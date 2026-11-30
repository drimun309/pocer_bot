"""Range-vs-range river CFR+, exact card removal and best responses in a finite betting tree.

Ranges are public model beliefs, not known opponent cards. Solving an isolated river
with heuristic entry beliefs is not safe continual resolving or a full-game GTO proof.
"""
import itertools
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from room_game import DECK, Hand, action_menu, card_id, features, hand_class, score, visible_strength

ROOT = Path(__file__).resolve().parent
RANGE_SCHEMA = 'public-river-ranges-v1'
book = json.loads((ROOT / 'data/preflop/hu-ranges.json').read_text())
nodes = {tuple(node['history']): node for node in book['nodes']}
class_index = {name: i for i, name in enumerate(book['classes'])}


class Kernel:
    """O(hands + cards * rank_groups), avoiding a dense hand-by-hand payoff matrix."""
    def __init__(self, combos, ranks):
        self.combos = np.asarray(combos, dtype=np.int64)
        self.a, self.b = self.combos.T
        self.ranks = np.asarray(ranks)
        _, self.group = np.unique(self.ranks, return_inverse=True)
        self.groups = int(self.group.max()) + 1
        self.card_groups = np.r_[self.a * self.groups + self.group, self.b * self.groups + self.group]

    def masses(self, reach):
        group = np.bincount(self.group, weights=reach, minlength=self.groups)
        by_card = np.bincount(self.card_groups, weights=np.r_[reach, reach], minlength=52 * self.groups).reshape(52, self.groups)
        prefix = np.r_[0., group.cumsum()]
        card_prefix = np.pad(by_card.cumsum(axis=1), ((0, 0), (1, 0)))
        compatible = prefix[-1] - card_prefix[self.a, -1] - card_prefix[self.b, -1] + reach
        weaker = prefix[self.group] - card_prefix[self.a, self.group] - card_prefix[self.b, self.group]
        tied = group[self.group] - by_card[self.a, self.group] - by_card[self.b, self.group] + reach
        return np.maximum(compatible, 0), np.maximum(weaker, 0), np.maximum(tied, 0)

    def compatible(self, reach):
        by_card = np.bincount(np.r_[self.a, self.b], weights=np.r_[reach, reach], minlength=52)
        return np.maximum(reach.sum() - by_card[self.a] - by_card[self.b] + reach, 0)


@lru_cache(maxsize=8)
def board_kernel(board):
    blocked = {card_id(c) for c in board}
    combos = list(itertools.combinations([c for c in range(52) if c not in blocked], 2))
    ranks = [score((*hole, *[card_id(c) for c in board])) for hole in combos]
    return Kernel(combos, ranks)


def reconstruct(state):
    if state['street'] != 'river' or len(state['board']) != 5:
        raise ValueError('River observation required')
    # Placeholder hole cards are independent of both real private hands.
    spare = [c for c in DECK if c not in state['board']]
    board = state['board']
    deck = [*spare[:4], spare[4], *board[:3], spare[5], board[3], spare[6], board[4], *spare[7:]]
    stacks = [0, 0]
    for p in [state['hero'], state['opponent']]: stacks[p['seat']] = p['stack'] + p['total']
    hand = Hand(deck, stacks=stacks, button=state['button'], number=state['hand'])
    for event in state['history']:
        if event['kind'] in ['check', 'call', 'fold', 'raise']:
            action = dict(kind='raise_to', amount=event['amount']) if event['kind'] == 'raise' else dict(kind=event['kind'])
            hand.act(event['seat'], action)
    actual = hand.observation(state['hero']['seat'])
    keys = ['actor', 'button', 'board', 'pot', 'bigBlind', 'street', 'legal', 'history']
    if any(actual[k] != state[k] for k in keys):
        raise ValueError('Replayed public state differs from the recorded room')
    for role in ['hero', 'opponent']:
        if any(actual[role][k] != state[role][k] for k in ['seat', 'stack', 'total', 'contribution']):
            raise ValueError('Replayed bankroll differs from the recorded room')
    return hand


def response(q, price, pressure, call, cheap, can_raise, street, style):
    gt = lambda t: 1 / (1 + np.exp(np.clip((t - q) / .05, -60, 60)))
    if style == 0:
        raise_p = gt(.8); call_p = gt(max(.57, price + .2 + (.08 if pressure > .25 else 0)))
    elif style == 1:
        value = gt(.64); light = .65 * gt(.44) if cheap else 0
        raise_p = value + (1 - value) * (light + (1 - light) * (.16 if call == 0 else 0))
        call_p = gt(price + .06 + (.1 if pressure > .4 else 0))
    elif style == 2:
        raise_p = gt(.79 if call > 500 else .66 if street == 'preflop' else .72)
        call_p = gt(price + (.065 if street == 'preflop' else .045) + min(.14, pressure * .28))
    else:
        raise_p = .3 * gt(.85); call_p = gt(price)
    if not can_raise: raise_p = np.zeros_like(q)
    return {'raise': raise_p, 'call': (1 - raise_p) * call_p if call else np.zeros_like(q),
            'check': 1 - raise_p if not call else np.zeros_like(q),
            'fold': (1 - raise_p) * (1 - call_p) if call else np.zeros_like(q)}


def canonical_cards(hole, board):
    suits = {}
    def convert(card):
        if card[1] not in suits: suits[card[1]] = 'cdhs'[len(suits)]
        return card[0] + suits[card[1]]
    public = [convert(c) for c in board]
    private = [convert(c) for c in sorted(hole, key=lambda c: -(card_id(c)//4))]
    return private, public


@lru_cache(maxsize=32768)
def symmetric_strength(hole, board):
    private, public = canonical_cards([DECK[c] for c in hole], [DECK[c] for c in board])
    return visible_strength(tuple(sorted(card_id(c) for c in private)), tuple(sorted(card_id(c) for c in public)))


def public_ranges(state, kernel=None):
    """Public board + action likelihoods only. Real hero cards do not enter either prior."""
    kernel = kernel or board_kernel(tuple(state['board']))
    classes = np.array([class_index[hand_class([DECK[a], DECK[b]])] for a, b in kernel.combos])
    weights = np.ones((2, len(classes), 4), np.float64)
    total = [0, 0]; contribution = [0, 0]; starting = [0, 0]
    for player in [state['hero'], state['opponent']]: starting[player['seat']] = player['stack'] + player['total']
    pot = 0; street = 'preflop'; tokens = []; projected = 0; strengths = {}; off_tree = False
    for event in state['history']:
        if event['street'] != street:
            street = event['street']; contribution = [0, 0]
        if event['kind'] not in ['blind', 'check', 'call', 'raise', 'fold']:
            continue
        seat = event['seat']; due = max(contribution) - contribution[seat]
        remaining = starting[seat] - total[seat]
        if event['kind'] != 'blind':
            role = int(seat != state['button']); node = nodes.get(tuple(tokens)) if street == 'preflop' and not off_tree else None
            if node is not None and node['player'] != role: node = None
            if node is not None and node['player'] == role:
                choices = [i for i, a in enumerate(node['actions']) if a['kind'] == ('raise_to' if event['kind'] == 'raise' else event['kind'])]
                if event['kind'] == 'raise' and choices:
                    fraction = (event['amount'] - contribution[seat] - due) / max(1, pot + due)
                    def distance(i):
                        token = node['actions'][i]['token']
                        return abs(event['amount'] - contribution[seat] - remaining) / max(1, remaining) if token == 'a' else abs(float(token[1:]) - fraction)
                    index = min(choices, key=distance); projected += int(distance(index) > .02)
                elif choices:
                    index = choices[0]
                else:
                    index = None
                if index is not None:
                    likelihood = .97 * np.array(node['frequencies'])[classes, index] + .03 / len(node['actions'])
                    weights[seat] *= likelihood[:, None]; tokens.append(node['actions'][index]['token'])
                else:
                    node = None
            if node is None:
                if street == 'preflop': off_tree = True
                n = {'preflop': 0, 'flop': 3, 'turn': 4, 'river': 5}[street]
                if street not in strengths:
                    if n == 5:
                        mass, weaker, tied = kernel.masses(np.ones(len(classes)))
                        strengths[street] = (weaker + .5 * tied) / mass
                    else:
                        visible = tuple(card_id(c) for c in state['board'][:n])
                        strengths[street] = np.array([symmetric_strength(tuple(hole), visible) for hole in kernel.combos])
                q = strengths[street]
                for style in range(4):
                    probabilities = response(q, due / max(1, pot + due), due / max(1, remaining), due,
                                             due <= max(200, pot * .2), remaining > due and starting[1-seat] > total[1-seat], street, style)
                    weights[seat, :, style] *= .03 + .97 * probabilities[event['kind']]
            weights[seat] /= weights[seat].sum()
        paid = event['amount'] - contribution[seat] if event['kind'] == 'raise' else event['amount'] if event['kind'] in ['blind', 'call'] else 0
        contribution[seat] += paid; total[seat] += paid; pot = event['pot']
    ranges = weights.sum(axis=2); ranges /= ranges.sum(axis=1, keepdims=True)
    return ranges, {'schema': RANGE_SCHEMA, 'preflop_reference_bb': 100, 'projected_preflop_actions': projected,
                    'preflop_off_tree': off_tree,
                    'postflop_model': 'regularized mixture of four V5 surrogate response families', 'gto_certified': False}


def range_features(state, kernel=None, ranges=None):
    kernel = kernel or board_kernel(tuple(state['board']))
    ranges = public_ranges(state, kernel)[0] if ranges is None else ranges
    classes = np.array([class_index[hand_class([DECK[a], DECK[b]])] for a, b in kernel.combos])
    hero = state['hero']['seat']
    # Public reach marginals; mutual private-card blockers are applied exactly in the solver.
    return np.concatenate([np.bincount(classes, weights=ranges[p], minlength=169) for p in [hero, 1-hero]]).astype(np.float32)


def river_features(state, history_limit=64, kernel=None, ranges=None, context=None):
    kernel = kernel or board_kernel(tuple(state['board']))
    ranges = public_ranges(state, kernel)[0] if ranges is None else ranges
    hero = state['hero']['seat']
    if context is None:
        m, w, t = kernel.masses(ranges[1-hero]); uniform, uw, ut = kernel.masses(np.ones(len(kernel.combos)))
        context = (range_features(state, kernel, ranges), (w + .5*t)/m, (uw + .5*ut)/uniform)
    vector, equity, percentile = context
    hole = tuple(sorted(card_id(c) for c in state['hero']['cards']))
    index = int(np.flatnonzero((kernel.combos == hole).all(axis=1))[0])
    canonical = {**state, 'hero': dict(state['hero'])}
    canonical['hero']['cards'], canonical['board'] = canonical_cards(state['hero']['cards'], state['board'])
    base = features(canonical, history_limit, strength_override=percentile[index])
    price = (state['legal']['call'] or 0) / max(1, state['pot'] + (state['legal']['call'] or 0))
    return np.r_[base, vector, equity[index], percentile[index], price].astype(np.float32)


@dataclass
class Node:
    actor: int | None = None
    slots: tuple = ()
    children: list = field(default_factory=list)
    pot: int = 0
    spent: tuple = (0, 0)
    winner: int | None = None
    button: int = 0
    regret: np.ndarray | None = None
    average: np.ndarray | None = None


def tree(hand):
    if hand.status == 'runout': hand.advance_runout()
    if hand.status == 'finished':
        return Node(pot=hand.result['pot'], spent=tuple(p['total'] for p in hand.players),
                    winner=hand.result['winners'][0] if hand.result['reason'] == 'fold' else None, button=hand.button)
    menu = action_menu(hand.observation(hand.actor)); node = Node(actor=hand.actor, slots=tuple(menu))
    for action in menu.values():
        child = hand.clone(); child.act(child.actor, action); node.children.append(tree(child))
    return node


class RiverSolver:
    def __init__(self, root, kernel, ranges):
        self.root, self.kernel = root, kernel
        self.ranges = np.asarray(ranges, np.float64)
        self.ranges = self.ranges / self.ranges.sum(axis=1, keepdims=True)
        self.normalizer = float(self.ranges[0] @ kernel.masses(self.ranges[1])[0])
        if self.normalizer <= 0: raise ValueError('Ranges have no compatible deals')
        self.nodes = []
        def visit(node):
            self.nodes.append(node)
            if node.children:
                node.regret = np.zeros((len(kernel.combos), len(node.children)))
                node.average = np.zeros_like(node.regret)
                for child in node.children: visit(child)
        visit(root)

    def terminal(self, node, opponent_reach, player):
        if node.winner is not None:
            return ((node.pot if node.winner == player else 0) - node.spent[player]) * self.kernel.compatible(opponent_reach)
        compatible, weaker, tied = self.kernel.masses(opponent_reach)
        tie_payout = node.pot // 2 + int(node.pot % 2 and player == 1-node.button)
        return node.pot * weaker + tie_payout * tied - node.spent[player] * compatible

    @staticmethod
    def policy(node, average=False):
        positive = node.average if average else np.maximum(node.regret, 0)
        mass = positive.sum(axis=1, keepdims=True)
        return np.divide(positive, mass, out=np.full_like(positive, 1/positive.shape[1]), where=mass > 0)

    def walk(self, node, reach, player, iteration=0, best_response=False):
        if not node.children: return self.terminal(node, reach[1-player], player)
        strategy = self.policy(node, average=iteration == 0)
        values = []
        for i, child in enumerate(node.children):
            next_reach = list(reach); next_reach[node.actor] = reach[node.actor] * strategy[:, i]
            values.append(self.walk(child, next_reach, player, iteration, best_response))
        actions = np.stack(values, axis=1)
        if node.actor != player: return actions.sum(axis=1)
        if best_response: return actions.max(axis=1)
        value = (strategy * actions).sum(axis=1)
        if iteration:
            node.regret = np.maximum(node.regret + actions - value[:, None], 0)
            node.average += iteration * reach[player][:, None] * strategy
        return value

    def quality(self):
        br = [float(self.ranges[p] @ self.walk(self.root, list(self.ranges), p, best_response=True)) / self.normalizer for p in range(2)]
        value = float(self.ranges[0] @ self.walk(self.root, list(self.ranges), 0)) / self.normalizer
        return {'best_response_values': br, 'value_player0': value, 'nash_conv_chips': max(0., sum(br)),
                'exploitability_chips': max(0., sum(br) / 2)}

    def solve(self, iterations=256, target_gap=None):
        for iteration in range(1, iterations + 1):
            for player in range(2): self.walk(self.root, list(self.ranges), player, iteration)
            if target_gap is not None and iteration % 64 == 0:
                if self.quality()['exploitability_chips'] <= target_gap: break
        return {**self.quality(), 'iterations': iteration, 'public_nodes': len(self.nodes), 'private_hands': len(self.kernel.combos)}
