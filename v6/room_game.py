"""The arena's heads-up rules, sampled-deck Deep CFR adapter, and public-only features.

Rules ported from pinned soadiv/room src/poker.js; parity is checked by tools/check_room_v6.mjs.
The trainer samples a complete hidden deck once per traversal. Neither future cards nor the
opponent's hole cards are accessible to information_state_tensor.
"""
import copy
import functools
import hashlib
import json
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyspiel

RANKS, SUITS = '23456789TJQKA', 'cdhs'
DECK = tuple(r + s for r in RANKS for s in SUITS)
STREETS = ('preflop', 'flop', 'turn', 'river')
KINDS = ('blind', 'fold', 'check', 'call', 'raise', 'street', 'refund', 'showdown')
MAX_EVENTS, NUM_ACTIONS = 512, 9
FEATURE_SIZE = 104 + 169 + 20 + MAX_EVENTS * 4


def card_id(card):
    return RANKS.index(card[0]) * 4 + SUITS.index(card[1])


def score(cards):
    counts = [0] * 15; suits = [[], [], [], []]; mask = 0
    for card in cards:
        rank = card // 4 + 2; counts[rank] += 1; mask |= 1 << rank; suits[card % 4].append(rank)
    def straight(bits):
        for high in range(14, 5, -1):
            if bits & (31 << (high - 4)) == 31 << (high - 4):
                return high
        return 5 if bits & ((1 << 14) | 60) == (1 << 14) | 60 else 0
    def value(category, ranks):
        result = category
        for r in (list(ranks) + [0] * 5)[:5]: result = result * 15 + r
        return result
    flush = next((s for s in suits if len(s) >= 5), None)
    if flush:
        high = straight(sum(1 << rank for rank in flush))
        if high: return value(8, [high])
    ranks = [r for r in range(14, 1, -1) if counts[r]]
    pairs = [r for r in ranks if counts[r] >= 2]
    trips = [r for r in ranks if counts[r] >= 3]
    quads = [r for r in ranks if counts[r] == 4]
    if quads: return value(7, [quads[0], next(r for r in ranks if r != quads[0])])
    if trips and any(r != trips[0] for r in pairs):
        return value(6, [trips[0], next(r for r in pairs if r != trips[0])])
    if flush: return value(5, sorted(flush, reverse=True))
    high = straight(mask)
    if high: return value(4, [high])
    if trips: return value(3, [trips[0]] + [r for r in ranks if r != trips[0]][:2])
    if len(pairs) >= 2: return value(2, pairs[:2] + [next(r for r in ranks if r not in pairs[:2])])
    if pairs: return value(1, [pairs[0]] + [r for r in ranks if r != pairs[0]][:3])
    return value(0, ranks)


class Hand:
    def __init__(self, deck, stacks=(10000, 10000), button=0, number=1, small_blind=50, big_blind=100):
        self.deck = tuple(deck); self.cursor = 4; self.initial_stacks = list(stacks)
        self.button, self.number, self.small_blind, self.big_blind = button, number, small_blind, big_blind
        self.players = [dict(seat=i, stack=stacks[i], contribution=0, total=0,
                             cards=(deck[0 if i != button else 1], deck[2 if i != button else 3]), lastAction=None)
                        for i in range(2)]
        self.board = (); self.street = 'preflop'; self.status = 'active'; self.actor = button
        self.current_bet = big_blind; self.last_raise = big_blind
        self.pending = {0, 1}; self.raise_rights = {0, 1}; self.history = (); self.result = None
        for seat, blind in [(button, small_blind), (1 - button, big_blind)]:
            amount = min(self.players[seat]['stack'], blind); self.commit(seat, amount); self.record('blind', seat, amount)
        self.current_bet = max(p['contribution'] for p in self.players)
        self.close_all_in()

    @property
    def pot(self): return sum(p['total'] for p in self.players)

    def clone(self):
        other = copy.copy(self); other.players = [dict(p) for p in self.players]
        other.pending = set(self.pending); other.raise_rights = set(self.raise_rights)
        return other

    def commit(self, seat, amount):
        p = self.players[seat]; p['stack'] -= amount; p['contribution'] += amount; p['total'] += amount

    def record(self, kind, seat=None, amount=None):
        self.history += (dict(index=len(self.history), street=self.street, kind=kind, seat=seat, amount=amount, pot=self.pot),)
        if seat is not None and kind != 'refund': self.players[seat]['lastAction'] = dict(kind=kind, amount=amount)

    def legal(self, seat=None):
        if seat is None: seat = self.actor
        if self.status != 'active' or seat != self.actor: return None
        p, other = self.players[seat], self.players[1 - seat]
        call = min(p['stack'], max(0, self.current_bet - p['contribution']))
        maximum = p['stack'] + p['contribution']
        can_raise = seat in self.raise_rights and other['stack'] > 0 and maximum > self.current_bet
        return dict(fold=call > 0, check=call == 0, call=call if call else None,
                    raiseTo=dict(min=min(maximum, self.current_bet + self.last_raise), max=maximum) if can_raise else None)

    def act(self, seat, action):
        if self.status != 'active' or self.actor != seat: raise ValueError('Not your turn')
        legal = self.legal(seat); p = self.players[seat]; other = 1 - seat; kind = action['kind']
        if kind == 'fold':
            if not legal['fold']: raise ValueError('Cannot fold')
            self.record('fold', seat); self.finish([other], 'fold'); return
        if kind == 'check':
            if not legal['check']: raise ValueError('Cannot check')
            self.record('check', seat)
        elif kind == 'call':
            if legal['call'] is None: raise ValueError('Cannot call')
            self.commit(seat, legal['call']); self.record('call', seat, legal['call'])
        elif kind == 'raise_to':
            amount = action['amount']
            if not legal['raiseTo'] or not legal['raiseTo']['min'] <= amount <= legal['raiseTo']['max']:
                raise ValueError('Illegal raise')
            increment = amount - self.current_bet
            self.commit(seat, amount - p['contribution']); self.current_bet = amount
            if increment >= self.last_raise: self.last_raise = increment; self.raise_rights.add(other)
            self.pending.add(other); self.record('raise', seat, amount)
        else: raise ValueError('Unknown action')
        self.pending.discard(seat); self.raise_rights.discard(seat)
        if self.close_all_in(): return
        if not self.pending: self.next_street()
        else: self.actor = other

    def refund(self):
        difference = self.players[0]['total'] - self.players[1]['total']
        if difference:
            seat = 0 if difference > 0 else 1; amount = abs(difference); p = self.players[seat]
            p['stack'] += amount; p['total'] -= amount; p['contribution'] -= amount; self.record('refund', seat, amount)

    def close_all_in(self):
        if not any(p['stack'] == 0 for p in self.players): return False
        alive = next((i for i, p in enumerate(self.players) if p['stack'] > 0), -1)
        if alive >= 0 and self.players[alive]['contribution'] < self.players[1 - alive]['contribution']:
            self.pending = {alive}; self.actor = alive
        else:
            self.refund(); self.pending.clear(); self.actor = None; self.status = 'runout'
        return True

    def next_street(self):
        if self.street == 'river': self.showdown(); return
        self.cursor += 1; self.street = STREETS[STREETS.index(self.street) + 1]
        count = 3 if self.street == 'flop' else 1
        self.board += self.deck[self.cursor:self.cursor + count]; self.cursor += count
        for p in self.players: p['contribution'] = 0
        self.current_bet = 0; self.last_raise = self.big_blind
        self.pending = {0, 1}; self.raise_rights = {0, 1}; self.actor = 1 - self.button; self.record('street')

    def advance_runout(self):
        if self.status != 'runout': raise ValueError('Not running out')
        if self.street == 'river': self.showdown(); return
        self.next_street(); self.status = 'runout'; self.actor = None

    def showdown(self):
        values = [score([card_id(c) for c in (*p['cards'], *self.board)]) for p in self.players]
        self.finish([0, 1] if values[0] == values[1] else [0] if values[0] > values[1] else [1], 'showdown')

    def finish(self, winners, reason):
        self.refund(); pot = self.pot; payouts = [pot // len(winners) if i in winners else 0 for i in range(2)]
        remainder = pot - sum(payouts)
        payouts[1 - self.button if 1 - self.button in winners else winners[0]] += remainder
        for i in range(2): self.players[i]['stack'] += payouts[i]
        self.result = dict(winners=winners, reason=reason, pot=pot, payouts=payouts,
                           deltas=[p['stack'] - self.initial_stacks[i] for i, p in enumerate(self.players)])
        self.status = 'finished'; self.actor = None; self.record(reason)

    def observation(self, seat):
        p, other = self.players[seat], self.players[1 - seat]
        return dict(hand=self.number, button=self.button, actor=self.actor, street=self.street,
                    board=list(self.board), pot=self.pot, bigBlind=self.big_blind,
                    hero={**p, 'cards': list(p['cards'])},
                    opponent={k: other[k] for k in ['seat', 'stack', 'contribution', 'total']},
                    legal=self.legal(seat), history=list(self.history))

    def parity_view(self):
        return dict(status=self.status, street=self.street, actor=self.actor, board=list(self.board), pot=self.pot,
                    players=[{**p, 'cards': list(p['cards'])} for p in self.players],
                    legal=[self.legal(0), self.legal(1)], history=list(self.history), result=self.result)


def action_menu(state, raise_cap=3):
    legal = state['legal']; actions = {}
    if not legal: return actions
    if legal['fold']: actions[0] = dict(kind='fold')
    actions[1] = dict(kind='check' if legal['check'] else 'call')
    raises = sum(e['kind'] == 'raise' and e['street'] == state['street'] for e in state['history'])
    if legal['raiseTo']:
        lo, hi = legal['raiseTo']['min'], legal['raiseTo']['max']
        targets = []
        if raises < raise_cap:
            if state['street'] == 'preflop': targets += [(2, 2 * state['bigBlind']), (3, 5 * state['bigBlind'] // 2), (4, 3 * state['bigBlind'])]
            for slot, fraction in [(5, 0.5), (6, 1.0)]:
                # JS Math.round for non-negative chips.
                amount = state['hero']['contribution'] + (legal['call'] or 0) + int((state['pot'] + (legal['call'] or 0)) * fraction + 0.5)
                targets.append((slot, min(hi, max(lo, amount))))
            targets.append((8, lo))
        targets.append((7, hi)); seen = set()
        for slot, amount in targets:
            if lo <= amount <= hi and amount not in seen:
                actions[slot] = dict(kind='raise_to', amount=amount); seen.add(amount)
    return actions


_chance = json.loads((Path(__file__).parent / 'data/gto/shortstack-equity.json').read_text())
_class_strength = {}
for name, row in zip(_chance['classes'], _chance['training']):
    _class_strength[name] = sum(q * (6 if len(c) == 2 else 4 if c.endswith('s') else 12)
                                for q, c in zip(row, _chance['classes'])) / 1326


def hand_class(cards):
    a, b = sorted(cards, key=lambda c: RANKS.index(c[0]), reverse=True)
    return a[0] + b[0] + ('' if a[0] == b[0] else 's' if a[1] == b[1] else 'o')


@functools.lru_cache(maxsize=32768)
def visible_strength(hole, board):
    if not board: return _class_strength[hand_class([DECK[c] for c in hole])]
    available = np.array([c for c in range(52) if c not in (*hole, *board)])
    rng = np.random.default_rng(zlib.crc32(bytes((*hole, 255, *board))))
    points = 0.0
    for _ in range(16):
        sample = rng.choice(available, size=7 - len(board), replace=False).tolist()
        runout = (*board, *sample[2:]); a = score((*hole, *runout)); b = score((*sample[:2], *runout))
        points += 0.5 if a == b else 1 if a > b else 0
    return points / 16


def features(state, history_limit=MAX_EVENTS, strength_override=None):
    hero, other, legal = state['hero'], state['opponent'], state['legal']
    history = state['history']
    if len(history) > history_limit: raise ValueError('History exceeds this checkpoint\'s supported bound')
    out = np.zeros(293 + history_limit * 4, dtype=np.float32)
    hole = tuple(sorted(card_id(c) for c in hero['cards'])); board = tuple(sorted(card_id(c) for c in state['board']))
    for c in hole: out[c] = 1
    for c in board: out[52 + c] = 1
    out[104 + _chance['classes'].index(hand_class(hero['cards']))] = 1
    depth = min(hero['stack'] + hero['total'], other['stack'] + other['total'])
    raised = legal['raiseTo'] if legal else None
    scalars = [depth / 10000, hero['stack'] / 20000, other['stack'] / 20000,
               hero['total'] / 20000, other['total'] / 20000, hero['contribution'] / 20000,
               other['contribution'] / 20000, state['pot'] / 20000, (legal['call'] or 0) / 20000 if legal else 0,
               raised['min'] / 20000 if raised else 0, raised['max'] / 20000 if raised else 0,
               float(hero['seat'] == state['button'])]
    scalars += [float(state['street'] == s) for s in STREETS]
    scalars += [visible_strength(hole, board) if strength_override is None else strength_override, score((*hole, *board)) // (15 ** 5) / 8,
                max(sum(c % 4 == suit for c in (*hole, *board)) for suit in range(4)) / 7, len(history) / MAX_EVENTS]
    out[273:293] = scalars
    for i, event in enumerate(history):
        kind = KINDS.index(event['kind'])
        role = 0 if event['seat'] is None else 1 if event['seat'] == state['button'] else 2
        out[293 + i * 4:297 + i * 4] = [kind / 7, role / 2, (event['amount'] or 0) / 20000,
                                      STREETS.index(event['street']) / 3]
    return out


class RoomState:
    def __init__(self, hand, history_limit=MAX_EVENTS): self.hand = hand; self.history_limit = history_limit
    def is_terminal(self): return self.hand.status == 'finished'
    def is_chance_node(self): return False
    def current_player(self): return self.hand.actor if self.hand.actor is not None else -2
    def legal_actions(self, player=None):
        if self.is_terminal() or player is not None and player != self.hand.actor: return []
        return list(action_menu(self.hand.observation(self.hand.actor)))
    def information_state_tensor(self, player=None):
        return features(self.hand.observation(self.hand.actor if player is None else player), self.history_limit)
    def child(self, action):
        hand = self.hand.clone(); menu = action_menu(hand.observation(hand.actor)); hand.act(hand.actor, menu[action])
        while hand.status == 'runout': hand.advance_runout()
        return RoomState(hand, self.history_limit)
    def returns(self):
        return [v / min(self.hand.initial_stacks) for v in self.hand.result['deltas']]


class DealRoot:
    sampled_deal_root = True
    def __init__(self, game): self.game = game
    def information_state_tensor(self, player=0): return np.zeros(293 + self.game.history_limit * 4, np.float32)
    def sample(self): return self.game.sample()


class NoLimitGame:
    def __init__(self, depths=(20, 40), seed=20261108, history_limit=MAX_EVENTS, balanced_replay=False):
        if any(not 1 <= d <= 100 for d in depths): raise ValueError('Supported initial depths: 1..100 BB')
        if not 32 <= history_limit <= MAX_EVENTS: raise ValueError('Unsupported history bound')
        self.depths = tuple(depths); self.rng = np.random.default_rng(seed)
        self.history_limit = history_limit; self.balanced_replay = balanced_replay
    def get_type(self): return SimpleNamespace(dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL)
    def num_players(self): return 2
    def num_distinct_actions(self): return NUM_ACTIONS
    def new_initial_state(self): return DealRoot(self)
    def sample(self):
        chips = int(self.rng.choice(self.depths)) * 100
        stacks = [chips, chips]
        if self.rng.random() < 0.5:
            stacks[int(self.rng.integers(2))] = 20000 - chips
        hand = Hand(self.rng.permutation(DECK).tolist(), stacks=stacks)
        while hand.status == 'runout': hand.advance_runout()
        return RoomState(hand, self.history_limit)


if __name__ == '__main__':
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if 'scores' in request:
                print(json.dumps({'scores': [score(cards) for cards in request['scores']]}), flush=True)
                continue
            hand = Hand(request['deck'], request['stacks'], request['button'])
            def digest():
                text = json.dumps(hand.parity_view(), sort_keys=True, separators=(',', ':'))
                return hashlib.sha256(text.encode()).hexdigest()
            hashes = [digest()]
            for entry in request['actions']:
                if entry['action']['kind'] == 'runout': hand.advance_runout()
                else: hand.act(entry['seat'], entry['action'])
                hashes.append(digest())
            print(json.dumps({'hashes': hashes}), flush=True)
        except Exception as error:
            print(json.dumps({'error': repr(error)}), flush=True)
