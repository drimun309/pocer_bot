import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from room_game import DECK, Hand, card_id
from river_solver import Kernel, Node, RiverSolver, board_kernel, public_ranges, range_features, reconstruct, river_features, tree


def river_state(button=0):
    hand = Hand(np.random.default_rng(8).permutation(DECK).tolist(), button=button)
    while hand.street != 'river':
        legal = hand.legal(); hand.act(hand.actor, dict(kind='check' if legal['check'] else 'call'))
    return hand


class RiverChecks(unittest.TestCase):
    def test_card_removal_kernel_matches_dense_payoffs_and_odd_chip(self):
        kernel = board_kernel(('As', 'Kd', '7h', '5c', '2s'))
        rng = np.random.default_rng(3); reach = rng.random(len(kernel.combos))
        mass, weak, tied = kernel.masses(reach)
        for i in rng.choice(len(reach), 40, replace=False):
            compatible = ~np.isin(kernel.combos, kernel.combos[i]).any(axis=1)
            self.assertAlmostEqual(mass[i], reach[compatible].sum(), places=9)
            self.assertAlmostEqual(weak[i], reach[compatible & (kernel.ranks < kernel.ranks[i])].sum(), places=9)
            self.assertAlmostEqual(tied[i], reach[compatible & (kernel.ranks == kernel.ranks[i])].sum(), places=9)
        ranges = np.ones((2, len(reach)))
        solver = RiverSolver(Node(pot=301, spent=(150, 151), button=0), kernel, ranges)
        for player in [0, 1]:
            value = solver.terminal(solver.root, reach, player)
            for i in range(15):
                compatible = ~np.isin(kernel.combos, kernel.combos[i]).any(axis=1)
                payout = np.where(kernel.ranks[i] > kernel.ranks, 301, np.where(kernel.ranks[i] == kernel.ranks, 150 + player, 0))
                expected = ((payout - solver.root.spent[player]) * compatible * reach).sum()
                self.assertAlmostEqual(value[i], expected, places=8)

    def test_cfr_plus_matches_known_kuhn_value_and_best_response(self):
        # Three mutually exclusive private types, same information structure as Kuhn.
        kernel = Kernel([(0, 1), (2, 3), (4, 5)], [0, 1, 2])
        showdown = lambda n: Node(pot=2*n, spent=(n, n))
        fold = lambda winner: Node(pot=2, spent=(1, 1), winner=winner)
        after_bet = Node(actor=1, slots=(0, 1), children=[fold(0), showdown(2)])
        check_bet = Node(actor=0, slots=(0, 1), children=[fold(1), showdown(2)])
        after_check = Node(actor=1, slots=(1, 7), children=[showdown(1), check_bet])
        root = Node(actor=0, slots=(1, 7), children=[after_check, after_bet])
        solver = RiverSolver(root, kernel, np.ones((2, 3)))
        before = solver.quality()['exploitability_chips']
        result = solver.solve(1000)
        self.assertLess(result['exploitability_chips'], .01)
        self.assertLess(result['exploitability_chips'], before / 20)
        self.assertAlmostEqual(result['value_player0'], -1/18, delta=.005)

    def test_replay_and_terminal_tree_match_room_both_buttons(self):
        for button in [0, 1]:
            hand = river_state(button); state = hand.observation(hand.actor)
            restored = reconstruct(state)
            self.assertEqual(restored.history, hand.history)
            self.assertEqual(restored.legal(), hand.legal())
            root = tree(restored)
            self.assertTrue(root.children)
            def check(node):
                if node.children:
                    for child in node.children: check(child)
                else:
                    self.assertEqual(sum(node.spent), node.pot)
            check(root)
            bad = copy.deepcopy(state); bad['legal']['raiseTo']['min'] += 1
            with self.assertRaisesRegex(ValueError, 'differs'): reconstruct(bad)

    def test_public_priors_ignore_real_private_cards_and_deck(self):
        hand = river_state(); state = hand.observation(hand.actor)
        kernel = board_kernel(tuple(state['board'])); a, _ = public_ranges(state, kernel)
        altered = copy.deepcopy(state); altered['hero']['cards'] = ['As', 'Ah']
        altered['opponent']['cards'] = ['Ks', 'Kh']; altered['deck'] = list(reversed(DECK))
        b, _ = public_ranges(altered, kernel)
        self.assertTrue(np.array_equal(a, b)); self.assertTrue(np.allclose(a.sum(axis=1), 1))
        vector = range_features(state, kernel, a)
        self.assertEqual(len(vector), 338); self.assertTrue(np.allclose(vector.reshape(2,169).sum(axis=1), 1))

    def test_range_inputs_are_suit_invariant_and_private_only(self):
        state = river_state().observation(1)
        original = river_features(state)
        self.assertEqual(len(original), 890); self.assertTrue(np.isfinite(original).all())
        changed = copy.deepcopy(state); suits = dict(zip('cdhs','hscd'))
        swap = lambda c: c[0]+suits[c[1]]
        changed['hero']['cards'] = list(map(swap,changed['hero']['cards']))
        changed['board'] = list(map(swap,changed['board']))
        self.assertTrue(np.allclose(original,river_features(changed),atol=1e-6))
        changed = copy.deepcopy(state); changed['opponent']['cards']=['As','Ah']; changed['deck']=list(DECK)
        self.assertTrue(np.array_equal(original,river_features(changed)))


if __name__ == '__main__': unittest.main()
