import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import pyspiel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from room_game import Hand, DECK, NoLimitGame, FEATURE_SIZE, features, action_menu
from deep_cfr_v6 import Solver
from street_replay import StreetReplay
from open_spiel.python.pytorch.deep_cfr import AdvantageMemory

ROOT = Path(__file__).resolve().parents[1]


class V6Checks(unittest.TestCase):
    def test_frozen_v5_assets_and_running_source_are_unchanged(self):
        frozen = ROOT.parent / 'versions/v5-frozen-20261108'
        manifest = json.loads((frozen / 'FROZEN_V5.json').read_text())
        for name, expected in manifest['files'].items():
            self.assertEqual(hashlib.sha256((frozen / name).read_bytes()).hexdigest(), expected, name)
        for name in ['live-bot.mjs', 'blueprint-runtime.mjs', 'range-ev-policy.mjs']:
            self.assertEqual(hashlib.sha256((ROOT.parent / name).read_bytes()).hexdigest(), manifest['files'][name], name)
        for name, expected in manifest['files'].items():
            if name.startswith(('models/', 'configs/', 'data/preflop/', '.reference/')) or name == 'data/gto/shortstack-equity.json':
                self.assertEqual(hashlib.sha256((ROOT.parent / name).read_bytes()).hexdigest(), expected, name)
        self.assertFalse((frozen / '.env').exists()); self.assertFalse((ROOT / '.env').exists())

    def test_python_arena_matches_original_engine(self):
        report = json.loads((ROOT / 'models/v6-engine-parity.json').read_text())
        self.assertEqual(report['hands'], 2000); self.assertGreater(report['transitions'], 7000)
        self.assertTrue(report['all_states_identical'])

    def test_private_features_ignore_other_cards_and_future_deck(self):
        hand = Hand(DECK, stacks=[2000, 18000])
        original = features(hand.observation(hand.actor))
        changed = hand.clone(); other = 1 - hand.actor
        changed.players[other]['cards'] = ('As', 'Ah')
        changed.deck = tuple(reversed(changed.deck))
        self.assertTrue(np.array_equal(original, features(changed.observation(changed.actor))))
        observation = hand.observation(hand.actor); observation['opponent']['cards'] = ['Ks', 'Kh']
        self.assertTrue(np.array_equal(original, features(observation)))
        self.assertEqual(len(original), FEATURE_SIZE)

    def test_full_public_history_is_retained(self):
        hand = Hand(DECK); state = hand.observation(hand.actor)
        a = features(state); state['history'] = [dict(e) for e in state['history']]
        state['history'][0]['amount'] += 1
        self.assertFalse(np.array_equal(a, features(state)))

    def test_action_menu_and_deep_cfr_utilities(self):
        game = NoLimitGame([10, 20, 40, 60, 100]); random = np.random.default_rng(123)
        for _ in range(100):
            state = game.sample()
            while not state.is_terminal():
                observation = state.hand.observation(state.current_player()); legal = observation['legal']; menu = action_menu(observation)
                self.assertEqual(len({json.dumps(a, sort_keys=True) for a in menu.values()}), len(menu))
                for action in menu.values():
                    if action['kind'] == 'raise_to': self.assertTrue(legal['raiseTo']['min'] <= action['amount'] <= legal['raiseTo']['max'])
                    else: self.assertTrue(legal[action['kind']])
                self.assertTrue(np.isfinite(state.information_state_tensor()).all())
                state = state.child(int(random.choice(state.legal_actions())))
            self.assertAlmostEqual(sum(state.returns()), 0)
            self.assertLessEqual(max(abs(x) for x in state.returns()), 1)

    def test_reservoir_resume_keeps_samples_and_policy_normalized(self):
        torch.set_num_threads(1)
        game = pyspiel.load_game('kuhn_poker')
        solver = Solver(game, memory_capacity=100, num_traversals=10, batch_size_advantage=16,
                        batch_size_strategy=16, advantage_network_train_steps=2, policy_network_train_steps=2)
        with tempfile.TemporaryDirectory(dir=ROOT / 'models') as directory:
            path = Path(directory) / 'resume.pt'
            solver.train_iterations(2, Path(directory) / 'progress.json', checkpoint=path)
            other = Solver(game, memory_capacity=100)
            other.load_resume(path)
            self.assertEqual(other._iteration, solver._iteration)
            self.assertEqual(len(other.strategy_buffer), len(solver.strategy_buffer))
            self.assertTrue(np.array_equal(other.strategy_buffer.experience.info_state[:len(other.strategy_buffer)],
                                           solver.strategy_buffer.experience.info_state[:len(solver.strategy_buffer)]))
            state = game.new_initial_state(); state.apply_action(0); state.apply_action(1)
            probs = other.action_probabilities(state)
            self.assertAlmostEqual(sum(probs.values()), 1)

    def test_kuhn_exact_exploitability_and_known_value(self):
        result = json.loads((ROOT / 'models/deepcfr-v6/kuhn/metrics.json').read_text())
        self.assertLess(result['deep_cfr_exploitability'], 0.05)
        self.assertLess(abs(result['self_play_value'][0] + 1 / 18), 0.02)

    def test_leduc_improves_over_uniform_on_exact_exploitability(self):
        result = json.loads((ROOT / 'models/deepcfr-v6/leduc/metrics.json').read_text())
        self.assertLess(result['deep_cfr_exploitability'], 0.5)
        self.assertLess(result['deep_cfr_exploitability'], result['uniform_exploitability'] * 0.25)

    def test_street_replay_keeps_rare_early_decisions_and_aligned_labels(self):
        buffer = StreetReplay(40)
        for street, count in enumerate([100, 100, 100, 900]):
            for _ in range(count):
                vector = np.zeros(549, np.float32); vector[285 + street] = 1
                buffer.append(AdvantageMemory(vector, np.array([1]), np.array([street], np.float32)))
        self.assertEqual([len(b) for b in buffer.buffers], [10, 10, 10, 10])
        sample = buffer.sample(256); streets = sample.info_state[:,285:289].argmax(1)
        self.assertTrue(np.array_equal(np.bincount(streets), [64, 64, 64, 64]))
        self.assertTrue(np.array_equal(streets, sample.advantage[:,0]))

    def test_balanced_replay_resume_and_chance_generator(self):
        torch.set_num_threads(1)
        game = NoLimitGame([20, 40], history_limit=64, balanced_replay=True)
        kwargs = dict(memory_capacity=64, num_traversals=2, batch_size_advantage=16, batch_size_strategy=16,
                      advantage_network_train_steps=1, policy_network_train_steps=1)
        solver = Solver(game, **kwargs)
        with tempfile.TemporaryDirectory(dir=ROOT / 'models') as directory:
            path = Path(directory) / 'resume.pt'
            solver.train_iterations(1, Path(directory) / 'progress.json', checkpoint=path)
            other_game = NoLimitGame([20, 40], history_limit=64, balanced_replay=True)
            other = Solver(other_game, **kwargs); other.load_resume(path)
            self.assertIsInstance(other.strategy_buffer, StreetReplay)
            self.assertTrue(np.array_equal(other.strategy_buffer.experience.info_state, solver.strategy_buffer.experience.info_state))
            self.assertEqual(game.sample().hand.parity_view(), other_game.sample().hand.parity_view())


if __name__ == '__main__': unittest.main()
