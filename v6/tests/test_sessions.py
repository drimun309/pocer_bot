import copy
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from room_game import Hand, DECK, action_menu
from train_sessions import loss, masked_probabilities

spec = importlib.util.spec_from_file_location('prepare_sessions', ROOT / 'tools/prepare-sessions.py')
sessions = importlib.util.module_from_spec(spec); spec.loader.exec_module(sessions)


class SessionChecks(unittest.TestCase):
    def test_private_observation_and_distribution_mapping(self):
        state = Hand(DECK).observation(0)
        sessions.validate_observation(state)
        bad = copy.deepcopy(state); bad['opponent']['cards'] = ['As', 'Ah']
        with self.assertRaisesRegex(ValueError, 'Hidden'):
            sessions.validate_observation(bad)
        row = dict(state=state, action={'kind': 'call'}, mode='teacher',
                   options=[dict(action='call', prob=.25), dict(action='raise', toAmount=300, prob=.75)])
        (target, legal), source = sessions.training_target(row)
        self.assertEqual(source, 'teacher_distribution'); self.assertAlmostEqual(target[1], .25)
        self.assertAlmostEqual(target[4], .75); self.assertEqual(float(target[~legal].sum()), 0)
        row['evGuard'] = {'changed': True}; row['action'] = {'kind': 'fold'}
        (target, _), source = sessions.training_target(row)
        self.assertEqual(source, 'guarded_action'); self.assertEqual(target[0], 1)
        row['evGuard'] = {}; row['options'][1]['toAmount'] = 777
        self.assertIsNone(sessions.training_target(row)[0])

    def test_timezone_and_whole_match_split_across_midnight(self):
        self.assertEqual(sessions.local_day('2026-11-07T20:01:00Z'), '2026-11-08')
        rows = [dict(matchId=str(i), at=f'2026-11-07T18:{i:02}:00Z') for i in range(10)]
        rows.append(dict(matchId='7', at='2026-11-08T00:00:00Z'))
        split = sessions.split_matches(rows)
        self.assertEqual(len(split), 10); self.assertEqual(sum(split.values()), 2)
        self.assertEqual(split['7'], 0); self.assertEqual(split['9'], 1)

    def test_supervised_loss_learns_only_legal_actions(self):
        torch.manual_seed(4); torch.set_num_threads(1)
        model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Softmax(-1))
        x = torch.tensor([[1., 0.], [0., 1.]])
        y = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
        legal = torch.tensor([[True, True, False], [True, True, False]])
        optimizer = torch.optim.Adam(model.parameters(), lr=.1)
        before = float(loss(model, x, y, legal).mean().detach())
        for _ in range(60):
            optimizer.zero_grad(); loss(model, x, y, legal).mean().backward(); optimizer.step()
        self.assertLess(float(loss(model, x, y, legal).mean().detach()), before / 5)
        self.assertTrue(np.allclose(masked_probabilities(model, x, legal).detach().numpy()[:, 2], 0))


if __name__ == '__main__':
    unittest.main()
