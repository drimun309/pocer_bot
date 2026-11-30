import copy
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from gto import (DECK, POSTFLOP_SCHEMA, ROOT, combo, load_config, read_json, rows_from_tree,
                 scenario_config, sha256, solve, solver_commands, write_json)
from train_v3 import COMBOS, COMBO_INDEX, RangePolicy, encode_v3, load_ranges


class PostflopChecks(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "configs/river-seed.json")
        self.scenario = copy.deepcopy(self.config["scenarios"][0])
        self.scenario["board"] = self.scenario["board"][:4]
        available = [c for c in DECK if c not in self.scenario["board"]]
        self.hands = [combo(pair) for pair in itertools.combinations(available, 2)]

    def node(self, player, actions, target):
        return {"node_type": "action_node", "player": player, "actions": actions,
                "strategy": {"actions": actions, "strategy": {hand: target for hand in self.hands}}}

    def test_bayes_range_updates_follow_observed_actions_with_correct_roles(self):
        root = self.node(1, ["CHECK", "BET 300.000000"], [0.5, 0.5])
        for hand in self.hands:
            if hand[0] == hand[2] == "A":
                root["strategy"]["strategy"][hand] = [0.0, 1.0]
            elif hand[0] == hand[2] == "K":
                root["strategy"]["strategy"][hand] = [0.75, 0.25]
        root["childrens"] = {"BET 300.000000": self.node(0, ["FOLD", "CALL"], [0.5, 0.5])}
        contexts = []
        rows = list(rows_from_tree(root, self.config, self.scenario, contexts))
        self.assertEqual(len(contexts), 2)
        after = contexts[1]
        aa = next(h for h in self.hands if h[0] == h[2] == "A")
        kk = next(h for h in self.hands if h[0] == h[2] == "K")
        self.assertAlmostEqual(after["ranges"][1][aa] / after["ranges"][1][kk], 4)
        self.assertEqual(after["ranges"][0], contexts[0]["ranges"][0])
        self.assertTrue(all(row["street"] == "turn" for row in rows))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write_json(path / "range-contexts.json", {"schema": POSTFLOP_SCHEMA, "order": ["ip", "oop"], "contexts": contexts})
            _, bank, uniform = load_ranges(path, {"range_contexts_sha256": sha256(path / "range-contexts.json")})
            self.assertAlmostEqual(float(bank[1, 1, COMBO_INDEX[aa]] / bank[1, 1, COMBO_INDEX[kk]]), 4)
            self.assertTrue(torch.allclose(bank.sum(-1), torch.ones(2, 2)))
            self.assertTrue(torch.allclose(uniform.sum(-1), torch.ones(2, 2)))

    def test_call_can_end_the_current_street_without_exporting_future_cards(self):
        root = self.node(1, ["CHECK", "BET 300.000000"], [0.0, 1.0])
        call = self.node(0, ["CALL"], [1.0])
        call["childrens"] = {"CALL": {"node_type": "chance_node", "deal_number": 0}}
        root["childrens"] = {"BET 300.000000": call}
        contexts = []
        rows = list(rows_from_tree(root, self.config, self.scenario, contexts))
        self.assertEqual(len(rows), 2 * len(self.hands))
        self.assertEqual(len(contexts), 2)
        row = next(row for row in rows if row["history"])
        self.assertEqual(row["pot"], 900)
        self.assertEqual(row["stacks"], [9700, 9400])
        self.assertEqual(len(row["board"]), 4)
        call["childrens"]["CALL"]["dealcards"] = {"2d": {}}
        with self.assertRaisesRegex(ValueError, "unexpected expanded chance"):
            list(rows_from_tree(root, self.config, self.scenario, []))

    def test_same_flop_family_cannot_leak_across_streets_and_splits(self):
        config = {**self.config, "schema": "gto-postflop-v3", "range_contexts": {
            "uniform": {key: self.config[key] for key in ("pot", "effective_stack", "ranges")}},
            "scenarios": [
                {"id": "flop", "board": ["Ac", "Kd", "2h"], "split": "train", "range_context": "uniform"},
                {"id": "turn", "board": ["As", "Kh", "2d", "Jc"], "split": "test", "range_context": "uniform"}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            write_json(path, config)
            with self.assertRaisesRegex(ValueError, "Suit-isomorphic"):
                load_config(path)

    def test_model_depends_on_ranges_and_encoder_ignores_actual_opponent_cards(self):
        contexts = []
        row = next(rows_from_tree(self.node(1, ["CHECK", "BET 300.000000"], [0.5, 0.5]),
                                  self.config, self.scenario, contexts))
        row["hand_features"] = [0.0] * 15
        before = encode_v3(row, 100)
        row["opponent_cards"] = ["Kh", "Kd"]
        self.assertEqual(before, encode_v3(row, 100))
        torch.manual_seed(17)
        model = RangePolicy(len(before[0]))
        x = torch.tensor([before[0], before[0]])
        ranges = torch.zeros(2, 2, len(COMBOS))
        ranges[0, :, 0] = 1
        ranges[1, :, -1] = 1
        logits = model(x, ranges)
        self.assertGreater(float((logits[0] - logits[1]).abs().max().detach()), 1e-5)
        logits.sum().backward()
        self.assertGreater(float(model.range_encoder[0].weight.grad.abs().sum()), 0)

    def test_unchanged_solver_inputs_can_be_reused_when_other_contexts_change(self):
        solver = ROOT / ".tools/texassolver/console_solver.exe"
        if not solver.exists():
            self.skipTest("Solver not installed")
        scenario = {**self.scenario, "range_context": "uniform"}
        config = {**self.config, "schema": "gto-postflop-v3", "dataset_id": "cache-test", "scenarios": [scenario],
                  "range_contexts": {"uniform": {key: self.config[key] for key in ("pot", "effective_stack", "ranges")}}}
        with tempfile.TemporaryDirectory() as temporary, patch("gto.DATA", Path(temporary)), \
                patch("gto.room_commit", return_value=config["room_commit"]), \
                patch("gto.subprocess.run", side_effect=AssertionError("Cache reuse must not run a process")):
            directory = Path(temporary) / "cache-test" / scenario["id"]
            directory.mkdir(parents=True)
            (directory / "input.txt").write_text(solver_commands(scenario_config(config, scenario), scenario,
                                                               directory / "strategy.pending.json"))
            write_json(directory / "strategy.json", {})
            metadata = {"config_sha256": "previous-config", "scenario": scenario,
                        "input_sha256": sha256(directory / "input.txt"), "solver_sha256": sha256(solver),
                        "strategy_sha256": sha256(directory / "strategy.json"),
                        "room_engine_sha256": sha256(ROOT / ".reference/room/src/poker.js")}
            write_json(directory / "metadata.json", metadata)
            solve(config)
            self.assertEqual(len(read_json(directory / "metadata.json")["verified_config_sha256s"]), 1)
            config["range_contexts"]["uniform"]["all_in_threshold"] = 1.0
            with self.assertRaisesRegex(ValueError, "changed inputs"):
                solve(config)

    def test_range_context_cannot_override_runtime_settings_or_use_invalid_threshold(self):
        for override in ({"threads": 0}, {"all_in_threshold": -1}, {"all_in_threshold": True}):
            config = {**self.config, "range_contexts": {"bad": override}}
            with self.assertRaises(ValueError):
                scenario_config(config, {"range_context": "bad"})


if __name__ == "__main__":
    unittest.main()
