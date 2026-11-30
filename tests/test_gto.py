import copy
import itertools
import json
import tempfile
import unittest
from pathlib import Path

from gto import (ROOT, DECK, action_amount, combo, convergence, full_range, load_config,
                 probabilities, range_reach, range_scale, range_text, rows_from_tree, solver_action)


class GtoChecks(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "configs" / "river-seed.json")
        self.scenario = self.config["scenarios"][0]

    def tree(self, target):
        hands = [combo(pair) for pair in itertools.combinations([c for c in DECK if c not in self.scenario["board"]], 2)]
        return {"node_type": "action_node", "player": 1, "actions": ["CHECK", "BET 300.000000"],
                "strategy": {"actions": ["CHECK", "BET 300.000000"], "strategy": {h: target for h in hands}}}

    def test_solver_errors_and_unconverged_results_are_rejected(self):
        self.assertEqual(convergence("Total exploitability 0.08 precent", 0.1), 0.08)
        for log in ("command not recognized: x\nTotal exploitability 0.01 precent",
                    "Total exploitability 0.11 precent", "No output", "Total exploitability -1 precent"):
            with self.assertRaises(ValueError):
                convergence(log, 0.1)

    def test_probabilities_preserve_mixtures_and_reject_bad_labels(self):
        self.assertEqual(probabilities([0.25, 0.75], 2), [0.25, 0.75])
        for values in ([0.2, 0.3], [-0.1, 1.1], [float("nan"), 0], [1]):
            with self.assertRaises(ValueError):
                probabilities(values, 2)

    def test_card_blockers_and_joint_reach_mass(self):
        rows = list(rows_from_tree(self.tree([0.25, 0.75]), self.config, self.scenario))
        self.assertEqual(len(rows), 1081)
        self.assertAlmostEqual(sum(row["weight"] for row in rows), 1.0)
        for row in rows:
            self.assertFalse(set(row["hero_cards"]) & set(row["board"]))
            self.assertNotIn("opponent_cards", row)

    def test_weighted_ranges_preserve_small_weights_and_card_removal(self):
        spec = {"AA": 1.0, "AKs": 0.00392156862745098, "72o": 0.0}
        encoded = {name: float(weight) for name, weight in (part.split(":") for part in range_text(spec).split(","))}
        self.assertGreater(min(encoded.values()), 0.005)
        self.assertAlmostEqual(encoded["AKs"] / encoded["AA"], spec["AKs"])
        self.assertGreater(range_scale(spec), 1.0)
        reach = range_reach(spec, ["As", "Ks", "2c", "7d", "Jh"])
        self.assertEqual(len(reach), 6)  # Three AA and three suited AK combos survive.
        self.assertEqual(len(range_reach("uniform", self.scenario["board"])), 1081)

    def test_weighted_joint_reach_agrees_with_enumeration(self):
        config = copy.deepcopy(self.config)
        config["ranges"] = {"ip": {"AA": 0.5, "KK": 1.0}, "oop": {"AA": 1.0, "AKs": 0.2}}
        rows = list(rows_from_tree(self.tree([0.25, 0.75]), config, self.scenario))
        reaches = [range_reach(config["ranges"][p], self.scenario["board"]) for p in ("ip", "oop")]
        def cards(hand):
            return {hand[:2], hand[2:]}
        masses = {h: w * sum(v for other, v in reaches[0].items() if not cards(h) & cards(other))
                  for h, w in reaches[1].items()}
        total = sum(masses.values())
        self.assertAlmostEqual(sum(row["weight"] for row in rows), 1.0)
        for row in rows:
            self.assertAlmostEqual(row["weight"], masses[combo(row["hero_cards"])] / total)

    def test_weighted_config_requires_matching_preflop_provenance(self):
        config = copy.deepcopy(self.config)
        config["ranges"] = {"ip": {"AA": 1.0}, "oop": {"KK": 1.0}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "verified imported preflop"):
                load_config(path)

    def test_zero_reach_branches_do_not_become_training_examples(self):
        tree = self.tree([0.0, 1.0])
        child = self.tree([0.25, 0.75])
        child["player"] = 0
        tree["childrens"] = {"CHECK": child}
        rows = list(rows_from_tree(tree, self.config, self.scenario))
        self.assertEqual(len(rows), 1081)
        self.assertTrue(all(row["history"] == [] for row in rows))

    def test_held_out_board_cannot_leak_into_training(self):
        config = copy.deepcopy(self.config)
        config["scenarios"][-1]["board"] = config["scenarios"][0]["board"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_suit_isomorphic_board_cannot_leak_between_splits(self):
        config = copy.deepcopy(self.config)
        mapping = dict(zip("cdhs", "dhsc"))
        config["scenarios"][-1]["board"] = [c[0] + mapping[c[1]] for c in config["scenarios"][0]["board"]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Suit-isomorphic"):
                load_config(path)

    def test_repeated_raise_labels_are_paid_chips_not_raise_to(self):
        from train import action_slot
        self.assertEqual(solver_action("RAISE 4800.000000", 300), {"kind": "raise_to", "amount": 5100})
        row = {"player": 1, "pot": 2400, "stacks": [8200, 9400], "contributions": [1500, 300]}
        self.assertEqual(action_slot(row, "RAISE 4800.000000"), 5)
        self.assertEqual(action_slot(row, "RAISE 9400.000000"), 6)
        root = self.tree([0.0, 1.0])
        def node(player, actions):
            hands = root["strategy"]["strategy"]
            return {"node_type": "action_node", "player": player, "actions": actions,
                    "strategy": {"actions": actions, "strategy": {h: [0.0, 1.0] for h in hands}}}
        second = node(0, ["FOLD", "RAISE 1500.000000"])
        third = node(1, ["FOLD", "RAISE 4800.000000"])
        fourth = node(0, ["CALL", "RAISE 8200.000000"])
        root["childrens"] = {"BET 300.000000": second}
        second["childrens"] = {"RAISE 1500.000000": third}
        third["childrens"] = {"RAISE 4800.000000": fourth}
        exported = next(r for r in rows_from_tree(root, self.config, self.scenario) if len(r["history"]) == 3)
        self.assertEqual(exported["pot"], 7200)
        self.assertEqual(exported["contributions"], [1500, 5100])
        self.assertEqual(exported["stacks"], [8200, 4600])

    def test_uniform_range_is_complete_and_chip_targets_are_exact(self):
        self.assertEqual(len(full_range().split(",")), 169)
        self.assertEqual(combo(["As", "Kh"]), combo(["Kh", "As"]))
        self.assertEqual(action_amount("RAISE 1500.000000"), ("RAISE", 1500))
        for label in ("BET 10.5", "RAISE nan", "ALL_IN", "BET -1"):
            with self.assertRaises(ValueError):
                action_amount(label)
        with self.assertRaises(ValueError):
            combo(["As", "As"])

    def test_neural_features_cannot_read_opponent_hole_cards(self):
        from train import encode
        row = next(rows_from_tree(self.tree([0.25, 0.75]), self.config, self.scenario))
        row["hand_features"] = [0.0] * 15
        encoded = encode(row, self.config["big_blind"])
        row["opponent_cards"] = ["As", "Ah"]
        self.assertEqual(encoded, encode(row, self.config["big_blind"]))

    def test_solver_paths_work_when_workspace_contains_spaces(self):
        from gto import solver_commands
        output = ROOT / "data" / "gto" / "river-dry" / "strategy.pending.json"
        commands = solver_commands(self.config, self.scenario, output)
        self.assertIn("dump_result ../../data/gto/river-dry/strategy.pending.json", commands)
        self.assertNotIn("set_raise_limit", commands)  # Unsupported by the pinned TexasSolver release.


if __name__ == "__main__":
    unittest.main()
