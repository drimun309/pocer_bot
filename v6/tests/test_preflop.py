import collections
import gzip
import itertools
import unittest

from gto import DECK, read_json
from preflop import Blueprint, CONFIG, REFERENCE, blocker_counts, class_cards, class_index, class_name, load_blueprint


class PreflopChecks(unittest.TestCase):
    def test_all_1326_combos_map_to_169_classes_with_correct_multiplicities(self):
        counts = collections.Counter(class_index(pair) for pair in itertools.combinations(DECK, 2))
        self.assertEqual(len(counts), 169)
        for index, count in counts.items():
            name = class_name(index)
            self.assertEqual(count, 6 if len(name) == 2 else 4 if name.endswith("s") else 12)
            self.assertEqual(class_index(class_cards(index)), index)

    def test_card_removal_uses_1225_compatible_opponent_combos(self):
        matrix, multiplicities = blocker_counts()
        self.assertTrue((matrix.sum(axis=1) == 1225).all())
        self.assertEqual(multiplicities.sum(), 1326)
        aa = class_index(["As", "Ah"])
        self.assertEqual(matrix[aa, aa], 1)

    def test_truncated_or_corrupt_blueprint_is_rejected(self):
        source = REFERENCE / "blueprint" / "web" / "policy.gpobp.gz"
        if not source.exists():
            self.skipTest("Blueprint assets not installed")
        data = gzip.decompress(source.read_bytes())
        for broken in (b"bad", b"BADMAGIC" + data[8:], data[:-1]):
            with self.assertRaises(ValueError):
                Blueprint(broken)

    def test_pinned_policy_has_visited_preflop_distributions(self):
        if not REFERENCE.exists():
            self.skipTest("Blueprint source not installed")
        blueprint = load_blueprint(read_json(CONFIG))
        nodes = [i for i, node in enumerate(blueprint.nodes) if node.type == 0 and node.street == 0]
        self.assertEqual(len(nodes), 60)
        for index in nodes:
            for bucket in range(169):
                self.assertAlmostEqual(sum(blueprint.strategy(index, bucket)), 1.0)

    def test_unvisited_strategy_is_rejected_instead_of_inventing_uniform(self):
        if not REFERENCE.exists():
            self.skipTest("Blueprint source not installed")
        blueprint = load_blueprint(read_json(CONFIG))
        index = next(i for i, node in enumerate(blueprint.nodes) if node.type == 0 and node.street == 0)
        node = blueprint.nodes[index]
        data = bytearray(blueprint.data)
        start = blueprint.header["strategy_offset"] + node.strategy_offset
        data[start:start + node.nact] = bytes(node.nact)
        with self.assertRaisesRegex(ValueError, "Unvisited"):
            Blueprint(data).strategy(index, 0)


if __name__ == "__main__":
    unittest.main()
