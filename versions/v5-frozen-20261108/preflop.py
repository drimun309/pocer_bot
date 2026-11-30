"""Import and inspect a pinned, approximate HU MCCFR blueprint without manual charts."""
import argparse
import gzip
import itertools
import json
import math
import struct
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

from gto import ROOT, DECK, RANKS, combo, read_json, room_commit, sha256, write_json

CONFIG = ROOT / "configs" / "preflop-blueprint.json"
REFERENCE = ROOT / ".reference" / "gto-blueprint"
OUTPUT = ROOT / "data" / "preflop"
RECORD = struct.Struct("<6BH3I2i")
KINDS = ("root", "fold", "check", "call", "bet", "raise", "allin")


def class_index(cards):
    canonical = combo(cards)
    a, b = canonical[:2], canonical[2:]
    high, low = sorted((RANKS.index(a[0]), RANKS.index(b[0])), reverse=True)
    if high == low or a[1] == b[1]:
        return high * 13 + low
    return low * 13 + high


def class_name(index):
    row, column = divmod(index, 13)
    if row == column:
        return RANKS[row] * 2
    return RANKS[max(row, column)] + RANKS[min(row, column)] + ("s" if row > column else "o")


def class_cards(index):
    name = class_name(index)
    return [name[0] + "c", name[1] + ("c" if name.endswith("s") else "d")]


@dataclass(frozen=True)
class Node:
    type: int
    player: int
    street: int
    nact: int
    action_kind: int
    raises: int
    frac_milli: int
    child: int
    parent: int
    strategy_offset: int
    contribution0: int
    contribution1: int


class Blueprint:
    def __init__(self, data):
        if len(data) < 12 or data[:8] != b"GPOBP001":
            raise ValueError("Invalid blueprint magic")
        header_size = struct.unpack_from("<I", data, 8)[0]
        if header_size > 65536 or 12 + header_size > len(data):
            raise ValueError("Invalid blueprint header size")
        self.header = json.loads(data[12:12 + header_size])
        h = self.header
        if h.get("format") != "gpo-blueprint" or h.get("version") != 1 or h.get("node_record_bytes") != RECORD.size:
            raise ValueError("Unsupported blueprint format")
        if h.get("stack") != 10000 or h.get("blinds") != [50, 100] or h.get("buckets", [None])[0] != 169:
            raise ValueError("Expected the documented 100-BB heads-up game")
        for key in ("num_nodes", "num_slots", "nodes_offset", "strategy_offset"):
            if type(h.get(key)) is not int or h[key] < 0:
                raise ValueError("Invalid section offsets")
        if (h["nodes_offset"] < 12 + header_size or h["nodes_offset"] + h["num_nodes"] * RECORD.size > h["strategy_offset"]
                or h["strategy_offset"] + h["num_slots"] != len(data)):
            raise ValueError("Truncated or overlapping blueprint sections")
        self.data = data
        self.nodes = [Node(*RECORD.unpack_from(data, h["nodes_offset"] + i * RECORD.size)) for i in range(h["num_nodes"])]
        for index, node in enumerate(self.nodes):
            if node.type not in (0, 1, 2) or node.player not in (0, 1) or node.street not in range(4) or node.action_kind not in range(7):
                raise ValueError("Invalid node tag")
            if node.type == 0:
                if not 1 <= node.nact <= 16 or node.child + node.nact > len(self.nodes):
                    raise ValueError("Invalid decision children")
                slots = h["buckets"][node.street] * node.nact
                if node.strategy_offset + slots > h["num_slots"]:
                    raise ValueError("Strategy offset outside policy")
                for child in range(node.child, node.child + node.nact):
                    if self.nodes[child].parent != index:
                        raise ValueError("Child/parent mismatch")

    def token(self, index):
        node = self.nodes[index]
        if node.action_kind in (1, 2, 3, 6):
            return {1: "f", 2: "k", 3: "c", 6: "a"}[node.action_kind]
        if node.action_kind in (4, 5):
            return ("b" if node.action_kind == 4 else "r") + format(node.frac_milli / 1000, "g")
        raise ValueError("Root has no incoming action")

    def strategy(self, index, bucket):
        node = self.nodes[index]
        if node.type != 0 or not 0 <= bucket < self.header["buckets"][node.street]:
            raise ValueError("Invalid decision/bucket")
        start = self.header["strategy_offset"] + node.strategy_offset + bucket * node.nact
        raw = self.data[start:start + node.nact]
        if sum(raw) != 255:
            raise ValueError("Unvisited or malformed strategy; uniform substitution is forbidden")
        return [value / 255 for value in raw]

    def action(self, parent, child_index):
        node, child = self.nodes[parent], self.nodes[child_index]
        kind = KINDS[child.action_kind]
        action = {"token": self.token(child_index), "kind": kind if kind in ("fold", "check", "call") else "raise_to"}
        if action["kind"] == "raise_to":
            action["amount"] = child.contribution0 if node.player == 0 else child.contribution1
        return action


def load_blueprint(config):
    revision = subprocess.run(["git", "-c", f"safe.directory={REFERENCE.as_posix()}", "-C", str(REFERENCE),
                               "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if revision != config["source_commit"] or room_commit() != config["room_commit"]:
        raise ValueError("Pinned source revision mismatch")
    source = REFERENCE / "blueprint" / "web" / "policy.gpobp.gz"
    if sha256(source) != config["policy_sha256"]:
        raise ValueError("Blueprint checksum mismatch")
    return Blueprint(gzip.decompress(source.read_bytes()))


def blocker_counts():
    pairs = list(itertools.combinations(DECK, 2))
    counts = np.zeros((169, 169), dtype=np.float64)
    multiplicities = np.zeros(169, dtype=np.float64)
    for cards in pairs:
        multiplicities[class_index(cards)] += 1
    for own_class in range(169):
        own = set(class_cards(own_class))
        for cards in pairs:
            if own.isdisjoint(cards):
                counts[own_class, class_index(cards)] += 1
    return counts, multiplicities


def import_blueprint():
    config = read_json(CONFIG)
    blueprint = load_blueprint(config)
    blocker_matrix, multiplicities = blocker_counts()
    nodes, frontiers, rows = [], [], []
    initial_mass = math.comb(52, 2) * math.comb(50, 2)

    def visit(index, history, reaches):
        node = blueprint.nodes[index]
        if node.type != 0 or node.street != 0:
            return
        probabilities = np.asarray([blueprint.strategy(index, bucket) for bucket in range(169)])
        children = list(range(node.child, node.child + node.nact))
        actions = [blueprint.action(index, child) for child in children]
        nodes.append({"index": index, "history": history, "player": node.player,
                      "contributions": [node.contribution0, node.contribution1],
                      "actions": actions, "probabilities": probabilities.tolist()})
        other_mass = blocker_matrix @ reaches[1 - node.player]
        weights = multiplicities * reaches[node.player] * other_mass / initial_mass
        for bucket, weight in enumerate(weights):
            if weight > 1e-14:
                rows.append({"history": history, "node": index, "player": node.player,
                             "hand_class": class_name(bucket), "class_index": bucket,
                             "hero_cards": class_cards(bucket), "contributions": [node.contribution0, node.contribution1],
                             "actions": actions, "target": probabilities[bucket].tolist(), "weight": float(weight)})
        for action_index, child in enumerate(children):
            next_reaches = list(reaches)
            next_reaches[node.player] = reaches[node.player] * probabilities[:, action_index]
            next_history = history + [blueprint.token(child)]
            next_node = blueprint.nodes[child]
            if next_node.type == 0 and next_node.street == 1:
                joint_mass = float((multiplicities * next_reaches[0]) @ (blocker_matrix @ next_reaches[1])) / initial_mass
                if joint_mass > 1e-14:
                    frontiers.append({"node": child, "history": next_history,
                        "pot": next_node.contribution0 + next_node.contribution1,
                        "effective_stack": blueprint.header["stack"] - max(next_node.contribution0, next_node.contribution1),
                        "joint_reach_probability": joint_mass,
                        "ranges": {"ip": {class_name(b): float(v) for b, v in enumerate(next_reaches[0]) if v > 0},
                                   "oop": {class_name(b): float(v) for b, v in enumerate(next_reaches[1]) if v > 0}}})
            else:
                visit(child, next_history, next_reaches)

    visit(0, [], [np.ones(169), np.ones(169)])
    if len(nodes) != sum(n.type == 0 and n.street == 0 for n in blueprint.nodes):
        raise ValueError("Incomplete preflop tree traversal")
    policy = {"schema": config["schema"], "source": config, "header": blueprint.header,
              "classes": [class_name(index) for index in range(169)], "nodes": nodes,
              "frontiers": frontiers, "gto_certified": False, "live_play_ready": False}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pending = OUTPUT / "policy.pending.json"
    write_json(pending, policy)
    audit = subprocess.run(["node", str(ROOT / "tools" / "verify-preflop.mjs"), str(pending)],
                           capture_output=True, text=True, check=True)
    audit_report = json.loads(audit.stdout)
    pending.replace(OUTPUT / "policy.json")
    with (OUTPUT / "dataset.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, separators=(",", ":")) + "\n")
    write_json(OUTPUT / "manifest.json", {"schema": config["schema"], "source": config,
               "policy_sha256": sha256(OUTPUT / "policy.json"), "dataset_sha256": sha256(OUTPUT / "dataset.jsonl"),
               "preflop_nodes": len(nodes), "hand_classes": 169, "actual_combos": int(sum(multiplicities)),
               "training_rows": len(rows), "flop_frontiers": len(frontiers), "audit": audit_report,
               "gto_certified": False, "live_play_ready": False})
    print(json.dumps(read_json(OUTPUT / "manifest.json"), indent=2))


def query_policy(hand, history):
    policy = read_json(OUTPUT / "policy.json")
    manifest = read_json(OUTPUT / "manifest.json")
    if sha256(OUTPUT / "policy.json") != manifest["policy_sha256"]:
        raise ValueError("Policy checksum mismatch")
    bucket = class_index([hand[:2], hand[2:]])
    node = next((n for n in policy["nodes"] if n["history"] == history), None)
    if node is None:
        raise ValueError("History is outside the supported preflop tree")
    return {"hand_class": class_name(bucket), "history": history, "player": node["player"],
            "actions": [{**action, "probability": probability} for action, probability in
                        zip(node["actions"], node["probabilities"][bucket])],
            "quality": policy["source"]["quality"], "gto_certified": False, "live_play_ready": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("import", "query", "ranges"))
    parser.add_argument("--hand", default="AsAh")
    parser.add_argument("--history", nargs="*", default=[])
    args = parser.parse_args()
    if args.command == "import":
        import_blueprint()
    elif args.command == "query":
        print(json.dumps(query_policy(args.hand, args.history), indent=2))
    else:
        policy = read_json(OUTPUT / "policy.json")
        manifest = read_json(OUTPUT / "manifest.json")
        if sha256(OUTPUT / "policy.json") != manifest["policy_sha256"]:
            raise ValueError("Policy checksum mismatch")
        frontier = next((f for f in policy["frontiers"] if f["history"] == args.history), None)
        if frontier is None:
            raise ValueError("No supported flop frontier at that history")
        print(json.dumps({**frontier, "source": policy["source"], "gto_certified": False}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"Preflop import/query failed: {error}", file=sys.stderr)
        sys.exit(1)
