"""Build the reproducible v3 conditional postflop curriculum from imported priors."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gto import DECK, ROOT, canonical_board, read_json, sha256, write_json


def main():
    policy_path = ROOT / "data/preflop/policy.json"
    policy = read_json(policy_path)
    contexts = {"uniform": {"pot": 600, "effective_stack": 9700, "ranges": {"ip": "uniform", "oop": "uniform"}}}
    for name, history in (("open3", ["r1", "c"]), ("threebet9", ["r1", "r1", "c"]),
                          ("fourbet27", ["r1", "r1", "r1", "c"])):
        frontier = next(f for f in policy["frontiers"] if f["history"] == history)
        contexts[name] = {key: frontier[key] for key in ("pot", "effective_stack", "ranges")}
        contexts[name]["range_source"] = {"policy_sha256": sha256(policy_path), "history": history,
            "source_commit": policy["source"]["source_commit"], "gto_certified": False}
    contexts["fourbet27"]["all_in_threshold"] = 1.0
    rng, seen, scenarios = random.Random(20261109), set(), []
    for split, count in (("train", 6), ("validation", 2), ("test", 2)):
        for index in range(1, count + 1):
            while True:
                board = rng.sample(DECK, 5)
                family = canonical_board(board[:3])
                if family not in seen:
                    seen.add(family)
                    break
            for street, size, names in (("flop", 3, ("fourbet27",)), ("turn", 4, ("uniform", "open3")),
                                         ("river", 5, ("uniform", "open3", "threebet9"))):
                for name in names:
                    scenarios.append({"id": f"{split}-{index:02d}-{street}-{name}", "board": board[:size],
                                      "split": split, "range_context": name})
    seed = read_json(ROOT / "configs/river-seed.json")
    config = {key: value for key, value in seed.items() if key not in ("pot", "effective_stack", "ranges", "scenarios")}
    config.update(schema="gto-postflop-v3", dataset_id="postflop-v3", range_contexts=contexts, scenarios=scenarios,
        accuracy_pct_pot=0.3, timeout_seconds=300,
        scope="Conditional flop/turn/river teacher games with public combo ranges. Flop: 4-bet pots; turn: uniform/open3; river: uniform/open3/threebet9. Prior-street checks do not update imported preflop priors; current-street actions do. Not a full-game GTO certificate or live-play policy.")
    path = ROOT / "configs/postflop-v3.json"
    write_json(path, config)
    print(f"Wrote {path}: {len(scenarios)} scenarios, 10 split-disjoint flop families, 4 range contexts")


if __name__ == "__main__":
    main()
