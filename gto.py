"""Reproducible conditional river solves and reach-weighted soft-label export."""
import argparse
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "gto"
EXPORT_SCHEMA = "gto-river-dataset-v2-paid-chips"
POSTFLOP_SCHEMA = "gto-postflop-dataset-v3"
RANKS, SUITS = "23456789TJQKA", "cdhs"
DECK = [r + s for r in RANKS for s in SUITS]
CARD = re.compile(r"^[2-9TJQKA][cdhs]$")


def dataset_directory(config):
    name = config.get("dataset_id")
    if name is None:
        return DATA
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9-]+", name):
        raise ValueError("Invalid dataset_id")
    return DATA / name


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def combo(cards):
    if len(cards) != 2 or len(set(cards)) != 2 or any(not CARD.fullmatch(c) for c in cards):
        raise ValueError("Expected two distinct cards")
    return "".join(sorted(cards, key=DECK.index))


def full_range():
    ranks = RANKS[::-1]
    return ",".join(ranks[i] + ranks[j] + suffix
                    for i in range(13) for j in range(i, 13)
                    for suffix in ([""] if i == j else ["s", "o"]))


def hand_class(cards):
    a, b = sorted(cards, key=lambda card: RANKS.index(card[0]), reverse=True)
    return a[0] + b[0] + ("" if a[0] == b[0] else "s" if a[1] == b[1] else "o")


def range_text(specification):
    if specification == "uniform":
        return full_range()
    scale = range_scale(specification)
    return ",".join(f"{name}:{weight * scale:.12g}" for name, weight in specification.items() if weight > 0)


def range_scale(specification):
    if specification == "uniform":
        return 1.0
    # v0.2.0 PrivateRangeConverter drops weights <= 0.005. A common multiplier
    # preserves the normalized range while keeping every positive combo.
    return max(1.0, 0.01 / min(weight for weight in specification.values() if weight > 0))


def range_reach(specification, board):
    result = {}
    for pair in itertools.combinations([card for card in DECK if card not in board], 2):
        weight = 1.0 if specification == "uniform" else specification.get(hand_class(pair), 0.0)
        if weight > 0:
            result[combo(pair)] = weight
    return result


def normalise_reach(reach):
    total = sum(reach.values())
    if total <= 0 or any(not math.isfinite(value) or value < 0 for value in reach.values()):
        raise ValueError("Invalid public range mass")
    return {hand: value / total for hand, value in reach.items() if value > 0}


def validate_ranges(config):
    ranges = config.get("ranges")
    if ranges == {"ip": "uniform", "oop": "uniform"}:
        return
    if not isinstance(ranges, dict) or set(ranges) != {"ip", "oop"}:
        raise ValueError("Expected IP and OOP ranges")
    classes = set(full_range().split(","))
    for specification in ranges.values():
        if not isinstance(specification, dict) or not specification or not set(specification) <= classes:
            raise ValueError("Expected explicit 169-class range weights")
        if any(type(weight) not in (float, int) or not math.isfinite(weight) or not 0 <= weight <= 1
               for weight in specification.values()) or sum(specification.values()) <= 0:
            raise ValueError("Invalid range weights")
    provenance = config.get("range_source", {})
    policy_path = ROOT / "data" / "preflop" / "policy.json"
    if provenance.get("policy_sha256") != sha256(policy_path):
        raise ValueError("Weighted ranges require a verified imported preflop policy")
    policy = read_json(policy_path)
    frontier = next((f for f in policy["frontiers"] if f["history"] == provenance.get("history")), None)
    if (frontier is None or frontier["ranges"] != ranges or frontier["pot"] != config["pot"]
            or frontier["effective_stack"] != config["effective_stack"]):
        raise ValueError("Ranges or chips differ from the recorded preflop frontier")


def scenario_config(config, scenario):
    if "range_contexts" not in config:
        return config
    name = scenario.get("range_context")
    if name not in config["range_contexts"]:
        raise ValueError("Unknown range context")
    context = config["range_contexts"][name]
    if not isinstance(context, dict) or set(context) - {"pot", "effective_stack", "ranges", "range_source", "all_in_threshold"}:
        raise ValueError("Unsupported range-context setting")
    threshold = context.get("all_in_threshold", config["all_in_threshold"])
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError("Invalid range-context all-in threshold")
    return {**config, **context}


def load_config(path):
    config = read_json(path)
    dataset_directory(config)
    if config.get("schema") not in ("gto-river-seed-v1", "gto-postflop-v3"):
        raise ValueError("Unsupported config schema")
    postflop = config["schema"] == "gto-postflop-v3"
    if postflop and (not isinstance(config.get("range_contexts"), dict) or not config["range_contexts"]):
        raise ValueError("Postflop v3 requires range contexts")
    if not postflop:
        validate_ranges(config)
    for key in ("big_blind", "max_iterations", "threads", "timeout_seconds"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"Invalid {key}")
    accuracy = config.get("accuracy_pct_pot")
    if not isinstance(accuracy, (int, float)) or not 0 < accuracy <= 1:
        raise ValueError("accuracy_pct_pot must be in (0, 1]")
    if type(config.get("all_in")) is not bool or not 0 < config.get("all_in_threshold", 0) <= 1:
        raise ValueError("Invalid all-in settings")
    for key in ("bet_sizes_pct", "raise_sizes_pct"):
        if not config.get(key) or any(type(v) is not int or v <= 0 for v in config[key]):
            raise ValueError(f"Invalid {key}")
    seen_ids, seen_boards, board_splits = set(), set(), {}
    if not config.get("scenarios"):
        raise ValueError("No scenarios")
    for scenario in config["scenarios"]:
        board = scenario["board"]
        game = scenario_config(config, scenario)
        for key in ("pot", "effective_stack"):
            if type(game.get(key)) is not int or game[key] <= 0:
                raise ValueError(f"Invalid {key}")
        if postflop:
            validate_ranges(game)
        if not re.fullmatch(r"[a-z0-9-]+", scenario["id"]) or scenario["id"] in seen_ids:
            raise ValueError("Scenario ids must be unique lowercase names")
        if len(board) not in ((3, 4, 5) if postflop else (5,)) or len(set(board)) != len(board) or any(not CARD.fullmatch(c) for c in board):
            raise ValueError("Expected distinct cards on a supported postflop street")
        if scenario["split"] not in ("train", "validation", "test"):
            raise ValueError("Invalid split")
        board_key = (scenario.get("range_context"), tuple(sorted(board)))
        if board_key in seen_boards:
            raise ValueError("A board must occur in only one scenario/split")
        # A public flop family stays in one split even when later streets or ranges differ.
        canonicals = [("board", canonical_board(board))]
        if postflop:
            canonicals.append(("flop", canonical_board(board[:3])))
        for canonical in canonicals:
            if canonical in board_splits and board_splits[canonical] != scenario["split"]:
                raise ValueError("Suit-isomorphic boards cannot cross train/validation/test splits")
            board_splits[canonical] = scenario["split"]
        seen_ids.add(scenario["id"])
        seen_boards.add(board_key)
    return config


def canonical_board(board):
    return min(tuple(sorted(card[0] + permutation[SUITS.index(card[1])] for card in board))
               for permutation in itertools.permutations(SUITS))


def room_commit():
    reference = ROOT / ".reference" / "room"
    result = subprocess.run(["git", "-c", f"safe.directory={reference.as_posix()}", "-C", str(reference),
                             "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    return result.stdout.strip()


def solver_commands(config, scenario, output):
    commands = [f"set_pot {config['pot']}", f"set_effective_stack {config['effective_stack']}",
                "set_board " + ",".join(scenario["board"]),
                "set_range_ip " + range_text(config["ranges"]["ip"]),
                "set_range_oop " + range_text(config["ranges"]["oop"])]
    for position in ("oop", "ip"):
        for street in ("flop", "turn", "river"):
            for kind, key in (("bet", "bet_sizes_pct"), ("raise", "raise_sizes_pct")):
                commands.append(f"set_bet_sizes {position},{street},{kind}," + ",".join(map(str, config[key])))
            if config["all_in"]:
                commands.append(f"set_bet_sizes {position},{street},allin")
    commands += [f"set_allin_threshold {config['all_in_threshold']}", "build_tree",
                 f"set_thread_num {config['threads']}", f"set_accuracy {config['accuracy_pct_pot']}",
                 f"set_max_iteration {config['max_iterations']}", "set_print_interval 50",
                 "set_use_isomorphism 1", "start_solve",
                 "set_dump_rounds " + ("1" if config["schema"] == "gto-postflop-v3" else "3"),
                 "dump_result " + Path(os.path.relpath(output, ROOT / ".tools" / "texassolver")).as_posix()]
    return "\n".join(commands) + "\n"


def convergence(log, limit):
    if re.search(r"command not recognized|ArgumentParser error|terminate called|runtime_error", log, re.I):
        raise ValueError("Solver reported an error; inspect solver.log")
    values = re.findall(r"Total exploitability\s+([-+0-9.eE]+)\s+precent", log)
    if not values:
        raise ValueError("No convergence metric reported")
    value = float(values[-1])
    if not math.isfinite(value) or value < 0 or value > limit + 1e-6:
        raise ValueError(f"Solver did not meet accuracy target: {value} > {limit}% of pot")
    return value


def solve(config, force=False, only=None):
    solver = ROOT / ".tools" / "texassolver" / "console_solver.exe"
    if not solver.is_file():
        raise ValueError("Run setup.ps1 to install TexasSolver")
    if room_commit() != config["room_commit"]:
        raise ValueError("Room revision changed; recheck rule compatibility before using it")
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if config["schema"] == "gto-postflop-v3":
        archive = dataset_directory(config) / "solve-configs" / (config_hash + ".json")
        if not archive.exists():
            write_json(archive, config)
    selected = [s for s in config["scenarios"] if only is None or s["id"] == only]
    if not selected:
        raise ValueError("Unknown scenario")
    for scenario in selected:
        game = scenario_config(config, scenario)
        directory = dataset_directory(config) / scenario["id"]
        metadata_path = directory / "metadata.json"
        if metadata_path.exists() and not force:
            metadata = read_json(metadata_path)
            expected_input = solver_commands(game, scenario, directory / "strategy.pending.json")
            inputs_match = (directory / "input.txt").read_text(encoding="utf-8") == expected_input
            same_config = metadata.get("config_sha256") == config_hash
            reusable = (config["schema"] == "gto-postflop-v3" and metadata.get("scenario") == scenario
                        and inputs_match and metadata.get("input_sha256") == sha256(directory / "input.txt"))
            if ((not same_config and not reusable) or not inputs_match or
                    metadata.get("strategy_sha256") != sha256(directory / "strategy.json") or
                    metadata.get("solver_sha256") != sha256(solver) or
                    metadata.get("room_engine_sha256") != sha256(ROOT / ".reference/room/src/poker.js")):
                raise ValueError("Existing result has changed inputs; use --force to recalculate")
            if not same_config:
                verified = metadata.setdefault("verified_config_sha256s", [])
                if config_hash not in verified:
                    verified.append(config_hash)
                    write_json(metadata_path, metadata)
            print(f"{scenario['id']}: verified existing solve", flush=True)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / "strategy.pending.json"
        output.unlink(missing_ok=True)
        input_path = directory / "input.txt"
        input_path.write_text(solver_commands(game, scenario, output), encoding="utf-8")
        started = time.monotonic()
        process = subprocess.run([str(solver), "--input_file", str(input_path), "--resource_dir",
                                  str(solver.parent / "resources"), "--mode", "holdem"],
                                 cwd=solver.parent, capture_output=True, timeout=config["timeout_seconds"],
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        log = (process.stdout + process.stderr).decode("utf-8", errors="replace")
        clean_log = "\n".join(line.replace("\b", "") for line in log.splitlines() if len(line) < 1000)
        (directory / "solver.log").write_text(clean_log, encoding="utf-8")
        if process.returncode:
            raise ValueError(f"Solver exited with code {process.returncode}")
        accuracy = convergence(log, config["accuracy_pct_pot"])
        tree = read_json(output)
        if tree.get("node_type") != "action_node" or tree.get("player") != 1:
            raise ValueError("Unexpected solver root (OOP must act first)")
        output.replace(directory / "strategy.json")
        write_json(metadata_path, {"schema": config["schema"], "scenario": scenario, "scope": config["scope"],
                   "input_sha256": sha256(input_path),
                   "solver_range_multipliers": {p: range_scale(r) for p, r in game["ranges"].items()},
                   "config_sha256": config_hash, "solver_sha256": sha256(solver),
                   "strategy_sha256": sha256(directory / "strategy.json"), "room_commit": config["room_commit"],
                   "room_engine_sha256": sha256(ROOT / ".reference" / "room" / "src" / "poker.js"),
                   "solver_reported_exploitability_pct_pot": accuracy,
                   "target_pct_pot": config["accuracy_pct_pot"], "elapsed_seconds": round(time.monotonic() - started, 3)})
        print(f"{scenario['id']}: converged to {accuracy:.6f}% of pot", flush=True)


def probabilities(values, count):
    if len(values) != count or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Invalid strategy probabilities")
    total = sum(values)
    if abs(total - 1) > 1e-4:
        raise ValueError("Strategy probabilities do not sum to one")
    return [v / total for v in values]


def action_amount(label):
    """TexasSolver BET/RAISE labels are chips PAID, not a street-level raise_to."""
    if label in ("FOLD", "CHECK", "CALL"):
        return label, 0
    match = re.fullmatch(r"(BET|RAISE) ([0-9]+(?:\.[0-9]+)?)", label)
    if not match or not float(match[2]).is_integer():
        raise ValueError(f"Unsupported or fractional-chip action: {label}")
    return match[1], int(float(match[2]))


def solver_action(label, contribution):
    kind, paid = action_amount(label)
    if kind in ("BET", "RAISE"):
        return {"kind": "raise_to", "amount": contribution + paid}
    return {"kind": kind.lower()}


def rows_from_tree(tree, config, scenario, range_contexts=None):
    board = scenario["board"]
    hands = [combo(pair) for pair in itertools.combinations([c for c in DECK if c not in board], 2)]
    initial_reaches = [range_reach(config["ranges"][position], board) for position in ("ip", "oop")]
    total_oop = sum(initial_reaches[1].values())
    oop_cards = {card: 0.0 for card in DECK}
    for hand, weight in initial_reaches[1].items():
        oop_cards[hand[:2]] += weight
        oop_cards[hand[2:]] += weight
    joint_mass = sum(weight * max(0.0, total_oop - oop_cards[hand[:2]] - oop_cards[hand[2:]]
                                 + initial_reaches[1].get(hand, 0.0)) for hand, weight in initial_reaches[0].items())
    if joint_mass <= 0:
        raise ValueError("Ranges have no compatible joint deal")
    valid_hands = set(hands)

    def visit(node, reaches, stacks, contributions, pot, history):
        if node.get("node_type") == "chance_node" and range_contexts is not None and len(board) < 5:
            if node.get("dealcards") or node.get("deal_number") != 0:
                raise ValueError("V3 exports the current street; unexpected expanded chance node")
            return
        if node.get("node_type") != "action_node":
            raise ValueError("Unsupported strategy node")
        if any(sum(reach.values()) <= 0 for reach in reaches):
            return
        player = node["player"]
        if player not in (0, 1):
            raise ValueError("Invalid actor")
        actions = node["actions"]
        if not actions or len(set(actions)) != len(actions) or actions != node["strategy"]["actions"]:
            raise ValueError("Action list mismatch")
        strategies = {}
        for hand, values in node["strategy"]["strategy"].items():
            key = combo([hand[:2], hand[2:]])
            if key in strategies or key not in valid_hands:
                raise ValueError("Duplicate combo or collision with board")
            strategies[key] = probabilities(values, len(actions))
        if not set(initial_reaches[player]) <= set(strategies):
            raise ValueError("Incomplete private-hand coverage")
        other = 1 - player
        context_id = None
        if range_contexts is not None:
            context_id = len(range_contexts)
            range_contexts.append({"scenario_id": scenario["id"], "board": board, "history": history,
                "player": player, "ranges": [normalise_reach(reach) for reach in reaches]})
        # Precompute blocker-adjusted opponent mass once per node, not per hand.
        total_other = sum(reaches[other].values())
        card_mass = {card: 0.0 for card in DECK}
        for hand, value in reaches[other].items():
            card_mass[hand[:2]] += value
            card_mass[hand[2:]] += value
        for hand, target in strategies.items():
            other_mass = max(0.0, total_other - card_mass[hand[:2]] - card_mass[hand[2:]] + reaches[other].get(hand, 0.0))
            weight = reaches[player].get(hand, 0.0) * other_mass / joint_mass
            if weight > 1e-14:
                row = {"scenario_id": scenario["id"], "split": scenario["split"], "board": board,
                       "hero_cards": [hand[:2], hand[2:]], "player": player, "pot": pot,
                       "stacks": stacks, "contributions": contributions, "history": history,
                       "actions": actions, "target": target, "weight": weight}
                if range_contexts is not None:
                    row.update(street={3: "flop", 4: "turn", 5: "river"}[len(board)], range_context=context_id)
                yield row
        for label, child in node.get("childrens", {}).items():
            if label not in actions:
                raise ValueError("Unknown child action")
            index = actions.index(label)
            new_reaches = list(reaches)
            new_reaches[player] = {h: value * strategies[h][index] for h, value in reaches[player].items()}
            kind, amount = action_amount(label)
            new_stacks, new_contributions = list(stacks), list(contributions)
            paid = min(stacks[player], max(contributions) - contributions[player]) if kind == "CALL" else amount
            if kind not in ("CHECK", "CALL", "BET", "RAISE") or paid < 0 or paid > stacks[player]:
                raise ValueError("Unexpected nonterminal action")
            new_stacks[player] -= paid
            new_contributions[player] += paid
            yield from visit(child, new_reaches, new_stacks, new_contributions, pot + paid, history + [label])

    yield from visit(tree, initial_reaches, [config["effective_stack"]] * 2, [0, 0], config["pot"], [])


def export_dataset(config_path, config):
    data = dataset_directory(config)
    for scenario in config["scenarios"]:
        game = scenario_config(config, scenario)
        directory = data / scenario["id"]
        metadata = read_json(directory / "metadata.json")
        expected_config = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        accepted_configs = [metadata["config_sha256"]]
        if config["schema"] == "gto-postflop-v3":
            accepted_configs += metadata.get("verified_config_sha256s", [])
        if (expected_config not in accepted_configs or
                metadata["strategy_sha256"] != sha256(directory / "strategy.json") or
                metadata["room_commit"] != room_commit() or
                (directory / "input.txt").read_text(encoding="utf-8") != solver_commands(
                    game, scenario, directory / "strategy.pending.json") or
                metadata["room_engine_sha256"] != sha256(ROOT / ".reference" / "room" / "src" / "poker.js")):
            raise ValueError("Solve provenance check failed")
        convergence((directory / "solver.log").read_text(encoding="utf-8"), config["accuracy_pct_pot"])
    parity = subprocess.run(["node", str(ROOT / "tools" / "verify-room.mjs"), str(config_path)],
                            check=True, capture_output=True, text=True)
    parity_report = json.loads(parity.stdout)
    write_json(data / "room-parity.json", parity_report)
    counts = {}
    contexts = [] if config["schema"] == "gto-postflop-v3" else None
    pending = data / "dataset.pending.jsonl"
    with pending.open("w", encoding="utf-8", newline="\n") as file:
        for scenario in config["scenarios"]:
            count = 0
            tree = read_json(data / scenario["id"] / "strategy.json")
            hand_features = read_json(data / scenario["id"] / "hand-features.json")
            for row in rows_from_tree(tree, scenario_config(config, scenario), scenario, contexts):
                row["hand_features"] = hand_features[combo(row["hero_cards"])]
                file.write(json.dumps(row, separators=(",", ":")) + "\n")
                count += 1
            counts[scenario["id"]] = count
    pending.replace(data / "dataset.jsonl")
    extra = {}
    if contexts is not None:
        write_json(data / "range-contexts.json", {"schema": POSTFLOP_SCHEMA, "order": ["ip", "oop"], "contexts": contexts})
        extra = {"range_contexts_sha256": sha256(data / "range-contexts.json"), "range_contexts": len(contexts),
                 "export_scope": "Current-street decisions; solver lookahead includes every remaining street",
                 "range_semantics": "Normalized public reach factors after observed actions; no actual opponent hole cards",
                 "hand_feature_semantics": "Current made-hand category/kickers and strength against uniform current hands; future cards are excluded",
                 "gto_certified": False}
    else:
        extra["solver_range_multipliers"] = {p: range_scale(r) for p, r in config["ranges"].items()}
    write_json(data / "dataset-manifest.json", {"schema": POSTFLOP_SCHEMA if contexts is not None else EXPORT_SCHEMA, "scope": config["scope"],
               "solver_action_semantics": "BET/RAISE are paid chips; room raise_to includes the previous contribution",
               **extra,
               "big_blind": config["big_blind"], "config": config, "rows": counts,
               "dataset_sha256": sha256(data / "dataset.jsonl"), "room_parity": parity_report,
               "live_play_ready": False})
    print(json.dumps({"rows": counts, "room_parity": parity_report}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("solve", "export"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "river-seed.json")
    parser.add_argument("--only")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "solve":
        solve(config, args.force, args.only)
    else:
        export_dataset(args.config.resolve(), config)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"GTO pipeline failed: {error}", file=sys.stderr)
        sys.exit(1)
