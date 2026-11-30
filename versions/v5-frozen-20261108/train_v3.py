"""Distil conditional postflop teachers with explicit public own/opponent combo ranges."""
import argparse
import itertools
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from gto import DECK, POSTFLOP_SCHEMA, ROOT, combo, probabilities, read_json, sha256, solver_action, write_json
from train import ACTION_SLOTS, encode

SCHEMA = "postflop-range-policy-v3"
STREETS = ("flop", "turn", "river")
COMBOS = tuple(combo(pair) for pair in itertools.combinations(DECK, 2))
COMBO_INDEX = {hand: index for index, hand in enumerate(COMBOS)}
DEFAULT_DATA = ROOT / "data/gto/postflop-v3"


def encode_v3(row, big_blind):
    if row.get("street") not in STREETS or len(row["board"]) != STREETS.index(row["street"]) + 3:
        raise ValueError("Street and visible board disagree")
    probabilities(row["target"], len(row["actions"]))
    x, y, mask, slots = encode(row, big_blind)
    return x + [float(row["street"] == street) for street in STREETS], y, mask, slots


class RangePolicy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.range_encoder = nn.Sequential(nn.Linear(len(COMBOS), 32), nn.ReLU())
        self.policy = nn.Sequential(nn.Linear(width + 64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                    nn.Linear(64, len(ACTION_SLOTS)))

    def forward(self, x, ranges):
        # The invertible square-root transform keeps diffuse and concentrated ranges on a useful scale.
        beliefs = self.range_encoder((ranges * len(COMBOS)).clamp_min(0).sqrt()).flatten(1)
        return self.policy(torch.cat((x, beliefs), dim=-1))


def logits_for(model, x, mask, slots, ranges):
    return model(x, ranges).gather(1, slots).masked_fill(~mask, -1e9)


def load_ranges(data, manifest):
    path = data / "range-contexts.json"
    if sha256(path) != manifest["range_contexts_sha256"]:
        raise ValueError("Range catalog checksum mismatch")
    catalog = read_json(path)
    if catalog["schema"] != POSTFLOP_SCHEMA or catalog["order"] != ["ip", "oop"]:
        raise ValueError("Unsupported range catalog")
    contexts = catalog["contexts"]
    bank = np.zeros((len(contexts), 2, len(COMBOS)), dtype=np.float32)
    uniform = np.zeros_like(bank)
    for index, context in enumerate(contexts):
        player = context["player"]
        board = set(context["board"])
        if player not in (0, 1):
            raise ValueError("Invalid range actor")
        for output, source in enumerate((player, 1 - player)):
            specification = context["ranges"][source]
            if not specification or abs(sum(specification.values()) - 1) > 1e-8:
                raise ValueError("Public range is not normalized")
            for hand, value in specification.items():
                if hand not in COMBO_INDEX or {hand[:2], hand[2:]} & board or not np.isfinite(value) or value < 0:
                    raise ValueError("Invalid combo weight or collision with public board")
                bank[index, output, COMBO_INDEX[hand]] = value
        available = [not ({hand[:2], hand[2:]} & board) for hand in COMBOS]
        uniform[index, :, available] = 1.0 / sum(available)
    return contexts, torch.from_numpy(bank), torch.from_numpy(uniform)


def load_tensors(data):
    manifest = read_json(data / "dataset-manifest.json")
    if manifest.get("schema") != POSTFLOP_SCHEMA or sha256(data / "dataset.jsonl") != manifest["dataset_sha256"]:
        raise ValueError("Expected a verified v3 postflop dataset")
    contexts, bank, uniform = load_ranges(data, manifest)
    rows, counts = defaultdict(list), defaultdict(lambda: defaultdict(int))
    with (data / "dataset.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            context_id = row["range_context"]
            if type(context_id) is not int or not 0 <= context_id < len(contexts):
                raise ValueError("Invalid row range context")
            context = contexts[context_id]
            if any(context[key] != row[key] for key in ("scenario_id", "board", "history", "player")):
                raise ValueError("A row is bound to the wrong public range")
            x, y, mask, slots = encode_v3(row, manifest["big_blind"])
            if not np.isfinite(row["weight"]) or row["weight"] <= 0:
                raise ValueError("Invalid reach weight")
            rows[row["split"]].append((x, y, mask, row["weight"], slots, context_id))
            counts[row["split"]][row["street"]] += 1
    if set(rows) != {"train", "validation", "test"} or any(set(counts[s]) != set(STREETS) for s in rows):
        raise ValueError("Every split must cover flop, turn and river")
    tensors = {}
    for split, values in rows.items():
        columns = zip(*values)
        tensors[split] = tuple(torch.from_numpy(np.asarray(column, dtype=dtype)) for column, dtype in
                               zip(columns, (np.float32, np.float32, np.bool_, np.float32, np.int64, np.int64)))
    return manifest, tensors, bank, uniform, dict(counts)


@torch.no_grad()
def evaluate(model, tensors, bank):
    model.eval()
    totals, sums = defaultdict(float), defaultdict(lambda: defaultdict(float))
    for x, y, mask, weight, slots, ids in DataLoader(TensorDataset(*tensors), batch_size=1024):
        logp = logits_for(model, x, mask, slots, bank[ids]).log_softmax(-1)
        logy = y.clamp_min(1e-30).log()
        uniform = mask.float() / mask.sum(-1, keepdim=True)
        values = {"kl": (y * (logy - logp)).sum(-1), "tv": (y - logp.exp()).abs().sum(-1) / 2,
                  "uniform_kl": (y * (logy - uniform.clamp_min(1e-30).log())).sum(-1),
                  "uniform_tv": (y - uniform).abs().sum(-1) / 2}
        for name, selector in [("overall", torch.ones(len(x), dtype=torch.bool))] + [
                (street, x[:, -3 + i] == 1) for i, street in enumerate(STREETS)]:
            selected = weight * selector
            totals[name] += float(selected.sum())
            for metric, value in values.items():
                sums[name][metric] += float((value * selected).sum())
    return {name: {metric: max(0, value / totals[name]) for metric, value in metrics.items()}
            for name, metrics in sums.items() if totals[name] > 0}


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    manifest, tensors, bank, uniform, counts = load_tensors(args.data_dir)
    model = RangePolicy(tensors["train"][0].shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    # Balance streets in training; evaluation retains the original joint-reach weights.
    sampling = tensors["train"][3].clone()
    for i in range(3):
        selector = tensors["train"][0][:, -3 + i] == 1
        sampling[selector] /= sampling[selector].sum()
    sampler = WeightedRandomSampler(sampling, args.samples_per_epoch, replacement=True,
                                   generator=torch.Generator().manual_seed(args.seed))
    loader = DataLoader(TensorDataset(*tensors["train"]), batch_size=256, sampler=sampler)
    best, best_epoch, best_state, history = float("inf"), 0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y, mask, _, slots, ids in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(logits_for(model, x, mask, slots, bank[ids]), y)
            loss.backward()
            optimizer.step()
        validation = evaluate(model, tensors["validation"], bank)
        value = validation["overall"]["kl"]
        if value < best:
            best, best_epoch = value, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        history.append({"epoch": epoch, "validation": validation})
        print(f"epoch={epoch} validation_KL={value:.5f} " + " ".join(
            f"{street}={validation[street]['kl']:.4f}" for street in STREETS), flush=True)
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    metrics = {split: evaluate(model, values, bank) for split, values in tensors.items()}
    ablation = evaluate(model, tensors["test"], uniform)
    output = ROOT / "models"
    output.mkdir(exist_ok=True)
    checkpoint_path = output / (args.name + ".pt")
    checkpoint = {"schema": SCHEMA, "width": tensors["train"][0].shape[-1], "state_dict": best_state,
        "dataset_sha256": manifest["dataset_sha256"], "range_contexts_sha256": manifest["range_contexts_sha256"],
        "big_blind": manifest["big_blind"], "action_slots": list(ACTION_SLOTS), "scope": manifest["scope"],
        "range_order": ["own", "opponent"], "gto_certified": False, "live_play_ready": False}
    torch.save(checkpoint, checkpoint_path)
    restored = RangePolicy(checkpoint["width"])
    restored.load_state_dict(torch.load(checkpoint_path, weights_only=True)["state_dict"])
    x, _, mask, _, slots, ids = (tensor[:8] for tensor in tensors["test"])
    with torch.no_grad():
        before = logits_for(model, x, mask, slots, bank[ids])
        after = logits_for(restored, x, mask, slots, bank[ids])
        torch.testing.assert_close(before, after)
        assert (after.softmax(-1)[~mask] == 0).all()
    write_json(output / (args.name + "-metrics.json"), {"schema": SCHEMA, "seed": args.seed,
        "torch_version": torch.__version__, "device": "cpu", "epochs": len(history), "best_epoch": best_epoch,
        "epoch_limit": args.epochs, "patience": args.patience, "data_directory": str(args.data_dir),
        "scope": manifest["scope"], "range_context_count": len(bank),
        "samples_per_epoch": args.samples_per_epoch, "split_rows": {s: len(v[0]) for s, v in tensors.items()},
        "street_rows": counts, "dataset_sha256": manifest["dataset_sha256"],
        "range_contexts_sha256": manifest["range_contexts_sha256"], "checkpoint_sha256": sha256(checkpoint_path),
        "input": {"public_context_width": checkpoint["width"], "combos_per_range": len(COMBOS),
                  "range_order": ["own", "opponent"], "range_transform": "sqrt(probability * 1326)"},
        "metrics": metrics, "test_uniform_range_ablation": ablation, "history": history,
        "gto_certified": False, "live_play_ready": False,
        "meaning": "Joint-reach-weighted teacher imitation on disjoint flop families; not exploitability or win rate."})
    print(json.dumps({"checkpoint": str(checkpoint_path), "best_epoch": best_epoch, "test": metrics["test"],
                      "test_uniform_range_ablation": ablation}, indent=2))


def query(args):
    requested = combo([args.hand[:2], args.hand[2:]])
    manifest = read_json(args.data_dir / "dataset-manifest.json")
    metrics = read_json(ROOT / "models" / (args.name + "-metrics.json"))
    path = ROOT / "models" / (args.name + ".pt")
    if (sha256(path) != metrics["checkpoint_sha256"] or manifest.get("schema") != POSTFLOP_SCHEMA
            or sha256(args.data_dir / "dataset.jsonl") != manifest["dataset_sha256"]):
        raise ValueError("Checkpoint or dataset checksum mismatch")
    checkpoint = torch.load(path, weights_only=True)
    if (checkpoint["schema"] != SCHEMA or checkpoint["dataset_sha256"] != manifest["dataset_sha256"]
            or checkpoint["range_contexts_sha256"] != manifest["range_contexts_sha256"]
            or checkpoint["action_slots"] != list(ACTION_SLOTS)):
        raise ValueError("Checkpoint belongs to different data or ranges")
    contexts, bank, uniform = load_ranges(args.data_dir, manifest)
    with (args.data_dir / "dataset.jsonl").open(encoding="utf-8") as file:
        row = next((row for line in file if (row := json.loads(line))["scenario_id"] == args.query
                    and combo(row["hero_cards"]) == requested and row["history"] == args.history), None)
    if row is None:
        raise ValueError("No covered, reachable decision for this board, hand and history")
    x, _, mask, slots = encode_v3(row, manifest["big_blind"])
    model = RangePolicy(checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    ids = [row["range_context"]]
    with torch.no_grad():
        values = [logits_for(model, torch.tensor([x]), torch.tensor([mask]), torch.tensor([slots]), source[ids])
                  .softmax(-1)[0].tolist() for source in (bank, uniform)]
    print(json.dumps({"scenario": args.query, "street": row["street"], "board": row["board"],
        "hero_cards": row["hero_cards"], "history": row["history"],
        "range_support_own_opponent": (bank[ids][0] > 0).sum(-1).tolist(),
        "actions": [{"room_action": solver_action(label, row["contributions"][row["player"]]),
            "teacher_probability": target, "network_probability": values[0][i],
            "network_with_uniform_ranges": values[1][i]} for i, (label, target) in enumerate(zip(row["actions"], row["target"]))],
        "gto_certified": False, "live_play_ready": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--name", default="postflop-v3")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--samples-per-epoch", type=int, default=30000)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--query")
    parser.add_argument("--hand", default="AsAh")
    parser.add_argument("--history", nargs="*", default=[])
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+", args.name) or min(args.epochs, args.samples_per_epoch, args.patience) < 1:
        parser.error("Use a lowercase run name and positive training counts")
    try:
        query(args) if args.query else train(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"V3 pipeline failed: {error}\n")
