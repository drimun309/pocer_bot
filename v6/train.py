"""Distil solver action distributions; board-disjoint validation is not a game-strength certificate."""
import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from gto import ROOT, DATA, DECK, EXPORT_SCHEMA, action_amount, combo, read_json, sha256, solver_action, write_json

KINDS = ("FOLD", "CHECK", "CALL", "BET", "RAISE")
MAX_ACTIONS, MAX_HISTORY = 8, 16
FEATURE_SCHEMA = "river-soft-policy-v2"
ACTION_SLOTS = ("fold", "check", "call", "bet_half_pot", "bet_pot", "raise_pot", "allin")
DEFAULT_DATA = DATA / "river-expanded"


def action_slot(row, label):
    kind, amount = action_amount(label)
    if kind in ("FOLD", "CHECK", "CALL"):
        return ("FOLD", "CHECK", "CALL").index(kind)
    player = row["player"]
    paid = amount
    if paid == row["stacks"][player]:
        return 6
    if kind == "BET":
        fraction = paid / row["pot"]
        if abs(fraction - 0.5) < 1e-8:
            return 3
        if abs(fraction - 1) < 1e-8:
            return 4
    else:
        to_call = max(row["contributions"]) - row["contributions"][player]
        fraction = (amount - to_call) / (row["pot"] + to_call)
        if abs(fraction - 1) < 1e-8:
            return 5
    raise ValueError(f"Action is outside this checkpoint's fixed semantic output space: {label}")


def encode(row, big_blind):
    player = row["player"]
    context = [float(card in row["hero_cards"]) for card in DECK]
    context += [float(card in row["board"]) for card in DECK]
    context += row["hand_features"] + [float(player)]
    to_call = max(row["contributions"]) - row["contributions"][player]
    numeric = [row["pot"], row["stacks"][player], row["stacks"][1-player],
               row["contributions"][player], row["contributions"][1-player], to_call]
    context += [math.log1p(value / big_blind) / 6 for value in numeric]
    if len(row["history"]) > MAX_HISTORY or len(row["actions"]) > MAX_ACTIONS:
        raise ValueError("History/action space exceeds checkpoint schema")
    for index in range(MAX_HISTORY):
        kind, amount = action_amount(row["history"][index]) if index < len(row["history"]) else (None, 0)
        context += [float(kind == name) for name in KINDS] + [math.log1p(amount / big_blind) / 6]
    targets, mask, slots = [], [], []
    for label, probability in zip(row["actions"], row["target"]):
        slots.append(action_slot(row, label))
        targets.append(probability)
        mask.append(True)
    if len(set(slots)) != len(slots):
        raise ValueError("Two actions map to one output slot")
    while len(targets) < MAX_ACTIONS:
        targets.append(0.0)
        mask.append(False)
        slots.append(0)
    return context, targets, mask, slots


def policy_model(width):
    return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, len(ACTION_SLOTS)))


def logits_for(model, features, mask, slots):
    return model(features).gather(1, slots).masked_fill(~mask, -1e9)


@torch.no_grad()
def evaluate(model, tensors):
    model.eval()
    sums = {"kl": 0.0, "tv": 0.0, "uniform_kl": 0.0, "uniform_tv": 0.0}
    total = 0.0
    for x, y, mask, weights, slots in DataLoader(TensorDataset(*tensors), batch_size=1024):
        logp = logits_for(model, x, mask, slots).log_softmax(-1)
        probabilities = logp.exp()
        logy = y.clamp_min(1e-30).log()
        kl = (y * (logy - logp)).sum(-1)
        tv = (y - probabilities).abs().sum(-1) / 2
        uniform = mask.float() / mask.sum(-1, keepdim=True)
        uniform_kl = (y * (logy - uniform.clamp_min(1e-30).log())).sum(-1)
        uniform_tv = (y - uniform).abs().sum(-1) / 2
        for name, value in (("kl", kl), ("tv", tv), ("uniform_kl", uniform_kl), ("uniform_tv", uniform_tv)):
            sums[name] += float((value * weights).sum())
        total += float(weights.sum())
    return {name: max(0, value / total) for name, value in sums.items()}


def load_tensors(data=DEFAULT_DATA):
    manifest = read_json(data / "dataset-manifest.json")
    if manifest.get("schema") != EXPORT_SCHEMA:
        raise ValueError("Obsolete dataset action semantics; rerun gto.py export")
    if manifest["config"]["ranges"] != {"ip": "uniform", "oop": "uniform"}:
        raise ValueError("The v2 network does not encode nonuniform range priors; keep these teacher data separate")
    if sha256(data / "dataset.jsonl") != manifest["dataset_sha256"]:
        raise ValueError("Dataset checksum mismatch; regenerate it")
    rows = defaultdict(list)
    with (data / "dataset.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            x, y, mask, slots = encode(row, manifest["big_blind"])
            rows[row["split"]].append((x, y, mask, row["weight"], slots))
    if set(rows) != {"train", "validation", "test"}:
        raise ValueError("Need independent train, validation, and test boards")
    tensors = {}
    for split, values in rows.items():
        xs, ys, masks, weights, slots = zip(*values)
        tensors[split] = (torch.from_numpy(np.asarray(xs, dtype=np.float32)), torch.from_numpy(np.asarray(ys, dtype=np.float32)),
                          torch.from_numpy(np.asarray(masks, dtype=np.bool_)), torch.from_numpy(np.asarray(weights, dtype=np.float32)),
                          torch.from_numpy(np.asarray(slots, dtype=np.int64)))
    return manifest, tensors


def train(args):
    if args.epochs < 1 or args.samples_per_epoch < 1:
        raise ValueError("Training counts must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    manifest, tensors = load_tensors(args.data_dir)
    model = policy_model(tensors["train"][0].shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015)
    sampler = WeightedRandomSampler(tensors["train"][3], args.samples_per_epoch, replacement=True,
                                   generator=torch.Generator().manual_seed(args.seed))
    loader = DataLoader(TensorDataset(*tensors["train"]), batch_size=256, sampler=sampler)
    best_kl, history, best_state, best_epoch = float("inf"), [], None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y, mask, _, slots in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = logits_for(model, x, mask, slots)
            # Preserve the teacher's mixed strategy instead of replacing it with argmax labels.
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
        validation = evaluate(model, tensors["validation"])
        if validation["kl"] < best_kl:
            best_kl = validation["kl"]
            best_epoch = epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        history.append({"epoch": epoch, "validation": validation})
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"epoch={epoch} validation_KL={validation['kl']:.5f} TV={validation['tv']:.5f}", flush=True)
        if epoch - best_epoch >= args.patience:
            print(f"early stop at epoch={epoch}; best validation epoch={best_epoch}", flush=True)
            break
    model.load_state_dict(best_state)
    metrics = {split: evaluate(model, values) for split, values in tensors.items()}
    output = ROOT / "models"
    output.mkdir(exist_ok=True)
    checkpoint_path = output / (args.name + ".pt")
    checkpoint = {"schema": FEATURE_SCHEMA, "width": tensors["train"][0].shape[-1],
                  "state_dict": best_state, "dataset_sha256": manifest["dataset_sha256"],
                  "scope": manifest["scope"], "live_play_ready": False, "big_blind": manifest["big_blind"],
                  "action_slots": list(ACTION_SLOTS)}
    torch.save(checkpoint, checkpoint_path)
    restored = policy_model(checkpoint["width"])
    restored.load_state_dict(torch.load(checkpoint_path, weights_only=True)["state_dict"])
    x, _, mask, _, slots = tensors["test"]
    with torch.no_grad():
        before, after = logits_for(model, x[:8], mask[:8], slots[:8]), logits_for(restored, x[:8], mask[:8], slots[:8])
        torch.testing.assert_close(before, after)
        assert (after.softmax(-1)[~mask[:8]] == 0).all()
    write_json(output / (args.name + "-metrics.json"), {"schema": FEATURE_SCHEMA, "seed": args.seed,
               "torch_version": torch.__version__, "device": "cpu", "epochs": len(history),
               "epoch_limit": args.epochs, "best_epoch": best_epoch, "data_directory": str(args.data_dir),
               "samples_per_epoch": args.samples_per_epoch, "split_rows": {s: len(v[0]) for s, v in tensors.items()},
               "dataset_sha256": manifest["dataset_sha256"], "checkpoint_sha256": sha256(checkpoint_path),
               "metrics": metrics, "history": history, "live_play_ready": False,
               "meaning": "Reach-weighted imitation KL/TV on board-disjoint splits; not exploitability or poker win rate."})
    print(json.dumps({"checkpoint": str(checkpoint_path), "metrics": metrics, "live_play_ready": False}, indent=2))


def query(args):
    if not args.hand or len(args.hand) != 4:
        raise ValueError("Use --hand AsKd (two distinct cards)")
    requested_hand = combo([args.hand[:2], args.hand[2:]])
    manifest = read_json(args.data_dir / "dataset-manifest.json")
    metrics = read_json(ROOT / "models" / (args.name + "-metrics.json"))
    checkpoint_path = ROOT / "models" / (args.name + ".pt")
    if sha256(checkpoint_path) != metrics["checkpoint_sha256"] or sha256(args.data_dir / "dataset.jsonl") != manifest["dataset_sha256"]:
        raise ValueError("Checkpoint or dataset checksum mismatch")
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    if checkpoint["schema"] != FEATURE_SCHEMA or checkpoint["dataset_sha256"] != manifest["dataset_sha256"]:
        raise ValueError("Checkpoint does not match this dataset")
    with (args.data_dir / "dataset.jsonl").open(encoding="utf-8") as file:
        row = next((r for line in file if (r := json.loads(line))["scenario_id"] == args.query
                    and combo(r["hero_cards"]) == requested_hand and r["history"] == args.history), None)
    if row is None:
        raise ValueError("No covered/reachable decision with that board, hand, and history")
    x, _, mask, slots = encode(row, manifest["big_blind"])
    model = policy_model(checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        predicted = logits_for(model, torch.tensor([x]), torch.tensor([mask]), torch.tensor([slots])).softmax(-1)[0].tolist()
    print(json.dumps({"scope": manifest["scope"], "scenario": args.query, "board": row["board"],
          "hero_cards": row["hero_cards"], "history": row["history"], "live_play_ready": False,
          "actions": [{"solver_label": a, "room_action": solver_action(a, row["contributions"][row["player"]]),
                       "solver_probability": target, "network_probability": predicted[i]}
                      for i, (a, target) in enumerate(zip(row["actions"], row["target"]))]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--samples-per-epoch", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--name", default="river-v2")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--query", help="Inspect a covered scenario instead of training")
    parser.add_argument("--hand", help="Two hero cards, e.g. AsKd")
    parser.add_argument("--history", nargs="*", default=[])
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+", args.name) or args.patience < 1:
        parser.error("Use a lowercase run name and positive patience")
    if args.query:
        query(args)
    else:
        train(args)
