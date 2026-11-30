"""Persistent experimental v3 inference; public ranges only, never opponent hole cards."""
import json
import math
import random
import sys

import torch

from gto import ROOT, combo, range_reach, read_json, sha256
from train_v3 import COMBOS, COMBO_INDEX, RangePolicy, encode_v3


def candidates(stacks, contributions, pot, player, last_raise, big_blind):
    call = min(stacks[player], max(contributions) - contributions[player])
    result = [("fold", None, 0), ("call", None, 2)] if call else [("check", None, 1)]
    maximum = stacks[player] + contributions[player]
    minimum = min(maximum, max(contributions) + last_raise)
    if stacks[1-player] > 0 and maximum > max(contributions):
        sizes = ([(int(pot / 2 + 0.5), 3), (pot, 4)] if not call else [(call + pot + call, 5)])
        sizes += [(stacks[player], 6)]
        seen = set()
        for paid, slot in sizes:
            target = contributions[player] + paid
            if not minimum <= target <= maximum or target in seen or paid <= call:
                continue
            seen.add(target)
            result.append(("raise_to", target, 6 if paid == stacks[player] else slot))
    return result


class LivePolicy:
    def __init__(self):
        torch.set_num_threads(2)
        metrics = read_json(ROOT / "models/postflop-v3-metrics.json")
        path = ROOT / "models/postflop-v3.pt"
        if sha256(path) != metrics["checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        checkpoint = torch.load(path, weights_only=True)
        if checkpoint["schema"] != "postflop-range-policy-v3":
            raise ValueError("Unexpected checkpoint schema")
        self.model = RangePolicy(checkpoint["width"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        path = ROOT / "data/preflop/policy.json"
        if sha256(path) != read_json(path.with_name("manifest.json"))["policy_sha256"]:
            raise ValueError("Preflop checksum mismatch")
        self.preflop = read_json(path)
        self.nodes = {tuple(node["history"]): node for node in self.preflop["nodes"]}

    def frontier(self, state):
        if state["bigBlind"] != 100 or any(p["stack"] + p["total"] != 10000 for p in (state["hero"], state["opponent"])):
            return None
        history = []
        for event in state["history"]:
            if event["street"] != "preflop" or event["kind"] == "blind":
                continue
            node = self.nodes.get(tuple(history))
            if node is None:
                return None
            action = next((a for a in node["actions"] if
                (a["kind"] == "raise_to" and event["kind"] == "raise" and a["amount"] == event["amount"])
                or a["kind"] == event["kind"]), None)
            if action is None:
                return None
            history.append(action["token"])
        return next((f for f in self.preflop["frontiers"] if f["history"] == history), None)

    @torch.no_grad()
    def distribution(self, state, features, reaches, stacks, contributions, pot, player, history, last_raise):
        options = candidates(stacks, contributions, pot, player, last_raise, state["bigBlind"])
        hands = list(features)
        rows = []
        for hand in hands:
            row = {"street": state["street"], "board": state["board"], "hero_cards": [hand[:2], hand[2:]],
                "hand_features": features[hand], "player": player, "pot": pot, "stacks": stacks,
                "contributions": contributions, "history": history, "actions": ["CHECK"], "target": [1.0]}
            rows.append(encode_v3(row, state["bigBlind"])[0])
        bank = torch.tensor([[reaches[player], reaches[1-player]]], dtype=torch.float32).expand(len(hands), -1, -1)
        logits = self.model(torch.tensor(rows, dtype=torch.float32), bank)
        probabilities = logits[:, [o[2] for o in options]].softmax(-1).tolist()
        return options, dict(zip(hands, probabilities))

    def decide(self, state, features):
        board = set(state["board"])
        available = [not ({h[:2], h[2:]} & board) for h in COMBOS]
        uniform = [float(valid) / sum(available) for valid in available]
        frontier = self.frontier(state)
        reaches = []
        for position in ("ip", "oop"):
            weights = range_reach(frontier["ranges"][position], state["board"]) if frontier else {}
            total = sum(weights.values())
            # Small model-error allowance keeps unknown opponents' deviations possible.
            reaches.append([0.99 * weights.get(h, 0) / total + 0.01 * uniform[i] if total else uniform[i]
                            for i, h in enumerate(COMBOS)])
        seats = {p["seat"]: p for p in (state["hero"], state["opponent"])}
        players = [seats[state["button"]], seats[1-state["button"]]]
        stacks = [p["stack"] + p["contribution"] for p in players]
        contributions = [0, 0]
        pot = state["pot"] - sum(p["contribution"] for p in players)
        supported_lines = {"flop": {("r1", "r1", "r1", "c")}, "turn": {("r1", "c")},
                           "river": {("r1", "c"), ("r1", "r1", "c")}}
        calibrated = bool(frontier and tuple(frontier["history"]) in supported_lines[state["street"]]
                          and pot == frontier["pot"] and stacks == [frontier["effective_stack"]] * 2)
        history, last_raise, projected = [], state["bigBlind"], False
        for event in state["history"]:
            if event["street"] != state["street"] or event["kind"] not in ("check", "call", "raise"):
                continue
            player = 0 if event["seat"] == state["button"] else 1
            options, probabilities = self.distribution(state, features, reaches, stacks, contributions, pot, player, history, last_raise)
            if event["kind"] == "raise":
                paid = event["amount"] - contributions[player]
                raises = [(i, option) for i, option in enumerate(options) if option[0] == "raise_to"]
                if not raises or paid <= 0 or paid > stacks[player]:
                    raise ValueError("Unsupported observed raise")
                selected, option = min(raises, key=lambda entry: abs(math.log(
                    (entry[1][1] - contributions[player]) / paid)))
                projected |= option[1] != event["amount"]
                label = ("BET" if max(contributions) == 0 else "RAISE") + f" {paid:.6f}"
                increment = event["amount"] - max(contributions)
                if increment >= last_raise:
                    last_raise = increment
            else:
                selected = next(i for i, option in enumerate(options) if option[0] == event["kind"])
                paid = min(stacks[player], max(contributions) - contributions[player]) if event["kind"] == "call" else 0
                label = event["kind"].upper()
            updated = [value * max(1e-6, probabilities[h][selected]) if h in probabilities else 0
                       for h, value in zip(COMBOS, reaches[player])]
            total = sum(updated)
            reaches[player] = [value / total for value in updated]
            stacks[player] -= paid
            contributions[player] += paid
            pot += paid
            history.append(label)
        player = 0 if state["hero"]["seat"] == state["button"] else 1
        if pot != state["pot"] or any(stacks[i] != p["stack"] or contributions[i] != p["contribution"] for i, p in enumerate(players)):
            raise ValueError("Public history replay differs from observation")
        options, probabilities = self.distribution(state, features, reaches, stacks, contributions, pot, player, history, last_raise)
        hand = combo(state["hero"]["cards"])
        weights = probabilities[hand]
        draw, cumulative = random.random(), 0
        selected = len(options) - 1
        for i, weight in enumerate(weights):
            cumulative += weight
            if draw < cumulative:
                selected = i
                break
        kind, amount, _ = options[selected]
        action = {"kind": kind, **({"amount": amount} if amount is not None else {})}
        return {"action": action, "mode": "neural-v3-experimental", "range_source": frontier["history"] if frontier else "uniform-assumption",
                "projected_actions": projected, "extrapolated_context": not calibrated,
                "prior_uniform_mixture": 0.01, "gto_certified": False}


if __name__ == "__main__":
    policy = LivePolicy()
    print(json.dumps({"ready": True, "model": "postflop-v3"}), flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        try:
            result = policy.decide(message["state"], message["features"])
            print(json.dumps({"id": message["id"], **result}), flush=True)
        except Exception as error:
            print(json.dumps({"id": message["id"], "error": type(error).__name__ + ": " + str(error)}), flush=True)
