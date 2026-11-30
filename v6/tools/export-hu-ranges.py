"""Export the pinned HU preflop teacher as an auditable range book for the bot."""
import argparse
import gzip
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gto import ROOT, read_json, sha256, write_json
from preflop import Blueprint, CONFIG, OUTPUT, class_name, load_blueprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch the pinned public source and verify SHA-256")
    args = parser.parse_args()
    source = read_json(CONFIG)
    url = ("https://raw.githubusercontent.com/hellomate2/gto-poker-overlay/"
           + source["source_commit"] + "/blueprint/web/policy.gpobp.gz")
    if args.download:
        request = urllib.request.Request(url, headers={"User-Agent": "HU-research-range-importer/1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read(32 * 1024 * 1024 + 1)
        if len(content) > 32 * 1024 * 1024 or hashlib.sha256(content).hexdigest() != source["policy_sha256"]:
            raise ValueError("Downloaded teacher checksum mismatch")
        blueprint = Blueprint(gzip.decompress(content))
        OUTPUT.mkdir(parents=True, exist_ok=True)
        (OUTPUT / "source-policy.gpobp.gz").write_bytes(content)
    else:
        blueprint = load_blueprint(source)

    policy = read_json(OUTPUT / "policy.json")
    manifest = read_json(OUTPUT / "manifest.json")
    if sha256(OUTPUT / "policy.json") != manifest["policy_sha256"] or policy["source"] != source:
        raise ValueError("Imported preflop source/provenance mismatch")
    classes = [class_name(i) for i in range(169)]
    if classes != policy["classes"]:
        raise ValueError("Unexpected private hand ordering")
    nodes = []
    for node in policy["nodes"]:
        original = blueprint.nodes[node["index"]]
        actions = [blueprint.action(node["index"], i) for i in range(original.child, original.child + original.nact)]
        frequencies = [blueprint.strategy(node["index"], i) for i in range(169)]
        if actions != node["actions"] or frequencies != node["probabilities"]:
            raise ValueError("Range book differs from published teacher")
        nodes.append({"node": node["index"], "history": node["history"], "player": node["player"],
                      "contributions_bb": [c / 100 for c in node["contributions"]],
                      "actions": [{**a, **({"amount_bb": a["amount"] / 100} if "amount" in a else {})} for a in actions],
                      "frequencies": frequencies})

    short_path = ROOT / "models/shortstack-v4.json"
    short = read_json(short_path) if short_path.exists() else None
    if short:
        if short["classes"] != classes or short["schema"] != "hu-shortstack-cfr-v4":
            raise ValueError("Incompatible shortstack policy")
        release = read_json(ROOT / "models/blueprint-v4-export.json")
        if sha256(short_path) != release["shortstack_sha256"]:
            raise ValueError("Shortstack source checksum mismatch")

    book = {"schema": "hu-preflop-ranges-v1", "source": {**source, "download_url": url, "license": "MIT"},
            "rules": {"players": 2, "small_blind_bb": 0.5, "big_blind_bb": 1, "ante_bb": 0,
                      "rake": 0, "reference_stack_bb": 100, "roles": ["sb_button", "bb"]},
            "classes": classes, "combo_order": "23456789TJQKA x cdhs; combinations of two cards in ascending deck order",
            "nodes": nodes, "flop_frontiers": policy["frontiers"],
            "shortstack": None if short is None else {
                "source": "Local CFR+ on a restricted SB-shove/fold BB-call/fold game",
                "sha256": sha256(short_path), "equity_sha256": short["equity_sha256"],
                "profiles": [{"depth_bb": p["depth_bb"], "sb_shove": p["sb_shove"], "bb_call": p["bb_call"]}
                             for p in short["profiles"]]},
            "limitations": ["Approximate quantized MCCFR policy; full-game equilibrium error is not certified",
                            "Ordinary preflop betting is solved at 100 BB in the published abstract tree only",
                            "Shortstack profiles do not cover limps, small raises, or subsequent postflop play"],
            "gto_certified": False}
    path = OUTPUT / "hu-ranges.json"
    write_json(path, book)
    report = {"schema": book["schema"], "range_book_sha256": sha256(path), "source_commit": source["source_commit"],
              "teacher_sha256": source["policy_sha256"], "downloaded_and_verified": args.download,
              "preflop_nodes": len(nodes), "hand_classes": len(classes), "actual_combos": 1326,
              "matched_teacher_distributions": len(nodes) * len(classes), "flop_frontiers": len(policy["frontiers"]),
              "shortstack_depths_bb": [] if not short else [p["depth_bb"] for p in short["profiles"]],
              "gto_certified": False}
    write_json(OUTPUT / "hu-ranges-manifest.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
