#!/usr/bin/env python3
"""Build an inference policy config from an ``eval_behavior.py`` JSON.

Two threshold rules are supported:

* ``target_fpr`` (default): for each product, take the threshold with the
  highest recall whose false-positive rate stays within the evaluation's
  ``--target-fpr`` budget.  This is the "control false alarms first" rule.
* ``best_f1``: the threshold that maximises F1 (the older rule).

The output keeps the template's ``index_to_tag`` and ``routes``; only the
per-product thresholds in ``tag_policy`` are replaced.

Example:
    python examples/eval_behavior.py $VEC model/C.model --tags-json ... \
        --target-fpr 0.01 --json-out reports/eval_fpr1.json
    python examples/make_policy_from_eval.py \
        --eval reports/eval_fpr1.json \
        --template config/inference_product16.json \
        --source target_fpr \
        --out config/inference_product16_fpr1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a tag_policy config from an eval_behavior.py JSON."
    )
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True,
                        help="config holding index_to_tag and routes")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", choices=("target_fpr", "best_f1"),
                        default="target_fpr")
    parser.add_argument("--decimals", type=int, default=4)
    args = parser.parse_args()

    evaluation = json.loads(args.eval.read_text(encoding="utf-8"))
    template = json.loads(args.template.read_text(encoding="utf-8"))
    key = (
        "tpr_at_target_fpr_threshold"
        if args.source == "target_fpr"
        else "best_f1_threshold"
    )
    found = {}
    for entry in evaluation.get("tags") or []:
        tag, value = entry.get("tag"), entry.get(key)
        if tag and value is not None:
            found[tag] = round(float(value), args.decimals)
    if not found:
        raise SystemExit(
            f"{args.eval} has no {key}; rerun eval_behavior.py with this build"
        )

    policy = {}
    for tag, entry in template.get("tag_policy", {}).items():
        policy[tag] = {
            "product": entry.get("product", tag),
            "threshold": found.get(tag, entry.get("threshold", 0.5)),
        }
    if not policy:
        raise SystemExit(f"{args.template} has no tag_policy")

    payload = {
        "version": template.get("version", 1),
        "index_to_tag": template["index_to_tag"],
        "tag_policy": policy,
        "routes": template["routes"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} (source: {args.source})")
    for tag in template["index_to_tag"]:
        print(f"  {tag:12s} {policy[tag]['threshold']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
