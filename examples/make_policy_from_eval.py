#!/usr/bin/env python3
"""Build an inference policy config from an ``eval_behavior.py`` JSON.

Two threshold rules are supported:

* ``target_fpr`` (default): for each product, take the threshold with the
  highest recall whose false-positive rate stays within the evaluation's
  ``--target-fpr`` budget.  This is the "control false alarms first" rule.
* ``best_f1``: the threshold that maximises F1 (the older rule).

The template supplies only the shape: ``index_to_tag``, ``routes`` and, if
present, per-tag fields such as ``product``.  Which tags end up in the policy
comes from the evaluation, not from the template: every tag the eval scored is
included unless ``--tags`` narrows the list.  Thresholds are always taken from
the evaluation.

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
import math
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
    parser.add_argument("--tags", default=None,
                        help="comma-separated tags to put in the policy "
                             "(default: every tag the eval scored)")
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
            # Round down, never up: scores saturate at float32 1.0, and a
            # best threshold of 0.999955 rounded up to 1.0 keeps only the
            # rows scoring exactly 1.0, which can cost most of the recalls.
            found[tag] = math.floor(float(value) * 10 ** args.decimals) / 10 ** args.decimals
    if not found:
        raise SystemExit(
            f"{args.eval} has no {key}; rerun eval_behavior.py with this build"
        )

    wanted = None
    if args.tags:
        wanted = [t.strip() for t in args.tags.split(",") if t.strip()]
        missing = [t for t in wanted if t not in found]
        if missing:
            raise SystemExit(
                f"no {key} for tag(s): {', '.join(missing)}; "
                f"evaluated tags are: {', '.join(sorted(found))}"
            )

    template_policy = template.get("tag_policy", {})
    policy = {}
    for tag in template.get("index_to_tag", []):
        if tag not in found or (wanted is not None and tag not in wanted):
            continue
        entry = dict(template_policy.get(tag) or {})
        entry.setdefault("product", tag)
        entry["threshold"] = found[tag]
        policy[tag] = entry
    if wanted is not None:
        for tag in wanted:
            if tag not in policy:
                raise SystemExit(
                    f"{tag}: not in the template's index_to_tag, so it has no "
                    "model output to gate on"
                )
    if not policy:
        raise SystemExit(f"no evaluable tag in {args.template}['index_to_tag']")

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
        if tag in policy:
            print(f"  {tag:12s} {policy[tag]['threshold']}")
        else:
            print(f"  {tag:12s} -")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
