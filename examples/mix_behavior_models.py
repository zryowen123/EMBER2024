#!/usr/bin/env python3
"""Fuse per-tag boosters from several trained models into one model file.

Models are pickled ``list[lgb.Booster]`` plus a ``<model>.tags.json`` that maps
tag -> index.  This script keeps the base model's tag order and replaces the
named tags with boosters from another model, which is how the C/B hybrids were
built.  Use it instead of ``mix_behavior_parts.py`` when the training runs'
part files are gone and only the merged models remain.

Example: take everything from the down-weighted run, but keep the
unknown-weighted checkpoints for the four tags that regressed.
    python examples/mix_behavior_models.py \\
        --base model/behavior_product_merged_B.model \\
        --override model/behavior_product_merged_C_best.model:virus,worm,packed,coinminer \\
        --out model/behavior_product_merged_BC.model
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path


def load_tags_json(model_path: Path, explicit: Path | None) -> dict:
    path = explicit or model_path.with_suffix(".tags.json")
    if not path.is_file():
        raise SystemExit(f"missing {path}; pass --tags-json for {model_path}")
    table = json.loads(path.read_text())
    tag_to_index = table.get("tag_to_index")
    if not isinstance(tag_to_index, dict) or not tag_to_index:
        raise SystemExit(f"{path} has no tag_to_index")
    return {"path": path, "tag_to_index": {str(k): int(v) for k, v in tag_to_index.items()}, "table": table}


def load_boosters(model_path: Path) -> list:
    if not model_path.is_file():
        raise SystemExit(f"missing model: {model_path}")
    with model_path.open("rb") as handle:
        boosters = pickle.load(handle)
    if not isinstance(boosters, list) or not boosters:
        raise SystemExit(f"{model_path} is not a pickled list of boosters")
    return boosters


def parse_override(text: str) -> tuple[Path, list[str]]:
    model, sep, tags = text.rpartition(":")
    if not sep or not tags.strip():
        raise SystemExit(f"--override expects MODEL:TAG[,TAG...], got {text!r}")
    return Path(model), [t.strip() for t in tags.split(",") if t.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fuse per-tag boosters from several model files."
    )
    parser.add_argument("--base", type=Path, required=True,
                        help="model that supplies every tag by default")
    parser.add_argument("--override", action="append", default=[],
                        metavar="MODEL:TAG[,TAG...]",
                        help="take these tags from MODEL instead (repeatable)")
    parser.add_argument("--out", type=Path, required=True, help="output model path")
    parser.add_argument("--tags-json", type=Path, default=None,
                        help="base model's tag table (default: <base>.tags.json)")
    parser.add_argument("--tags-out", type=Path, default=None,
                        help="default: <out>.tags.json")
    args = parser.parse_args(argv)

    base_info = load_tags_json(args.base, args.tags_json)
    base_map = base_info["tag_to_index"]
    base_boosters = load_boosters(args.base)
    if len(base_boosters) != len(base_map):
        raise SystemExit(
            f"{args.base} holds {len(base_boosters)} boosters but its tag table "
            f"lists {len(base_map)}"
        )

    index_by_tag = {tag: index for tag, index in base_map.items()}
    chosen = list(base_boosters)
    origin = {tag: str(args.base) for tag in base_map}

    for spec in args.override:
        model_path, tags = parse_override(spec)
        other_map = load_tags_json(model_path, None)["tag_to_index"]
        other_boosters = load_boosters(model_path)
        if len(other_boosters) != len(other_map):
            raise SystemExit(
                f"{model_path} holds {len(other_boosters)} boosters but its tag "
                f"table lists {len(other_map)}"
            )
        if other_map != base_map:
            raise SystemExit(
                f"{model_path} tag table differs from {args.base}; refusing to fuse"
            )
        for tag in tags:
            if tag not in base_map:
                raise SystemExit(
                    f"unknown tag {tag!r} (base tags: {', '.join(sorted(base_map))})"
                )
            index = index_by_tag[tag]
            chosen[index] = other_boosters[index]
            origin[tag] = str(model_path)

    features = {int(b.num_feature()) for b in chosen if hasattr(b, "num_feature")}
    if len(features) > 1:
        raise SystemExit(f"boosters disagree on feature count: {sorted(features)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as handle:
        pickle.dump(chosen, handle, protocol=pickle.HIGHEST_PROTOCOL)

    tags_out = args.tags_out or args.out.with_suffix(".tags.json")
    table = dict(base_info["table"])
    table["source"] = dict(table.get("source") or {}, fused_from=origin)
    tags_out.write_text(json.dumps(table, indent=2, ensure_ascii=False) + "\n")

    print(f"{len(chosen)} booster(s) -> {args.out}"
          f" ({args.out.stat().st_size / 1e6:.1f} MB, "
          f"{features.pop() if features else '?'} features)")
    print(f"tag table -> {tags_out}")
    for tag in sorted(origin):
        print(f"  {tag:<12} {origin[tag]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
