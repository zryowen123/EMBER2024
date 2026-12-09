#!/usr/bin/env python3
"""Merge per-tag boosters written by ``train_behavior.py --parts-dir``.

``train_behavior.py`` drops ``<index>_<tag>.pkl`` (one pickled ``lgb.Booster``,
plus a ``.json`` sidecar with that tag's training stats) into its parts
directory as each tag finishes.  This script stitches them back into the usual
pickled ``list[lgb.Booster]`` model, in the canonical tag order from
``vectorize_meta.json`` / ``--label-map``, so a model trained by several
parallel workers (or resumed after a crash) is byte-for-byte the same layout
as a serial run.

Example
-------
    python examples/merge_behavior_parts.py \
        --parts-dir model/parts_C \
        --data-dir /data/train/ember2024/by_type/Behavior/product_merged_vec \
        --out model/behavior_product_merged_C.model
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path


def load_label_map(data_dir: Path, override: str | None) -> dict[str, int]:
    if override:
        raw = json.loads(Path(override).read_text())
    else:
        meta_path = data_dir / "vectorize_meta.json"
        if not meta_path.is_file():
            raise SystemExit(f"missing {meta_path}; pass --label-map")
        raw = json.loads(meta_path.read_text()).get("label_map")
    if isinstance(raw, dict) and "label_map" in raw:
        raw = raw["label_map"]
    if not isinstance(raw, dict) or not raw:
        raise SystemExit("no label map found (expected {tag: index})")
    label_map = {str(tag): int(index) for tag, index in raw.items()}
    indices = sorted(label_map.values())
    if indices != list(range(len(label_map))):
        raise SystemExit(
            f"label map indices must be contiguous 0..K-1; got {indices[:5]}..."
        )
    return label_map


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge train_behavior.py part files into one model."
    )
    parser.add_argument("--parts-dir", type=Path, required=True)
    parser.add_argument(
        "--data-dir", type=Path, required=True,
        help="vectorized dir containing vectorize_meta.json",
    )
    parser.add_argument("--label-map", default=None,
                        help="optional {tag: index} JSON overriding vectorize_meta.json")
    parser.add_argument("--label-type", default="behavior")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tags-out", type=Path, default=None,
                        help="default: <out>.tags.json")
    parser.add_argument("--report-out", type=Path, default=None,
                        help="default: <out>.train.json; omit to skip")
    args = parser.parse_args(argv)

    if not args.parts_dir.is_dir():
        raise SystemExit(f"not a directory: {args.parts_dir}")

    label_map = load_label_map(args.data_dir, args.label_map)
    tag_by_index = [None] * len(label_map)
    for tag, index in label_map.items():
        tag_by_index[index] = tag

    boosters: list = []
    stats: list[dict] = []
    missing: list[str] = []
    for index, tag in enumerate(tag_by_index):
        part = args.parts_dir / f"{index:02d}_{tag}.pkl"
        if not part.is_file():
            missing.append(f"{index:02d}_{tag}")
            continue
        with part.open("rb") as f:
            boosters.append(pickle.load(f))
        stat_path = part.with_suffix(".json")
        if stat_path.is_file():
            stats.append(json.loads(stat_path.read_text()))

    if missing:
        print(
            f"missing {len(missing)} of {len(tag_by_index)} parts: "
            + ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else ""),
            file=sys.stderr,
        )
        return 1

    n_features = {int(b.num_feature()) for b in boosters}
    if len(n_features) != 1:
        raise SystemExit(f"parts disagree on feature count: {sorted(n_features)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        pickle.dump(boosters, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"Merged {len(boosters)} boosters -> {args.out} "
        f"({args.out.stat().st_size / 1e6:.1f} MB, {n_features.pop()} features)"
    )

    tags_out = args.tags_out or args.out.with_suffix(".tags.json")
    tags_out.parent.mkdir(parents=True, exist_ok=True)
    tags_out.write_text(
        json.dumps(
            {
                "version": 1,
                "labels": {args.label_type: tag_by_index},
                "tag_to_index": label_map,
                "source": {
                    "data_dir": str(args.data_dir.resolve()),
                    "label_type": args.label_type,
                    "model": str(args.out),
                    "parts_dir": str(args.parts_dir),
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved tag map -> {tags_out}")

    report_out = args.report_out or args.out.with_suffix(".train.json")
    if report_out is not None:
        report_out.write_text(
            json.dumps(
                {
                    "label_type": args.label_type,
                    "model_path": str(args.out),
                    "tag_config": str(tags_out),
                    "num_tags": len(boosters),
                    "parts_dir": str(args.parts_dir),
                    "tags": sorted(stats, key=lambda s: s.get("index", -1)),
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Saved report  -> {report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
