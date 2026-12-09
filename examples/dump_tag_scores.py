#!/usr/bin/env python3
"""Score the test split with the 93-booster Behavior model and dump all mapped
tag scores plus ground-truth tag labels.

This is the input for the tag-aggregation / fusion experiments (U-C variants):

* ``scores``  - float16 (N, 39), raw probability from each mapped tag booster
* ``tag_pos`` - bool (N, 39), ground-truth tag presence from ``behavior``
* ``binary``  - int8 (N,), file label (1 = malicious)
* ``types``   - str (N,), file type from the JSON row
* ``weeks``   - str (N,), test week parsed from the JSONL filename
* ``tags``    - str (39,), tag order

Example:
    python examples/dump_tag_scores.py data \
        --model model/Behavior.model \
        --tags-json model/Behavior.tags.json \
        --mapping-config config/product_label_map.json \
        --out reports/tag_scores_39.npz
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

from thrember.features import PEFeatureExtractor


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dump mapped Behavior tag scores for the test split.")
    parser.add_argument("data_dir", type=Path, help="directory with *test*.jsonl")
    parser.add_argument("--model", type=Path, default=Path("model/Behavior.model"))
    parser.add_argument("--tags-json", type=Path, default=Path("model/Behavior.tags.json"))
    parser.add_argument("--mapping-config", type=Path,
                        default=Path("config/product_label_map.json"))
    parser.add_argument("--out", type=Path, default=Path("reports/tag_scores_39.npz"))
    parser.add_argument("--batch-size", type=int, default=20_000)
    parser.add_argument("--threads", type=int, default=0,
                        help="LightGBM predict threads (0 = all cores)")
    parser.add_argument("--max-per-file", type=int, default=None,
                        help="debug: only read the first N rows of each test file")
    args = parser.parse_args(argv)

    mapping = load_json(args.mapping_config)
    tag_product = mapping.get("tag_product")
    if not isinstance(tag_product, dict) or not tag_product:
        raise SystemExit(f"{args.mapping_config}: missing tag_product")
    tags = list(tag_product)

    tags_json = load_json(args.tags_json)
    label_list = tags_json.get("labels", {}).get("behavior")
    if not label_list:
        raise SystemExit(f"{args.tags_json}: missing labels.behavior")
    tag_to_index = tags_json.get("tag_to_index")
    if not isinstance(tag_to_index, dict):
        tag_to_index = {tag: i for i, tag in enumerate(label_list)}
    missing = [tag for tag in tags if tag not in tag_to_index]
    if missing:
        raise SystemExit("mapping tags missing from the model tag list: " + ", ".join(missing))
    indices = [int(tag_to_index[tag]) for tag in tags]

    with args.model.open("rb") as handle:
        boosters = pickle.load(handle)
    if not isinstance(boosters, list) or len(boosters) != len(label_list):
        raise SystemExit(
            f"{args.model} has {len(boosters) if isinstance(boosters, list) else '?'} "
            f"boosters, tag list has {len(label_list)}"
        )
    print(f"model: {args.model}  boosters: {len(boosters)}  mapped tags: {len(tags)}",
          file=sys.stderr)

    paths = sorted(args.data_dir.glob("*test*.jsonl"))
    if not paths:
        raise SystemExit(f"no *test*.jsonl in {args.data_dir}")
    print(f"test files: {len(paths)}", file=sys.stderr)

    extractor = PEFeatureExtractor()
    all_scores: list[np.ndarray] = []
    all_tags: list[np.ndarray] = []
    all_binary: list[np.ndarray] = []
    all_types: list[str] = []
    all_weeks: list[str] = []
    nrows = 0

    feats: list[np.ndarray] = []
    tag_pos: list[np.ndarray] = []
    labels: list[int] = []
    ftypes: list[str] = []
    weeks: list[str] = []

    def flush() -> None:
        nonlocal feats, tag_pos, labels, ftypes, weeks, nrows
        if not feats:
            return
        X = np.stack(feats).astype(np.float32, copy=False)
        scores = np.empty((len(feats), len(indices)), dtype=np.float64)
        for j, index in enumerate(indices):
            # Predict raw margins and apply the sigmoid in float64. LightGBM
            # 4.7 computes the probability internally in float32, which
            # collapses every leaf above ~16.6 log-odds to exactly 1.0 and
            # destroys the ranking between those leaves.
            raw = boosters[index].predict(
                X, raw_score=True, num_threads=args.threads
            )
            scores[:, j] = expit(raw)
        all_scores.append(scores)
        all_tags.append(np.stack(tag_pos))
        all_binary.append(np.array(labels, dtype=np.int8))
        all_types.extend(ftypes)
        all_weeks.extend(weeks)
        nrows += len(feats)
        feats = []
        tag_pos = []
        labels = []
        ftypes = []
        weeks = []
        print(f"  scored {nrows:,} rows", file=sys.stderr, flush=True)

    for path in paths:
        week = path.name.split("_")[0]
        count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                behavior = row.get("behavior") or []
                if not isinstance(behavior, list):
                    behavior = []
                typed = set(behavior)
                feats.append(extractor.process_raw_features(row))
                tag_pos.append(np.array([tag in typed for tag in tags], dtype=bool))
                labels.append(int(row.get("label", 0)))
                ftypes.append(str(row.get("file_type", "unknown")))
                weeks.append(week)
                count += 1
                if len(feats) >= args.batch_size:
                    flush()
                if args.max_per_file is not None and count >= args.max_per_file:
                    break
        print(f"  done {path.name}", file=sys.stderr, flush=True)
    flush()

    # float64 matters: one-tree boosters can emit leaf values within 1e-9 of
    # 1.0, and float32 collapses them into a single tie group (AP collapses).
    scores = np.concatenate(all_scores).astype(np.float64)
    tag_pos_arr = np.concatenate(all_tags)
    binary = np.concatenate(all_binary)
    types = np.array(all_types)
    weeks_arr = np.array(all_weeks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        scores=scores,
        tag_pos=tag_pos_arr,
        binary=binary,
        types=types,
        weeks=weeks_arr,
        tags=np.array(tags),
    )
    print(
        f"\nwrote {args.out}\n  rows {len(scores):,}  tags {len(tags)}  "
        f"positives/rows {int(tag_pos_arr.sum())}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
