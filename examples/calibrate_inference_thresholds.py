#!/usr/bin/env python3
"""Calibrate per-tag decision thresholds for the baseline behavior config.

The baseline inference config (``config/inference_baseline_93.json``) maps a
handful of behavior tags to product types.  Its thresholds are placeholders;
this script scores the test split with the pickled 93-booster Behavior model
and reports, per tag, the score distribution and the threshold that maximises
F1 on three populations:

* ``all``       - every test row (benign rows are negatives)
* ``labeled``   - benign rows + malicious rows that carry at least one mapped tag
* ``malicious`` - malicious rows only

It also reports precision/recall/F1 at the current config threshold, at 0.5,
and the TPR at a target FPR on benign files.

Example:
    python examples/calibrate_inference_thresholds.py data \
        --model model/Behavior.model \
        --tags-json model/Behavior.tags.json \
        --config config/inference_baseline_93.json \
        --json-out reports/thresholds.json

The data directory must contain the raw ``*test*.jsonl`` feature dumps.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve

from thrember.features import PEFeatureExtractor

MAPPED_COUNT = 39


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON: {exc}") from exc


def load_model(path: Path, tags_json: dict) -> tuple[list, list[str]]:
    with path.open("rb") as handle:
        boosters = pickle.load(handle)
    if not isinstance(boosters, list):
        raise SystemExit(f"{path} is not a pickled list of boosters")
    labels = tags_json.get("labels", {}).get("behavior")
    if not labels:
        raise SystemExit(f"{tags_json.get('_path', 'tags json')} has no labels.behavior")
    if len(labels) != len(boosters):
        raise SystemExit(
            f"{path} has {len(boosters)} boosters but the tag list has "
            f"{len(labels)} tags; they must match"
        )
    return boosters, list(labels)


def tag_index_map(tags_json: dict, labels: list[str]) -> dict[str, int]:
    raw = tags_json.get("tag_to_index")
    if isinstance(raw, dict):
        mapping = {str(k): int(v) for k, v in raw.items()}
    else:
        mapping = {tag: i for i, tag in enumerate(labels)}
    ordered = [None] * len(labels)
    for tag, index in mapping.items():
        if 0 <= index < len(labels):
            ordered[index] = tag
    for i, tag in enumerate(ordered):
        if tag != labels[i]:
            raise SystemExit(f"tag_to_index disagrees with labels at index {i}")
    return mapping


def mapped_tags(mapping_config: dict) -> set[str]:
    tag_product = mapping_config.get("tag_product") or {}
    if not tag_product:
        raise SystemExit("mapping config has no tag_product")
    return set(tag_product)


def score_rows(
    rows: list[tuple[dict, list[str]]],
    extractor: PEFeatureExtractor,
    boosters: list,
    indices: list[int],
    threads: int,
) -> np.ndarray:
    features = np.stack(
        [extractor.process_raw_features(row) for row, _ in rows]
    ).astype(np.float32, copy=False)
    scores = np.empty((len(rows), len(indices)), dtype=np.float32)
    for j, index in enumerate(indices):
        scores[:, j] = boosters[index].predict(features, num_threads=threads)
    return scores


def best_f1_threshold(positives: np.ndarray, scores: np.ndarray) -> dict:
    if positives.sum() == 0:
        return {"threshold": None, "precision": None, "recall": None, "f1": None}
    precision, recall, thresholds = precision_recall_curve(positives, scores)
    denom = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    best = int(np.argmax(f1))
    threshold = None
    if thresholds.size:
        # precision_recall_curve returns len(thresholds) == len(precision) - 1
        threshold = float(thresholds[min(best, thresholds.size - 1)])
    return {
        "threshold": threshold,
        "precision": float(precision[best]),
        "recall": float(recall[best]),
        "f1": float(f1[best]),
    }


def metrics_at(positives: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tp = int(np.count_nonzero(pred & positives))
    fp = int(np.count_nonzero(pred & ~positives))
    fn = int(np.count_nonzero(~pred & positives))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def fpr_curve(positives: np.ndarray, scores: np.ndarray, benign: np.ndarray):
    """Return (thresholds ascending, fpr, tpr) on this population."""
    order = np.argsort(scores, kind="mergesort")[::-1]
    s = scores[order]
    p = positives[order]
    b = benign[order]
    n_pos = int(p.sum())
    n_neg = int(b.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    tps = np.cumsum(p)
    fps = np.cumsum(b)
    # operating point after each distinct score
    distinct = np.r_[np.flatnonzero(np.diff(s)), s.size - 1]
    return s[distinct], fps[distinct] / n_neg, tps[distinct] / n_pos


def threshold_at_fpr(
    positives: np.ndarray, scores: np.ndarray, benign: np.ndarray, target_fpr: float
) -> dict | None:
    curve = fpr_curve(positives, scores, benign)
    if curve is None:
        return None
    thresholds, fpr, tpr = curve
    ok = np.flatnonzero(fpr <= target_fpr)
    if ok.size == 0:
        return None
    i = int(ok[0])
    return {
        "threshold": float(thresholds[i]),
        "fpr": float(fpr[i]),
        "tpr": float(tpr[i]),
    }


def iter_rows(path: Path, max_rows: int | None):
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            behavior = row.get("behavior") or []
            if not isinstance(behavior, list):
                behavior = []
            yield row, behavior
            count += 1
            if max_rows is not None and count >= max_rows:
                break


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate per-tag thresholds for the baseline behavior config."
    )
    parser.add_argument("data_dir", type=Path, help="directory with *test*.jsonl")
    parser.add_argument("--model", type=Path, default=Path("model/Behavior.model"))
    parser.add_argument("--tags-json", type=Path, default=Path("model/Behavior.tags.json"))
    parser.add_argument(
        "--config", type=Path, default=Path("config/inference_baseline_93.json")
    )
    parser.add_argument(
        "--mapping-config", type=Path, default=Path("config/product_label_map.json")
    )
    parser.add_argument("--target-fpr", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=20_000)
    parser.add_argument("--threads", type=int, default=0,
                        help="LightGBM predict threads (0 = all cores)")
    parser.add_argument("--max-per-file", type=int, default=None,
                        help="debug: only read the first N rows of each test file")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--scores-out", type=Path, default=None,
                        help="optional .npz dump of scores/labels for analysis")
    args = parser.parse_args(argv)

    tags_json = load_json(args.tags_json)
    tags_json["_path"] = str(args.tags_json)
    config = load_json(args.config)
    mapping = load_json(args.mapping_config)
    boosters, labels = load_model(args.model, tags_json)
    mapping_indices = tag_index_map(tags_json, labels)
    mapped = mapped_tags(mapping)

    policy = config.get("tag_policy") or {}
    if not policy:
        raise SystemExit(f"{args.config} has no tag_policy")
    tags = list(policy)
    indices = []
    for tag in tags:
        if tag not in mapping_indices:
            raise SystemExit(f"tag {tag!r} from {args.config} is not in the model tags")
        indices.append(mapping_indices[tag])
    print(
        f"model: {args.model} ({len(boosters)} boosters)  tags: {len(tags)}  "
        f"data: {args.data_dir}",
        file=sys.stderr,
    )

    paths = sorted(args.data_dir.glob("*test*.jsonl"))
    if not paths:
        raise SystemExit(f"no *test*.jsonl in {args.data_dir}")
    print(f"test files: {len(paths)}", file=sys.stderr)

    extractor = PEFeatureExtractor()
    all_scores: list[np.ndarray] = []
    all_tag_pos: list[np.ndarray] = []
    all_label: list[np.ndarray] = []
    all_has_mapped: list[np.ndarray] = []
    file_types: list[str] = []

    batch_rows: list[tuple[dict, list[str]]] = []
    batch_tag_pos: list[np.ndarray] = []
    batch_label: list[int] = []
    batch_has_mapped: list[bool] = []
    batch_type: list[str] = []
    nrows = 0

    def flush() -> None:
        nonlocal batch_rows, batch_tag_pos, batch_label, batch_has_mapped
        nonlocal batch_type, nrows
        if not batch_rows:
            return
        scores = score_rows(batch_rows, extractor, boosters, indices, args.threads)
        all_scores.append(scores)
        all_tag_pos.append(np.stack(batch_tag_pos))
        all_label.append(np.array(batch_label, dtype=np.int8))
        all_has_mapped.append(np.array(batch_has_mapped, dtype=bool))
        file_types.extend(batch_type)
        nrows += len(batch_rows)
        batch_rows = []
        batch_tag_pos = []
        batch_label = []
        batch_has_mapped = []
        batch_type = []
        print(f"  scored {nrows:,} rows", file=sys.stderr, flush=True)

    for path in paths:
        for row, behavior in iter_rows(path, args.max_per_file):
            typed = set(behavior)
            batch_rows.append((row, behavior))
            batch_tag_pos.append(np.array([t in typed for t in tags], dtype=bool))
            batch_label.append(int(row.get("label", 0)))
            batch_has_mapped.append(bool(typed & mapped))
            batch_type.append(str(row.get("file_type", "unknown")))
            if len(batch_rows) >= args.batch_size:
                flush()
        print(f"  done {path.name}", file=sys.stderr, flush=True)

    flush()

    scores = np.concatenate(all_scores)
    tag_pos = np.concatenate(all_tag_pos)
    binary = np.concatenate(all_label) > 0
    has_mapped = np.concatenate(all_has_mapped)
    types = np.array(file_types)

    if args.scores_out:
        args.scores_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.scores_out,
            scores=scores.astype(np.float16),
            tag_pos=tag_pos,
            binary=binary,
            tags=np.array(tags),
            types=types,
        )
        print(f"wrote {args.scores_out}", file=sys.stderr)

    benign = ~binary
    labeled_keep = benign | has_mapped
    print(
        f"\nrows {scores.shape[0]:,}  benign {int(benign.sum()):,}  "
        f"malicious {int(binary.sum()):,}  "
        f"malicious with mapped tag {int((binary & has_mapped).sum()):,}",
        file=sys.stderr,
    )

    results = {}
    for j, tag in enumerate(tags):
        pos = tag_pos[:, j]
        s = scores[:, j]
        current = float(policy[tag].get("threshold", 0.5))
        entry = {
            "tag": tag,
            "product": policy[tag].get("product"),
            "current_threshold": current,
            "positives": int(pos.sum()),
            "malicious_positives": int((pos & binary).sum()),
            "benign_positives": int((pos & benign).sum()),
            "positive_rate": float(pos.mean()),
            "file_types": {
                t: int(pos[types == t].sum()) for t in sorted(set(file_types))
            },
            "best_f1": {
                "all": best_f1_threshold(pos, s),
                "labeled": best_f1_threshold(pos[labeled_keep], s[labeled_keep]),
                "malicious": best_f1_threshold(pos[binary], s[binary]),
            },
            "precision_grid": {
                f"{t:g}": metrics_at(pos, s, t)
                for t in (0.5, 0.8, 0.9, 0.95, 0.99, 0.999, 1.0)
            },
            "at_current": metrics_at(pos, s, current),
            "fpr_curve_benign": threshold_at_fpr(pos, s, benign, args.target_fpr),
            "score_saturation": {
                "ge_0.999": int((s >= 0.999).sum()),
                "ge_0.999_positive": int((pos & (s >= 0.999)).sum()),
                "eq_1.0": int((s == 1.0).sum()),
                "eq_1.0_positive": int((pos & (s == 1.0)).sum()),
            },
        }
        results[tag] = entry

    header = (
        f"{'tag':<14} {'pos':>7} {'mal_pos':>8} {'best_all':>9} "
        f"{'best_lab':>9} {'best_mal':>9} {'P@best':>7} {'R@best':>7} "
        f"{'F1@best':>8} {'cur':>5} {'P@cur':>7} {'R@cur':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for tag, entry in results.items():
        bal = entry["best_f1"]["all"]
        blab = entry["best_f1"]["labeled"]
        bmal = entry["best_f1"]["malicious"]

        def fmt(v, spec=".3f"):
            return "-" if v is None else format(v, spec)

        print(
            f"{tag:<14} {entry['positives']:>7,} {entry['malicious_positives']:>8,} "
            f"{fmt(bal['threshold']):>9} {fmt(blab['threshold']):>9} "
            f"{fmt(bmal['threshold']):>9} {fmt(bal['precision']):>7} "
            f"{fmt(bal['recall']):>7} {fmt(bal['f1']):>8} "
            f"{entry['current_threshold']:>5.2f} "
            f"{entry['at_current']['precision']:>7.3f} "
            f"{entry['at_current']['recall']:>7.3f}"
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "config": str(args.config),
                    "model": str(args.model),
                    "data_dir": str(args.data_dir),
                    "rows": int(scores.shape[0]),
                    "benign": int(benign.sum()),
                    "malicious": int(binary.sum()),
                    "target_fpr": args.target_fpr,
                    "tags": results,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"\nwrote {args.json_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
