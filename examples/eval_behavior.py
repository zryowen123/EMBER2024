#!/usr/bin/env python3
"""Evaluate a pickled multi-label (one-vs-rest) EMBER2024 tag model.

The benchmark ships tag models (behavior, file_property, ...) as a pickled
Python list with one binary LightGBM booster per tag, so ``eval_lgbm.py`` and
``eval_dataset.py`` cannot read them. This script scores every tag on the
vectorized **test** split and reports per-tag metrics.

Data layout (from ``examples/vectorize_fast.py --label-type behavior``)::

    DATA/X_test.dat         float32 (N x 2568)
    DATA/y_test.dat         int32   (N x K)   columns in the training label order
    DATA/vectorize_meta.json   contains "label_map": {tag: index}

Tag names come from ``--tags-json``, which accepts any of:

* the table written by ``train_behavior.py`` (``<model>.tags.json``):
  ``{"labels": {"behavior": [tag, ...]}, "tag_to_index": {...}}``
* ``config/tag_labels.json``: ``{"labels": {"behavior": [tag, ...]}}``
* ``vectorize_meta.json``: ``{"label_map": {tag: index}}``
* a bare ``{tag: index}`` object.

Without a tag table the columns are reported as ``#index`` (the model files
themselves embed no names).

Example::

    python examples/eval_behavior.py data/vectorized \\
        model/EMBER2024_behavior.model \\
        --json-out behavior_eval.json

Notes
-----
* Only the test split is evaluated: the vectorizer writes behavior labels for
  train/test, but the challenge split is vectorized with the binary ``label``
  field and has no tags.
* Duplicate rows in the published test JSONL are *not* removed here: the
  vectorized ``.dat`` files do not carry ``sha256``. Duplicates double the
  reported ``positives`` but do not bias ROC AUC / AP. Use
  ``examples/eval_dataset.py``'s per-file ``sha256`` dedup if exact counts
  matter.
* ``is_unbalance=True`` means the scores are not calibrated probabilities, so
  treat ``--threshold 0.5`` as an operating point to inspect, not a truth.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

FEATURE_DIM = 2568
DEFAULT_TAG_LABELS = Path(__file__).resolve().parent.parent / "config" / "tag_labels.json"


# --------------------------------------------------------------------------- #
# Progress
# --------------------------------------------------------------------------- #


class ProgressBar:
    """Minimal dependency-free progress bar written to stderr.

    On a tty it draws in place; when stderr is a pipe/file (or progress is
    forced there) it prints at most ~ten plain lines. ``update`` is throttled
    so a fast per-chunk loop does not slow prediction down.
    """

    def __init__(
        self,
        total: int,
        label: str = "eval",
        enabled: bool = True,
        stream=sys.stderr,
        width: int = 28,
    ):
        self.total = max(1, int(total))
        self.count = 0
        self.label = label
        self.enabled = enabled
        self.stream = stream
        self.width = width
        self.plain = not bool(getattr(stream, "isatty", lambda: False)())
        self.start = time.monotonic()
        self._last_draw = 0.0
        self._last_len = 0
        self._next_plain = 0

    def update(self, n: int = 1, detail: str = "") -> None:
        self.count = min(self.total, self.count + n)
        if not self.enabled:
            return
        done = self.count >= self.total
        now = time.monotonic()

        if self.plain:
            if not done and self.count < self._next_plain:
                return
            self._next_plain = self.count + max(1, self.total // 10)
            self.stream.write(
                f"{self.label} {self.count}/{self.total} "
                f"({self.count / self.total:.0%})"
                + (f"  {detail}" if detail else "")
                + "\n"
            )
            self.stream.flush()
            return

        if not done and now - self._last_draw < 0.1:
            return
        self._last_draw = now
        fraction = self.count / self.total
        filled = int(self.width * fraction)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = max(now - self.start, 1e-9)
        rate = self.count / elapsed
        eta = (self.total - self.count) / rate if rate > 0 else 0.0
        text = (
            f"\r{self.label} [{bar}] {self.count}/{self.total} "
            f"{fraction:6.1%} {rate:5.2f} it/s ETA {_format_seconds(eta)}"
        )
        if detail:
            text += f"  {detail}"
        self.stream.write(text + " " * max(0, self._last_len - len(text)))
        self.stream.flush()
        self._last_len = len(text)

    def close(self) -> None:
        if self.enabled and not self.plain and self._last_len:
            self.stream.write("\n")
            self.stream.flush()
            self._last_len = 0


def _format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"
    return f"{seconds // 60}m{seconds % 60:02d}s"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def load_boosters(path: Path) -> list:
    """Load the pickled list-of-boosters layout used by the tag models."""
    try:
        with path.open("rb") as handle:
            boosters = pickle.load(handle)
    except (OSError, pickle.UnpicklingError) as exc:
        raise SystemExit(f"cannot read {path}: {exc}") from exc
    if not isinstance(boosters, list) or not boosters:
        raise SystemExit(
            f"{path} is not a non-empty pickled list of boosters; this script "
            "only evaluates multi-label tag models"
        )
    for index, booster in enumerate(boosters):
        if not hasattr(booster, "predict") or not hasattr(booster, "num_feature"):
            raise SystemExit(
                f"{path}: entry {index} is {type(booster).__name__}, expected a "
                "LightGBM Booster"
            )
        if booster.num_feature() != FEATURE_DIM:
            raise SystemExit(
                f"{path}: booster {index} expects {booster.num_feature()} "
                f"features, but EMBER2024 feature version 3 has {FEATURE_DIM}"
            )
    return boosters


def _names_from_index_map(
    mapping: dict, key: str, nclasses: int
) -> list[str | None]:
    """Invert a ``{tag: index}`` object into a positional name list."""
    names: list[str | None] = [None] * nclasses
    for tag, index in mapping.items():
        try:
            index = int(index)
        except (TypeError, ValueError):
            raise SystemExit(f"{key} holds a non-integer index for {tag!r}")
        if not 0 <= index < nclasses:
            raise SystemExit(
                f"{key} index {index} for {tag!r} is outside 0..{nclasses - 1}"
            )
        names[index] = str(tag)
    return names


def names_from_mapping(raw: dict, label_type: str, nclasses: int) -> list[str | None] | None:
    """Turn any supported index->tag structure into a positional name list."""
    labels = raw.get("labels")
    if isinstance(labels, dict):
        names = labels.get(label_type)
        if names is None and len(labels) == 1:
            names = next(iter(labels.values()))
        if isinstance(names, list):
            return [name if isinstance(name, str) else None for name in names]

    for key in ("label_map", "tag_to_index"):
        mapping = raw.get(key)
        if isinstance(mapping, dict) and mapping:
            return _names_from_index_map(mapping, key, nclasses)

    # A bare {tag: index} object, provided every value looks like an index.
    if raw and all(
        isinstance(value, (int, str)) and not isinstance(value, bool)
        for value in raw.values()
    ):
        try:
            return _names_from_index_map(raw, "tag map", nclasses)
        except SystemExit:
            return None
    return None


def load_tag_names(path: Path | None, label_type: str, nclasses: int) -> list[str | None]:
    """Load a positional tag-name table, falling back to ``#index`` labels."""
    if path is None:
        return [None] * nclasses
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise SystemExit(f"{path}: expected a JSON object at top level")

    names = names_from_mapping(raw, label_type, nclasses)
    if names is None:
        raise SystemExit(
            f"{path}: no tag table found (expected 'labels', 'label_map' or "
            "'tag_to_index')"
        )
    if len(names) != nclasses:
        raise SystemExit(
            f"{path} lists {len(names)} tags but the model has {nclasses} "
            "boosters / y_test.dat has "
            f"{nclasses} columns; the table does not match this model"
        )
    return names


def open_test_data(data_dir: Path) -> tuple[np.memmap, np.memmap]:
    """Memory-map X_test.dat / y_test.dat (no full-array copy)."""
    X_path = data_dir / "X_test.dat"
    y_path = data_dir / "y_test.dat"
    for path in (X_path, y_path):
        if not path.is_file():
            raise SystemExit(
                f"missing file: {path}\n"
                "Vectorize the test split with examples/vectorize_fast.py "
                "--label-type behavior first."
            )

    X = np.memmap(X_path, dtype=np.float32, mode="r")
    if X.size % FEATURE_DIM != 0:
        raise SystemExit(
            f"{X_path} holds {X.size} float32 values, not a multiple of "
            f"{FEATURE_DIM}"
        )
    nrows = X.size // FEATURE_DIM
    X = X.reshape(nrows, FEATURE_DIM)

    y = np.memmap(y_path, dtype=np.int32, mode="r")
    if nrows == 0 or y.size % nrows != 0:
        raise SystemExit(
            f"{y_path} holds {y.size} values but {X_path} has {nrows} rows; "
            "expected an (N x K) multi-label matrix"
        )
    nclasses = y.size // nrows
    y = y.reshape(nrows, nclasses)
    return X, y


def check_label_map(data_dir: Path, nclasses: int) -> None:
    """Cross-check the vectorizer's saved label map against the y columns."""
    meta_path = data_dir / "vectorize_meta.json"
    if not meta_path.is_file():
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    saved = meta.get("label_map")
    if isinstance(saved, dict) and len(saved) != nclasses:
        raise SystemExit(
            f"{meta_path} lists {len(saved)} tags but y_test.dat has "
            f"{nclasses} columns; the vectors do not match this run"
        )


# --------------------------------------------------------------------------- #
# Scoring and metrics
# --------------------------------------------------------------------------- #


def predict_scores(
    booster,
    X: np.memmap,
    rows: np.ndarray,
    chunk_size: int,
    on_chunk=None,
) -> np.ndarray:
    """Predict in bounded-memory chunks, reporting each finished chunk."""
    scores = np.empty(rows.size, dtype=np.float64)
    for start in range(0, rows.size, chunk_size):
        stop = min(start + chunk_size, rows.size)
        scores[start:stop] = booster.predict(np.asarray(X[rows[start:stop]]))
        if on_chunk is not None:
            on_chunk()
    return scores


def sweep_tag(
    col: np.ndarray, scores: np.ndarray, thresholds: list[float]
) -> list[dict]:
    """TP/FP/FN for one tag at every threshold in ``thresholds``."""
    positives = int(np.count_nonzero(col == 1))
    negatives = int(col.size - positives)
    out = []
    for threshold in thresholds:
        predicted = scores >= threshold
        tp = int(np.count_nonzero(predicted & (col == 1)))
        fp = int(np.count_nonzero(predicted & (col == 0)))
        out.append(
            {
                "threshold": float(threshold),
                "tp": tp,
                "fp": fp,
                "fn": positives - tp,
                "positives": positives,
                "negatives": negatives,
            }
        )
    return out


def summarise_sweep(
    per_tag: list[list[dict]],
    thresholds: list[float],
    value_key: str = "threshold",
) -> list[dict]:
    """Aggregate the per-tag sweep: micro counts/rates and macro recall/FPR."""
    rows = []
    for j, threshold in enumerate(thresholds):
        tp = sum(tag[j]["tp"] for tag in per_tag)
        fp = sum(tag[j]["fp"] for tag in per_tag)
        fn = sum(tag[j]["fn"] for tag in per_tag)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls = [
            tag[j]["tp"] / tag[j]["positives"]
            for tag in per_tag
            if tag[j]["positives"] > 0
        ]
        fprs = [
            tag[j]["fp"] / tag[j]["negatives"]
            for tag in per_tag
            if tag[j]["negatives"] > 0
        ]
        rows.append(
            {
                value_key: float(threshold),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "macro_recall": float(np.mean(recalls)) if recalls else None,
                "macro_fpr": float(np.mean(fprs)) if fprs else None,
            }
        )
    return rows


def print_sweep(
    rows: list[dict],
    value_key: str = "threshold",
    title: str = "阈值扫描（漏报=FN，误报=FP；micro 为 16 列合计，macro 为各列平均）：",
) -> None:
    print()
    print(title)
    header = "阈值" if value_key == "threshold" else "偏移"
    print(
        f"{header:>6} {'TP':>10} {'FP':>12} {'FN':>9} "
        f"{'精确率':>8} {'召回率':>8} {'F1':>8} {'宏召回':>8} {'宏误报率':>9}"
    )
    for r in rows:
        macro_recall = "-" if r["macro_recall"] is None else f"{r['macro_recall']:.4f}"
        macro_fpr = "-" if r["macro_fpr"] is None else f"{r['macro_fpr']:.4f}"
        value = r[value_key]
        value_str = f"{value:+7.3f}" if value_key == "offset" else f"{value:6.3f}"
        print(
            f"{value_str} {r['tp']:10,} {r['fp']:12,} {r['fn']:9,} "
            f"{r['precision']:8.4f} {r['recall']:8.4f} {r['f1']:8.4f} "
            f"{macro_recall:>8} {macro_fpr:>9}"
        )


def print_policy_by_tag(policy_by_tag: list[dict], offsets: list[float]) -> None:
    print()
    print("按产品 × 偏移（检出=TP，误报=FP，漏报=FN）：")
    for entry in policy_by_tag:
        print()
        print(f"{entry['tag']}:")
        print(
            f"{'偏移':>7} {'TP':>8} {'FP':>10} {'FN':>8} "
            f"{'精确率':>8} {'召回率':>8} {'F1':>8}"
        )
        for offset, row in zip(offsets, entry["sweeps"]):
            tp, fp, fn = row["tp"], row["fp"], row["fn"]
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0.0
            )
            print(
                f"{offset:+7.3f} {tp:8,} {fp:10,} {fn:8,} "
                f"{precision:8.4f} {recall:8.4f} {f1:8.4f}"
            )


def evaluate_tag(
    col: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    target_fpr: float,
) -> dict:
    """Compute metrics for one tag; AUC-style metrics need both classes."""
    n = int(col.size)
    positives = int(np.count_nonzero(col == 1))
    negatives = n - positives
    result: dict = {
        "positives": positives,
        "negatives": negatives,
        "roc_auc": None,
        "ap": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "best_f1": None,
        "best_f1_threshold": None,
        "best_tp": None,
        "best_fp": None,
        "best_fn": None,
        "best_precision": None,
        "best_recall": None,
        "tp": None,
        "fp": None,
        "fn": None,
        "tpr_at_target_fpr": None,
        "tpr_at_target_fpr_threshold": None,
        "achieved_fpr": None,
    }
    if positives == 0 or negatives == 0:
        result["skipped"] = (
            "no positives in the evaluated rows" if positives == 0
            else "no negatives in the evaluated rows"
        )
        return result

    result["roc_auc"] = float(roc_auc_score(col, scores))
    result["ap"] = float(average_precision_score(col, scores))

    predicted = scores >= threshold
    tp = int(np.count_nonzero(predicted & (col == 1)))
    fp = int(np.count_nonzero(predicted & (col == 0)))
    fn = positives - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / positives if positives else 0.0
    result.update(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / (precision + recall)
        if precision + recall else 0.0,
    )

    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(col, scores)
    denominator = precision_curve + recall_curve
    f1_curve = np.divide(
        2 * precision_curve * recall_curve,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    if f1_curve.size:
        best = int(np.argmax(f1_curve))
        result["best_f1"] = float(f1_curve[best])
        if pr_thresholds.size:
            best_threshold = float(pr_thresholds[min(best, pr_thresholds.size - 1)])
            result["best_f1_threshold"] = best_threshold
            # Operating point at the reported best-F1 threshold, so a policy
            # built from these thresholds can quote recall and alarm counts.
            best_predicted = scores >= best_threshold
            best_tp = int(np.count_nonzero(best_predicted & (col == 1)))
            best_fp = int(np.count_nonzero(best_predicted & (col == 0)))
            result["best_tp"] = best_tp
            result["best_fp"] = best_fp
            result["best_fn"] = positives - best_tp
            result["best_precision"] = (
                best_tp / (best_tp + best_fp) if best_tp + best_fp else 0.0
            )
            result["best_recall"] = best_tp / positives if positives else 0.0

    # Keep every operating point: with drop_intermediate=True, a perfectly
    # separated tag collapses to (0, 0) and (1, 1) and the nearest point to a
    # small target FPR would be (0, 0), reporting TPR=0.
    fpr, tpr, roc_thresholds = roc_curve(col, scores, drop_intermediate=False)
    # Highest TPR whose FPR stays within the target budget; fall back to the
    # nearest point when even the first operating point exceeds the budget.
    within = np.flatnonzero(fpr <= target_fpr)
    if within.size:
        nearest = int(within[np.argmax(tpr[within])])
    else:
        nearest = int(np.argmin(np.abs(fpr - target_fpr)))
    result["tpr_at_target_fpr"] = float(tpr[nearest])
    result["achieved_fpr"] = float(fpr[nearest])
    result["tpr_at_target_fpr_threshold"] = float(roc_thresholds[nearest])
    return result


def summarise(results: list[dict], threshold: float, target_fpr: float) -> dict:
    """Macro averages over evaluable tags plus a micro F1 over decisions."""
    evaluable = [r for r in results if r["roc_auc"] is not None]
    summary: dict = {
        "tags": len(results),
        "evaluable": len(evaluable),
        "skipped": [
            {"index": r["index"], "tag": r["tag"], "reason": r.get("skipped")}
            for r in results if r["roc_auc"] is None
        ],
        "threshold": threshold,
        "target_fpr": target_fpr,
        "macro": {},
        "micro": {},
    }
    if not evaluable:
        return summary

    summary["macro"] = {
        key: float(np.mean([r[key] for r in evaluable]))
        for key in ("roc_auc", "ap", "f1", "best_f1", "tpr_at_target_fpr")
        if all(r[key] is not None for r in evaluable)
    }
    tp = sum(r["tp"] for r in evaluable)
    fp = sum(r["fp"] for r in evaluable)
    fn = sum(r["fn"] for r in evaluable)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    summary["micro"] = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall else 0.0,
    }
    if all(r["best_tp"] is not None for r in evaluable):
        btp = sum(r["best_tp"] for r in evaluable)
        bfp = sum(r["best_fp"] for r in evaluable)
        bfn = sum(r["best_fn"] for r in evaluable)
        bp = btp / (btp + bfp) if btp + bfp else 0.0
        br = btp / (btp + bfn) if btp + bfn else 0.0
        summary["at_best_thresholds"] = {
            "tp": btp,
            "fp": bfp,
            "fn": bfn,
            "precision": bp,
            "recall": br,
            "f1": 2 * bp * br / (bp + br) if bp + br else 0.0,
        }
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a pickled multi-label (OvR) EMBER2024 tag model on the "
            "vectorized test split."
        )
    )
    parser.add_argument("data_dir", type=Path,
                        help="directory with X_test.dat, y_test.dat")
    parser.add_argument("model_path", type=Path,
                        help="pickled list of LightGBM boosters")
    parser.add_argument("--label-type", default="behavior",
                        help="tag task name used to pick the name list "
                             "(default: behavior)")
    parser.add_argument("--tags-json", type=Path, default=None,
                        help="index -> tag table (default: <model>.tags.json "
                             "if it exists, else config/tag_labels.json)")
    parser.add_argument("--tags", default="",
                        help="comma-separated tag names or indices to evaluate "
                             "(default: all)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="decision threshold for P/R/F1 (default: 0.5)")
    parser.add_argument("--target-fpr", type=float, default=0.01,
                        help="FPR at which to report TPR (default: 0.01)")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="randomly subsample this many test rows")
    parser.add_argument("--row-mask", type=Path, default=None,
                        help="optional boolean row mask (.npy or raw uint8); "
                             "evaluate only rows where it is true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=50_000,
                        help="prediction chunk size (default: 50000)")
    progress = parser.add_mutually_exclusive_group()
    progress.add_argument(
        "--progress", dest="progress", action="store_true", default=None,
        help="show a progress bar on stderr (default: on when stderr is a tty)",
    )
    progress.add_argument(
        "--no-progress", dest="progress", action="store_false",
        help="disable the progress bar",
    )
    parser.add_argument("--json-out", type=Path, default=None,
                        help="write all metrics as JSON")
    parser.add_argument(
        "--sweep", default=None,
        help="comma-separated thresholds to report TP/FP/FN at, "
             "e.g. 0.5,0.7,0.8,0.9,0.95,0.99,1.0",
    )
    parser.add_argument(
        "--policy", type=Path, default=None,
        help="inference config with tag_policy; use each class's configured "
             "threshold instead of one global threshold",
    )
    parser.add_argument(
        "--policy-offsets", default="0",
        help="comma-separated offsets added to every policy threshold, "
             "e.g. -0.1,-0.05,0,0.05,0.1 (only with --policy)",
    )
    parser.add_argument(
        "--policy-by-tag", action="store_true",
        help="with --policy, also print TP/FP/FN for every product at every offset",
    )
    return parser


def resolve_tag_names(args: argparse.Namespace, nclasses: int) -> list[str | None]:
    if args.tags_json is not None:
        print(f"Tag names: {args.tags_json}")
        return load_tag_names(args.tags_json, args.label_type, nclasses)

    # train_behavior.py writes the table next to the model.
    candidate = args.model_path.with_suffix(".tags.json")
    if candidate.is_file():
        return load_tag_names(candidate, args.label_type, nclasses)

    # Fall back to the reconstructed table for the released benchmark model.
    if DEFAULT_TAG_LABELS.is_file():
        try:
            names = load_tag_names(DEFAULT_TAG_LABELS, args.label_type, nclasses)
        except SystemExit as exc:
            print(
                f"warning: {exc}\n"
                "warning: reporting column indices; pass --tags-json for this "
                "model's own table",
                file=sys.stderr,
            )
            return [None] * nclasses
        print(
            f"warning: {candidate} is missing; using {DEFAULT_TAG_LABELS}, whose "
            "order is only valid for the released benchmark model",
            file=sys.stderr,
        )
        return names

    print("warning: no tag table found; reporting column indices only")
    return [None] * nclasses


def parse_tag_filter(spec: str, tag_by_index: list[str | None]) -> set[int] | None:
    if not spec.strip():
        return None
    by_name = {name: i for i, name in enumerate(tag_by_index) if name}
    wanted: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if part in by_name:
            wanted.add(by_name[part])
        elif part.isdigit() and 0 <= int(part) < len(tag_by_index):
            wanted.add(int(part))
        else:
            known = ", ".join(name for name in tag_by_index if name) or "none"
            raise SystemExit(f"unknown tag {part!r}; known tags: {known}")
    return wanted


def format_name(index: int, name: str | None) -> str:
    return name if name else f"#{index}"


def print_report(
    args: argparse.Namespace,
    nrows: int,
    nboosters: int,
    results: list[dict],
    summary: dict,
) -> None:
    evaluated = "" if summary["tags"] == nboosters else f", {summary['tags']} evaluated"
    print(f"Data: {args.data_dir}")
    print(f"Model: {args.model_path} ({nboosters} boosters{evaluated})")
    print(f"Rows: {nrows:,}  threshold: {args.threshold:g}  "
          f"target FPR: {args.target_fpr:g}")
    if args.row_mask is not None:
        print(f"Row mask: {args.row_mask}")
    print(
        f"Evaluable tags: {summary['evaluable']} / {summary['tags']}"
        + (f" (skipped {len(summary['skipped'])})" if summary["skipped"] else "")
    )
    if summary["macro"]:
        macro = summary["macro"]
        print(
            "Macro: "
            f"ROC AUC={macro.get('roc_auc', float('nan')):.4f}  "
            f"AP={macro.get('ap', float('nan')):.4f}  "
            f"F1@{args.threshold:g}={macro.get('f1', float('nan')):.4f}  "
            f"best F1={macro.get('best_f1', float('nan')):.4f}  "
            f"TPR@{args.target_fpr:g} FPR="
            f"{macro.get('tpr_at_target_fpr', float('nan')):.4f}"
        )
    if summary["micro"]:
        micro = summary["micro"]
        print(
            "Micro: "
            f"P={micro['precision']:.4f}  R={micro['recall']:.4f}  "
            f"F1={micro['f1']:.4f}  (tp={micro['tp']:,} fp={micro['fp']:,} "
            f"fn={micro['fn']:,})"
        )
    if summary.get("at_best_thresholds"):
        best = summary["at_best_thresholds"]
        print(
            "At each tag's best-F1 threshold: "
            f"P={best['precision']:.4f}  R={best['recall']:.4f}  "
            f"F1={best['f1']:.4f}  (tp={best['tp']:,} fp={best['fp']:,} "
            f"fn={best['fn']:,})"
        )
    if summary["skipped"]:
        names = ", ".join(
            f"{format_name(r['index'], r['tag'])} ({r['reason']})"
            for r in summary["skipped"]
        )
        print(f"Skipped: {names}")

    header = (
        f"{'idx':>3}  {'tag':<22} {'pos':>8} {'AUC':>7} {'AP':>7} "
        f"{'F1@thr':>7} {'bestF1':>7} {'TPR@fpr':>8}"
    )
    print()
    print(header)
    print("-" * len(header))
    for r in sorted(
        (r for r in results if r["roc_auc"] is not None),
        key=lambda r: r["ap"],
    ):
        print(
            f"{r['index']:>3}  {format_name(r['index'], r['tag']):<22} "
            f"{r['positives']:>8,} {r['roc_auc']:>7.4f} {r['ap']:>7.4f} "
            f"{r['f1']:>7.4f} {r['best_f1']:>7.4f} "
            f"{r['tpr_at_target_fpr']:>8.4f}"
        )
    print("\n(sorted by AP, weakest first; 'TPR@fpr' is TPR at the nearest "
          f"FPR to {args.target_fpr:g})")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sweep_thresholds = None
    if args.sweep:
        try:
            sweep_thresholds = [
                float(x) for x in args.sweep.split(",") if x.strip()
            ]
        except ValueError:
            raise SystemExit("--sweep must be comma-separated numbers")
    policy_offsets = None
    if args.policy is not None:
        try:
            policy_offsets = [
                float(x) for x in args.policy_offsets.split(",") if x.strip()
            ]
        except ValueError:
            raise SystemExit("--policy-offsets must be comma-separated numbers")

    if not 0 <= args.threshold <= 1:
        raise SystemExit("--threshold must be in [0, 1]")
    if not 0 <= args.target_fpr <= 1:
        raise SystemExit("--target-fpr must be in [0, 1]")
    if args.chunk_size <= 0:
        raise SystemExit("--chunk-size must be positive")
    if not args.data_dir.is_dir():
        raise SystemExit(f"not a directory: {args.data_dir}")
    if not args.model_path.is_file():
        raise SystemExit(f"model file not found: {args.model_path}")

    boosters = load_boosters(args.model_path)
    X, y = open_test_data(args.data_dir)
    nrows, nclasses = y.shape
    check_label_map(args.data_dir, nclasses)
    if len(boosters) != nclasses:
        raise SystemExit(
            f"{args.model_path} holds {len(boosters)} boosters but "
            f"{args.data_dir / 'y_test.dat'} has {nclasses} tag columns; the "
            "model and the vectors were not produced with the same label map"
        )

    tag_by_index = resolve_tag_names(args, nclasses)
    wanted = parse_tag_filter(args.tags, tag_by_index)
    if wanted is not None and not wanted:
        raise SystemExit("no tags selected")

    row_mask = None
    if args.row_mask is not None:
        if not args.row_mask.is_file():
            raise SystemExit(f"row mask not found: {args.row_mask}")
        if args.row_mask.suffix == ".npy":
            row_mask = np.load(args.row_mask)
        else:
            row_mask = np.fromfile(args.row_mask, dtype=np.uint8).astype(bool)
        if row_mask.ndim != 1 or row_mask.size != nrows:
            raise SystemExit(
                f"{args.row_mask} has {row_mask.size:,} values but y_test.dat "
                f"has {nrows:,} rows"
            )
        row_mask = row_mask.astype(bool)

    rows = np.arange(nrows)
    if row_mask is not None:
        rows = rows[row_mask]
        print(
            f"Row mask: keeping {rows.size:,}/{nrows:,} rows",
            file=sys.stderr,
        )
    if args.max_rows is not None:
        if args.max_rows <= 0:
            raise SystemExit("--max-rows must be positive")
        if args.max_rows < rows.size:
            rows = rows[
                np.sort(
                    np.random.default_rng(args.seed).choice(
                        rows.size, args.max_rows, replace=False
                    )
                )
            ]

    selected = [
        index for index in range(nclasses)
        if wanted is None or index in wanted
    ]

    policy_thresholds = None
    if args.policy is not None:
        if not args.policy.is_file():
            raise SystemExit(f"policy not found: {args.policy}")
        try:
            policy_cfg = json.loads(args.policy.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"cannot read policy {args.policy}: {exc}")
        policy = policy_cfg.get("tag_policy") or {}
        if not isinstance(policy, dict) or not policy:
            raise SystemExit(f"{args.policy} has no tag_policy")
        excluded = [
            tag_by_index[index] for index in selected
            if tag_by_index[index] not in policy
        ]
        if excluded:
            print(
                f"Policy excludes: {', '.join(excluded)}",
                file=sys.stderr,
            )
        selected = [
            index for index in selected if tag_by_index[index] in policy
        ]
        if not selected:
            raise SystemExit("policy covers none of the selected tags")
        policy_thresholds = {}
        for index in selected:
            entry = policy[tag_by_index[index]]
            policy_thresholds[index] = (
                float(entry["threshold"])
                if isinstance(entry, dict) and "threshold" in entry
                else float(args.threshold)
            )

    chunks_per_tag = max(1, math.ceil(rows.size / args.chunk_size))
    progress = ProgressBar(
        len(selected) * chunks_per_tag,
        "eval",
        enabled=args.progress if args.progress is not None else sys.stderr.isatty(),
    )

    results: list[dict] = []
    tag_sweeps: list[list[dict]] = []
    policy_sweeps: list[list[dict]] = []
    try:
        for index in selected:
            col = np.asarray(y[rows, index])
            detail = (
                f"{format_name(index, tag_by_index[index])} "
                f"({len(results) + 1}/{len(selected)}, "
                f"{int(col.sum()):,} pos)"
            )
            scores = predict_scores(
                boosters[index], X, rows, args.chunk_size,
                on_chunk=lambda: progress.update(1, detail),
            )
            result = evaluate_tag(col, scores, args.threshold, args.target_fpr)
            result.update(index=index, tag=tag_by_index[index])
            results.append(result)
            if sweep_thresholds:
                tag_sweeps.append(sweep_tag(col, scores, sweep_thresholds))
            if policy_thresholds is not None and policy_offsets is not None:
                base = policy_thresholds[index]
                policy_sweeps.append(
                    [
                        sweep_tag(
                            col,
                            scores,
                            [min(1.0, max(0.0, base + offset))],
                        )[0]
                        for offset in policy_offsets
                    ]
                )
    finally:
        progress.close()

    summary = summarise(results, args.threshold, args.target_fpr)
    print_report(args, rows.size, len(boosters), results, summary)
    sweep_rows = None
    if sweep_thresholds:
        sweep_rows = summarise_sweep(tag_sweeps, sweep_thresholds)
        print_sweep(sweep_rows)
    policy_rows = None
    if (
        policy_thresholds is not None
        and policy_offsets is not None
        and policy_sweeps
    ):
        policy_rows = summarise_sweep(
            policy_sweeps, policy_offsets, value_key="offset"
        )
        print_sweep(
            policy_rows,
            value_key="offset",
            title="按配置阈值评估（每个产品用自己的阈值，偏移为相对值）：",
        )

    policy_by_tag = None
    if (
        policy_thresholds is not None
        and policy_offsets is not None
        and policy_sweeps
    ):
        policy_by_tag = [
            {"tag": tag_by_index[index], "index": index, "sweeps": sweeps}
            for index, sweeps in zip(selected, policy_sweeps)
        ]
        if args.policy_by_tag:
            print_policy_by_tag(policy_by_tag, policy_offsets)

    if args.json_out is not None:
        payload = {
            "data_dir": str(args.data_dir),
            "model": str(args.model_path),
            "label_type": args.label_type,
            "rows": int(rows.size),
            "row_mask": str(args.row_mask) if args.row_mask else None,
            "feature_dim": FEATURE_DIM,
            "summary": summary,
            "tags": results,
            "sweep": sweep_rows,
            "sweep_by_tag": tag_sweeps if sweep_thresholds else None,
            "policy": str(args.policy) if args.policy else None,
            "policy_thresholds": (
                {tag_by_index[i]: policy_thresholds[i] for i in selected}
                if policy_thresholds is not None
                else None
            ),
            "policy_sweep": policy_rows,
            "policy_sweep_by_tag": policy_by_tag,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n",
                                 encoding="utf-8")
        print(f"Metrics JSON: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
