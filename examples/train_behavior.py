#!/usr/bin/env python3
"""Train an EMBER2024 tag model (multi-label one-vs-rest) and save its tag map.

The reference ``thrember.train_ovr_model()`` builds one binary LightGBM booster
per tag column but never persists the tag names, so a trained model can only
emit integer indices.  This script trains the same OvR layout and writes the
index -> tag table next to the model, in the format ``detect_sample.py`` reads.

Workflow
--------
1. Vectorize with the fast vectorizer, which builds a *deterministic* tag order
   (sorted names; train tags first, then test-only tags) and persists it:

       python examples/vectorize_fast.py data --out-dir data/vectorized \
           --label-type behavior --workers 16

   -> data/vectorized/X_train.dat      (N x 2568 float32)
      data/vectorized/y_train.dat      (N x K int32, multi-label)
      data/vectorized/vectorize_meta.json  (contains "label_map": {tag: index})

2. Train and save both the model and the tag table:

       python examples/train_behavior.py data/vectorized \
           model/EMBER2024_behavior.model

   -> model/EMBER2024_behavior.model       pickled list of K lgb.Booster
      model/EMBER2024_behavior.tags.json   {"version": 1, "labels": {...}}
      model/EMBER2024_behavior.train.json  per-tag training report

3. Name tags at inference time:

       python examples/detect_sample.py sample.bin --tags behavior \
           --config model/EMBER2024_behavior.tags.json

The tag order is whatever the vectorizer wrote; because it is saved, the model
and the names can never drift apart.  This is the mapping the official code
fails to persist (its label order comes from an unordered multiprocessing
stream, so the released benchmark model's order cannot be recovered from code).

Memory: X stays a memmap read in batches; y is N x K int32 (about 1 GB for the
full 2.6M x 92 behavior task), and the binned Dataset is roughly 1 KB/row.
The 64 GB concern from multiclass family training does not apply here: each OvR
booster is binary, so the per-tag training state is O(N), not O(N x K).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from lightgbm.callback import EarlyStopException
from sklearn.model_selection import train_test_split

# Reuse the bounded-memory Dataset feeder and progress printer.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_lgbm_memmap import (  # noqa: E402
    CATEGORICAL_FEATURES,
    IndexedMemmapSequence,
    peak_rss_gb,
    progress_callback,
)

import thrember  # noqa: E402

TAG_LABEL_TYPES = {"behavior", "file_property", "packer", "exploit", "group"}


class RankEarlyStopping:
    """Stop on a ranking metric (AUC / AP) but never before ``min_iterations``.

    LightGBM's built-in early stopping keeps the *first* iteration that reaches
    the best value.  For a tag a single tree already separates (validation
    AUC = 1.0 at round 1), that means a 1-tree model no matter how large the
    patience is.  Searching only at/after ``min_iterations`` avoids that, and
    stopping on a ranking metric stops before extra trees improve weighted
    logloss while hurting ranking.
    """

    def __init__(
        self,
        metric_name: str,
        patience: int,
        min_iterations: int,
        min_delta: float = 0.0,
    ) -> None:
        self.metric_name = metric_name
        self.patience = patience
        self.min_iterations = max(0, min_iterations)
        self.min_delta = max(0.0, min_delta)
        self.best_score: float | None = None
        self.best_iteration: int | None = None
        self.best_result_list = None

    def __call__(self, env: lgb.callback.CallbackEnv) -> None:
        value = None
        for _, name, score, _ in env.evaluation_result_list or []:
            if name == self.metric_name:
                value = score
                break
        if value is None:
            return
        iteration = env.iteration  # 0-based
        if iteration + 1 < self.min_iterations:
            return  # too early to be a candidate
        if self.best_score is None or value > self.best_score + self.min_delta:
            self.best_score = value
            self.best_iteration = iteration
            self.best_result_list = env.evaluation_result_list
        elif iteration - self.best_iteration >= self.patience:
            raise EarlyStopException(
                best_iteration=self.best_iteration,
                best_score=self.best_result_list,
            )

    order = 30  # after metric evaluation, like LightGBM's own early stopping



def load_label_map(data_dir: Path, label_type: str, override: str | None) -> tuple[dict[str, int], dict]:
    """Return ({tag: index}, vectorizer meta), preferring --label-map."""
    meta: dict = {}
    meta_path = data_dir / "vectorize_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())

    raw = None
    if override:
        raw = json.loads(Path(override).read_text())
    elif meta.get("label_map"):
        raw = meta["label_map"]
    if not raw:
        raise SystemExit(
            "no tag mapping found.\n"
            "Re-vectorize with examples/vectorize_fast.py --label-type "
            f"{label_type} (it writes label_map into vectorize_meta.json), "
            "or pass --label-map with a {tag: index} JSON file."
        )

    if isinstance(raw, dict) and "label_map" in raw:
        raw = raw["label_map"]
    if not isinstance(raw, dict) or not raw:
        raise SystemExit("label map must be a non-empty {tag: index} object")

    label_map = {str(tag): int(index) for tag, index in raw.items()}
    indices = sorted(label_map.values())
    if indices != list(range(len(label_map))):
        raise SystemExit(
            "label map indices must be contiguous 0..K-1; got "
            f"{indices[:5]}{'...' if len(indices) > 5 else ''}"
        )
    if meta.get("label_type") and meta["label_type"] != label_type:
        raise SystemExit(
            f"{meta_path} was built for label_type={meta['label_type']!r}, "
            f"not {label_type!r}"
        )
    return label_map, meta


def open_training_data(data_dir: Path, dim: int) -> tuple[np.memmap, np.memmap, int]:
    X_path = data_dir / "X_train.dat"
    y_path = data_dir / "y_train.dat"
    for path in (X_path, y_path):
        if not path.is_file():
            raise SystemExit(f"missing file: {path}")

    X = np.memmap(X_path, dtype=np.float32, mode="r")
    if X.size % dim != 0:
        raise SystemExit(f"{X_path} size {X.size} is not a multiple of feature dim {dim}")
    nrows = X.size // dim
    X = X.reshape(nrows, dim)

    y = np.memmap(y_path, dtype=np.int32, mode="r")
    if nrows == 0 or y.size % nrows != 0:
        raise SystemExit(
            f"{y_path} has {y.size} values but {X_path} has {nrows} rows; "
            "expected a 2-D multi-label matrix (N x K)"
        )
    nclasses = y.size // nrows
    if nclasses == 1:
        raise SystemExit(
            "y_train.dat is flat; this script trains multi-label tag models. "
            "Vectorize with a tag label type (e.g. --label-type behavior)."
        )
    y = y.reshape(nrows, nclasses)
    return X, y, nrows


def make_dataset(
    X: np.memmap,
    rows: np.ndarray | None,
    labels: np.ndarray,
    reference: lgb.Dataset | None,
    batch_size: int,
    bin_sample_count: int,
    weights: np.ndarray | None = None,
) -> lgb.Dataset:
    sequence = IndexedMemmapSequence(X, rows, batch_size)
    return lgb.Dataset(
        sequence,
        label=labels,
        weight=weights,
        reference=reference,
        categorical_feature=CATEGORICAL_FEATURES,
        params={"bin_construct_sample_cnt": bin_sample_count},
        free_raw_data=True,
    )


def split_positions(col: np.ndarray, nrows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """10% validation split, stratified when possible (official behaviour)."""
    positions = np.arange(nrows)
    try:
        train_pos, valid_pos = train_test_split(
            positions, test_size=0.1, stratify=col, random_state=seed
        )
    except ValueError:
        # Too few positives for stratification; fall back to a plain split.
        train_pos, valid_pos = train_test_split(
            positions, test_size=0.1, random_state=seed
        )
    train_pos.sort()
    valid_pos.sort()
    return train_pos, valid_pos


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train EMBER2024 tag models (multi-label OvR) and persist the tag map."
    )
    parser.add_argument("data_dir", type=Path, help="directory with X_train.dat, y_train.dat")
    parser.add_argument("model_path", type=Path, help="output pickled list of LightGBM boosters")
    parser.add_argument(
        "--label-type", default="behavior", choices=sorted(TAG_LABEL_TYPES),
        help="which tag task to train (default: behavior)",
    )
    parser.add_argument(
        "--label-map", default=None,
        help="optional {tag: index} JSON; defaults to vectorize_meta.json's label_map",
    )
    parser.add_argument(
        "--tags", default=None,
        help="comma-separated subset of tags to train; the saved model only holds "
             "these, in the same order (use for parallel workers or single-tag probes)",
    )
    parser.add_argument(
        "--config-file", default="examples/lgbm_config_tag.json",
        help="LightGBM params (default: examples/lgbm_config_tag.json)",
    )
    parser.add_argument(
        "--tag-config", type=Path, default=None,
        help="output index->tag JSON (default: <model>.tags.json)",
    )
    parser.add_argument(
        "--report", type=Path, default=None,
        help="output training report JSON (default: <model>.train.json)",
    )
    parser.add_argument(
        "--parts-dir", type=Path, default=None,
        help="save every finished booster as <index>_<tag>.pkl here "
             "(default: <model>.parts); merge with examples/merge_behavior_parts.py",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="reuse boosters already present in --parts-dir instead of retraining them",
    )
    parser.add_argument(
        "--no-parts", action="store_true",
        help="do not write per-tag booster files",
    )
    parser.add_argument(
        "--split-mode", choices=("fixed", "per-tag"), default="per-tag",
        help="per-tag: stratified split per tag, like train_ovr_model (default); "
             "fixed: one split reused for all tags, faster (reuses the binned Dataset)",
    )
    parser.add_argument(
        "--max-rows", type=int, default=None,
        help="randomly subsample this many training rows (useful for experiments)",
    )
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="optional per-row float32 weights aligned with X_train.dat "
             "(0 ignores the row; see examples/build_unknown_weights.py)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--batch-size", type=int, default=4096,
        help="rows materialised per batch while feeding LightGBM (default: 4096)",
    )
    parser.add_argument(
        "--bin-sample-count", type=int, default=200000,
        help="rows sampled to build feature bins (default: 200000)",
    )
    parser.add_argument("--threads", type=int, default=None, help="override num_threads")
    parser.add_argument(
        "--num-iterations", type=int, default=None,
        help="override the config's num_iterations (useful for timing probes)",
    )
    parser.add_argument(
        "--early-stop-metric",
        choices=("binary_logloss", "auc", "average_precision"),
        default="auc",
        help="metric that picks and truncates the saved checkpoint. Default 'auc' "
             "searches for the best ranking checkpoint at or after "
             "--min-iterations; 'binary_logloss' uses LightGBM's built-in early "
             "stopping (keeps the earliest best iteration, which can be 1 tree)",
    )
    parser.add_argument(
        "--min-iterations", type=int, default=30,
        help="with --early-stop-metric auc/average_precision, ignore checkpoints "
             "before this round (default 30; guards against 1-tree models when "
             "AUC saturates, while still allowing early peaks such as ~40)",
    )
    parser.add_argument(
        "--min-delta", type=float, default=0.0005,
        help="with --early-stop-metric auc/average_precision, only count an "
             "improvement larger than this as a new best (default 0.0005, which "
             "ignores AUC wobble at ~0.001; set 0 to let every tiny gain reset "
             "the patience)",
    )
    parser.add_argument("--no-valid", action="store_true", help="do not hold out validation data")
    parser.add_argument("--log-every", type=int, default=10, help="progress every N rounds (0 disables)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing model file")
    parser.add_argument("--verbose", action="store_true", help="keep LightGBM's own logging")
    args = parser.parse_args(argv)

    if not args.data_dir.is_dir():
        raise SystemExit(f"not a directory: {args.data_dir}")
    if not Path(args.config_file).is_file():
        raise SystemExit(f"not a file: {args.config_file}")
    if args.model_path.exists() and not args.overwrite:
        raise SystemExit(f"{args.model_path} exists; pass --overwrite to replace it")

    label_map, meta = load_label_map(args.data_dir, args.label_type, args.label_map)
    tag_by_index = [None] * len(label_map)
    for tag, index in label_map.items():
        tag_by_index[index] = tag

    if args.tags:
        wanted = [t.strip() for t in args.tags.split(",") if t.strip()]
        if not wanted:
            raise SystemExit("--tags given but no tag names")
        unknown = [t for t in wanted if t not in label_map]
        if unknown:
            raise SystemExit(f"unknown tag(s): {', '.join(unknown)}")
        tag_indices = [label_map[t] for t in wanted]
    else:
        tag_indices = list(range(len(tag_by_index)))

    dim = thrember.PEFeatureExtractor().dim
    X, y, nrows_all = open_training_data(args.data_dir, dim)
    if y.shape[1] != len(label_map):
        raise SystemExit(
            f"y_train.dat has {y.shape[1]} columns but the label map has "
            f"{len(label_map)} tags"
        )
    if meta.get("splits", {}).get("train", {}).get("rows") not in (None, nrows_all):
        print(
            f"warning: meta says {meta['splits']['train']['rows']:,} train rows, "
            f"X_train.dat has {nrows_all:,}",
            file=sys.stderr,
        )

    if args.max_rows is not None and args.max_rows < nrows_all:
        rng = np.random.default_rng(args.seed)
        rows = np.sort(rng.choice(nrows_all, args.max_rows, replace=False))
    else:
        rows = np.arange(nrows_all)
    nrows = len(rows)

    weights_rows: np.ndarray | None = None
    if args.weights is not None:
        w = np.memmap(args.weights, dtype=np.float32, mode="r")
        if w.size != nrows_all:
            raise SystemExit(
                f"{args.weights} has {w.size:,} weights but X_train.dat has "
                f"{nrows_all:,} rows"
            )
        weights_rows = np.asarray(w)[rows]
        zero = int((weights_rows == 0).sum())
        print(
            f"Weights: {args.weights}  zero-weight rows {zero:,}/{nrows:,}"
        )

    params = json.loads(Path(args.config_file).read_text())
    if args.threads is not None:
        params["num_threads"] = args.threads
    if not args.verbose:
        params["verbosity"] = -1
    if args.num_iterations is not None:
        params["num_iterations"] = args.num_iterations
    num_boost_round = int(params.get("num_iterations", 100))
    if args.no_valid:
        for key in ("early_stopping_rounds", "early_stopping_round"):
            params.pop(key, None)

    stop_metric = args.early_stop_metric
    patience = params.get("early_stopping_rounds", params.get("early_stopping_round", 30))
    patience = int(patience) if patience is not None else 30
    # Ranking metrics are looked up by name in RankEarlyStopping, so the config
    # keeps deciding the display order.  The built-in logloss path still needs
    # binary_logloss first because ``first_metric_only`` reads the first metric.
    metrics = list(params.get("metric") or [])
    if stop_metric == "binary_logloss":
        if "binary_logloss" in metrics:
            metrics.remove("binary_logloss")
        metrics.insert(0, "binary_logloss")
        params["metric"] = metrics
    elif stop_metric not in metrics:
        metrics.insert(0, stop_metric)
        params["metric"] = metrics
    if stop_metric != "binary_logloss":
        # The built-in early stopping only honours the first metric and keeps the
        # earliest best iteration.  Disable it here; RankEarlyStopping below
        # searches the ranking metric at/after --min-iterations instead.  With
        # --no-valid there is nothing to search, so training just runs the fixed
        # number of rounds.
        params.pop("early_stopping_rounds", None)
        params.pop("early_stopping_round", None)

    print(
        f"Task: {args.label_type}  tags: {len(tag_indices)}/{len(label_map)}  "
        f"features: {dim}  "
        f"train rows: {nrows:,}" + (f" (sampled from {nrows_all:,})" if nrows != nrows_all else "")
    )
    print(f"Split: {args.split_mode}" + (" (no validation)" if args.no_valid else ""))
    print(f"Save: {args.model_path}  + tag map")

    boosters: list[lgb.Booster] = []
    tag_stats: list[dict] = []
    reference: lgb.Dataset | None = None

    # Fixed split: build the binned Datasets once and swap labels per tag.
    if args.split_mode == "fixed":
        positions = np.arange(nrows)
        if args.no_valid:
            train_pos, valid_pos = positions, None
        else:
            train_pos, valid_pos = train_test_split(
                positions, test_size=0.1, random_state=args.seed
            )
            train_pos.sort()
            valid_pos.sort()
        train_rows = rows[train_pos]
        valid_rows = rows[valid_pos] if valid_pos is not None else None
        train_set = valid_set = None

    parts_dir = (
        None
        if args.no_parts
        else (args.parts_dir or args.model_path.with_suffix(".parts"))
    )
    if parts_dir is not None:
        parts_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    for step, index in enumerate(tag_indices):
        tag = tag_by_index[index]
        part_path = (
            None if parts_dir is None else parts_dir / f"{index:02d}_{tag}.pkl"
        )
        if args.resume and part_path is not None and part_path.is_file():
            with part_path.open("rb") as f:
                booster = pickle.load(f)
            stats_path = part_path.with_suffix(".json")
            if stats_path.is_file():
                tag_stats.append(json.loads(stats_path.read_text()))
            boosters.append(booster)
            print(
                f"[{step + 1:>{len(str(len(tag_indices)))}}/{len(tag_indices)}] "
                f"{tag}  resumed  trees={booster.num_trees()}",
                flush=True,
            )
            continue
        col_full = np.asarray(y[:, index])
        col = col_full[rows]
        positives = int(col.sum())

        if args.split_mode == "fixed":
            y_train = col[train_pos]
            y_valid = col[valid_pos] if valid_pos is not None else None
            if train_set is None:
                w_train = None if weights_rows is None else weights_rows[train_pos]
                w_valid = (
                    None
                    if weights_rows is None or valid_pos is None
                    else weights_rows[valid_pos]
                )
                train_set = make_dataset(
                    X, train_rows, y_train, None, args.batch_size,
                    args.bin_sample_count, weights=w_train,
                )
                if y_valid is not None:
                    valid_set = make_dataset(
                        X, valid_rows, y_valid, train_set,
                        args.batch_size, args.bin_sample_count, weights=w_valid,
                    )
            else:
                train_set.set_label(y_train)
                if valid_set is not None:
                    valid_set.set_label(y_valid)
            valid_sets = [valid_set] if valid_set is not None else None
        else:
            if args.no_valid:
                train_pos = np.arange(nrows)
                valid_pos = None
            else:
                train_pos, valid_pos = split_positions(col, nrows, args.seed)
            train_rows = rows[train_pos]
            w_train = None if weights_rows is None else weights_rows[train_pos]
            train_set = make_dataset(
                X, train_rows, col[train_pos], reference,
                args.batch_size, args.bin_sample_count, weights=w_train,
            )
            if reference is None:
                reference = train_set  # reuse bin mappers for later tags
            valid_sets = None
            if valid_pos is not None:
                valid_rows = rows[valid_pos]
                w_valid = (
                    None if weights_rows is None else weights_rows[valid_pos]
                )
                valid_sets = [
                    make_dataset(
                        X, valid_rows, col[valid_pos], train_set,
                        args.batch_size, args.bin_sample_count, weights=w_valid,
                    )
                ]

        print(
            f"[{step + 1:>{len(str(len(tag_indices)))}}/{len(tag_indices)}] "
            f"{tag}  positives={positives:,}/{nrows:,}"
            + (f"  ({positives / nrows:.4%})" if nrows else ""),
            flush=True,
        )

        callbacks = []
        if stop_metric != "binary_logloss" and not args.no_valid:
            callbacks.append(
                RankEarlyStopping(
                    stop_metric, patience, args.min_iterations, args.min_delta
                )
            )
        if args.log_every > 0:
            callbacks.append(progress_callback(args.log_every, time.time()))
        booster = lgb.train(
            params,
            train_set,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            callbacks=callbacks or None,
        )

        best_iteration = int(getattr(booster, "best_iteration", -1) or -1)
        best_score: dict[str, float] = {}
        for data_name, metrics in (getattr(booster, "best_score", None) or {}).items():
            for metric_name, value in metrics.items():
                best_score[f"{data_name}/{metric_name}"] = float(value)
        trees_trained = booster.num_trees()
        # Match the reference model files: keep only the best early-stopped trees.
        if best_iteration > 0:
            booster = lgb.Booster(model_str=booster.model_to_string(num_iteration=best_iteration))
        boosters.append(booster)

        tag_stats.append(
            {
                "index": index,
                "tag": tag,
                "positives": positives,
                "trees_trained": trees_trained,
                "best_iteration": best_iteration,
                "trees_saved": booster.num_trees(),
                "best_score": best_score,
            }
        )
        if part_path is not None:
            with part_path.open("wb") as f:
                pickle.dump(booster, f, protocol=pickle.HIGHEST_PROTOCOL)
            part_path.with_suffix(".json").write_text(
                json.dumps(tag_stats[-1]) + "\n"
            )

    elapsed = time.time() - t_start

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    with args.model_path.open("wb") as f:
        pickle.dump(boosters, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(boosters)} boosters -> {args.model_path} ({args.model_path.stat().st_size / 1e6:.1f} MB)")

    tag_config_path = args.tag_config or args.model_path.with_suffix(".tags.json")
    trained_tags = [tag_by_index[index] for index in tag_indices]
    tag_config = {
        "version": 1,
        "labels": {args.label_type: trained_tags},
        "tag_to_index": {tag: pos for pos, tag in enumerate(trained_tags)},
        "source": {
            "data_dir": str(args.data_dir.resolve()),
            "label_type": args.label_type,
            "class_min": meta.get("class_min"),
            "model": str(args.model_path),
        },
    }
    tag_config_path.parent.mkdir(parents=True, exist_ok=True)
    tag_config_path.write_text(json.dumps(tag_config, indent=2) + "\n")
    print(f"Saved tag map -> {tag_config_path}")

    report_path = args.report or args.model_path.with_suffix(".train.json")
    report = {
        "label_type": args.label_type,
        "model_path": str(args.model_path),
        "tag_config": str(tag_config_path),
        "data_dir": str(args.data_dir.resolve()),
        "feature_dim": dim,
        "rows": nrows,
        "rows_available": nrows_all,
        "num_tags": len(boosters),
        "split_mode": args.split_mode,
        "seed": args.seed,
        "weights": str(args.weights) if args.weights else None,
        "zero_weight_rows": (
            None if weights_rows is None else int((weights_rows == 0).sum())
        ),
        "params": params,
        "early_stop_metric": stop_metric,
        "early_stop_patience": patience,
        "min_iterations": args.min_iterations,
        "min_delta": args.min_delta,
        "elapsed_seconds": round(elapsed, 1),
        "peak_rss_gb": round(peak_rss_gb(), 2),
        "tags": tag_stats,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved report  -> {report_path}")
    print(
        f"Done in {elapsed / 60:.1f} min; "
        f"{sum(t['trees_saved'] for t in tag_stats):,} trees saved across {len(tag_stats)} tags; "
        f"peak RSS {peak_rss_gb():.1f} GB"
    )
    print(
        "Inference:\n"
        f"  python examples/detect_sample.py <sample> --tags {args.label_type} "
        f"--config {tag_config_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
