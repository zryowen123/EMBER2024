#!/usr/bin/env python3
"""Evaluate product-type scores aggregated from a multi-label behavior model.

This is the **U-C** baseline for the product-label plan: reuse the existing
93-tag behavior model, select the 39 tags that map precisely to product types
(``config/product_label_map.json``), and aggregate each product type with
``max`` over its member tag scores.

The primary metric is the conservative one: every test row is scored, and a
row with no mapped tag is a negative for every product type (the same label
convention the current model was trained with). If a binary ``label`` array is
available (0=benign, 1=malicious) aligned with ``X_test.dat``, the script also
reports the labeled-subset metrics: benign rows plus malicious rows with at
least one mapped tag; unknown malicious rows (malicious but no mapped tag) are
excluded.

Examples
--------
::

    python examples/eval_product.py /data/vec model/Behavior.model \\
        --tags-json model/Behavior.tags.json \\
        --json-out reports/product_u_c.json

    # Optional labeled-subset metrics; array must have one value per test row.
    python examples/eval_product.py /data/vec model/Behavior.model \\
        --binary-labels /data/vec/y_test_binary.npy

The model must have one booster per tag column in ``y_test.dat``. Tag names
come from ``--tags-json`` (default: ``<model>.tags.json`` if present, else
``model/Behavior.tags.json``); the file must match the model's label order.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# Reuse the tag-model loader / scorer / metric code.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_behavior import (  # noqa: E402
    ProgressBar,
    check_label_map,
    evaluate_tag,
    load_boosters,
    load_tag_names,
    open_test_data,
    predict_scores,
    summarise,
)

DEFAULT_MAPPING = Path(__file__).resolve().parent.parent / "config" / "product_label_map.json"
DEFAULT_TAGS_JSON = Path(__file__).resolve().parent.parent / "model" / "Behavior.tags.json"


def load_mapping(path: Path) -> dict:
    try:
        mapping = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"cannot read mapping config {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(mapping, dict) or not isinstance(mapping.get("product_types"), dict):
        raise SystemExit(f"{path}: missing 'product_types'")
    if not isinstance(mapping.get("tag_product"), dict):
        raise SystemExit(f"{path}: missing 'tag_product'")
    return mapping


def resolve_tags_json(model_path: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    candidate = model_path.with_suffix(".tags.json")
    if candidate.is_file():
        return candidate
    if DEFAULT_TAGS_JSON.is_file():
        return DEFAULT_TAGS_JSON
    raise SystemExit(
        "no tag table found; pass --tags-json with this model's "
        "{'labels': {'behavior': [...]}} or {'tag_to_index': {...}} file"
    )


def load_binary_labels(path: Path, nrows: int, rows: np.ndarray) -> np.ndarray:
    """Load a 0/1 array aligned with X_test.dat and select ``rows``."""
    if path.suffix == ".npy":
        values = np.load(path)
    else:
        values = np.fromfile(path, dtype=np.int32)
    values = np.asarray(values).reshape(-1)
    if values.size != nrows:
        raise SystemExit(
            f"{path} has {values.size:,} values but X_test.dat has {nrows:,} rows; "
            "the binary label array must be aligned with the test split"
        )
    values = values[rows].astype(np.int8, copy=False)
    unique = set(np.unique(values).tolist())
    if not unique <= {0, 1}:
        raise SystemExit(f"{path}: expected 0/1 labels, got values {sorted(unique)}")
    return values


def select_products(mapping: dict, spec: str | None) -> dict[str, dict]:
    products = mapping["product_types"]
    if not spec:
        return dict(products)
    wanted = [part.strip() for part in spec.split(",") if part.strip()]
    unknown = [name for name in wanted if name not in products]
    if unknown:
        raise SystemExit(
            f"unknown product type(s): {', '.join(unknown)}; "
            f"known: {', '.join(products)}"
        )
    return {name: products[name] for name in wanted}


def validate_mapping(selected: dict[str, dict], tag_product: dict, name_to_index: dict) -> None:
    missing: list[str] = []
    for product, info in selected.items():
        for tag in info["tags"]:
            mapped = tag_product.get(tag)
            if mapped != product:
                raise SystemExit(
                    f"mapping config inconsistent: {tag!r} is a member of {product!r} "
                    f"but tag_product says {mapped!r}"
                )
            if tag not in name_to_index:
                missing.append(tag)
    if missing:
        raise SystemExit(
            "the model/tag table has no index for mapped tag(s): "
            + ", ".join(missing)
            + "\npass --tags-json with the label order this model was trained with"
        )


def column(y: np.memmap, rows: np.ndarray, index: int) -> np.ndarray:
    return np.asarray(y[rows, index])


def build_product_labels(
    selected: dict[str, dict],
    name_to_index: dict,
    y: np.memmap,
    rows: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return ({product: OR labels}, any_mapped mask). Reads each y column once."""
    any_mapped = np.zeros(rows.size, dtype=bool)
    labels: dict[str, np.ndarray] = {}
    for product, info in selected.items():
        label = np.zeros(rows.size, dtype=np.int8)
        for tag in info["tags"]:
            index = name_to_index[tag]
            positive = column(y, rows, index) > 0
            label |= positive.astype(np.int8)
            any_mapped |= positive
        labels[product] = label
    return labels, any_mapped


def aggregate_scores(
    scores: np.ndarray | None,
    tag_scores: np.ndarray,
    method: str,
) -> np.ndarray:
    if method == "max":
        return tag_scores if scores is None else np.maximum(scores, tag_scores)
    # mean: accumulate the sum, divide once all member tags have been scored.
    if scores is None:
        return tag_scores.astype(np.float64, copy=True)
    return scores + tag_scores


def finalise_scores(scores: np.ndarray, tag_count: int, method: str) -> np.ndarray:
    return scores / tag_count if method == "mean" else scores


def scoped_metrics(
    label: np.ndarray,
    scores: np.ndarray,
    mask: np.ndarray | None,
    threshold: float,
    target_fpr: float,
) -> tuple[dict, dict | None]:
    conservative = evaluate_tag(label, scores, threshold, target_fpr)
    if mask is None:
        return conservative, None
    return conservative, evaluate_tag(label[mask], scores[mask], threshold, target_fpr)


def fmt(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def print_table(title: str, rows: list[dict], threshold: float, target_fpr: float) -> None:
    print(f"\n{title}")
    header = (
        f"{'product':<12} {'tags':>4} {'pos':>9} {'neg':>10} {'AUC':>7} "
        f"{'AP':>7} {f'F1@{threshold:g}':>7} {'bestF1':>7} {'TPR@fpr':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in sorted(rows, key=lambda r: (r["ap"] is None, r["ap"] or 0.0)):
        print(
            f"{row['product']:<12} {row['tag_count']:>4} {row['positives']:>9,} "
            f"{row['negatives']:>10,} {fmt(row['roc_auc']):>7} {fmt(row['ap']):>7} "
            f"{fmt(row['f1']):>7} {fmt(row['best_f1']):>7} "
            f"{fmt(row['tpr_at_target_fpr']):>8}"
        )
    print(
        f"\n(sorted by AP, weakest first; TPR@fpr is TPR at the nearest FPR to "
        f"{target_fpr:g})"
    )


def print_summary(name: str, summary: dict, threshold: float, target_fpr: float) -> None:
    if summary.get("macro"):
        macro = summary["macro"]
        print(
            f"{name}: macro n={summary['evaluable']}/{summary['tags']}  "
            f"AUC={fmt(macro.get('roc_auc'))}  AP={fmt(macro.get('ap'))}  "
            f"F1@{threshold:g}={fmt(macro.get('f1'))}  "
            f"bestF1={fmt(macro.get('best_f1'))}  "
            f"TPR@{target_fpr:g} FPR={fmt(macro.get('tpr_at_target_fpr'))}"
        )
    if summary.get("micro"):
        micro = summary["micro"]
        print(
            f"{name}: micro P={micro['precision']:.4f}  R={micro['recall']:.4f}  "
            f"F1={micro['f1']:.4f}  tp={micro['tp']:,} fp={micro['fp']:,} "
            f"fn={micro['fn']:,}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate product-type scores from a multi-label behavior model."
    )
    parser.add_argument("data_dir", type=Path,
                        help="directory with X_test.dat and y_test.dat")
    parser.add_argument("model_path", type=Path,
                        help="pickled list of per-tag LightGBM boosters")
    parser.add_argument("--tags-json", type=Path, default=None,
                        help="index -> tag table (default: <model>.tags.json or "
                             "model/Behavior.tags.json)")
    parser.add_argument("--mapping-config", type=Path, default=DEFAULT_MAPPING,
                        help=f"product mapping (default: {DEFAULT_MAPPING})")
    parser.add_argument("--product", default="",
                        help="comma-separated product types to evaluate (default: all)")
    parser.add_argument("--score-aggregation", choices=("max", "mean"), default="max",
                        help="how member tag scores become a product score (default: max)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="decision threshold for P/R/F1 (default: 0.5)")
    parser.add_argument("--target-fpr", type=float, default=0.01,
                        help="FPR at which to report TPR (default: 0.01)")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="randomly subsample this many test rows")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=50_000,
                        help="prediction chunk size (default: 50000)")
    parser.add_argument("--binary-labels", type=Path, default=None,
                        help="optional 0/1 array aligned with X_test.dat; enables "
                             "labeled-subset metrics (unknown malicious excluded)")
    parser.add_argument("--json-out", type=Path, default=None,
                        help="write all metrics as JSON")
    progress = parser.add_mutually_exclusive_group()
    progress.add_argument("--progress", dest="progress", action="store_true", default=None,
                          help="show a progress bar on stderr (default: on when tty)")
    progress.add_argument("--no-progress", dest="progress", action="store_false",
                          help="disable the progress bar")
    args = parser.parse_args(argv)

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
    if not args.mapping_config.is_file():
        raise SystemExit(f"mapping config not found: {args.mapping_config}")

    mapping = load_mapping(args.mapping_config)
    tag_product: dict[str, str] = mapping["tag_product"]
    selected = select_products(mapping, args.product)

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

    tags_json = resolve_tags_json(args.model_path, args.tags_json)
    tag_by_index = load_tag_names(tags_json, "behavior", nclasses)
    name_to_index = {
        name: index for index, name in enumerate(tag_by_index) if name is not None
    }
    validate_mapping(selected, tag_product, name_to_index)

    rows = np.arange(nrows)
    if args.max_rows is not None:
        if args.max_rows <= 0:
            raise SystemExit("--max-rows must be positive")
        if args.max_rows < nrows:
            rows = np.sort(
                np.random.default_rng(args.seed).choice(
                    nrows, args.max_rows, replace=False
                )
            )
    binary = None
    if args.binary_labels is not None:
        binary = load_binary_labels(args.binary_labels, nrows, rows)

    print(f"Data: {args.data_dir}")
    print(f"Model: {args.model_path} ({len(boosters)} boosters)")
    print(f"Tags: {tags_json} ({nclasses} labels)")
    print(f"Mapping: {args.mapping_config} ({len(selected)} product types)")
    print(f"Rows: {rows.size:,}  threshold: {args.threshold:g}  "
          f"target FPR: {args.target_fpr:g}  aggregate: {args.score_aggregation}")

    # Labels and coverage first: this also gives the labeled-subset mask before
    # we spend time predicting.
    product_labels, any_mapped = build_product_labels(
        selected, name_to_index, y, rows
    )
    labeled_mask = None
    coverage: dict = {
        "rows": int(rows.size),
        "rows_with_any_mapped_tag": int(any_mapped.sum()),
        "rows_all_zero": int(rows.size - any_mapped.sum()),
        "mapped_positive_rate": float(any_mapped.mean()) if rows.size else None,
    }
    if binary is not None:
        malicious = binary == 1
        benign = binary == 0
        labeled_malicious = malicious & any_mapped
        unknown_malicious = malicious & ~any_mapped
        labeled_mask = benign | any_mapped
        coverage.update(
            {
                "benign": int(benign.sum()),
                "malicious": int(malicious.sum()),
                "labeled_malicious": int(labeled_malicious.sum()),
                "unknown_malicious": int(unknown_malicious.sum()),
                "malicious_coverage": (
                    float(labeled_malicious.sum() / malicious.sum())
                    if malicious.sum() else None
                ),
            }
        )
    print(
        "Coverage: "
        f"{coverage['rows_with_any_mapped_tag']:,}/{coverage['rows']:,} rows "
        f"with any mapped tag "
        f"({coverage['mapped_positive_rate']:.2%})"
    )
    if binary is not None:
        cov = coverage.get("malicious_coverage")
        print(
            f"Coverage: malicious={coverage['malicious']:,}  "
            f"labeled={coverage['labeled_malicious']:,}  "
            f"unknown={coverage['unknown_malicious']:,}  "
            + ("malicious coverage=n/a" if cov is None else f"malicious coverage={cov:.2%}")
        )

    total_tags = sum(len(info["tags"]) for info in selected.values())
    chunks_per_tag = max(1, math.ceil(rows.size / args.chunk_size))
    progress = ProgressBar(
        total_tags * chunks_per_tag,
        "eval",
        enabled=args.progress if args.progress is not None else sys.stderr.isatty(),
    )

    tag_results: list[dict] = []
    product_results: list[dict] = []
    done_tags = 0
    start = time.time()
    try:
        for product, info in selected.items():
            member_tags = info["tags"]
            scores: np.ndarray | None = None
            for tag in member_tags:
                done_tags += 1
                index = name_to_index[tag]
                col = column(y, rows, index)
                detail = (
                    f"{product}/{tag} ({done_tags}/{total_tags}, "
                    f"{int((col > 0).sum()):,} pos)"
                )
                tag_scores = predict_scores(
                    boosters[index], X, rows, args.chunk_size,
                    on_chunk=lambda: progress.update(1, detail),
                )
                conservative, labeled = scoped_metrics(
                    (col > 0).astype(np.int8), tag_scores, labeled_mask,
                    args.threshold, args.target_fpr,
                )
                tag_results.append(
                    {
                        "tag": tag,
                        "index": index,
                        "product": product,
                        "positives": conservative["positives"],
                        "conservative": conservative,
                        "labeled_subset": labeled,
                    }
                )
                scores = aggregate_scores(scores, tag_scores, args.score_aggregation)

            assert scores is not None, f"{product} has no member tags"
            scores = finalise_scores(scores, len(member_tags), args.score_aggregation)
            label = product_labels[product]
            conservative, labeled = scoped_metrics(
                label, scores, labeled_mask, args.threshold, args.target_fpr
            )
            product_results.append(
                {
                    "product": product,
                    "tag_count": len(member_tags),
                    "tags": member_tags,
                    "positives": conservative["positives"],
                    "negatives": conservative["negatives"],
                    "conservative": conservative,
                    "labeled_subset": labeled,
                }
            )
    finally:
        progress.close()

    elapsed = time.time() - start
    print(f"Scored {total_tags} tags x {rows.size:,} rows in {elapsed:.1f}s")

    conservative_products = [
        {**item["conservative"], "product": item["product"],
         "tag_count": item["tag_count"], "tags": item["tags"]}
        for item in product_results
    ]
    conservative_summary = summarise(
        [{**row, "index": -1, "tag": row["product"]} for row in conservative_products],
        args.threshold, args.target_fpr,
    )

    labeled_summary = None
    if labeled_mask is not None:
        labeled_products = [
            {**item["labeled_subset"], "product": item["product"],
             "tag_count": item["tag_count"], "tags": item["tags"]}
            for item in product_results if item["labeled_subset"] is not None
        ]
        labeled_summary = summarise(
            [{**row, "index": -1, "tag": row["product"]} for row in labeled_products],
            args.threshold, args.target_fpr,
        )

    print_table("Product metrics (conservative: all rows; no mapped tag = negative)",
                conservative_products, args.threshold, args.target_fpr)
    print_summary("Conservative", conservative_summary, args.threshold, args.target_fpr)
    if labeled_summary is not None:
        print_table(
            "Product metrics (labeled subset: benign + malicious with a mapped tag)",
            [{**item["labeled_subset"], "product": item["product"],
              "tag_count": item["tag_count"], "tags": item["tags"]}
             for item in product_results if item["labeled_subset"] is not None],
            args.threshold, args.target_fpr,
        )
        print_summary("Labeled subset", labeled_summary, args.threshold, args.target_fpr)

    if args.json_out is not None:
        payload = {
            "data_dir": str(args.data_dir),
            "model": str(args.model_path),
            "tags_json": str(tags_json),
            "mapping_config": str(args.mapping_config),
            "rows": int(rows.size),
            "threshold": args.threshold,
            "target_fpr": args.target_fpr,
            "score_aggregation": args.score_aggregation,
            "coverage": coverage,
            "products": product_results,
            "tags": tag_results,
            "summary": {
                "conservative": conservative_summary,
                "labeled_subset": labeled_summary,
            },
            "elapsed_seconds": round(elapsed, 1),
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n",
                                 encoding="utf-8")
        print(f"Metrics JSON: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
