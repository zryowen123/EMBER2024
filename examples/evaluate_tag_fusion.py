#!/usr/bin/env python3
"""Compare U-C aggregation variants against M-C on the same test rows.

Reads the score dump written by ``examples/dump_tag_scores.py`` and builds
out-of-fold product scores with 2-fold cross-fitting over test weeks:

* fold A: calibrate on the first 6 weeks, score the last 6
* fold B: calibrate on the last 6 weeks, score the first 6

Every row is therefore scored by a calibrator that never saw its week, which
keeps the comparison against ``reports/m_c.json`` (full test set) honest.

Aggregation variants, all fitted on the calibration fold only:

* ``raw_max``      - current U-C: max of raw tag probabilities
* ``cal_max``      - max of per-tag isotonic-calibrated probabilities
* ``cal_noisy_or`` - 1 - prod(1 - calibrated probability)
* ``stacker``      - per-product logistic regression on calibrated member scores
* ``primary``      - one fixed primary tag per product (where one exists)

Example:
    python examples/evaluate_tag_fusion.py reports/tag_scores_39.npz \
        --json-out reports/fusion_comparison.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

PRIMARY = {
    "virus": "virus",
    "backdoor": "backdoor",
    "worm": "worm",
    "ransom": "ransom",
    "downloader": "downloader",
    "dropper": "dropper",
    "adware": "adware",
    "exploit": "exploit",
    "phish": "phishing",
    "packed": "packed",
    "botnet": "ircbot",
    "spyware": "spyware",
    "coinminer": "coinminer",
    "keylogger": "keylogger",
}

METHODS = ["raw_max", "cal_max", "cal_noisy_or", "stacker"]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, s))


def best_f1(y: np.ndarray, s: np.ndarray) -> float:
    if y.sum() == 0:
        return float("nan")
    precision, recall, _ = precision_recall_curve(y, s)
    denom = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    return float(f1.max())


def micro_at(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    pred = s >= threshold
    tp = int(np.count_nonzero(pred & (y == 1)))
    fp = int(np.count_nonzero(pred & (y == 0)))
    fn = int(np.count_nonzero(~pred & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def calibrate_fold(
    scores: np.ndarray,
    tag_pos: np.ndarray,
    calib: np.ndarray,
    min_pos: int = 30,
) -> np.ndarray:
    """Return calibrated probabilities for every row (identity for weak tags).

    The calibration is fitted on the calibration weeks and applied to every
    row, so the stacker sees the same scale on its training rows and on the
    held-out evaluation rows. Evaluation metrics only use held-out rows.
    """
    out = np.clip(scores, 0.0, 1.0).astype(np.float64, copy=True)
    for j in range(scores.shape[1]):
        y_cal = tag_pos[calib, j]
        positives = int(y_cal.sum())
        negatives = int(calib.sum() - positives)
        if positives < min_pos or negatives < min_pos:
            continue
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(scores[calib, j], y_cal.astype(np.float64))
        out[:, j] = iso.predict(scores[:, j])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cross-fitted calibrated fusion vs M-C."
    )
    parser.add_argument("scores", type=Path,
                        help="npz from examples/dump_tag_scores.py")
    parser.add_argument("--mapping-config", type=Path,
                        default=Path("config/product_label_map.json"))
    parser.add_argument("--u-c", type=Path, default=Path("reports/product_u_c.json"))
    parser.add_argument("--m-c", type=Path, default=Path("reports/m_c.json"))
    parser.add_argument("--min-calib-positives", type=int, default=30)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    z = np.load(args.scores)
    scores = z["scores"].astype(np.float64)
    tag_pos = z["tag_pos"]
    tags = [str(t) for t in z["tags"]]
    weeks = z["weeks"]
    nrows = scores.shape[0]

    mapping = load_json(args.mapping_config)["product_types"]
    product_tags = {name: list(info["tags"]) for name, info in mapping.items()}
    tag_index = {tag: i for i, tag in enumerate(tags)}
    missing = [t for ts in product_tags.values() for t in ts if t not in tag_index]
    if missing:
        raise SystemExit("mapping tags missing from the score dump: " + ", ".join(missing))

    unique_weeks = sorted(set(weeks.tolist()))
    half = len(unique_weeks) // 2
    folds = [
        (set(unique_weeks[:half]), set(unique_weeks[half:])),
        (set(unique_weeks[half:]), set(unique_weeks[:half])),
    ]
    print(
        f"rows {nrows:,}  tags {len(tags)}  weeks {len(unique_weeks)}  "
        f"fold A calib {sorted(folds[0][0])}",
        flush=True,
    )

    oof = {method: {p: np.empty(nrows, dtype=np.float64) for p in product_tags}
           for method in METHODS}
    primary = {p: np.empty(nrows, dtype=np.float64) for p in PRIMARY}

    for fold_id, (calib_weeks, eval_weeks) in enumerate(folds, 1):
        calib = np.isin(weeks, list(calib_weeks))
        eval_mask = np.isin(weeks, list(eval_weeks))
        print(
            f"fold {fold_id}: calib {int(calib.sum()):,} rows  "
            f"eval {int(eval_mask.sum()):,} rows",
            flush=True,
        )
        p_cal = calibrate_fold(
            scores, tag_pos, calib, args.min_calib_positives
        )
        for product, members in product_tags.items():
            idx = [tag_index[t] for t in members]
            y_cal = tag_pos[calib][:, idx].any(axis=1).astype(np.int8)

            raw = scores[eval_mask][:, idx]
            cal = p_cal[eval_mask][:, idx]
            oof["raw_max"][product][eval_mask] = raw.max(axis=1)
            oof["cal_max"][product][eval_mask] = cal.max(axis=1)
            oof["cal_noisy_or"][product][eval_mask] = 1.0 - np.prod(
                1.0 - cal, axis=1
            )

            if len(idx) > 1 and y_cal.min() != y_cal.max():
                clf = LogisticRegression(
                    max_iter=2000, class_weight="balanced", C=1.0
                )
                clf.fit(p_cal[calib][:, idx], y_cal)
                oof["stacker"][product][eval_mask] = clf.predict_proba(cal)[:, 1]
            else:
                oof["stacker"][product][eval_mask] = cal.max(axis=1)

            if product in PRIMARY and PRIMARY[product] in tag_index:
                pj = tag_index[PRIMARY[product]]
                primary[product][eval_mask] = scores[eval_mask, pj]

    def y_product(product: str) -> np.ndarray:
        idx = [tag_index[t] for t in product_tags[product]]
        return np.asarray(tag_pos[:, idx].any(axis=1), dtype=np.int8)

    u = load_json(args.u_c)
    u_products = {p["product"]: p["conservative"] for p in u["products"]}
    m = load_json(args.m_c)
    m_tags = {t["tag"]: t for t in m["tags"]}

    rows = []
    for product in product_tags:
        y = y_product(product)
        entry = {
            "product": product,
            "tags": product_tags[product],
            "positives": int(y.sum()),
            "u_c_max_ap": float(u_products[product]["ap"]),
            "m_c_ap": float(m_tags[product]["ap"]),
            "m_c_best_f1": float(m_tags[product]["best_f1"]),
        }
        for method in METHODS:
            entry[f"{method}_ap"] = average_precision(y, oof[method][product])
            entry[f"{method}_best_f1"] = best_f1(y, oof[method][product])
        entry["primary_tag"] = PRIMARY.get(product)
        entry["primary_ap"] = (
            average_precision(y, primary[product])
            if product in PRIMARY
            else None
        )
        rows.append(entry)

    rows.sort(key=lambda r: -r["m_c_ap"])
    header = (
        f"{'product':<12} {'pos':>7} {'U-Cmax':>7} {'primary':>8} "
        f"{'calmax':>7} {'noisyOR':>8} {'stacker':>8} {'M-C':>7}"
    )
    print("\nAP comparison (cross-fitted over test weeks)")
    print(header)
    print("-" * len(header))

    def fmt(v):
        return "-" if v is None or np.isnan(v) else f"{v:.4f}"

    for r in rows:
        print(
            f"{r['product']:<12} {r['positives']:>7,} "
            f"{r['raw_max_ap']:>7.4f} {fmt(r['primary_ap']):>8} "
            f"{r['cal_max_ap']:>7.4f} {r['cal_noisy_or_ap']:>8.4f} "
            f"{r['stacker_ap']:>8.4f} {r['m_c_ap']:>7.4f}"
        )

    macro = {
        "u_c_max": float(np.mean([r["u_c_max_ap"] for r in rows])),
        "m_c": float(np.mean([r["m_c_ap"] for r in rows])),
    }
    for method in METHODS:
        macro[method] = float(np.mean([r[f"{method}_ap"] for r in rows]))
    print("\nmacro AP:")
    for key, value in macro.items():
        print(f"  {key:<14} {value:.4f}")

    # micro over all (row, product) pairs at 0.5
    y_all = np.stack([y_product(p) for p in product_tags], axis=1)
    micro = {}
    for method in METHODS:
        s_all = np.stack([oof[method][p] for p in product_tags], axis=1)
        micro[method] = micro_at(y_all, s_all, 0.5)
    micro["u_c"] = micro_at(
        y_all,
        np.stack([oof["raw_max"][p] for p in product_tags], axis=1),
        0.5,
    )
    print("\nmicro @ 0.5:")
    for key in ["u_c", "raw_max", "cal_max", "cal_noisy_or", "stacker"]:
        mm = micro[key]
        print(
            f"  {key:<14} P={mm['precision']:.4f} R={mm['recall']:.4f} "
            f"F1={mm['f1']:.4f}"
        )

    result = {
        "scores": str(args.scores),
        "rows": nrows,
        "weeks": unique_weeks,
        "folds": [sorted(a) for a, _ in folds],
        "min_calib_positives": args.min_calib_positives,
        "products": rows,
        "macro_ap": macro,
        "micro_at_0.5": micro,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
