#!/usr/bin/env python3
"""在 test split 上评测 296 类家族模型。

test 的 y_test.dat 不能直接用来评测：
* 它是 vectorize_fast 按 class_min 建的 362 类索引，和 296 类模型对不上；
* y_test = -1 同时表示"良性"和"类外家族"，无法区分。

所以这里和 prepare_family296.py 一样重新扫原始 *_test.jsonl，按名字重建
296 标签（不在 295 类内 -> unknown，不做采样，保持线上分布），并用
y_test.dat 做逐行对齐校验，防止文件顺序/版本不一致导致静默错位。

用法：
    python examples/eval_family296.py data/vec_family300 model/Family296.model \
        --data data --threads 8

可选：
    --sweep [t ...]          扫描 P(unknown) 阈值，打印误杀率/召回/top-1 权衡表
    --unknown-threshold T    固定阈值：P(unknown) >= T 才弃权，否则在 295 类里取 argmax
注意：阈值应在时间留出集（或 --valid-mode time 的验证集）上选，
test 上的扫描只用于诊断。
"""

import argparse
import importlib.util
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import lightgbm as lgb
import numpy as np


def _load_prepare():
    """复用 prepare 的 ROW_RE / UNKNOWN_INDEX，保证两边解析完全一致。"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prepare_family296.py")
    spec = importlib.util.spec_from_file_location("prepare_family296", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PREP = _load_prepare()
ROW_RE = PREP.ROW_RE


def effective_classes(counts: np.ndarray) -> float:
    """2 ** predicted entropy; include only classes with at least one count."""
    counts = counts[counts > 0].astype(np.float64)
    if counts.size == 0:
        return 0.0
    p = counts / counts.sum()
    return float(2.0 ** (-(p * np.log2(p)).sum()))


def scan_test_file(path):
    """返回 [(label, family), ...]；正则未命中记 label=-1。"""
    out = []
    with open(path, "rb") as fh:
        for line in fh:
            g = ROW_RE.search(line)
            if g is None:
                out.append((-1, ""))
                continue
            out.append((int(g.group(1)), g.group(3).decode() if g.group(3) else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vec_dir", help="含 X_test.dat / y_test.dat / vectorize_meta.json 的目录")
    ap.add_argument("model_path", help="train_family296.py 产出的 multiclass Booster")
    ap.add_argument("--data", default="data", help="原始 JSONL 目录（顶层 *_test.jsonl）")
    ap.add_argument("--class-map", default="config/family_296_class_map.json")
    ap.add_argument("--include", default="_test")
    ap.add_argument("--exclude", default="by_type")
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-support", type=int, default=20,
                    help="per-class 指标只统计 support >= 该值的类")
    ap.add_argument("--out", default=None, help="默认 <model>.test.json")
    ap.add_argument("--unknown-threshold", type=float, default=None,
                    help="P(unknown) 达到该值才弃权；默认 argmax（保持原行为）")
    ap.add_argument("--sweep", type=float, nargs="*", default=None,
                    help="扫描阈值并打印权衡表；不带值用 0.05..0.95，"
                         "也可写 --sweep 0.1 0.2 0.3")
    args = ap.parse_args()

    cmap = json.load(open(args.class_map))
    fam_index = {c["name"]: c["index"] for c in cmap["classes"] if c["name"] != "unknown"}
    idx_to_name = {c["index"]: c["name"] for c in cmap["classes"]}
    n_classes = int(cmap["n_classes"])
    unknown_index = next(
        (c["index"] for c in cmap["classes"] if c["name"] == "unknown"), PREP.UNKNOWN_INDEX
    )
    if unknown_index != PREP.UNKNOWN_INDEX:
        raise SystemExit(f"class map 的 unknown 索引 {unknown_index} != {PREP.UNKNOWN_INDEX}")
    if args.unknown_threshold is not None and not 0.0 <= args.unknown_threshold <= 1.0:
        raise SystemExit("--unknown-threshold 需在 [0, 1] 区间")
    fam_cols = np.array(
        [c for c in range(n_classes) if c != unknown_index], dtype=np.int64
    )
    thresholds = None
    if args.sweep is not None:
        thresholds = sorted(
            args.sweep or [round(float(x), 2) for x in np.arange(0.05, 1.0, 0.05)]
        )

    meta = json.load(open(os.path.join(args.vec_dir, "vectorize_meta.json")))
    label_map = meta.get("label_map") or {}
    if not label_map:
        raise SystemExit("vectorize_meta.json 没有 label_map（需 --label-type family）")
    dim = int(meta.get("dim") or 0)
    if dim <= 0:
        raise SystemExit("vectorize_meta.json 没有 dim")

    y_path = os.path.join(args.vec_dir, "y_test.dat")
    if not os.path.exists(y_path):
        raise SystemExit(
            '没有 y_test.dat：向量化时加上 --include "_test" 重跑（已有 X_ 文件需 --overwrite）'
        )
    X = np.memmap(os.path.join(args.vec_dir, "X_test.dat"), dtype=np.float32, mode="r")
    if X.size % dim:
        raise SystemExit(f"X_test.dat 大小 {X.size} 不是 dim({dim}) 的整数倍")
    X = X.reshape(X.size // dim, dim)
    vec_y = np.fromfile(y_path, dtype=np.int32)
    if len(vec_y) != X.shape[0]:
        raise SystemExit(f"y_test.dat {len(vec_y):,} 行 vs X_test.dat {X.shape[0]:,} 行")

    paths = [
        os.path.join(args.data, f) for f in sorted(os.listdir(args.data))
        if f.endswith(".jsonl") and args.include in f and args.exclude not in f
    ]
    if not paths:
        raise SystemExit(f"no _test jsonl matched in {args.data}")
    print(f"扫描 {len(paths)} 个 test 文件（{args.workers} workers）", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as ex:
        for i, chunk in enumerate(ex.map(scan_test_file, paths, chunksize=2), 1):
            rows.extend(chunk)
            if i % 20 == 0 or i == len(paths):
                print(f"  {i}/{len(paths)} files，{len(rows):,} rows", flush=True)
    if len(rows) != X.shape[0]:
        raise SystemExit(f"行数不一致：jsonl {len(rows):,} vs X_test.dat {X.shape[0]:,}")

    # 逐行对齐校验：vectorize 的 y 完全由 family 决定，所以每一行都应该满足
    # vec_y[i] == label_map.get(family)（family 不在 map 里则为 -1）。
    mismatch = 0
    examples = []
    for i, (_lab, fam) in enumerate(rows):
        expected = label_map.get(fam, -1) if fam else -1
        if int(vec_y[i]) != expected:
            mismatch += 1
            if len(examples) < 5:
                examples.append((i, fam, int(vec_y[i]), expected))
    if mismatch:
        raise SystemExit(
            f"y_test 对齐失败：{mismatch:,} 行不一致，例如 {examples}；"
            "确认 vectorize 和 --data 用的是同一批 test 文件"
        )

    y_eval = np.full(len(rows), -1, dtype=np.int32)
    st = {"family": 0, "unknown_nofam": 0, "unknown_out": 0, "benign": 0, "unparsed": 0}
    for i, (lab, fam) in enumerate(rows):
        if lab != 1:
            st["benign" if lab == 0 else "unparsed"] += 1
            continue
        if fam and fam in fam_index:
            y_eval[i] = fam_index[fam]
            st["family"] += 1
        elif not fam:
            y_eval[i] = unknown_index
            st["unknown_nofam"] += 1
        else:
            y_eval[i] = unknown_index
            st["unknown_out"] += 1

    eval_idx = np.flatnonzero(y_eval >= 0)
    if len(eval_idx) == 0:
        raise SystemExit("test 里没有可评测的恶意行")
    n_unk = st["unknown_nofam"] + st["unknown_out"]
    print(f"test 总行 {len(rows):,}；良性排除 {st['benign']:,}"
          + (f"；解析失败 {st['unparsed']:,}" if st["unparsed"] else ""))
    print(f"  可评测 {len(eval_idx):,}：家族 {st['family']:,} / unknown {n_unk:,} "
          f"({n_unk / len(eval_idx):.1%})")

    booster = lgb.Booster(model_file=args.model_path)
    if booster.num_model_per_iteration() != n_classes:
        raise SystemExit(
            f"模型每轮输出 {booster.num_model_per_iteration()} 个类，"
            f"class map 是 {n_classes} 类"
        )

    C = n_classes
    conf = np.zeros((C, C), dtype=np.int64)
    family_total = family_top1 = family_top5 = 0
    unk_total = unk_hit = false_unk = 0
    sweep_acc = (
        {t: {"fam_correct": 0, "false_unk": 0, "unk_hit": 0, "pred_unk": 0, "correct": 0}
         for t in thresholds}
        if thresholds else {}
    )
    t0 = time.time()
    bs = max(1, args.batch_size)
    for start in range(0, len(eval_idx), bs):
        idx = eval_idx[start:start + bs]
        proba = booster.predict(np.asarray(X[idx]), num_threads=args.threads)
        if proba.ndim != 2 or proba.shape[1] != C:
            raise SystemExit(f"模型输出 {proba.shape}，与类数 {C} 不符")
        yt = y_eval[idx].astype(np.int64)
        need_fam = args.unknown_threshold is not None or thresholds is not None
        if need_fam:
            fam_proba = proba[:, fam_cols]
            fam_arg = fam_cols[np.argmax(fam_proba, axis=1)]
        if args.unknown_threshold is not None:
            pred = np.where(
                proba[:, unknown_index] >= args.unknown_threshold,
                unknown_index, fam_arg,
            ).astype(np.int64)
        else:
            pred = proba.argmax(1).astype(np.int64)
        conf += np.bincount(yt * C + pred, minlength=C * C).reshape(C, C)
        famm = yt != unknown_index
        family_total += int(famm.sum())
        family_top1 += int((pred[famm] == yt[famm]).sum())
        if args.unknown_threshold is not None:
            # 阈值模式下 top-5 只在 295 个家族里算（弃权单独处理）
            top5 = fam_cols[np.argpartition(fam_proba, -5, axis=1)[:, -5:]]
        else:
            top5 = np.argpartition(proba, -5, axis=1)[:, -5:]
        family_top5 += int((top5[famm] == yt[famm, None]).any(1).sum())
        unkm = yt == unknown_index
        unk_total += int(unkm.sum())
        unk_hit += int((pred[unkm] == unknown_index).sum())
        false_unk += int((pred[famm] == unknown_index).sum())
        if thresholds:
            p_unk = proba[:, unknown_index]
            for t in thresholds:
                pt = np.where(p_unk >= t, unknown_index, fam_arg)
                a = sweep_acc[t]
                a["fam_correct"] += int((pt[famm] == yt[famm]).sum())
                a["false_unk"] += int((pt[famm] == unknown_index).sum())
                a["unk_hit"] += int((pt[unkm] == unknown_index).sum())
                a["pred_unk"] += int((pt == unknown_index).sum())
                a["correct"] += int((pt == yt).sum())
        done = min(start + bs, len(eval_idx))
        elapsed = max(time.time() - t0, 1e-9)
        eta = (len(eval_idx) - done) / (done / elapsed)
        print(f"  predict {done:,}/{len(eval_idx):,}  "
              f"{done / elapsed:,.0f} rows/s  ETA {int(eta)}s", flush=True)

    support = conf.sum(1)
    pred_count = conf.sum(0)
    tp = np.diag(conf)
    prec = np.divide(tp, pred_count, out=np.zeros(C), where=pred_count > 0)
    rec = np.divide(tp, support, out=np.zeros(C), where=support > 0)
    evaluated = int(conf.sum())

    fam_mask = np.arange(C) != unknown_index
    eff_all = effective_classes(pred_count)
    eff_family_pred = effective_classes(pred_count[fam_mask])
    eff_family_truth = effective_classes(support[fam_mask])
    fam_pred_total = int(pred_count[fam_mask].sum())
    max_family_share = (
        float(pred_count[fam_mask].max() / fam_pred_total) if fam_pred_total else 0.0
    )

    fam_classes = [c for c in range(C) if c != unknown_index and support[c] >= args.min_support]
    pc = np.array([prec[c] for c in fam_classes]) if fam_classes else np.array([])
    rc = np.array([rec[c] for c in fam_classes]) if fam_classes else np.array([])

    top1 = family_top1 / family_total if family_total else None
    top5 = family_top5 / family_total if family_total else None
    unk_recall = unk_hit / unk_total if unk_total else None
    unk_precision = float(prec[unknown_index])
    false_rate = false_unk / family_total if family_total else None
    unk_pred_share = float(pred_count[unknown_index] / evaluated)
    committed = family_total - false_unk
    cond_top1 = family_top1 / committed if committed else None

    mode = (f"unknown 阈值 t={args.unknown_threshold:.2f}，否则家族 argmax"
            if args.unknown_threshold is not None else "argmax")
    print()
    print(f"判定方式：{mode}")
    print(f"家族行：top-1 {top1:.1%}（目标 >=55%）/ top-5 {top5:.1%}")
    if cond_top1 is not None:
        print(f"非弃权家族准确率：{cond_top1:.1%}（报家族的 {committed:,} 行中）")
    print(f"open-set：unknown 召回 {unk_recall:.1%}（辅助指标）/ "
          f"unknown 精确率 {unk_precision:.1%} / "
          f"误杀率 {false_rate:.1%}（目标 <=10%）/ "
          f"预测 unknown 占比 {unk_pred_share:.1%}")
    print(f"整体准确率（家族+unknown）：{tp.sum() / evaluated:.1%}")
    print(
        f"有效类数：整体 {eff_all:.1f}（含 unknown）/ "
        f"家族预测 {eff_family_pred:.1f} / 家族真实 {eff_family_truth:.1f}；"
        f"家族预测最大单类占比 {max_family_share:.1%}"
    )
    if fam_classes:
        print(f"per-class（support>={args.min_support} 的 {len(fam_classes)} 个类）："
              f"prec 中位 {np.median(pc):.3f} / rec 中位 {np.median(rc):.3f} / "
              f"macro prec {pc.mean():.3f} / macro rec {rc.mean():.3f} / "
              f"prec>=0.6 占 {(pc >= 0.6).mean():.1%}")

    sweep_rows = []
    if thresholds:
        print()
        print("阈值扫描（P(unknown) >= t 才弃权；否则在 295 类里取 argmax）")
        print("   t   unknown占比  unknown精确  unknown召回   误杀率  非弃权准确率  家族top1  整体准确率")
        for t in thresholds:
            a = sweep_acc[t]
            pu = a["pred_unk"]
            share = pu / evaluated
            up = a["unk_hit"] / pu if pu else 0.0
            ur = a["unk_hit"] / unk_total if unk_total else 0.0
            fr = a["false_unk"] / family_total if family_total else 0.0
            cm = family_total - a["false_unk"]
            cond = a["fam_correct"] / cm if cm else 0.0
            t1 = a["fam_correct"] / family_total if family_total else 0.0
            overall = a["correct"] / evaluated
            sweep_rows.append({
                "threshold": float(t),
                "unknown_pred_share": float(share),
                "unknown_precision": float(up),
                "unknown_recall": float(ur),
                "false_unknown_rate": float(fr),
                "family_top1_committed": float(cond),
                "family_top1": float(t1),
                "overall_accuracy": float(overall),
            })
            print(f"  {t:.2f}  {share:10.1%}  {up:10.1%}  {ur:10.1%}  {fr:8.1%}  "
                  f"{cond:11.1%}  {t1:8.1%}  {overall:9.1%}")

    wrong = conf.copy()
    np.fill_diagonal(wrong, 0)
    top_pairs = np.argsort(wrong.ravel())[::-1][:20]
    confusions = []
    for flat in top_pairs:
        t, p = divmod(int(flat), C)
        if wrong[t, p] <= 0:
            continue
        confusions.append({
            "true": idx_to_name.get(t, str(t)),
            "pred": idx_to_name.get(p, str(p)),
            "count": int(wrong[t, p]),
        })
    if confusions:
        print("Top 混淆：")
        for c in confusions[:10]:
            print(f"  {c['true']} -> {c['pred']}: {c['count']:,}")

    per_class = [
        {"index": c, "name": idx_to_name.get(c, str(c)),
         "support": int(support[c]),
         "precision": float(prec[c]), "recall": float(rec[c])}
        for c in range(C) if support[c] > 0
    ]
    report = {
        "model": os.path.abspath(args.model_path),
        "vec_dir": os.path.abspath(args.vec_dir),
        "data": os.path.abspath(args.data),
        "rows": len(rows),
        "skipped": st,
        "evaluated": evaluated,
        "family_top1": top1,
        "family_top5": top5,
        "family_top1_committed": cond_top1,
        "unknown_threshold": args.unknown_threshold,
        "unknown_recall": unk_recall,
        "unknown_precision": unk_precision,
        "false_unknown_rate": false_rate,
        "unknown_pred_share": unk_pred_share,
        "overall_accuracy": float(tp.sum() / evaluated),
        "effective_classes": eff_all,
        "effective_family_classes": eff_family_pred,
        "effective_truth_family_classes": eff_family_truth,
        "max_family_class_share": max_family_share,
        "family_classes_evaluated": len(fam_classes),
        "min_support": args.min_support,
        "per_class": per_class,
        "top_confusions": confusions,
        "threshold_sweep": sweep_rows,
    }
    out = args.out or os.path.splitext(args.model_path)[0] + ".test.json"
    json.dump(report, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"报告已保存 {out}")


if __name__ == "__main__":
    main()
