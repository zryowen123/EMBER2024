#!/usr/bin/env python3
"""训练 295 类家族模型（自包含，不依赖 examples/train_lgbm_memmap.py）。

与现有训练脚本的差别（这是刻意做成独立脚本的原因）：
* 验证集按**周**切分（最后 N 周），不用随机 10%——同期样本近似副本，随机切分会过早早停。
* 支持逐行样本权重（family_confidence 派生）与逐行周索引。
* 训练后立刻算三个健康度指标：有效类数、最大单类占比、验证集 per-class precision。
  上一个 2538 类模型就毁在前两个指标上（单类占 33%，有效类数只有 86），而 top-1 看不出来。

前置：先跑 prepare_family296.py 生成 y_train_296.dat / conf_train.dat / week_train.dat。

用法：
    python examples/train_family296.py data/vec_family300 data/fam296 model/Family296.model
"""

import argparse
import json
import os
import resource
import sys
import time

import lightgbm as lgb
import numpy as np

CATEGORICAL_FEATURES = [2, 3, 4, 5, 6, 701, 702]


class RowSequence(lgb.Sequence):
    """按索引批量取 memmap 行交给 LightGBM，避免整块载入。"""

    def __init__(self, X, rows=None, batch_size=4096):
        self.X, self.rows, self.batch_size = X, rows, int(batch_size)

    def __len__(self):
        return self.X.shape[0] if self.rows is None else len(self.rows)

    def __getitem__(self, idx):
        if self.rows is None:
            data = self.X[idx]
        elif isinstance(idx, (int, np.integer)):
            data = self.X[self.rows[idx]]
        elif isinstance(idx, slice):
            data = self.X[self.rows[idx]]
        else:
            data = self.X[self.rows[np.asarray(idx)]]
        return np.asarray(data, dtype=np.float64)


def peak_rss_gb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if sys.platform == "darwin" else rss * 1024 / 1e9


def health_check(booster, X, rows, y, grp, n_classes, unknown_index, sample=20000, seed=0):
    """有效类数 / 单类占比 / 家族行 top-1 / per-class precision（抽样，避免全量预测太慢）。"""
    rng = np.random.default_rng(seed)
    sel = rng.choice(rows, size=min(sample, len(rows)), replace=False)
    proba = booster.predict(np.asarray(X[np.sort(sel)]), num_threads=8)
    pred = proba.argmax(1)
    cnt = np.bincount(pred, minlength=n_classes)
    share = cnt / cnt.sum()
    ent = -(share[share > 0] * np.log2(share[share > 0])).sum()
    # per-class precision（不含 unknown）
    order = np.sort(sel)
    yt, gt = y[order], grp[order]
    prec = {}
    for c in np.unique(yt):
        if c == unknown_index:
            continue
        m = pred[yt == c]
        if len(m) < 20:
            continue
        prec[int(c)] = (float((m == c).mean()), int(len(m)))
    # open-set 三项 + 家族行 top-1/top-5（预测成 unknown 也算错）
    is_unk_pred = pred == unknown_index
    should_unk = gt == 1
    should_fam = gt == 0
    if should_fam.any():
        top5_idx = np.argpartition(proba, -5, axis=1)[:, -5:]
        family_top1 = float((pred[should_fam] == yt[should_fam]).mean())
        family_top5 = float(
            (top5_idx[should_fam] == yt[should_fam, None]).any(1).mean()
        )
    else:
        family_top1 = family_top5 = None
    # 单类占比（不含 unknown）：unknown 自身占比会淹没家族类坍缩的指标
    fam_cnt = cnt.astype(np.float64).copy()
    fam_cnt[unknown_index] = 0.0
    fam_total = fam_cnt.sum()
    return {
        "effective_classes": float(2 ** ent),
        "max_single_class_share": float(share.max()),
        "max_family_class_share": float(fam_cnt.max() / fam_total) if fam_total else 0.0,
        "n_classes_predicted": int((cnt > 0).sum()),
        "family_top1": family_top1,
        "family_top5": family_top5,
        "unknown_pred_share": float(is_unk_pred.mean()),
        "unknown_recall": float(is_unk_pred[should_unk].mean()) if should_unk.any() else None,
        "false_unknown_rate": float(is_unk_pred[should_fam].mean()) if should_fam.any() else None,
        "per_class_precision": prec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vec_dir", help="含 X_train.dat 的目录")
    ap.add_argument("prep_dir", help="prepare_family296.py 的输出目录")
    ap.add_argument("model_path")
    ap.add_argument("--config-file", default="examples/lgbm_config_family296.json")
    ap.add_argument("--valid-frac", type=float, default=0.1,
                    help="验证集比例；默认 0.1 + stratify(随机)，与官方 thrember.train_model 一致")
    ap.add_argument("--valid-mode", choices=["random", "time"], default="random",
                    help="random=官方口径（默认）；time=按周切分，仅作诊断对比")
    ap.add_argument("--weight", choices=["none", "conf"], default="none",
                    help="样本权重；默认 none（与官方一致），conf -> clip(0.3+0.7*conf, 0.3, 1.0)")
    ap.add_argument("--unknown-weight", type=float, default=1.0,
                    help="unknown 行的额外权重（0<x<1 降低它对损失的影响，保护 295 类精度）")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--bin-sample-count", type=int, default=200000)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--health-sample", type=int, default=20000)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true", help="只读索引、打印切分，不训练")
    args = ap.parse_args()

    import thrember
    dim = thrember.PEFeatureExtractor().dim

    X = np.memmap(os.path.join(args.vec_dir, "X_train.dat"), dtype=np.float32, mode="r")
    if X.size % dim:
        raise SystemExit(f"X_train.dat 大小 {X.size} 不是 dim({dim}) 的整数倍")
    X = X.reshape(X.size // dim, dim)

    y = np.fromfile(os.path.join(args.prep_dir, "y_train_296.dat"), dtype=np.int32)
    conf = np.fromfile(os.path.join(args.prep_dir, "conf_train.dat"), dtype=np.float32)
    week = np.fromfile(os.path.join(args.prep_dir, "week_train.dat"), dtype=np.int16)
    meta = json.load(open(os.path.join(args.prep_dir, "label_map_296.json")))
    n_classes = meta["n_classes"]
    unknown_index = meta["unknown_index"]
    n_weeks = len(meta["weeks"])
    if not (len(y) == len(conf) == len(week) == X.shape[0]):
        raise SystemExit(f"长度不一致：X {X.shape[0]:,} / y {len(y):,} / conf {len(conf):,} / week {len(week):,}")

    labeled = np.flatnonzero(y >= 0)
    if args.valid_mode == "time":
        cut = n_weeks - max(1, round(n_weeks * args.valid_frac))
        tr = labeled[week[labeled] < cut]
        va = labeled[week[labeled] >= cut]
        desc = f"按周切分（前 {cut} 周训练 / 后 {n_weeks - cut} 周验证）"
    else:
        from sklearn.model_selection import train_test_split
        pos = np.arange(len(labeled))
        tr_pos, va_pos = train_test_split(
            pos, test_size=args.valid_frac, stratify=y[labeled], random_state=0
        )
        tr = labeled[np.sort(tr_pos)]
        va = labeled[np.sort(va_pos)]
        desc = f"随机分层 {args.valid_frac:.0%}（random_state=0，与官方一致）"
    if len(va) == 0 or len(tr) == 0:
        raise SystemExit("切分后训练集或验证集为空")

    w_all = None
    if args.weight == "conf" or args.unknown_weight != 1.0:
        w_all = np.ones(len(y), dtype=np.float32)
        if args.weight == "conf":
            w_all *= np.clip(0.3 + 0.7 * conf, 0.3, 1.0).astype(np.float32)
        if args.unknown_weight != 1.0:
            w_all[y == unknown_index] *= args.unknown_weight
        # 归一化到均值 1，保证有效学习率不变
        w_all *= len(w_all) / w_all.sum()

    print(f"特征 {dim} / 类数 {n_classes} / 总行 {X.shape[0]:,}")
    print(f"有标签 {len(labeled):,}；训练 {len(tr):,} / 验证 {len(va):,} —— {desc}")
    cnt_tr = np.bincount(y[tr], minlength=n_classes)
    print(f"训练集非空类 {int((cnt_tr > 0).sum())} / 最小类 {cnt_tr[cnt_tr > 0].min()} / 中位类 {int(np.median(cnt_tr[cnt_tr > 0]))}")
    print(f"验证集覆盖周数 {len(np.unique(week[va]))} / {n_weeks}；权重={args.weight}，unknown 权重={args.unknown_weight}")
    if w_all is not None:
        fam_w = w_all[y[tr] != unknown_index].sum(); unk_w = w_all[y[tr] == unknown_index].sum()
        print(f"加权后 unknown 占训练权重 {unk_w / (fam_w + unk_w):.1%}（行占比 {(y[tr] == unknown_index).mean():.1%}）")
    if args.dry_run:
        print("dry-run：不训练")
        return

    t0 = time.time()
    tr_set = lgb.Dataset(
        RowSequence(X, tr, args.batch_size), label=y[tr],
        weight=(None if w_all is None else w_all[tr]),
        categorical_feature=CATEGORICAL_FEATURES,
        params={"bin_construct_sample_cnt": args.bin_sample_count},
        free_raw_data=True,
    )
    va_set = lgb.Dataset(
        RowSequence(X, va, args.batch_size), label=y[va], reference=tr_set,
        categorical_feature=CATEGORICAL_FEATURES,
        params={"bin_construct_sample_cnt": args.bin_sample_count},
    )

    params = json.load(open(args.config_file))
    params.update({"objective": "multiclass", "num_class": n_classes, "metric": "multi_logloss",
                   "num_threads": args.threads, "verbosity": -1})
    print(f"建 Dataset 完成 {time.time() - t0:.0f}s，开始训练")

    def cb(env):
        done = env.iteration - env.begin_iteration + 1
        total = env.end_iteration - env.begin_iteration
        if done % args.log_every and done != total:
            return
        parts = [f"[{done}/{total}] {time.time() - t0:.0f}s"]
        for _, name, val, _ in env.evaluation_result_list or []:
            parts.append(f"{name}={val:.5f}")
        print("  ".join(parts), flush=True)

    booster = lgb.train(params, tr_set, valid_sets=[va_set], callbacks=[cb])
    booster.save_model(args.model_path)
    print(f"模型已保存 {args.model_path}（{booster.num_trees():,} 棵树，峰值内存 {peak_rss_gb():.1f} GB）")

    grp = np.fromfile(os.path.join(args.prep_dir, "truth_group.dat"), dtype=np.int8)
    h = health_check(booster, X, va, y, grp, n_classes, unknown_index, sample=args.health_sample)
    print(f"健康度：有效类数 {h['effective_classes']:.1f}（目标 >=200）/ "
          f"最大单类占比 {h['max_single_class_share']:.1%}"
          f"（家族类 {h['max_family_class_share']:.1%}）/ "
          f"被预测到 {h['n_classes_predicted']} 个类")
    if h["family_top1"] is not None:
        print(f"家族行：top-1 {h['family_top1']:.1%}（目标 >=55%）/ "
              f"top-5 {h['family_top5']:.1%}")
    if h["unknown_recall"] is not None:
        print(f"open-set：预测 unknown 占比 {h['unknown_pred_share']:.1%}（目标 38-50%）/ "
              f"unknown 召回 {h['unknown_recall']:.1%}（目标 >=70%）/ "
              f"误杀率 {h['false_unknown_rate']:.1%}（目标 <=10%）")
    prec = h["per_class_precision"]
    if prec:
        vals = np.array([v for v, _ in prec.values()])
        print(f"per-class precision（n>=20 的类 {len(prec)} 个）：中位 {np.median(vals):.3f}，"
              f"最低 {vals.min():.3f}，>=0.6 的占 {(vals >= 0.6).mean():.1%}")
    json.dump(h, open(os.path.splitext(args.model_path)[0] + ".health.json", "w"), indent=1)


if __name__ == "__main__":
    main()
