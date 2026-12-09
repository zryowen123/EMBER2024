#!/usr/bin/env python3
"""把 vectorize_fast 的 362 类标签重映射成 296 类（295 家族 + unknown），并落盘逐行元数据。

不修改任何现有脚本。输出文件：
    y_train_296.dat      int32  0..294 家族 / 295 unknown / -1 不参与训练
    truth_group.dat      int8   0=应报家族, 1=应报 unknown（评测用，与 y 不同）
    conf_train.dat       float32
    week_train.dat       int16
    label_map_296.json   类名映射 + 采样统计

unknown 采样规则（见 reports/family296_training_plan.md）：
* 良性（label=0）：一律排除，y=-1 / grp=-1，不参与训练与评测
* 无 family 的恶意行：全用
* 有 family 但不在 295 类内：单类 <= --out-cap 行全用；超过的每类用固定 seed 随机抽 --out-cap 行
  （默认 1,000，避免 wacatac/sinowal/jiagu 这类大类主导 unknown）

用法：
    python examples/prepare_family296.py --vec-dir data/vec_family300 --out data/fam296
"""

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

FNAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_\d{4}-\d{2}-\d{2}_[A-Za-z0-9_]+_train")
ROW_RE = re.compile(
    rb'"label": (-?\d+), "file_type": "([^"]*)", "family": (?:null|"([^"]*)"),'
    rb' "family_confidence": (null|[^,}\s]+)'
)

UNKNOWN_INDEX = 295


def scan_file(path):
    """逐行返回 (week, label, family, conf)。

    label 必须取出来：良性样本恰好是 label=0, family=null，若只看 family
    会把全部良性行当成 unknown。正则未命中的行 label 记为 -1。
    """
    week = FNAME_RE.match(os.path.basename(path)).group(1)
    out = []
    with open(path, "rb") as fh:
        for line in fh:
            g = ROW_RE.search(line)
            if g is None:
                out.append((week, -1, "", 0.0))
                continue
            label = int(g.group(1))
            fam = g.group(3).decode() if g.group(3) else ""
            conf = g.group(4)
            out.append((week, label, fam, float(conf) if conf != b"null" else 0.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--vec-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--class-map", default="config/family_296_class_map.json")
    ap.add_argument("--include", default="_train")
    ap.add_argument("--exclude", default="by_type")
    ap.add_argument("--out-cap", type=int, default=1000,
                    help="类外家族单类最多保留行数；超过则固定 seed 随机抽样")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.vec_dir, "vectorize_meta.json")))
    label_map = meta.get("label_map") or {}
    if not label_map:
        raise SystemExit("vectorize_meta.json 没有 label_map（需 --label-type family）")

    cmap = json.load(open(args.class_map))
    fam_index = {c["name"]: c["index"] for c in cmap["classes"] if c["name"] != "unknown"}
    n_cls = cmap["n_classes"]

    y_old = np.memmap(os.path.join(args.vec_dir, "y_train.dat"), dtype=np.int32, mode="r")
    nrows = len(y_old)

    paths = [
        os.path.join(args.data, f) for f in sorted(os.listdir(args.data))
        if f.endswith(".jsonl") and args.include in f and args.exclude not in f
    ]
    rows = []
    print(f"扫描 {len(paths)} 个训练文件（{args.workers} workers）", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as ex:
        for i, chunk in enumerate(ex.map(scan_file, paths, chunksize=2), 1):
            rows.extend(chunk)
            if i % 20 == 0 or i == len(paths):
                print(f"  {i}/{len(paths)} files，{len(rows):,} rows", flush=True)
    if len(rows) != nrows:
        raise SystemExit(f"行数不一致：jsonl {len(rows):,} vs y_train.dat {nrows:,}")

    weeks = sorted({r[0] for r in rows})
    wid = {w: i for i, w in enumerate(weeks)}

    # 类外家族按 "单类最多 --out-cap 行" 采样：超过上限的家族随机抽 cap 行（固定
    # seed），避免 wacatac/sinowal/jiagu 这类大类主导 unknown，也避免按文件顺序
    # 取前 N 行带来的周/文件类型偏差。按家族名排序遍历，保证结果可复现。
    out_fam_idx = {}
    for i, (_w, lab, fam, _c) in enumerate(rows):
        if lab == 1 and fam and fam not in fam_index:
            out_fam_idx.setdefault(fam, []).append(i)
    keep = np.zeros(nrows, dtype=bool)
    rng = np.random.default_rng(args.seed)
    n_capped = 0
    for fam in sorted(out_fam_idx):
        idxs = out_fam_idx[fam]
        if len(idxs) <= args.out_cap:
            keep[idxs] = True
        else:
            n_capped += 1
            keep[rng.choice(idxs, size=args.out_cap, replace=False)] = True

    y = np.full(nrows, -1, dtype=np.int32)
    grp = np.full(nrows, -1, dtype=np.int8)      # 0=家族, 1=应 unknown, -1=不参与
    conf = np.zeros(nrows, dtype=np.float32)
    wk = np.zeros(nrows, dtype=np.int16)
    st = {"family": 0, "unknown_nofam": 0, "unknown_out": 0, "unknown_cut": 0,
          "out_fam_total": len(out_fam_idx), "out_fam_capped": n_capped,
          "benign": 0, "unparsed": 0}
    for i, (w, lab, fam, c) in enumerate(rows):
        conf[i] = c
        wk[i] = wid[w]
        if lab != 1:
            # 良性（label=0）与解析失败行不参与训练，也不参与评测：
            # 家族模型只服务上游已判恶意的样本。
            st["benign" if lab == 0 else "unparsed"] += 1
            continue
        if fam and fam in fam_index:
            y[i] = fam_index[fam]
            grp[i] = 0
            st["family"] += 1
        elif not fam:
            y[i] = UNKNOWN_INDEX
            grp[i] = 1
            st["unknown_nofam"] += 1
        else:                                     # 有 family 但不在 295 类内
            if keep[i]:
                y[i] = UNKNOWN_INDEX
                grp[i] = 1
                st["unknown_out"] += 1
            else:
                st["unknown_cut"] += 1             # 超过 out-cap，保持 -1

    os.makedirs(args.out, exist_ok=True)
    # np.save 会自动给非 .npy 路径追加 .npy（写成 *.dat.npy），而训练脚本按
    # .dat 读取；这里用 tofile 写裸二进制，dtype 与上面的数组一致。
    y.tofile(os.path.join(args.out, "y_train_296.dat"))
    grp.tofile(os.path.join(args.out, "truth_group.dat"))
    conf.tofile(os.path.join(args.out, "conf_train.dat"))
    wk.tofile(os.path.join(args.out, "week_train.dat"))
    json.dump({"n_classes": n_cls, "unknown_index": UNKNOWN_INDEX,
               "label_map": {c["name"]: c["index"] for c in cmap["classes"]},
               "weeks": weeks, "n_rows": nrows, "stats": st,
               "out_cap": args.out_cap, "seed": args.seed},
              open(os.path.join(args.out, "label_map_296.json"), "w"), indent=1, ensure_ascii=False)

    n_unk = st["unknown_nofam"] + st["unknown_out"]
    n_use = st["family"] + n_unk
    print(f"总行 {nrows:,}")
    print(f"  良性排除  {st['benign']:9,}  (label=0，不进家族模型)")
    if st["unparsed"]:
        print(f"  解析失败  {st['unparsed']:9,}  (正则未命中，已排除)")
    print(f"  家族     {st['family']:9,}  ({st['family'] / n_use:.1%} of used)")
    print(f"  unknown  {n_unk:9,}  ({n_unk / n_use:.1%} of used)  其中无 family {st['unknown_nofam']:,} / 类外保留 {st['unknown_out']:,}")
    if st["unknown_cut"]:
        print(f"  类外截断 {st['unknown_cut']:9,}  "
              f"({st['out_fam_capped']}/{st['out_fam_total']} 个家族 > {args.out_cap} 行，每类随机取 {args.out_cap})")
    print(f"  参与训练 {n_use:9,}")
    print(f"输出 {args.out}：y_train_296.dat / truth_group.dat / conf_train.dat / week_train.dat / label_map_296.json")


if __name__ == "__main__":
    main()
