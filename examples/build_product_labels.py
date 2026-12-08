#!/usr/bin/env python3
"""Build product-type (merged) or mapped-tag (unmerged) label matrices.

The behavior vectorizer writes ``y_{train,test}.dat`` with one column per
behavior tag (currently 93).  The product experiments need different label
matrices, but they must not re-vectorize ``X``:

* ``merged``   -> 16 columns, one per product type, label = OR of member tags
* ``unmerged`` -> 39 columns, the precisely mapped behavior tags

This script reads the existing ``X_*.dat`` / ``y_*.dat`` memmaps, writes the
new label matrix, and creates a small training directory with symlinks to the
source ``X`` files, ``vectorize_meta.json`` and a tag table.  ``train_behavior.py``
and ``eval_behavior.py`` can then be pointed at that directory unchanged.

Examples
--------
::

    # Build 16-column merged labels under /data/vec_product/merged/
    python examples/build_product_labels.py /data/vec /data/vec_product \\
        --mode merged --overwrite

    # Build both merged and unmerged label sets
    python examples/build_product_labels.py /data/vec /data/vec_product \\
        --mode both --overwrite

    # Train the merged M-C model
    python examples/train_behavior.py /data/vec_product/merged \\
        model/behavior_product_merged.model

Output layout (``--mode both``)::

    OUT/merged/    X_train.dat -> source, X_test.dat -> source,
                   y_train.dat (16 cols), y_test.dat (16 cols),
                   vectorize_meta.json, product_tags.json, label_stats.json
    OUT/unmerged/  same, with 39 label columns

A single mode writes directly to ``OUT``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON: {exc}") from exc


def load_source(data_dir: Path) -> tuple[dict, dict[str, int], int]:
    meta_path = data_dir / "vectorize_meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"missing {meta_path}; this must be a vectorizer output directory")
    meta = load_json(meta_path)
    raw = meta.get("label_map")
    if not isinstance(raw, dict) or not raw:
        raise SystemExit(
            f"{meta_path} has no label_map; re-vectorize with "
            "examples/vectorize_fast.py --label-type behavior"
        )
    label_map = {str(tag): int(index) for tag, index in raw.items()}
    if sorted(label_map.values()) != list(range(len(label_map))):
        raise SystemExit(f"{meta_path}: label_map indices must be contiguous 0..K-1")
    dim = int(meta.get("dim", 2568))
    return meta, label_map, dim


def open_split(data_dir: Path, split: str, dim: int, nclasses: int):
    x_path = data_dir / f"X_{split}.dat"
    y_path = data_dir / f"y_{split}.dat"
    if not y_path.is_file():
        return None
    if not x_path.is_file():
        raise SystemExit(f"missing {x_path} (needed to infer the row count)")
    X = np.memmap(x_path, dtype=np.float32, mode="r")
    if X.size % dim:
        raise SystemExit(f"{x_path} size {X.size} is not a multiple of dim {dim}")
    nrows = X.size // dim
    y = np.memmap(y_path, dtype=np.int32, mode="r")
    if nrows == 0 or y.size % nrows:
        raise SystemExit(
            f"{y_path} has {y.size} values but {x_path} has {nrows} rows; "
            "expected an (N x K) label matrix"
        )
    k = y.size // nrows
    if k != nclasses:
        raise SystemExit(
            f"{y_path} has {k} columns but vectorize_meta.json lists "
            f"{nclasses} tags"
        )
    return X, y.reshape(nrows, k), nrows


def build_columns(
    mode: str,
    mapping: dict,
    source_label_map: dict[str, int],
) -> tuple[list[str], list[list[int]], list[list[str]]]:
    """Return (output names, source column indices per output, member tag names)."""
    product_types = mapping["product_types"]
    tag_product = mapping["tag_product"]

    if mode == "merged":
        names: list[str] = []
        columns: list[list[int]] = []
        members: list[list[str]] = []
        for product, info in product_types.items():
            tags = list(info["tags"])
            missing = [tag for tag in tags if tag not in source_label_map]
            if missing:
                raise SystemExit(
                    f"product {product!r}: source label_map is missing tag(s): "
                    + ", ".join(missing)
                )
            names.append(product)
            columns.append([source_label_map[tag] for tag in tags])
            members.append(tags)
        return names, columns, members

    if mode == "unmerged":
        names = list(tag_product)
        columns = []
        members = []
        missing = [tag for tag in names if tag not in source_label_map]
        if missing:
            raise SystemExit(
                "source label_map is missing mapped tag(s): " + ", ".join(missing)
            )
        for tag in names:
            columns.append([source_label_map[tag]])
            members.append([tag])
        return names, columns, members

    raise SystemExit(f"unknown mode: {mode}")


def write_matrix(
    out_path: Path,
    source_y: np.memmap,
    nrows: int,
    columns: list[list[int]],
) -> tuple[np.ndarray, int]:
    """Write the OR of each column group; return per-output positive counts."""
    if out_path.exists():
        out_path.unlink()
    out = np.memmap(out_path, dtype=np.int32, mode="w+", shape=(nrows, len(columns)))
    positives = np.zeros(len(columns), dtype=np.int64)
    any_positive = np.zeros(nrows, dtype=bool)
    for j, group in enumerate(columns):
        acc = np.zeros(nrows, dtype=bool)
        for index in group:
            acc |= np.asarray(source_y[:, index]) > 0
        out[:, j] = acc.astype(np.int32)
        positives[j] = int(acc.sum())
        any_positive |= acc
    out.flush()
    del out
    return positives, int(any_positive.sum())


def link_or_copy(source: Path, target: Path, overwrite: bool) -> None:
    if target.exists() or target.is_symlink():
        if not overwrite:
            raise SystemExit(f"{target} exists; pass --overwrite to replace it")
        target.unlink()
    target.symlink_to(source.resolve())


def write_meta(
    target: Path,
    mode: str,
    names: list[str],
    dim: int,
    source_meta: dict,
    source_dir: Path,
    mapping_path: Path,
    split_rows: dict[str, int],
) -> None:
    label_map = {name: index for index, name in enumerate(names)}
    meta = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dim": dim,
        "label_type": "behavior",
        "label_semantics": "product_type" if mode == "merged" else "mapped_behavior_tag",
        "class_min": source_meta.get("class_min"),
        "splits": {
            split: {"rows": rows, "errors": 0}
            for split, rows in split_rows.items()
        },
        "label_map": label_map,
        "source_data_dir": str(source_dir.resolve()),
        "mapping_config": str(mapping_path.resolve()),
        "mode": mode,
    }
    (target / "vectorize_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tag_table = {
        "version": 1,
        "labels": {"behavior": names},
        "tag_to_index": label_map,
        "source": {
            "data_dir": str(source_dir.resolve()),
            "mapping_config": str(mapping_path.resolve()),
            "mode": mode,
        },
    }
    (target / "product_tags.json").write_text(
        json.dumps(tag_table, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def print_stats(
    mode: str,
    names: list[str],
    members: list[list[str]],
    train_pos: np.ndarray | None,
    test_pos: np.ndarray | None,
    split_rows: dict[str, int],
    train_any: int | None,
    test_any: int | None,
) -> None:
    print(f"\n{mode} labels: {len(names)}  splits: "
          + ", ".join(f"{k}={v:,}" for k, v in split_rows.items()))
    header = f"{'label':<16} {'tags':>4}"
    if train_pos is not None:
        header += f" {'train_pos':>10}"
    if test_pos is not None:
        header += f" {'test_pos':>10}"
    print(header)
    print("-" * len(header))
    for j, name in enumerate(names):
        line = f"{name:<16} {len(members[j]):>4}"
        if train_pos is not None:
            line += f" {int(train_pos[j]):>10,}"
        if test_pos is not None:
            line += f" {int(test_pos[j]):>10,}"
        print(line)
    if train_any is not None and "train" in split_rows:
        print(f"train rows with any positive: {train_any:,}/{split_rows['train']:,}")
    if test_any is not None and "test" in split_rows:
        print(f"test rows with any positive: {test_any:,}/{split_rows['test']:,}")


def build_one(
    mode: str,
    target: Path,
    data_dir: Path,
    source_meta: dict,
    source_label_map: dict[str, int],
    mapping: dict,
    mapping_path: Path,
    dim: int,
    overwrite: bool,
) -> dict:
    names, columns, members = build_columns(mode, mapping, source_label_map)
    target.mkdir(parents=True, exist_ok=True)

    split_rows: dict[str, int] = {}
    train_pos = test_pos = None
    train_any = test_any = None

    for split in ("train", "test"):
        opened = open_split(data_dir, split, dim, len(source_label_map))
        if opened is None:
            if split == "train":
                raise SystemExit(f"missing {data_dir / 'y_train.dat'}")
            continue
        X, y, nrows = opened
        link_or_copy(data_dir / f"X_{split}.dat", target / f"X_{split}.dat", overwrite)
        y_out = target / f"y_{split}.dat"
        positives, any_pos = write_matrix(y_out, y, nrows, columns)
        split_rows[split] = nrows
        if split == "train":
            train_pos, train_any = positives, any_pos
        else:
            test_pos, test_any = positives, any_pos
        print(f"{mode}/{split}: wrote {y_out} ({nrows:,} x {len(names)})")

    write_meta(
        target, mode, names, dim, source_meta, data_dir, mapping_path, split_rows
    )
    stats = {
        "mode": mode,
        "labels": names,
        "members": members,
        "splits": split_rows,
        "train_positives": None if train_pos is None else train_pos.tolist(),
        "test_positives": None if test_pos is None else test_pos.tolist(),
        "train_rows_any_positive": train_any,
        "test_rows_any_positive": test_any,
    }
    (target / "label_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print_stats(
        mode, names, members, train_pos, test_pos, split_rows, train_any, test_any
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build merged product-type or unmerged mapped-tag label matrices."
    )
    parser.add_argument("data_dir", type=Path,
                        help="vectorizer output with X_*.dat, y_*.dat, vectorize_meta.json")
    parser.add_argument("out_dir", type=Path,
                        help="output directory (or parent for --mode both)")
    parser.add_argument("--mapping-config", type=Path,
                        default=Path("config/product_label_map.json"),
                        help="product mapping (default: config/product_label_map.json)")
    parser.add_argument("--mode", choices=("merged", "unmerged", "both"),
                        default="merged",
                        help="which label matrix to build (default: merged)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing output files")
    args = parser.parse_args(argv)

    if not args.data_dir.is_dir():
        raise SystemExit(f"not a directory: {args.data_dir}")
    if not args.mapping_config.is_file():
        raise SystemExit(f"mapping config not found: {args.mapping_config}")
    if args.out_dir.resolve() == args.data_dir.resolve():
        raise SystemExit("output directory must differ from the source data directory")

    source_meta, source_label_map, dim = load_source(args.data_dir)
    mapping = load_json(args.mapping_config)
    if not isinstance(mapping.get("product_types"), dict) or not isinstance(
        mapping.get("tag_product"), dict
    ):
        raise SystemExit(f"{args.mapping_config}: missing product_types/tag_product")

    modes = ["merged", "unmerged"] if args.mode == "both" else [args.mode]
    results = []
    for mode in modes:
        target = args.out_dir / mode if len(modes) > 1 else args.out_dir
        print(f"\n=== {mode} -> {target} ===")
        results.append(
            build_one(
                mode, target, args.data_dir, source_meta, source_label_map,
                mapping, args.mapping_config, dim, args.overwrite,
            )
        )

    print("\nDone.")
    for mode, stats in zip(modes, results):
        target = args.out_dir / mode if len(modes) > 1 else args.out_dir
        print(
            f"  {mode}: {target}  labels={len(stats['labels'])}  "
            f"splits={stats['splits']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
