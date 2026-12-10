#!/usr/bin/env python3
"""Build per-row weights for the "unknown malicious" handling experiments.

A malicious row (raw ``label`` == 1) whose ``behavior`` list carries no mapped
tag falls into one of two very different groups:

* ``empty`` - the ``behavior`` field is empty.  Nothing was annotated, so the
  file may well be one of the 16 products; treating it as a negative pushes
  every product's decision boundary up.  This is the group worth excluding.
* ``no-mapped-tag`` - it does carry behavior tags, just none of the 39 mapped
  ones (e.g. only technique tags such as ``rootkit``/``injector``).  Its
  behavior is known and lies outside the 16 products, so it is a legitimate
  negative.

``--scope`` picks which group gets the experimental weight (default ``empty``);
``--scope no-mapped-tag`` restores the earlier, coarser definition.

Two modes:

* ``A`` - weight 0 (exclude those rows from training)
* ``B`` - down-weight them to ``--b-weight`` (default 0.2)

Benign rows and malicious rows with at least one mapped tag keep weight 1.

The script also writes a boolean row mask that keeps the *labeled subset*
(benign rows plus malicious rows with a non-empty ``behavior`` list).  Pass it
to ``eval_behavior.py --row-mask`` to report the second evaluation caliber.

Row order must match the vectorized data.  The script re-discovers the raw
JSONL files with the same rules as ``vectorize_fast.py`` and verifies the row
count against the vectorizer's metadata; a mismatch aborts instead of writing
a misaligned file.

Example:
    python examples/build_unknown_weights.py \
        --vec-dir /data/train/ember2024/by_type/Behavior/product_merged_vec \
        --raw-dir /data/train/ember2024/by_type/Behavior \
        --mapping-config config/product_label_map.json \
        --mode A
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vectorize_fast import discover_files  # noqa: E402


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON: {exc}") from exc


def open_text(path: Path):
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build per-row weights and a labeled-subset mask for unknown malicious rows."
    )
    parser.add_argument("--vec-dir", type=Path, required=True,
                        help="vectorized data dir (or product dir with source_data_dir)")
    parser.add_argument("--raw-dir", type=Path, required=True,
                        help="raw JSONL dir used to build the vectors")
    parser.add_argument("--mapping-config", type=Path,
                        default=Path("config/product_label_map.json"))
    parser.add_argument("--mode", choices=("A", "B"), default="A")
    parser.add_argument("--b-weight", type=float, default=0.2,
                        help="weight for the selected rows in mode B")
    parser.add_argument(
        "--scope", choices=("empty", "no-mapped-tag"), default="empty",
        help="which malicious rows get the experimental weight: 'empty' = "
             "behavior list is empty (default, the unannotated group); "
             "'no-mapped-tag' = no mapped tag, empty or not (the earlier, "
             "coarser definition)",
    )
    parser.add_argument("--splits", default="train,test",
                        help="comma-separated splits to write (default: train,test)")
    parser.add_argument("--include", action="append", default=[],
                        help="only files whose path contains this substring (repeatable)")
    parser.add_argument("--exclude", action="append", default=[],
                        help="skip files whose path contains this substring (repeatable)")
    parser.add_argument("--force-split", choices=("train", "test", "challenge"),
                        default=None,
                        help="assign every matched file to this split")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="output directory (default: --vec-dir)")
    args = parser.parse_args(argv)

    if not args.raw_dir.is_dir():
        raise SystemExit(f"not a directory: {args.raw_dir}")
    if not args.vec_dir.is_dir():
        raise SystemExit(f"not a directory: {args.vec_dir}")
    out_dir = args.out_dir or args.vec_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    vec_meta = load_json(args.vec_dir / "vectorize_meta.json")
    source_dir = Path(vec_meta.get("source_data_dir") or args.vec_dir)
    source_meta = load_json(source_dir / "vectorize_meta.json")
    expected = {
        split: int(info["rows"])
        for split, info in (source_meta.get("splits") or {}).items()
        if int(info.get("rows", 0)) > 0
    }
    if not expected:
        raise SystemExit(f"{source_dir / 'vectorize_meta.json'} has no split row counts")

    mapped = set(load_json(args.mapping_config)["tag_product"])
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    for split in splits:
        if split not in expected:
            raise SystemExit(
                f"split {split!r} not in {source_dir} meta (have {sorted(expected)})"
            )

    files = discover_files(
        [str(args.raw_dir)], args.include, args.exclude, args.force_split
    )
    by_split: dict[str, list[Path]] = {split: [] for split in splits}
    for path, split in files:
        if split in by_split:
            by_split[split].append(path)
    for split in splits:
        print(f"{split}: {len(by_split[split])} raw file(s), "
              f"expected {expected[split]:,} rows", file=sys.stderr)

    summary: dict[str, dict] = {}
    for split in splits:
        rows = expected[split]
        weights = np.ones(rows, dtype=np.float32)
        mask = np.zeros(rows, dtype=bool)
        index = 0
        benign = malicious = empty = aux_only = unknown = 0
        for path in by_split[split]:
            with open_text(path) as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    if index >= rows:
                        break
                    row = json.loads(line)
                    label = int(row.get("label", 0))
                    behavior = row.get("behavior")
                    if isinstance(behavior, str):
                        behavior = [behavior] if behavior.strip() else []
                    elif not isinstance(behavior, list):
                        behavior = []
                    typed = set(behavior)
                    has_mapped = bool(typed & mapped)
                    if label == 1:
                        malicious += 1
                        if not typed:
                            empty += 1
                        elif not has_mapped:
                            aux_only += 1
                        # unknown = the group the experiment actually weights
                        if not has_mapped and (
                            args.scope == "no-mapped-tag" or not typed
                        ):
                            unknown += 1
                            weights[index] = 0.0 if args.mode == "A" else args.b_weight
                    else:
                        benign += 1
                    mask[index] = (label == 0) or bool(typed)
                    index += 1
                    if index % 200_000 == 0:
                        print(f"  {split}: {index:,}/{rows:,}", file=sys.stderr, flush=True)
            if index >= rows:
                break
        if index != rows:
            hint = (
                "the raw files do not line up with the vectorized rows; check "
                "--raw-dir and --include/--exclude/--force-split against the "
                "vectorize_fast.py command that built the data"
            )
            raise SystemExit(f"{split}: read {index:,} rows, expected {rows:,}; {hint}")

        weights_path = out_dir / f"weights_{split}.dat"
        weights.tofile(weights_path)
        mask_path = out_dir / f"labeled_mask_{split}.npy"
        np.save(mask_path, mask)
        summary[split] = {
            "rows": rows,
            "benign": benign,
            "malicious": malicious,
            "malicious_behavior_empty": empty,
            "malicious_no_mapped_tag": empty + aux_only,
            "malicious_aux_only": aux_only,
            "weighted_rows": unknown,
            "zero_weight_rows": int((weights == 0).sum()),
            "labeled_subset_rows": int(mask.sum()),
            "weights": str(weights_path),
            "mask": str(mask_path),
        }
        print(
            f"{split}: rows {rows:,}  benign {benign:,}  malicious {malicious:,}  "
            f"(empty {empty:,}  aux-only {aux_only:,})  weighted {unknown:,}  "
            f"zero-weight {int((weights == 0).sum()):,}  "
            f"labeled subset {int(mask.sum()):,}",
            file=sys.stderr,
        )

    summary_path = out_dir / "unknown_weights.json"
    summary_path.write_text(
        json.dumps(
            {
                "mode": args.mode,
                "scope": args.scope,
                "b_weight": args.b_weight,
                "raw_dir": str(args.raw_dir.resolve()),
                "vec_dir": str(args.vec_dir.resolve()),
                "source_dir": str(source_dir.resolve()),
                "splits": summary,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {summary_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
