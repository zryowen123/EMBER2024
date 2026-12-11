#!/usr/bin/env python3
"""Assemble a per-tag hybrid parts directory from several training runs.

``train_behavior.py --parts-dir`` writes one ``<index>_<tag>.pkl`` per tag, so
different tags can come from different runs.  This script links the base run's
parts into a new directory, then replaces the named tags with parts taken from
the override run(s).  Point ``merge_behavior_parts.py`` at the result.

The index prefix must agree between the runs (same ``--label-map``); a tag
picked from an override keeps its original file name, so the merge order does
not change.

Example: keep the unknown-weight-1 checkpoints for virus/worm/packed/coinminer,
take the down-weighted ones for every other tag.
    python examples/mix_behavior_parts.py \\
        --base model/parts_B \\
        --override model/parts_C:virus,worm,packed,coinminer \\
        --out-dir model/parts_BC
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def list_parts(directory: Path) -> dict[str, Path]:
    """Return {tag: pkl path} for ``<index>_<tag>.pkl`` files in ``directory``."""
    if not directory.is_dir():
        raise SystemExit(f"not a directory: {directory}")
    parts: dict[str, Path] = {}
    for path in sorted(directory.glob("*.pkl")):
        # 05_packed.pkl -> "packed"; keep full stem for the error message
        tag = path.stem.split("_", 1)[-1]
        parts[tag] = path
    if not parts:
        raise SystemExit(f"no part files in {directory}")
    return parts


def parse_override(text: str) -> tuple[Path, list[str]]:
    directory, sep, tags = text.partition(":")
    if not sep or not tags.strip():
        raise SystemExit(f"--override expects DIR:TAG[,TAG...], got {text!r}")
    return Path(directory), [t.strip() for t in tags.split(",") if t.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mix per-tag boosters from several parts directories."
    )
    parser.add_argument("--base", type=Path, required=True,
                        help="parts dir that supplies every tag by default")
    parser.add_argument("--override", action="append", default=[],
                        metavar="DIR:TAG[,TAG...]",
                        help="take these tags from DIR instead (repeatable)")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="new parts dir to write (must not exist or be empty)")
    parser.add_argument("--copy", action="store_true",
                        help="copy files instead of symlinking them")
    args = parser.parse_args(argv)

    base = list_parts(args.base)
    chosen: dict[str, Path] = dict(base)
    origin: dict[str, str] = {tag: str(args.base) for tag in base}

    for spec in args.override:
        directory, tags = parse_override(spec)
        available = list_parts(directory)
        for tag in tags:
            if tag not in available:
                raise SystemExit(
                    f"{directory}: no part for tag {tag!r} "
                    f"(have: {', '.join(sorted(available))})"
                )
            chosen[tag] = available[tag]
            origin[tag] = str(directory)

    missing_index = {}
    for tag, path in chosen.items():
        index = path.stem.split("_", 1)[0]
        if index in missing_index:
            other_tag, other_path = missing_index[index]
            raise SystemExit(
                f"index {index} used by both {other_tag!r} ({other_path}) and "
                f"{tag!r} ({path}); the runs disagree on the label map"
            )
        missing_index[index] = (tag, path)

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} is not empty; remove it or pick another --out-dir")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    link = shutil.copy2 if args.copy else _symlink
    for tag, source in sorted(chosen.items(), key=lambda item: item[1].name):
        link(source, args.out_dir / source.name)
        sidecar = source.with_suffix(".json")
        if sidecar.is_file():
            link(sidecar, args.out_dir / sidecar.name)

    print(f"{len(chosen)} booster(s) -> {args.out_dir}")
    for tag, source in sorted(chosen.items()):
        print(f"  {tag:<12} {origin[tag]}")
    return 0


def _symlink(source: Path, target: Path) -> None:
    target.symlink_to(source.resolve())


if __name__ == "__main__":
    sys.exit(main())
