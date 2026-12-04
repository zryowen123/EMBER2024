#!/usr/bin/env python3
"""
Detect a single file with the EMBER2024 benchmark models.

The file type is sniffed from its contents, one matching malicious/benign
model is loaded, and features are extracted exactly once. Family identification
and tag prediction are opt-in because they answer different questions and load
extra (sometimes large) models:

    python examples/detect_sample.py sample.bin
    python examples/detect_sample.py sample.bin --json
    python examples/detect_sample.py sample.bin --tags packer,behavior
    python examples/detect_sample.py sample.bin --family
    python examples/detect_sample.py sample.bin --tags behavior \\
        --config config/tag_labels.json

Notes:
- Family and tag outputs are class/tag *indices*: the model files do not embed
  label names, and create_vectorized_features() does not persist its label_map.
  Pass --config to translate those indices into names (see config/tag_labels.json).
  Without --config the output is unchanged: indices only.
- The score is not a calibrated probability; pick --threshold for your
  acceptable false-positive rate.
- Static analysis only: the sample is never executed.
"""

import argparse
import hashlib
import io
import json
import pickle
import sys
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pefile

from thrember.features import PEFeatureExtractor

MODEL_FILES = {
    "all": "EMBER2024_all.model",
    "PE": "EMBER2024_PE.model",
    "Win32": "EMBER2024_Win32.model",
    "Win64": "EMBER2024_Win64.model",
    "Dot_Net": "EMBER2024_Dot_Net.model",
    "APK": "EMBER2024_APK.model",
    "ELF": "EMBER2024_ELF.model",
    "PDF": "EMBER2024_PDF.model",
}

TAG_MODELS = {
    "behavior": "EMBER2024_behavior.model",
    "file_property": "EMBER2024_file_property.model",
    "packer": "EMBER2024_packer.model",
    "exploit": "EMBER2024_exploit.model",
    "group": "EMBER2024_group.model",
}

FAMILY_FILE = "EMBER2024_family.model"

# Schema version of the index -> label table written by
# examples/build_tag_label_config.py.
CONFIG_VERSION = 1


def load_label_config(path: Path) -> dict[str, dict]:
    """Load an index->label table and normalise it for fast lookup.

    Returns ``{task: {"labels": [name | None, ...], "low": {index, ...}}}``.
    ``None`` in ``labels`` marks a class whose name could not be recovered.
    """
    try:
        raw = json.loads(path.read_text())
    except OSError as exc:
        raise ValueError(f"cannot read config {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"config {path} is not valid JSON: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"config {path}: expected a JSON object at top level")

    version = raw.get("version", CONFIG_VERSION)
    if version != CONFIG_VERSION:
        raise ValueError(
            f"config {path}: unsupported version {version!r} "
            f"(this build understands version {CONFIG_VERSION})"
        )

    labels = raw.get("labels") or {}
    low = raw.get("low_confidence") or {}
    if not isinstance(labels, dict):
        raise ValueError(f"config {path}: 'labels' must be an object")
    if not isinstance(low, dict):
        raise ValueError(f"config {path}: 'low_confidence' must be an object")

    table = {}
    for task, names in labels.items():
        if not isinstance(names, list):
            raise ValueError(f"config {path}: labels[{task!r}] must be a list")
        flagged = low.get(task) or []
        if not isinstance(flagged, list):
            raise ValueError(f"config {path}: low_confidence[{task!r}] must be a list")
        try:
            flagged = {int(i) for i in flagged}
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"config {path}: low_confidence[{task!r}] must hold integers"
            ) from exc
        table[task] = {
            "labels": [name if isinstance(name, str) else None for name in names],
            "low": flagged,
        }
    return table


def _labelled(index: int, prob: float, table: dict | None) -> dict:
    """Build one tag/family entry, adding the name when the table covers it."""
    item = {"index": index, "prob": prob}
    if table is not None and 0 <= index < len(table["labels"]):
        name = table["labels"][index]
        if name:
            item["tag"] = name
            item["verified"] = index not in table["low"]
    return item


def detect_file_type(data: bytes) -> str:
    """Return one of MODEL_FILES' keys based on the file's contents."""
    if data.startswith(b"%PDF"):
        return "PDF"
    if data.startswith(b"\x7fELF"):
        return "ELF"

    if data.startswith(b"PK"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                if "AndroidManifest.xml" in zf.namelist():
                    return "APK"
        except (zipfile.BadZipFile, OSError):
            pass

    try:
        pe = pefile.PE(data=data)
    except Exception:
        # pefile raises PEFormatError for most malformed inputs, but other
        # errors are possible on truncated or adversarial files.
        return "all"

    try:
        com_descriptor = pe.OPTIONAL_HEADER.DATA_DIRECTORY[
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_COM_DESCRIPTOR"]
        ]
        has_dotnet = com_descriptor.VirtualAddress != 0
    except (AttributeError, IndexError, KeyError):
        has_dotnet = False

    if has_dotnet:
        return "Dot_Net"

    machine = pe.FILE_HEADER.Machine
    magic = pe.OPTIONAL_HEADER.Magic
    # AMD64, ARM64, or any PE32+ image
    if machine in (0x8664, 0xAA64) or magic == 0x20B:
        return "Win64"
    return "Win32"


def _model_path(models_dir: Path, filename: str) -> Path:
    path = models_dir / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"model not found: {path}\n"
            "download it with thrember.download_models() or hf download "
            "joyce8/EMBER2024-benchmark-models --repo-type model"
        )
    return path


def detect(
    data: bytes,
    models_dir: Path,
    *,
    file_type: str = "auto",
    threshold: float = 0.5,
    tag_threshold: float = 0.5,
    family: bool = False,
    family_top_k: int = 5,
    tags: tuple[str, ...] = (),
    label_config: dict | None = None,
) -> dict:
    """Run the requested model layers on one sample and return a result dict.

    ``label_config`` is optional; when given (see ``load_label_config``) tag and
    family entries also carry a ``tag`` name plus a ``verified`` flag. Omitting
    it keeps the original indices-only output.
    """
    if not data:
        raise ValueError("cannot analyze an empty file")

    if file_type == "auto":
        file_type = detect_file_type(data)
    if file_type not in MODEL_FILES:
        raise ValueError(f"unknown file type: {file_type}")

    # Extract features once; every layer below reuses this vector.
    features = np.asarray(PEFeatureExtractor().feature_vector(data), dtype=np.float32)

    model_path = _model_path(models_dir, MODEL_FILES[file_type])
    classifier = lgb.Booster(model_file=str(model_path))
    score = float(classifier.predict([features])[0])

    result = {
        "file_type": file_type,
        "model": model_path.name,
        "score": score,
        "threshold": threshold,
        "verdict": "malicious" if score >= threshold else "benign",
    }

    if family:
        family_model = lgb.Booster(model_file=str(_model_path(models_dir, FAMILY_FILE)))
        probs = np.asarray(family_model.predict([features])[0], dtype=np.float64)
        top = np.argsort(probs)[::-1][: max(1, family_top_k)]
        family_table = (label_config or {}).get("family")
        result["family_top_k"] = [
            _labelled(int(i), float(probs[i]), family_table) for i in top
        ]

    if tags:
        result["tags"] = {}
        for task in tags:
            if task not in TAG_MODELS:
                raise ValueError(
                    f"unknown tag model: {task} (choose from {', '.join(TAG_MODELS)})"
                )
            with _model_path(models_dir, TAG_MODELS[task]).open("rb") as f:
                boosters = pickle.load(f)
            probs = np.asarray(
                [float(booster.predict([features])[0]) for booster in boosters]
            )
            active = np.flatnonzero(probs >= tag_threshold)
            active = active[np.argsort(probs[active])[::-1]]
            table = (label_config or {}).get(task)
            result["tags"][task] = [
                _labelled(int(i), float(probs[i]), table) for i in active
            ]

    return result


def _parse_tags(value: str) -> tuple[str, ...]:
    value = value.strip()
    if not value:
        return ()
    if value == "all":
        return tuple(TAG_MODELS)
    tasks = tuple(t.strip() for t in value.split(",") if t.strip())
    unknown = sorted(set(tasks) - set(TAG_MODELS))
    if unknown:
        raise ValueError(
            f"unknown tag model(s): {', '.join(unknown)} "
            f"(choose from {', '.join(TAG_MODELS)} or 'all')"
        )
    return tasks


def _format_entry(item: dict) -> str:
    """Render one tag/family entry, falling back to '#index' without a config."""
    name = item.get("tag")
    if not name:
        return f"#{item['index']}={item['prob']:.4f}"
    suffix = "" if item.get("verified", True) else "?"
    return f"{name}{suffix}={item['prob']:.4f}"


def _format_group(items: list[dict], empty: str) -> tuple[str, bool]:
    """Render a list of entries; also report whether a name is unconfirmed."""
    if not items:
        return empty, False
    text = ", ".join(_format_entry(item) for item in items)
    if not any("tag" in item for item in items):
        text += "   [indices only]"
    unconfirmed = any(
        item.get("tag") and not item.get("verified", True) for item in items
    )
    return text, unconfirmed


def _print_human(sample: Path, digest: str, result: dict) -> None:
    print(f"Sample:      {sample}")
    print(f"SHA256:      {digest}")
    print(f"File type:   {result['file_type']}")
    print(f"Model:       {result['model']}")
    print(
        f"Score:       {result['score']:.6f} "
        f"(threshold {result['threshold']:.2f}) -> {result['verdict'].upper()}"
    )
    unconfirmed = False
    if "family_top_k" in result:
        text, flag = _format_group(result["family_top_k"], "(none)")
        unconfirmed |= flag
        print(f"Family top:  {text}")
    for task, items in result.get("tags", {}).items():
        text, flag = _format_group(items, "(none above threshold)")
        unconfirmed |= flag
        print(f"{task:13s}{text}")
    if unconfirmed:
        print("(? = label not confirmed by held-out evidence)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Detect a single file with EMBER2024 benchmark models."
    )
    parser.add_argument("sample", type=Path, help="file to analyze")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "model",
        help="directory containing EMBER2024_*.model (default: <repo>/model)",
    )
    parser.add_argument(
        "--file-type",
        choices=("auto", *MODEL_FILES),
        default="auto",
        help="override content-based file type detection",
    )
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="malicious/benign threshold (default: 0.5)")
    parser.add_argument("--tag-threshold", type=float, default=0.5,
                        help="tag activation threshold (default: 0.5)")
    parser.add_argument("--family", action="store_true",
                        help="also run the 2538-class family model")
    parser.add_argument("--family-top-k", type=int, default=5,
                        help="number of family indices to print (default: 5)")
    parser.add_argument("--tags", default="",
                        help="comma-separated tag models to run, or 'all': "
                             + ", ".join(TAG_MODELS))
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="index -> label table (e.g. config/tag_labels.json) used to name "
             "tag/family results; without it indices are printed as-is",
    )
    parser.add_argument("--json", action="store_true", dest="as_json",
                        help="emit JSON instead of human-readable text")
    args = parser.parse_args(argv)

    try:
        data = args.sample.read_bytes()
    except OSError as exc:
        parser.error(f"cannot read {args.sample}: {exc}")

    label_config = None
    if args.config is not None:
        try:
            label_config = load_label_config(args.config)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    try:
        result = detect(
            data,
            args.models_dir,
            file_type=args.file_type,
            threshold=args.threshold,
            tag_threshold=args.tag_threshold,
            family=args.family,
            family_top_k=args.family_top_k,
            tags=_parse_tags(args.tags),
            label_config=label_config,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    digest = hashlib.sha256(data).hexdigest()
    if args.as_json:
        print(json.dumps({"path": str(args.sample), "sha256": digest, **result},
                         indent=2))
    else:
        _print_human(args.sample, digest, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
