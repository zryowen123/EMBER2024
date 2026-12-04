"""Tests for examples/detect_sample.py (no model downloads required)."""

import importlib.util
import json
import os
import tempfile
import types
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "detect_sample.py"
_spec = importlib.util.spec_from_file_location("detect_sample", SCRIPT)
detect_sample = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(detect_sample)

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"


class _FakeDataDirectory:
    def __init__(self, virtual_address=0):
        self.VirtualAddress = virtual_address


class _FakePE:
    def __init__(self, machine=0x8664, magic=0x20B, com_rva=0):
        directories = [_FakeDataDirectory() for _ in range(16)]
        directories[14] = _FakeDataDirectory(com_rva)  # COM descriptor
        self.FILE_HEADER = types.SimpleNamespace(Machine=machine)
        self.OPTIONAL_HEADER = types.SimpleNamespace(
            Magic=magic, DATA_DIRECTORY=directories
        )


def test_detect_magic_based_types():
    assert detect_sample.detect_file_type(b"%PDF-1.7\n...") == "PDF"
    assert detect_sample.detect_file_type(b"\x7fELF" + bytes(64)) == "ELF"
    assert detect_sample.detect_file_type(b"not a known format") == "all"


def test_detect_apk():
    import io

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("AndroidManifest.xml", "<manifest/>")
        zf.writestr("classes.dex", bytes(16))
    assert detect_sample.detect_file_type(buf.getvalue()) == "APK"


def test_detect_pe_subtypes(monkeypatch):
    def with_pe(fake):
        monkeypatch.setattr(detect_sample.pefile, "PE", lambda data: fake)
        return detect_sample.detect_file_type(b"MZ" + bytes(64))

    assert with_pe(_FakePE(machine=0x8664)) == "Win64"
    assert with_pe(_FakePE(machine=0x14C, magic=0x10B)) == "Win32"
    assert with_pe(_FakePE(machine=0x14C, magic=0x10B, com_rva=0x2000)) == "Dot_Net"
    # PE32+ magic alone routes to Win64 (e.g. ARM64/IA64)
    assert with_pe(_FakePE(machine=0xAA64, magic=0x20B)) == "Win64"


def test_parse_tags():
    assert detect_sample._parse_tags("") == ()
    assert detect_sample._parse_tags("all") == tuple(detect_sample.TAG_MODELS)
    assert detect_sample._parse_tags("packer, behavior") == ("packer", "behavior")
    with pytest.raises(ValueError):
        detect_sample._parse_tags("packer,nope")


def test_empty_file_rejected():
    with pytest.raises(ValueError):
        detect_sample.detect(b"", MODEL_DIR, file_type="all")


CONFIG = {
    "version": 1,
    "labels": {"behavior": ["adware", None, "downloader"]},
    "low_confidence": {"behavior": [2]},
}


@pytest.fixture()
def write_config():
    """Write a config to a temp file and return its path."""
    paths = []

    def _write(payload, name="cfg.json"):
        fd, path = tempfile.mkstemp(suffix="-" + name, text=True)
        with os.fdopen(fd, "w") as f:
            f.write(payload if isinstance(payload, str) else json.dumps(payload))
        paths.append(path)
        return Path(path)

    yield _write
    for path in paths:
        Path(path).unlink(missing_ok=True)


def test_load_label_config(write_config):
    table = detect_sample.load_label_config(write_config(CONFIG))["behavior"]
    assert table["labels"] == ["adware", None, "downloader"]
    assert table["low"] == {2}


def test_load_label_config_rejects_bad_input(write_config):
    with pytest.raises(ValueError, match="cannot read"):
        detect_sample.load_label_config(Path("/nonexistent/cfg.json"))

    with pytest.raises(ValueError, match="not valid JSON"):
        detect_sample.load_label_config(write_config("{not json"))

    with pytest.raises(ValueError, match="unsupported version"):
        detect_sample.load_label_config(write_config({"version": 2, "labels": {}}))

    with pytest.raises(ValueError, match="must be a list"):
        detect_sample.load_label_config(write_config({"version": 1, "labels": {"x": 5}}))


def test_labelled_without_config_keeps_indices():
    assert detect_sample._labelled(2, 0.9, None) == {"index": 2, "prob": 0.9}


def test_labelled_with_config(write_config):
    table = detect_sample.load_label_config(write_config(CONFIG))["behavior"]
    assert detect_sample._labelled(0, 0.9, table) == {
        "index": 0, "prob": 0.9, "tag": "adware", "verified": True,
    }
    # index 2 is flagged low-confidence in the config
    assert detect_sample._labelled(2, 0.5, table)["verified"] is False
    # unnamed class (null in the config) and out-of-range index stay raw
    assert "tag" not in detect_sample._labelled(1, 0.5, table)
    assert "tag" not in detect_sample._labelled(99, 0.5, table)


def test_format_group():
    entries = [
        {"index": 0, "prob": 0.9, "tag": "adware", "verified": True},
        {"index": 2, "prob": 0.5, "tag": "downloader", "verified": False},
    ]
    text, unconfirmed = detect_sample._format_group(entries, "(none)")
    assert text == "adware=0.9000, downloader?=0.5000"
    assert unconfirmed is True

    text, unconfirmed = detect_sample._format_group(
        [{"index": 7, "prob": 0.4}], "(none)"
    )
    assert text == "#7=0.4000   [indices only]"
    assert unconfirmed is False

    assert detect_sample._format_group([], "(none)") == ("(none)", False)


@pytest.mark.skipif(
    not (MODEL_DIR / "EMBER2024_all.model").is_file(),
    reason="benchmark models not downloaded into model/",
)
def test_detect_integration():
    result = detect_sample.detect(
        b"MZ" + bytes(range(256)) * 8, MODEL_DIR, file_type="all"
    )
    assert result["model"] == "EMBER2024_all.model"
    assert 0.0 <= result["score"] <= 1.0
    assert result["verdict"] in {"benign", "malicious"}
