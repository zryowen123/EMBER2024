"""Tests for examples/eval_behavior.py (no real models or data required)."""

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "eval_behavior.py"
_spec = importlib.util.spec_from_file_location("eval_behavior", SCRIPT)
eval_behavior = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_behavior)

DIM = eval_behavior.FEATURE_DIM


class _FakeBooster:
    """Scores sample i from feature 0; monotone, so AUCs are meaningful."""

    def __init__(self, column=0):
        self.column = column

    def num_feature(self):
        return DIM

    def predict(self, X):
        return 1.0 / (1.0 + np.exp(-(np.asarray(X)[:, self.column] - 0.5)))


def _write_dataset(root: Path, n=60, k=3):
    rng = np.random.default_rng(0)
    data = rng.normal(size=(n, DIM)).astype(np.float32)
    y = np.zeros((n, k), dtype=np.int32)
    y[:, 0] = data[:, 0] > 0.0       # ~half positive
    y[:, 1] = data[:, 0] > 1.0       # few positive
    # column 2 stays all-zero: must be reported as skipped

    X = np.memmap(root / "X_test.dat", dtype=np.float32, mode="w+", shape=(n, DIM))
    X[:] = data
    X.flush()
    del X
    y_mm = np.memmap(root / "y_test.dat", dtype=np.int32, mode="w+", shape=(n, k))
    y_mm[:] = y
    y_mm.flush()
    del y_mm

    (root / "vectorize_meta.json").write_text(
        json.dumps({"label_type": "behavior",
                    "label_map": {f"tag{i}": i for i in range(k)}})
    )

    model = root / "behavior.model"
    with model.open("wb") as handle:
        pickle.dump([_FakeBooster() for _ in range(k)], handle)
    tags = root / "behavior.tags.json"
    tags.write_text(json.dumps({
        "version": 1,
        "labels": {"behavior": [f"tag{i}" for i in range(k)]},
        "tag_to_index": {f"tag{i}": i for i in range(k)},
    }))
    return model, tags


def test_reports_per_tag_and_skips_empty(tmp_path, capsys):
    model, _ = _write_dataset(tmp_path)
    out = tmp_path / "eval.json"
    assert eval_behavior.main([str(tmp_path), str(model),
                               "--json-out", str(out)]) == 0

    payload = json.loads(out.read_text())
    assert payload["rows"] == 60
    assert [t["tag"] for t in payload["tags"]] == ["tag0", "tag1", "tag2"]
    assert payload["summary"]["evaluable"] == 2
    assert payload["summary"]["skipped"][0]["tag"] == "tag2"
    assert payload["tags"][0]["roc_auc"] > 0.9
    printed = capsys.readouterr().out
    assert "Evaluable tags: 2 / 3" in printed
    assert "Micro:" in printed


def test_tag_filter_and_model_header(tmp_path, capsys):
    model, _ = _write_dataset(tmp_path)
    assert eval_behavior.main([str(tmp_path), str(model), "--tags", "tag0"]) == 0
    printed = capsys.readouterr().out
    assert "3 boosters, 1 evaluated" in printed
    assert "tag1" not in printed.split("idx  tag", 1)[1]


def test_tag_table_must_match(tmp_path):
    model, tags = _write_dataset(tmp_path)
    tags.write_text(json.dumps({"labels": {"behavior": ["only-one"]}}))
    with pytest.raises(SystemExit, match="does not match this model"):
        eval_behavior.main([str(tmp_path), str(model)])


def test_booster_count_must_match_vectors(tmp_path):
    model, _ = _write_dataset(tmp_path)
    with model.open("wb") as handle:
        pickle.dump([_FakeBooster(), _FakeBooster()], handle)
    with pytest.raises(SystemExit, match="same label map"):
        eval_behavior.main([str(tmp_path), str(model)])


def test_evaluate_tag_requires_both_classes():
    result = eval_behavior.evaluate_tag(
        np.zeros(10, dtype=np.int32), np.zeros(10), 0.5, 0.01
    )
    assert result["roc_auc"] is None
    assert "no positives" in result["skipped"]


class _TtyStream:
    def __init__(self):
        self.data = []

    def isatty(self):
        return True

    def write(self, text):
        self.data.append(text)

    def flush(self):
        pass


def test_progress_bar_tty_draws_one_line():
    stream = _TtyStream()
    bar = eval_behavior.ProgressBar(2, "eval", enabled=True, stream=stream)
    bar.update(1, "tag0")
    bar.update(1, "tag0")
    bar.close()
    text = "".join(stream.data)
    assert text.startswith("\r")
    assert "2/2" in text
    assert "100.0%" in text
    assert text.endswith("\n")


def test_progress_bar_plain_and_disabled(capsys):
    bar = eval_behavior.ProgressBar(2, "eval", enabled=True, stream=sys.stderr)
    bar.update(1)
    bar.update(1)
    bar.close()
    assert "eval 2/2 (100%)" in capsys.readouterr().err

    quiet = eval_behavior.ProgressBar(2, "eval", enabled=False, stream=sys.stderr)
    quiet.update(2)
    quiet.close()
    assert capsys.readouterr().err == ""
