"""Tests for the shared, already-implemented pieces. Owners add their own test files."""
import numpy as np
import pytest

from zsl.data import RAW_DIR, assert_no_test_classes, load_raw, read_descriptions
from zsl.results import load_results, save_result

needs_data = pytest.mark.skipif(not (RAW_DIR / "xlsa17").exists(), reason="run scripts/download_data.sh")


def test_results_round_trip(tmp_path):
    m = {"acc": 0.5, "p50": 0.4, "r1": None, "r5": None, "r10": None}
    save_result("attr_mlp", "val", 0, m, {"lr": 1e-3}, num_trainable=123, best_epoch=7, root=tmp_path)
    (rec,) = load_results("attr_mlp", "val", root=tmp_path)
    assert rec["metrics"] == m and rec["num_trainable"] == 123 and rec["best_epoch"] == 7


def test_results_rejects_missing_metric(tmp_path):
    with pytest.raises(AssertionError):
        save_result("x", "val", 0, {"acc": 0.5}, {}, num_trainable=0, root=tmp_path)


@needs_data
def test_raw_and_guard():
    raw = load_raw()
    assert raw.features.shape == (11788, 2048) and raw.labels.max() == 199
    assert len(read_descriptions(raw, np.array([0]))[0]) == 10
    train_ids = np.unique(raw.labels[raw.locs["trainval"]])
    assert_no_test_classes(raw, train_ids)                     # 150 seen classes: fine
    with pytest.raises(AssertionError):
        assert_no_test_classes(raw, np.unique(raw.labels[raw.locs["test_unseen"]]))


def test_load_results_skips_sidecars(tmp_path):
    """seed<k>_retrieval.json and similar sidecars sit next to runs but are not runs."""
    m = {"acc": 0.5, "p50": None, "r1": None, "r5": None, "r10": None}
    path = save_result("infonce_lstm", "val", 0, m, {}, 1, root=tmp_path)
    path.with_name("seed0_retrieval.json").write_text('{"acc": 0.5}')
    assert [r["seed"] for r in load_results("infonce_lstm", "val", root=tmp_path)] == [0]
