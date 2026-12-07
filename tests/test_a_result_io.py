"""Protect run counts and sidecar provenance when producing A's summaries."""
import json

import pytest

from scripts.a_result_io import load_run_records


def write_pair(tmp_path):
    folder = tmp_path / "example" / "val"
    folder.mkdir(parents=True)
    run = dict(experiment="example", split="val", seed=2,
               metrics=dict(acc=0.7, p50=None, r1=None, r5=None, r10=None), extra={})
    sidecar = dict(experiment="example", split="val", seed=2,
                   acc=0.7, p50=0.6, r1=0.1, r5=0.2, r10=0.3)
    path = folder / "seed2.json"
    path.write_text(json.dumps(run))
    side = folder / "seed2_retrieval.json"
    side.write_text(json.dumps(sidecar))
    return path, side


def test_join_does_not_count_sidecar_or_rewrite_run(tmp_path):
    path, _ = write_pair(tmp_path)
    original = path.read_bytes()
    plain = load_run_records(root=tmp_path)
    joined = load_run_records(root=tmp_path, include_retrieval=True)
    assert len(plain) == len(joined) == 1
    assert plain[0]["metrics"]["p50"] is None
    assert joined[0]["metrics"]["p50"] == 0.6
    assert joined[0]["extra"]["temporary_retrieval_metrics"] == ["p50", "r1", "r5", "r10"]
    assert path.read_bytes() == original


def test_join_rejects_sidecar_from_another_seed(tmp_path):
    _, side = write_pair(tmp_path)
    value = json.loads(side.read_text())
    value["seed"] = 1
    side.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="identity"):
        load_run_records(root=tmp_path, include_retrieval=True)
