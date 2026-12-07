"""Results schema shared by everyone (done).

One JSON per run at results/<experiment>/<split>/seed<k>.json. Every table and figure in the
report is built from these files with load_results(); never type numbers by hand.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
SPLITS = ("val", "test")
METRIC_KEYS = ("acc", "p50", "r1", "r5", "r10")


def save_result(experiment: str, split: str, seed: int, metrics: dict, config: dict,
                num_trainable: int, best_epoch: Optional[int] = None,
                history: Optional[list] = None, extra: Optional[dict] = None,
                root: Path = RESULTS_DIR) -> Path:
    """Write one run. `metrics` must contain METRIC_KEYS (retrieval keys may be None = N/A)."""
    assert split in SPLITS, split
    missing = [k for k in METRIC_KEYS if k not in metrics]
    assert not missing, f"metrics missing {missing}"
    record = {
        "experiment": experiment, "split": split, "seed": seed,
        "metrics": metrics, "config": config, "num_trainable": num_trainable,
        "best_epoch": best_epoch, "history": history or [], "extra": extra or {},
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path = root / experiment / split / f"seed{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=float))
    return path


def load_results(experiment: Optional[str] = None, split: Optional[str] = None,
                 root: Path = RESULTS_DIR) -> list[dict]:
    """All saved runs, optionally filtered by experiment and/or split.

    Only run files named seed<k>.json are read; sidecars next to them (for example A's
    seed<k>_retrieval.json) are not runs and are skipped."""
    pattern = f"{experiment or '*'}/{split or '*'}/seed*.json"
    return [json.loads(p.read_text()) for p in sorted(root.glob(pattern))
            if re.fullmatch(r"seed\d+\.json", p.name)]
