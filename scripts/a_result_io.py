"""Read run JSON and optionally join A's temporary retrieval sidecars in memory."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

from zsl.results import RESULTS_DIR


def load_run_records(experiment=None, split=None, root=RESULTS_DIR, *, include_retrieval=False):
    """Exclude sidecars from run counts and preserve the original saved run files."""
    records = []
    for path in sorted(Path(root).glob(f"{experiment or '*'}/{split or '*'}/seed*.json")):
        match = re.fullmatch(r"seed(\d+)\.json", path.name)
        if match is None:
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        identity = (path.parents[1].name, path.parent.name, int(match[1]))
        if tuple(row.get(key) for key in ("experiment", "split", "seed")) != identity:
            raise ValueError(f"Run identity does not match its path: {path}")
        sidecar = path.with_name(f"seed{identity[2]}_retrieval.json")
        if include_retrieval and sidecar.exists():
            retrieval = json.loads(sidecar.read_text(encoding="utf-8"))
            if tuple(retrieval.get(key) for key in ("experiment", "split", "seed")) != identity:
                raise ValueError(f"Retrieval identity does not match its run: {sidecar}")
            if abs(row["metrics"]["acc"] - retrieval["acc"]) >= 1e-6:
                raise ValueError(f"Retrieval accuracy disagrees with its run: {sidecar}")
            temporary = []
            for key in ("p50", "r1", "r5", "r10"):
                value = retrieval[key]
                if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
                    raise ValueError(f"Invalid {key} in {sidecar}")
                current = row["metrics"][key]
                if current is None:
                    row["metrics"][key] = value
                    if value is not None:
                        temporary.append(key)
                elif value is not None and abs(current - value) >= 1e-6:
                    raise ValueError(f"Shared and temporary {key} disagree: {sidecar}")
            row.setdefault("extra", {})["temporary_retrieval_metrics"] = temporary
        records.append(row)
    return records
