"""Check that the downloaded data lines up before anyone builds on it.

Run from the repo root:  python scripts/check_alignment.py
Exits non-zero if any check fails.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zsl.data import IMAGE_DIR, TEXT_DIR, load_raw  # noqa: E402


def main() -> int:
    raw = load_raw()
    names, y, locs = raw.class_names, raw.labels, raw.locs
    classes_of = lambda idx: {names[c] for c in np.unique(y[idx])}  # noqa: E731
    sc = raw.split_classes
    checks = {
        "11788 images x 2048 features": raw.features.shape == (11788, 2048),
        "200 class names, 312 attributes": len(names) == 200 and raw.att.shape == (200, 312),
        "label -> class name matches image folder":
            all(names[c] == f.split("/")[0] for c, f in zip(y, raw.image_files)),
        "split files: 100 / 50 / 50 disjoint classes":
            (len(sc["train"]), len(sc["val"]), len(sc["test"])) == (100, 50, 50)
            and not set(sc["train"]) & set(sc["val"])
            and not (set(sc["train"]) | set(sc["val"])) & set(sc["test"]),
        "train_loc covers exactly the 100 train classes": classes_of(locs["train"]) == set(sc["train"]),
        "val_loc covers exactly the 50 val classes": classes_of(locs["val"]) == set(sc["val"]),
        "test_unseen_loc covers exactly the 50 test classes": classes_of(locs["test_unseen"]) == set(sc["test"]),
        "trainval_loc = train_loc + val_loc":
            set(locs["trainval"]) == set(locs["train"]) | set(locs["val"])
            and not set(locs["train"]) & set(locs["val"]),
        "test_seen_loc is disjoint from trainval_loc": not set(locs["test_seen"]) & set(locs["trainval"]),
        "every image is in exactly one of trainval / test_seen / test_unseen":
            len(locs["trainval"]) + len(locs["test_seen"]) + len(locs["test_unseen"]) == 11788
            and len(set(locs["trainval"]) | set(locs["test_seen"]) | set(locs["test_unseen"])) == 11788,
    }
    missing_text, wrong_count, missing_img = 0, 0, 0
    for f in raw.image_files:
        t = TEXT_DIR / f.replace(".jpg", ".txt")
        if not t.exists():
            missing_text += 1
        elif sum(1 for line in t.read_text().splitlines() if line.strip()) != 10:
            wrong_count += 1
        if not (IMAGE_DIR / f).exists():
            missing_img += 1
    checks["every image has a description file"] = missing_text == 0
    checks["every description file has 10 sentences"] = wrong_count == 0
    checks["every image has a CUB photo (for figures)"] = missing_img == 0

    for name, ok in checks.items():
        print(f"[{'ok' if ok else 'FAIL'}] {name}")
    print(f"\nimages: train {len(locs['train'])}, val {len(locs['val'])}, trainval {len(locs['trainval'])}, "
          f"test_seen {len(locs['test_seen'])}, test_unseen {len(locs['test_unseen'])}")
    print(f"attributes: att L2-normalized per class (max {raw.att.max():.3f}); "
          f"original_att in [0, {raw.att_original.max():.0f}]")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
