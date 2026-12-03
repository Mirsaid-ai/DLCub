"""Data loading for Project 4 (Option F). Owner: A.

Raw files (after `bash scripts/download_data.sh`):
  data/raw/xlsa17/xlsa17/data/CUB/res101.mat      2048-d ResNet-101 features, labels 1..200
  data/raw/xlsa17/xlsa17/data/CUB/att_splits.mat  attributes, allclasses_names, *_loc index lists
  data/raw/reed/text_c10/<class>/<image>.txt       10 descriptions per image

Facts verified by scripts/check_alignment.py (2026-12-03):
  - `labels` index `allclasses_names` (1-based). That list is NOT in CUB's numeric order.
  - train_loc: 4702 images / 100 classes; val_loc: 2355 / 50; trainval_loc = train + val (7057 / 150).
  - test_seen_loc: 1764 held-out images of the 150 seen classes (includes the 50 val classes!).
  - test_unseen_loc: 2967 images / 50 test classes.
  - Every image has exactly 10 descriptions, matched by class folder + file basename.
  - `att` is L2-normalized per class; `original_att` is the 0-100 annotator percentage.

`load_raw` and `read_descriptions` are done. `load_stage` is A's Day 1 task.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio

from zsl.text import Vocab

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
XLSA_DIR = RAW_DIR / "xlsa17" / "xlsa17" / "data" / "CUB"
TEXT_DIR = RAW_DIR / "reed" / "text_c10"
IMAGE_DIR = RAW_DIR / "cub" / "CUB_200_2011" / "images"

STAGES = ("val", "test")


# --------------------------------------------------------------------------- raw files (done)

@dataclass
class Raw:
    features: np.ndarray            # (11788, 2048) float32
    labels: np.ndarray              # (11788,) int64, 0-based index into class_names
    image_files: list[str]          # '<class folder>/<image>.jpg', relative to IMAGE_DIR
    class_names: list[str]          # 200 names in allclasses_names order
    att: np.ndarray                 # (200, 312) xlsa17 attributes, L2-normalized per class
    att_original: np.ndarray        # (200, 312) fraction of annotators x 100
    locs: dict[str, np.ndarray]     # 0-based image indices: train, val, trainval, test_seen, test_unseen
    split_classes: dict[str, list[str]]  # 'train', 'val', 'test' class names from the split files


def _read_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_raw(xlsa_dir: Path = XLSA_DIR) -> Raw:
    """Load xlsa17 features, labels, attributes and the proposed split (v2.0)."""
    res = sio.loadmat(xlsa_dir / "res101.mat")
    att = sio.loadmat(xlsa_dir / "att_splits.mat")
    image_files = ["/".join(str(f[0][0]).split("/")[-2:]) for f in res["image_files"]]
    locs = {
        name: att[f"{name}_loc"].ravel().astype(np.int64) - 1
        for name in ("train", "val", "trainval", "test_seen", "test_unseen")
    }
    return Raw(
        features=res["features"].T.astype(np.float32),
        labels=res["labels"].ravel().astype(np.int64) - 1,
        image_files=image_files,
        class_names=[str(a[0][0]) for a in att["allclasses_names"]],
        att=att["att"].T.astype(np.float32),
        att_original=att["original_att"].T.astype(np.float32),
        locs=locs,
        split_classes={
            "train": _read_list(xlsa_dir / "trainclasses1.txt"),
            "val": _read_list(xlsa_dir / "valclasses1.txt"),
            "test": _read_list(xlsa_dir / "testclasses.txt"),
        },
    )


def read_descriptions(raw: Raw, idx: np.ndarray, text_dir: Path = TEXT_DIR) -> list[list[str]]:
    """Raw description strings (10 per image) for the given 0-based image indices."""
    out = []
    for i in idx:
        path = text_dir / raw.image_files[i].replace(".jpg", ".txt")
        out.append([line.strip() for line in path.read_text().splitlines() if line.strip()])
    return out


def assert_no_test_classes(raw: Raw, class_ids: np.ndarray) -> None:
    """Guard: call on every set of class ids used to FIT anything (vocab, PCA, CCA, models)."""
    test = {raw.class_names.index(c) for c in raw.split_classes["test"]}
    leaked = test.intersection(np.unique(class_ids).tolist())
    assert not leaked, f"test classes used for fitting: {sorted(raw.class_names[c] for c in leaked)}"


# --------------------------------------------------------------------------- the shared contract (A, Day 1)

@dataclass
class Stage:
    """Everything one experiment needs. `val`: fit on 100 classes, evaluate on 50 val classes.
    `test`: refit on all 150 train+val classes, evaluate once on the 50 test classes."""
    name: str                       # 'val' or 'test'
    class_names: list[str]          # all 200, index = class id
    fit_classes: np.ndarray         # class ids used for fitting (100 or 150)
    eval_classes: np.ndarray        # the 50 unseen class ids
    X_train: np.ndarray             # (N_tr, 2048) features of fit-class images
    y_train: np.ndarray             # (N_tr,) class ids
    X_eval: np.ndarray              # (N_ev, 2048) features of unseen-class images
    y_eval: np.ndarray
    X_seen_heldout: np.ndarray      # held-out images of the fit classes (test_seen_loc, filtered)
    y_seen_heldout: np.ndarray
    attributes: np.ndarray          # (200, 312) class attribute matrix (A picks att vs original_att/100)
    desc_train: list[list[list[int]]]  # per training image: up to 10 token-id lists (<= 30 tokens each)
    desc_eval: list[list[list[int]]]   # per eval image, same encoding (unknown words -> UNK id)
    vocab: Vocab                    # built from fit-class descriptions only
    files_train: list[str]          # image paths, for figures
    files_eval: list[str]


def load_stage(stage: str) -> Stage:
    """Build the Stage for 'val' or 'test'. Owner: A (Thu Dec 3).

    Must call `assert_no_test_classes` on fit_classes when stage == 'val', and must build the
    vocabulary, TF-IDF and any normalization statistics from fit-class images only.
    """
    assert stage in STAGES, stage
    raise NotImplementedError("A: implement load_stage on Thu Dec 3")
