"""Per-image predictions, saved alongside the run's JSON result.

Ablation (b) compares description and attribute errors by image and class. Save
these predictions during the final test run, which must only be evaluated once.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from zsl.api import ZSLModel
from zsl.results import RESULTS_DIR, SPLITS


def _integer_vector(values, name: str) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 1 or (values.size and not np.issubdtype(values.dtype, np.integer)):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return values.astype(np.int64)


def predict_classes(model: ZSLModel, X: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
    """Return the nearest-prototype class ID for each image; preserve candidate order."""
    class_ids = _integer_vector(class_ids, "class_ids")
    if not len(class_ids) or len(np.unique(class_ids)) != len(class_ids):
        raise ValueError("class_ids must be nonempty and unique")
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional feature array")
    if not len(X):
        return np.empty(0, dtype=np.int64)
    prototypes = model.class_prototypes(class_ids)
    embeddings = model.encode_images(X)
    if (prototypes.ndim != 2 or embeddings.ndim != 2
            or prototypes.shape != (len(class_ids), embeddings.shape[1])
            or embeddings.shape[0] != len(X)):
        raise ValueError("Model embeddings do not match the images and candidate classes")
    if not np.isfinite(prototypes).all() or not np.isfinite(embeddings).all():
        raise ValueError("Model embeddings must be finite")
    return class_ids[(embeddings @ prototypes.T).argmax(axis=1)]


def save_predictions(experiment: str, split: str, seed: int, image_files: list[str],
                     y_true: np.ndarray, y_pred: np.ndarray,
                     root: Path = RESULTS_DIR, *, class_ids: np.ndarray | None = None) -> Path:
    """Write results/<experiment>/<split>/seed<k>_predictions.npz without pickle.

    By default the candidate set is the sorted set of true labels. Pass class_ids
    explicitly to retain the prediction-time order or candidates with no images.
    """
    assert split in SPLITS, split
    files = np.asarray(image_files, dtype=str)
    y_true, y_pred = _integer_vector(y_true, "y_true"), _integer_vector(y_pred, "y_pred")
    if files.ndim != 1 or not (len(files) == len(y_true) == len(y_pred)):
        raise ValueError("image_files, y_true and y_pred must have matching lengths")
    candidates = np.unique(y_true) if class_ids is None else _integer_vector(class_ids, "class_ids")
    if len(np.unique(candidates)) != len(candidates):
        raise ValueError("class_ids must be unique")
    if not np.isin(y_true, candidates).all() or not np.isin(y_pred, candidates).all():
        raise ValueError("True and predicted labels must belong to class_ids")
    path = Path(root) / experiment / split / f"seed{seed}_predictions.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, image_files=files, y_true=y_true, y_pred=y_pred, class_ids=candidates)
    return path


def load_predictions(experiment: str, split: str, seed: int, root: Path = RESULTS_DIR) -> dict:
    """Read an archive with string filenames and numeric labels, without enabling pickle."""
    assert split in SPLITS, split
    path = Path(root) / experiment / split / f"seed{seed}_predictions.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in ("image_files", "y_true", "y_pred", "class_ids")}
