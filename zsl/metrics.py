"""Zero-shot evaluation. Owner: C.  Spec: Sec. 4.4 "Metrics".

- acc:    zero-shot average per-class top-1 (accuracy per class, then averaged), as in Xian et al.
- p50:    class retrieval: each class prototype as a query; fraction of its 50 highest-ranked
          eval images that belong to that class, averaged over classes.
- r1/5/10: instance retrieval: each single description as a query for its own image among all
          eval images. None (N/A) for attribute models.
- chance levels for each.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


def prototypes_from_texts(txt_emb: np.ndarray, txt_class: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
    """Normalize each description embedding, average per class, normalize the mean."""
    txt_emb, txt_class, class_ids = map(np.asarray, (txt_emb, txt_class, class_ids))
    if txt_emb.ndim != 2 or txt_class.shape != (len(txt_emb),):
        raise ValueError("Expected one species label per text embedding")
    if class_ids.ndim != 1 or not len(class_ids) or len(np.unique(class_ids)) != len(class_ids):
        raise ValueError("Prototype class IDs must be a nonempty vector of unique labels")
    normalized = l2n(txt_emb)
    means = []
    for label in class_ids:
        members = normalized[txt_class == label]
        if not len(members):
            raise ValueError(f"No text embeddings for class {label}")
        means.append(members.mean(axis=0))
    return l2n(np.stack(means))


def evaluate(img_emb: np.ndarray, img_y: np.ndarray, protos: np.ndarray, proto_y: np.ndarray,
             txt_emb: Optional[np.ndarray] = None, txt_img_idx: Optional[np.ndarray] = None) -> dict:
    """Score unit-normalized embeddings and return metrics as fractions.

    On small galleries P@50 uses all available images. Instance recall and its
    chance levels are None for attribute models.
    """
    img_emb, img_y, protos, proto_y = map(np.asarray, (img_emb, img_y, protos, proto_y))
    if img_emb.ndim != 2 or protos.ndim != 2 or img_emb.shape[1] != protos.shape[1]:
        raise ValueError("Image embeddings and prototypes must have the same embedding width")
    if img_y.shape != (len(img_emb),) or proto_y.shape != (len(protos),):
        raise ValueError("Expected one label per image embedding and prototype")
    if not len(img_y) or len(np.unique(proto_y)) != len(proto_y) or set(img_y) != set(proto_y):
        raise ValueError("Expected one prototype and at least one image per evaluation class")

    scores = img_emb @ protos.T
    predicted = proto_y[scores.argmax(axis=1)]
    per_class_acc = [(predicted[img_y == label] == label).mean() for label in proto_y]

    gallery_size = len(img_y)
    k = min(50, gallery_size)
    top_images = np.argsort(-scores, axis=0, kind="stable")[:k]
    metrics = {
        "acc": float(np.mean(per_class_acc)),
        "p50": float((img_y[top_images] == proto_y).mean()),
        "chance_acc": 1.0 / len(proto_y),
        # A random ranking retrieves each class in proportion to its prevalence.
        "chance_p50": float(np.mean([(img_y == label).mean() for label in proto_y])),
    }
    recall_at = (1, 5, 10)
    if txt_emb is None and txt_img_idx is None:
        for k in recall_at:
            metrics[f"r{k}"] = metrics[f"chance_r{k}"] = None
        return metrics
    if txt_emb is None or txt_img_idx is None:
        raise ValueError("Text embeddings and source image indices must be supplied together")
    txt_emb, txt_img_idx = np.asarray(txt_emb), np.asarray(txt_img_idx)
    if txt_emb.ndim != 2 or not len(txt_emb) or txt_emb.shape[1] != img_emb.shape[1]:
        raise ValueError("Expected nonempty text embeddings with the same width as the images")
    if (txt_img_idx.shape != (len(txt_emb),) or not np.issubdtype(txt_img_idx.dtype, np.integer)
            or np.any((txt_img_idx < 0) | (txt_img_idx >= gallery_size))):
        raise ValueError("Expected one valid gallery row index per text embedding")

    # Score captions in chunks. Count the images ahead of each true photo,
    # breaking ties by gallery order just like the stable class ranking.
    ranks = np.empty(len(txt_emb), dtype=np.int64)
    gallery_rows = np.arange(gallery_size)
    for start in range(0, len(txt_emb), 256):
        batch = slice(start, start + 256)
        matches = txt_img_idx[batch]
        similarity = txt_emb[batch] @ img_emb.T
        target = similarity[np.arange(len(matches)), matches, None]
        ahead = (similarity > target) | ((similarity == target) & (gallery_rows < matches[:, None]))
        ranks[batch] = 1 + ahead.sum(axis=1)
    for k in recall_at:
        metrics[f"r{k}"] = float((ranks <= k).mean())
        metrics[f"chance_r{k}"] = min(k, gallery_size) / gallery_size
    return metrics
