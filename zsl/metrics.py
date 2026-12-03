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
    raise NotImplementedError("C")


def evaluate(img_emb: np.ndarray, img_y: np.ndarray, protos: np.ndarray, proto_y: np.ndarray,
             txt_emb: Optional[np.ndarray] = None, txt_img_idx: Optional[np.ndarray] = None) -> dict:
    """Returns {'acc', 'p50', 'r1', 'r5', 'r10', 'chance_acc', 'chance_p50', 'chance_r1', ...}.
    Retrieval keys are None when txt_emb is None."""
    raise NotImplementedError("C")
