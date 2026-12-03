"""The model contract every method implements (PCA+CCA, InfoNCE, MSE, BoW, attribute MLP).

Every output is (N, 256) or (C, 256) and L2-normalized, so cosine similarity is a dot product.
Metrics (zsl/metrics.py) and the final-run script only ever talk to models through this.
"""
from __future__ import annotations

from typing import Optional, Protocol

import numpy as np


class ZSLModel(Protocol):
    name: str                       # e.g. 'infonce_lstm', used as the results/<experiment> folder
    has_text: bool                  # False for attribute models -> instance retrieval is N/A

    def encode_images(self, X: np.ndarray) -> np.ndarray:
        """(N, 2048) ResNet features -> (N, 256)."""

    def encode_texts(self, tokens: list[list[int]]) -> Optional[np.ndarray]:
        """(M,) token-id lists -> (M, 256). None for attribute models."""

    def class_prototypes(self, class_ids: np.ndarray) -> np.ndarray:
        """(C,) class ids -> (C, 256). Descriptions: L2-normalize each description embedding,
        average per class, L2-normalize the mean. Attributes: normalized g(a_y)."""

    def num_trainable(self) -> int:
        """Trainable parameter count for the report (0 for PCA+CCA)."""
