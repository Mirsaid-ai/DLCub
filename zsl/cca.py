"""Linear baseline: PCA + regularized CCA. Owner: A.  Spec: Sec. 4.2 and Step 2.

Image side: PCA of the 2048-d features (sweep 32/64/128/256 components).
Other side: PCA of TF-IDF description vectors, or the class attribute vectors.
Fit on fit-class pairs only. Attribute side has rank <= (#fit classes - 1): 99 for val,
149 for test. Report the effective dimensions used.
"""
from __future__ import annotations

import numpy as np


class PCACCA:
    """Implements the ZSLModel contract (zsl/api.py) with num_trainable() == 0."""

    def __init__(self, n_img_pca: int, n_other_pca: int, n_components: int, reg: float):
        raise NotImplementedError("A")

    def fit(self, X_img: np.ndarray, Y_other: np.ndarray) -> "PCACCA":
        raise NotImplementedError("A")
