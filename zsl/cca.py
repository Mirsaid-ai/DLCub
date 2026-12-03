"""Linear baseline: PCA + regularized CCA. Owner: A.  Spec: Sec. 4.2 and Step 2.

Image side: PCA of the 2048-d features (sweep 32/64/128/256 components).
Other side: PCA of TF-IDF description vectors, or the class attribute vectors.
Fit on fit-class pairs only. Attribute side has rank <= (#fit classes - 1): 99 for val,
149 for test. Report the effective dimensions used.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, svds

from zsl import data
from zsl.text import fit_tfidf


def _l2n(values: np.ndarray) -> np.ndarray:
    """Normalize nonzero rows; zero projections remain finite zero vectors."""
    return values / np.linalg.norm(values, axis=1, keepdims=True).clip(min=1e-12)


class _CenteredPCA:
    """Centered PCA, including sparse TF-IDF, without densifying the sparse corpus.

    ARPACK sees the centered matrix as a LinearOperator. A fixed starting vector
    makes the numerical solve repeatable. Full SVD is used for small matrices or
    when all directions are requested. No uncentered TruncatedSVD approximation
    is used for the text side.
    """

    def fit_transform(self, values, n_components: int) -> np.ndarray:
        values = values.astype(np.float64)
        if len(values.shape) != 2 or values.shape[0] < 2 or values.shape[1] < 1:
            raise ValueError("PCA needs a two-dimensional matrix with at least two rows")
        contents = values.data if sparse.issparse(values) else values
        if not np.isfinite(contents).all():
            raise ValueError("PCA inputs must be finite")
        self.mean_ = np.asarray(values.mean(axis=0)).ravel()
        n, width = values.shape
        k = min(n_components, n - 1, width)
        if k < 1:
            raise ValueError("PCA needs at least one direction")

        if not sparse.issparse(values) and n * width <= 250_000:
            _, singular, vt = np.linalg.svd(values - self.mean_, full_matrices=False)
            singular, vt = singular[:k], vt[:k]
        elif k == min(n, width):
            # The full-column case uses a feature covariance, not a dense corpus.
            gram = values.T @ values
            gram = gram.toarray() if sparse.issparse(gram) else gram
            covariance = gram - n * np.outer(self.mean_, self.mean_)
            eigenvalues, directions = np.linalg.eigh(covariance)
            order = np.argsort(eigenvalues)[::-1][:k]
            singular = np.sqrt(eigenvalues[order].clip(min=0))
            vt = directions[:, order].T
        else:
            centered = LinearOperator(
                (n, width), dtype=np.float64,
                matvec=lambda v: np.asarray(values @ v).ravel() - self.mean_ @ v,
                rmatvec=lambda u: np.asarray(values.T @ u).ravel() - self.mean_ * u.sum(),
                matmat=lambda v: np.asarray(values @ v) - (self.mean_ @ v)[None, :],
                rmatmat=lambda u: np.asarray(values.T @ u) - self.mean_[:, None] * u.sum(axis=0),
            )
            _, singular, vt = svds(centered, k=k,
                                   v0=np.random.default_rng(0).normal(size=min(n, width)))
            order = np.argsort(singular)[::-1]
            singular, vt = singular[order], vt[order]
        tolerance = np.finfo(np.float64).eps * max(n, width) * singular[0]
        keep = singular > tolerance
        if not keep.any():
            raise ValueError("PCA input has no nonconstant directions")
        self.singular_values_ = singular[keep]
        self.components_ = vt[keep]
        # Fix the arbitrary sign of each principal direction for reproducibility.
        pivots = np.abs(self.components_).argmax(axis=1)
        self.components_ *= np.sign(self.components_[np.arange(len(pivots)), pivots])[:, None]
        self.n_components_ = len(self.components_)
        return self.transform(values)

    def transform(self, values) -> np.ndarray:
        """Apply fitted centering after multiplication to preserve input sparsity."""
        return np.asarray(values @ self.components_.T) - self.mean_ @ self.components_.T


def _inverse_sqrt(covariance: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    return (eigenvectors * eigenvalues.clip(min=1e-10) ** -0.5) @ eigenvectors.T


class PCACCA:
    """PCA plus classical ridge CCA implementing the ZSLModel contract.

    Use ``fit_stage(stage)`` for the guarded project pipeline. ``fit(X, Y)`` is
    the numerical paired-array API; its caller must ensure the arrays contain
    only fit-class data. The effective PCA and canonical dimensions are exposed
    for reporting, and may be smaller than the requested dimensions.
    """

    def __init__(self, n_img_pca: int, n_other_pca: int, n_components: int, reg: float,
                 side: str = "desc", name: str | None = None):
        if side not in ("desc", "attr"):
            raise ValueError("side must be 'desc' or 'attr'")
        if any(not isinstance(k, (int, np.integer)) or k < 1
               for k in (n_img_pca, n_other_pca, n_components)):
            raise ValueError("PCA and canonical dimensions must be positive integers")
        if not np.isfinite(reg) or reg < 0:
            raise ValueError("reg must be finite and nonnegative")
        self.n_img_pca, self.n_other_pca = n_img_pca, n_other_pca
        self.n_components, self.reg = n_components, float(reg)
        self.side, self.name, self.has_text = side, name or f"pcacca_{side}", side == "desc"
        self.stage = self.tfidf = None
        self._fitted = False

    def fit(self, X_img: np.ndarray, Y_other: np.ndarray) -> "PCACCA":
        """Fit on paired numeric arrays; Y_other may be a sparse TF-IDF matrix.

        For raw project data, prefer fit_stage, which checks class IDs before
        every fitted transform and supplies text encodings and class metadata.
        """
        if X_img.shape[0] != Y_other.shape[0]:
            raise ValueError("Image and other-side arrays must have one row per pair")
        self._fitted = False
        self.stage = self.tfidf = None
        self.image_pca, self.other_pca = _CenteredPCA(), _CenteredPCA()
        X = self.image_pca.fit_transform(X_img, self.n_img_pca)
        Y = self.other_pca.fit_transform(Y_other, self.n_other_pca)
        return self._fit_cca(X, Y)

    def fit_stage(self, stage: data.Stage, raw: data.Raw | None = None) -> "PCACCA":
        """Fit fresh transforms on stage.X_train and its paired side information only.

        ``raw`` can reuse an already loaded Raw object. Evaluation features and
        descriptions never enter fitting. With ten descriptions per image, image
        PCA is fitted once per image; repeating its scores gives exactly the same
        PCA directions and pair covariance as repeating all 2048 input features.
        """
        raw = data.load_raw() if raw is None else raw
        if stage.name not in data.STAGES or stage.class_names != raw.class_names:
            raise ValueError("Stage metadata does not match the raw dataset")

        def guard():
            data.assert_no_test_classes(raw, stage.fit_classes)
            data.assert_no_test_classes(raw, stage.y_train)
            allowed = raw.split_classes["train"]
            if stage.name == "test":
                allowed = allowed + raw.split_classes["val"]
            allowed_ids = [raw.class_names.index(name) for name in allowed]
            assert np.isin(stage.fit_classes, allowed_ids).all(), "stage uses non-fit classes"
            assert np.isin(stage.y_train, stage.fit_classes).all(), "training labels exceed fit classes"
            assert not np.intersect1d(stage.fit_classes, stage.eval_classes).size, "fit/eval overlap"

        guard()
        if len(stage.X_train) != len(stage.y_train) or len(stage.desc_train) != len(stage.y_train):
            raise ValueError("Training features, labels and descriptions must align")
        self._fitted = False
        self.stage, self.tfidf = stage, None
        self.image_pca, self.other_pca = _CenteredPCA(), _CenteredPCA()
        if self.has_text:
            counts = np.asarray([len(descs) for descs in stage.desc_train], dtype=np.int64)
            if not len(counts) or (counts < 1).any():
                raise ValueError("Every fit image needs at least one description")
            tokens = [sentence for descs in stage.desc_train for sentence in descs]
            guard()
            self.tfidf = fit_tfidf(tokens)
            Y_other = self.tfidf.transform(tokens)
            guard()
            if np.all(counts == counts[0]):
                X = np.repeat(self.image_pca.fit_transform(stage.X_train, self.n_img_pca),
                              counts, axis=0)
            else:
                X = self.image_pca.fit_transform(np.repeat(stage.X_train, counts, axis=0),
                                                 self.n_img_pca)
            other_dim = self.n_other_pca
        else:
            guard()
            X = self.image_pca.fit_transform(stage.X_train, self.n_img_pca)
            Y_other = stage.attributes[stage.y_train]
            other_dim = min(self.n_other_pca, len(np.unique(stage.y_train)) - 1)
        guard()
        Y = self.other_pca.fit_transform(Y_other, other_dim)
        guard()
        return self._fit_cca(X, Y)

    def _fit_cca(self, X: np.ndarray, Y: np.ndarray) -> "PCACCA":
        self.mean_x, self.mean_y = X.mean(axis=0), Y.mean(axis=0)
        X, Y = X - self.mean_x, Y - self.mean_y
        denominator = len(X) - 1
        Cxx = X.T @ X / denominator + self.reg * np.eye(X.shape[1])
        Cyy = Y.T @ Y / denominator + self.reg * np.eye(Y.shape[1])
        Cxy = X.T @ Y / denominator
        inverse_x, inverse_y = _inverse_sqrt(Cxx), _inverse_sqrt(Cyy)
        U, singular, Vt = np.linalg.svd(inverse_x @ Cxy @ inverse_y, full_matrices=False)
        self.effective_img_pca = self.image_pca.n_components_
        self.effective_other_pca = self.other_pca.n_components_
        self.effective_components = min(self.n_components, X.shape[1], Y.shape[1])
        self.canonical_correlations = singular
        self.Wx = inverse_x @ U[:, :self.effective_components]
        self.Wy = inverse_y @ Vt[:self.effective_components].T
        self._fitted = True
        return self

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise ValueError("Fit PCACCA before encoding or predicting")

    def encode_images(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return _l2n((self.image_pca.transform(X) - self.mean_x) @ self.Wx)

    def encode_other(self, Y) -> np.ndarray:
        """Encode numeric attributes or an already fitted TF-IDF representation."""
        self._check_fitted()
        return _l2n((self.other_pca.transform(Y) - self.mean_y) @ self.Wy)

    def encode_texts(self, tokens: list[list[int]]) -> np.ndarray | None:
        if not self.has_text:
            return None
        self._check_fitted()
        if self.tfidf is None:
            raise ValueError("Text encoding requires fit_stage to fit the TF-IDF vectorizer")
        if not tokens:
            return np.empty((0, self.effective_components))
        return self.encode_other(self.tfidf.transform(tokens))

    def class_prototypes(self, class_ids: np.ndarray) -> np.ndarray:
        self._check_fitted()
        if self.stage is None:
            raise ValueError("Class prototypes require fit_stage metadata")
        class_ids = np.asarray(class_ids, dtype=np.int64)
        if class_ids.ndim != 1 or ((class_ids < 0) | (class_ids >= len(self.stage.class_names))).any():
            raise ValueError("class_ids must contain valid one-dimensional class indices")
        if not len(class_ids):
            return np.empty((0, self.effective_components))
        if not self.has_text:
            return self.encode_other(self.stage.attributes[class_ids])
        descriptions = {int(c): [] for c in class_ids}
        for pool, labels in ((self.stage.desc_train, self.stage.y_train),
                             (self.stage.desc_eval, self.stage.y_eval)):
            for sentences, class_id in zip(pool, labels):
                if int(class_id) in descriptions:
                    descriptions[int(class_id)].extend(sentences)
        missing = [c for c, sentences in descriptions.items() if not sentences]
        if missing:
            raise ValueError(f"No descriptions for classes {missing}")
        means = [self.encode_texts(descriptions[int(c)]).mean(axis=0) for c in class_ids]
        return _l2n(np.stack(means))

    def num_trainable(self) -> int:
        return 0
