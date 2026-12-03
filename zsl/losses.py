"""Alignment losses. Owner: B.  Spec: Sec. 4.2 "Alignment methods" and Step 5(a).

`img`, `txt`, `class_emb` are L2-normalized, so img @ txt.T is the cosine similarity.
`tau` is the scalar temperature from models.Temperature.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def infonce(img: torch.Tensor, txt: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE: s_nm = cos(img_n, txt_m) / tau, cross-entropy in both directions.
    Only (n, n) is a positive; other images of the same species count as negatives."""
    s = img @ txt.T / tau
    target = torch.arange(len(s), device=s.device)
    return 0.5 * (F.cross_entropy(s, target) + F.cross_entropy(s.T, target))


def multi_positive_infonce(img: torch.Tensor, txt: torch.Tensor, y: torch.Tensor,
                           tau: torch.Tensor) -> torch.Tensor:
    """Ablation (a): every same-species pair in the batch is a positive.
    For image n with positives P(n): -1/|P(n)| sum_{m in P(n)} log softmax_m(s_n.), and the same
    over descriptions (columns); the two directions are averaged."""
    s = img @ txt.T / tau
    pos = (y[:, None] == y[None, :]).to(s.dtype)        # symmetric, diagonal always 1

    def one_side(logits: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        return -((logp * pos).sum(1) / pos.sum(1)).mean()

    return 0.5 * (one_side(s) + one_side(s.T))


def mse_to_target(txt: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Regress the (unnormalized) text embedding onto the fixed whitened PCA image target u(v)."""
    return F.mse_loss(txt, target)


def class_contrastive(img: torch.Tensor, class_emb: torch.Tensor, y: torch.Tensor,
                      tau: torch.Tensor) -> torch.Tensor:
    """Attribute model: each image against the attribute embeddings of ALL fit classes.
    `y` holds row indices into `class_emb` (not raw class ids)."""
    return F.cross_entropy(img @ class_emb.T / tau, y)
