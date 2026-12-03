"""Encoders (all output d = 256) and the neural ZSLModel wrapper. Owner: B.
Spec: Sec. 4.2 "Encoders" and "Zero-shot inference".

Token convention: id 0 = PAD (see zsl/text.py), descriptions are right-padded. Because the LSTM is
unidirectional, hidden states at real tokens never see the padding after them, so masking the mean
is enough (no pack_padded_sequence, which keeps it fast on Apple GPUs).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

D = 256
PAD_ID = 0
MAX_TOKENS = 30


# --------------------------------------------------------------------------- encoders

class ImageHead(nn.Module):
    """theta(v): 2048 -> 512 (ReLU) -> 256. hidden=0 gives one linear map (ablation d)."""

    def __init__(self, in_dim: int = 2048, hidden: int = 512, out_dim: int = D):
        super().__init__()
        if hidden:
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))
        else:
            self.net = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of h (B, T, E) over positions where mask (B, T) is True."""
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


class LSTMTextEncoder(nn.Module):
    """phi(t): word embeddings (128, trained from scratch) -> 1-layer LSTM (512) -> mean of its
    hidden states over non-padding tokens -> linear to 256."""

    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden: int = 512, out_dim: int = D):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=1, batch_first=True)
        self.proj = nn.Linear(hidden, out_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.emb(tokens))
        return self.proj(masked_mean(h, tokens != PAD_ID))


class BoWTextEncoder(nn.Module):
    """Mean of the word embeddings over non-padding tokens -> linear to 256."""

    def __init__(self, vocab_size: int, emb_dim: int = 128, out_dim: int = D):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.proj = nn.Linear(emb_dim, out_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.proj(masked_mean(self.emb(tokens), tokens != PAD_ID))


class AttributeMLP(nn.Module):
    """g(a): 312 -> 512 (ReLU) -> 256."""

    def __init__(self, in_dim: int = 312, hidden: int = 512, out_dim: int = D):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self.net(a)


class Temperature(nn.Module):
    """tau, initialized to 0.07 and learnable. Stored as log(1/tau) and clamped to 1/tau <= 100,
    as in CLIP, so it cannot blow up."""

    def __init__(self, init: float = 0.07, learnable: bool = True):
        super().__init__()
        value = torch.tensor(math.log(1.0 / init))
        if learnable:
            self.log_inv_tau = nn.Parameter(value)
        else:
            self.register_buffer("log_inv_tau", value)

    def forward(self) -> torch.Tensor:
        return 1.0 / self.log_inv_tau.clamp(max=math.log(100.0)).exp()


# --------------------------------------------------------------------------- fixed image transforms

class FeatureNorm(nn.Module):
    """Fixed preprocessing of the 2048-d features before the image head.
    'raw' | 'l2' | 'zscore' (mean/std from fit-class training images only)."""

    def __init__(self, mode: str = "l2", X_fit: Optional[np.ndarray] = None):
        super().__init__()
        assert mode in ("raw", "l2", "zscore"), mode
        self.mode = mode
        if mode == "zscore":
            assert X_fit is not None, "zscore needs fit-class features"
            self.register_buffer("mean", torch.from_numpy(X_fit.mean(0)).float())
            self.register_buffer("std", torch.from_numpy(X_fit.std(0) + 1e-6).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "l2":
            return F.normalize(x, dim=-1)
        if self.mode == "zscore":
            return (x - self.mean) / self.std
        return x


class WhitenedPCA(nn.Module):
    """u(v) for the MSE method: whitened d-dim PCA projection of x(v), fitted on fit-class images.
    Never trained."""

    def __init__(self, X_fit: np.ndarray, d: int = D):
        super().__init__()
        assert len(X_fit) > d, f"need more than {d} fit images for a {d}-dim PCA, got {len(X_fit)}"
        X = X_fit.astype(np.float64)
        mean = X.mean(0)
        _, s, vt = np.linalg.svd(X - mean, full_matrices=False)
        var = s[:d] ** 2 / (len(X) - 1)
        self.register_buffer("mean", torch.from_numpy(mean).float())
        self.register_buffer("W", torch.from_numpy(vt[:d].T / np.sqrt(var)).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) @ self.W


# --------------------------------------------------------------------------- helpers

def pad_tokens(token_lists: Sequence[Sequence[int]], max_len: int = MAX_TOKENS) -> torch.Tensor:
    """Right-pad token-id lists with PAD_ID into a (B, T) LongTensor, truncating to max_len."""
    T = max(1, min(max_len, max((len(t) for t in token_lists), default=1)))
    out = torch.full((len(token_lists), T), PAD_ID, dtype=torch.long)
    for i, t in enumerate(token_lists):
        t = list(t)[:T]
        if t:
            out[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    return out


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


def count_trainable(*modules: Optional[nn.Module]) -> int:
    return sum(p.numel() for m in modules if m is not None for p in m.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- ZSLModel wrapper

class NeuralZSL:
    """Implements the ZSLModel contract (zsl/api.py) around trained encoders.

    Description models: image_encoder + text_encoder; class prototype = normalized mean of the
    normalized embeddings of every description of the class's images in the stage.
    Attribute model: image_encoder + attr_encoder; class prototype = normalized g(a_y).
    """

    def __init__(self, name: str, stage, image_encoder: nn.Module,
                 text_encoder: Optional[nn.Module] = None, attr_encoder: Optional[nn.Module] = None,
                 tau: Optional[Temperature] = None, device: torch.device = torch.device("cpu"),
                 batch_size: int = 2048):
        assert (text_encoder is None) != (attr_encoder is None), "exactly one of text / attributes"
        self.name, self.stage, self.device, self.batch_size = name, stage, device, batch_size
        self.image_encoder, self.text_encoder, self.attr_encoder, self.tau = (
            image_encoder, text_encoder, attr_encoder, tau)
        self.has_text = text_encoder is not None

    def modules(self) -> list[nn.Module]:
        return [m for m in (self.image_encoder, self.text_encoder, self.attr_encoder, self.tau) if m is not None]

    def train(self) -> None:
        for m in self.modules():
            m.train()

    def eval(self) -> None:
        for m in self.modules():
            m.eval()

    def num_trainable(self) -> int:
        return count_trainable(*self.modules())

    @torch.no_grad()
    def encode_images(self, X: np.ndarray) -> np.ndarray:
        self.eval()
        out = [self.image_encoder(torch.from_numpy(X[i:i + self.batch_size]).float().to(self.device)).cpu()
               for i in range(0, len(X), self.batch_size)]
        return l2n(torch.cat(out).numpy())

    @torch.no_grad()
    def encode_texts(self, tokens: Sequence[Sequence[int]]) -> Optional[np.ndarray]:
        if self.text_encoder is None:
            return None
        self.eval()
        out = [self.text_encoder(pad_tokens(tokens[i:i + self.batch_size]).to(self.device)).cpu()
               for i in range(0, len(tokens), self.batch_size)]
        return l2n(torch.cat(out).numpy())

    @torch.no_grad()
    def class_prototypes(self, class_ids: np.ndarray) -> np.ndarray:
        class_ids = np.asarray(class_ids)
        if self.attr_encoder is not None:
            self.eval()
            a = torch.from_numpy(self.stage.attributes[class_ids]).float().to(self.device)
            return l2n(self.attr_encoder(a).cpu().numpy())
        wanted = set(class_ids.tolist())
        texts, owner = [], []
        for pool_desc, pool_y in ((self.stage.desc_train, self.stage.y_train),
                                  (self.stage.desc_eval, self.stage.y_eval)):
            for descs, c in zip(pool_desc, pool_y):
                if int(c) in wanted:
                    texts.extend(descs)
                    owner.extend([int(c)] * len(descs))
        emb, owner = self.encode_texts(texts), np.asarray(owner)
        missing = wanted - set(owner.tolist())
        assert not missing, f"no descriptions for classes {sorted(missing)}"
        return l2n(np.stack([emb[owner == c].mean(0) for c in class_ids]))
