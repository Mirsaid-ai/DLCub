"""Training loop for every neural model. Owner: B (C reuses it for the attribute MLP).
Spec: Sec. 4.3 training defaults.

Methods (TrainConfig.method):
  'infonce'   image head + text encoder, symmetric InfoNCE over image-description pairs
  'multipos'  same, every same-species pair in the batch is a positive (ablation a)
  'mse'       text encoder only, regressed onto the fixed whitened PCA image target u(v)
  'class'     image head + attribute MLP, class-level contrastive over all fit classes

One epoch = every training image once, each paired with ONE description drawn at random from its
first `desc_per_image` descriptions. So the number of steps per epoch does not change with
desc_per_image, and an image never appears twice in a batch. The selected epoch is not fixed:
early stopping picks it, and with fewer descriptions the same pairs repeat every epoch and are
memorized sooner (ablation c on validation: the LSTM stops near epoch 6 with 1 description and
near 14 with 5).

Val stage: evaluate after every epoch with `eval_fn`, early-stop with `patience`, restore the best
epoch. Test stage: train exactly `cfg.epochs` epochs (the best epoch found on val) and never look
at the test classes during training.
"""
from __future__ import annotations

import copy
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from zsl import losses
from zsl.models import (AttributeMLP, BoWTextEncoder, FeatureNorm, ImageHead, LSTMTextEncoder,
                        NeuralZSL, Temperature, WhitenedPCA, pad_tokens)

METHODS = ("infonce", "multipos", "mse", "class")


@dataclass
class TrainConfig:
    method: str = "infonce"
    text: str = "lstm"              # 'lstm' | 'bow' (ignored by 'class')
    lr: float = 1e-3                # spec: 1e-3 or 3e-4
    weight_decay: float = 0.01
    batch_size: int = 256
    max_epochs: int = 100           # val stage cap
    patience: int = 5
    epochs: Optional[int] = None    # test stage: fixed length, = best_epoch from val
    img_hidden: int = 512           # 0 = linear image head (ablation d)
    img_input: str = "l2"           # 'raw' | 'l2' | 'zscore' (stats from fit-class images)
    tau_init: float = 0.07
    learn_tau: bool = True
    emb_dim: int = 128
    lstm_hidden: int = 512
    desc_per_image: int = 10        # ablation c: 1, 2, 5, 10
    image_fraction: float = 1.0     # ablation c: 0.25, 0.5, 1.0 (stratified per class)

    def __post_init__(self):
        assert self.method in METHODS, self.method
        assert self.text in ("lstm", "bow"), self.text

    @property
    def name(self) -> str:
        if self.method == "class":
            return "attr_mlp" if self.img_hidden else "attr_linear"
        return f"{self.method}_{self.text}" + ("" if self.img_hidden else "_linear")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FitResult:
    model: NeuralZSL
    history: list = field(default_factory=list)   # per epoch: epoch, loss, tau, [score], seconds
    best_epoch: int = 0
    best_score: Optional[float] = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device() -> torch.device:
    """CUDA if present, else CPU. Apple's MPS is slower than CPU at this model size (measured on an
    M3 Pro: 2.4 vs 1.4 s per LSTM epoch), so it is opt-in: ZSL_DEVICE=mps."""
    if os.environ.get("ZSL_DEVICE"):
        return torch.device(os.environ["ZSL_DEVICE"])
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def subsample_images(y: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Indices of a per-class stratified subset (at least one image per class)."""
    if fraction >= 1.0:
        return np.arange(len(y))
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        keep.append(rng.choice(idx, size=max(1, int(round(fraction * len(idx)))), replace=False))
    return np.sort(np.concatenate(keep))


def build_model(cfg: TrainConfig, stage, X_fit: np.ndarray, dev: torch.device) -> NeuralZSL:
    """Fresh, untrained encoders for cfg.method (fixed transforms fitted on X_fit only)."""
    tau = Temperature(cfg.tau_init, cfg.learn_tau) if cfg.method != "mse" else None
    if cfg.method == "mse":
        image = WhitenedPCA(X_fit)
    else:
        image = nn.Sequential(FeatureNorm(cfg.img_input, X_fit),
                              ImageHead(X_fit.shape[1], cfg.img_hidden))
    text = attr = None
    if cfg.method == "class":
        attr = AttributeMLP(stage.attributes.shape[1])
    elif cfg.text == "lstm":
        text = LSTMTextEncoder(len(stage.vocab), cfg.emb_dim, cfg.lstm_hidden)
    else:
        text = BoWTextEncoder(len(stage.vocab), cfg.emb_dim)
    model = NeuralZSL(cfg.name, stage, image, text_encoder=text, attr_encoder=attr, tau=tau, device=dev)
    for m in model.modules():
        m.to(dev)
    return model


def _optimizer(model: NeuralZSL, cfg: TrainConfig) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for m in model.modules():
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if (p.ndim < 2 or "log_inv_tau" in name) else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)


def fit(cfg: TrainConfig, stage, seed: int,
        eval_fn: Optional[Callable[[NeuralZSL], float]] = None,
        verbose: bool = True, dev: Optional[torch.device] = None) -> FitResult:
    """Train one model. eval_fn(model) -> zero-shot accuracy on stage's eval classes (val only)."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    dev = dev or device()
    is_val = stage.name == "val"
    if not is_val:
        assert cfg.epochs, "test stage: set cfg.epochs to the best epoch found on val"
    n_epochs = cfg.max_epochs if is_val else cfg.epochs

    idx = subsample_images(stage.y_train, cfg.image_fraction, rng)
    X_np = stage.X_train[idx]
    X = torch.from_numpy(X_np).float().to(dev)
    descs = [stage.desc_train[i][: cfg.desc_per_image] for i in idx]

    model = build_model(cfg, stage, X_np, dev)
    opt = _optimizer(model, cfg)

    if cfg.method == "class":
        fit_classes = np.asarray(stage.fit_classes)
        row_of = {int(c): r for r, c in enumerate(fit_classes)}
        y_rows = torch.tensor([row_of[int(c)] for c in stage.y_train[idx]], device=dev)
        A_fit = torch.from_numpy(stage.attributes[fit_classes]).float().to(dev)
    elif cfg.method == "mse":
        with torch.no_grad():
            target = model.image_encoder(X)                         # fixed u(v)
    y_t = torch.from_numpy(stage.y_train[idx]).to(dev)

    result = FitResult(model=model)
    best_state, best_score, bad_epochs = None, -np.inf, 0
    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(idx))
        total, count = 0.0, 0
        for start in range(0, len(perm), cfg.batch_size):
            b = perm[start:start + cfg.batch_size]
            if len(b) < 2:
                continue
            bt = torch.from_numpy(b).to(dev)
            if cfg.method == "class":
                img = F.normalize(model.image_encoder(X[bt]), dim=-1)
                cls = F.normalize(model.attr_encoder(A_fit), dim=-1)
                loss = losses.class_contrastive(img, cls, y_rows[bt], model.tau())
            else:
                picks = [descs[i][rng.integers(len(descs[i]))] for i in b]
                txt = model.text_encoder(pad_tokens(picks).to(dev))
                if cfg.method == "mse":
                    loss = losses.mse_to_target(txt, target[bt])
                else:
                    img = F.normalize(model.image_encoder(X[bt]), dim=-1)
                    txt = F.normalize(txt, dim=-1)
                    if cfg.method == "infonce":
                        loss = losses.infonce(img, txt, model.tau())
                    else:
                        loss = losses.multi_positive_infonce(img, txt, y_t[bt], model.tau())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total, count = total + loss.item() * len(b), count + len(b)

        rec = {"epoch": epoch, "loss": total / max(count, 1),
               "tau": model.tau().item() if model.tau is not None else None}
        if is_val and eval_fn is not None:
            score = float(eval_fn(model))
            rec["score"] = score
            if score > best_score:
                best_score, bad_epochs, result.best_epoch = score, 0, epoch
                best_state = [copy.deepcopy(m.state_dict()) for m in model.modules()]
            else:
                bad_epochs += 1
        rec["seconds"] = round(time.time() - t0, 2)
        result.history.append(rec)
        if verbose:
            extra = f" score {rec['score']:.4f}" if "score" in rec else ""
            tau = f" tau {rec['tau']:.4f}" if rec["tau"] is not None else ""
            print(f"[{cfg.name} seed {seed}] epoch {epoch:3d} loss {rec['loss']:.4f}{tau}{extra} "
                  f"({rec['seconds']}s)", flush=True)
        if is_val and eval_fn is not None and bad_epochs >= cfg.patience:
            break

    if best_state is not None:
        for m, s in zip(model.modules(), best_state):
            m.load_state_dict(s)
        result.best_score = best_score
    else:
        result.best_epoch = len(result.history)
    model.eval()
    return result


def zero_shot_accuracy(stage) -> Callable[[NeuralZSL], float]:
    """Default eval_fn: per-class top-1 on stage.eval_classes via zsl.metrics.evaluate (C)."""
    from zsl.metrics import evaluate

    def _score(model: NeuralZSL) -> float:
        protos = model.class_prototypes(stage.eval_classes)
        return evaluate(model.encode_images(stage.X_eval), stage.y_eval,
                        protos, np.asarray(stage.eval_classes))["acc"]
    return _score
