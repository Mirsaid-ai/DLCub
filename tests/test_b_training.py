"""B's tests: encoders, losses and the training loop, on random tensors and a synthetic world.

The synthetic world mimics zero-shot CUB: 8 "attributes", each with a direction in feature space
and a word. A class is a combination of 3 attributes; its images are the sum of the directions
plus noise, and its descriptions name the 3 attribute words plus filler. Training on 8 classes
must transfer to 4 unseen combinations, so a working loop beats chance (25%) by a wide margin.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from zsl import losses
from zsl.data import Stage
from zsl.models import (AttributeMLP, BoWTextEncoder, ImageHead, LSTMTextEncoder, NeuralZSL,
                        Temperature, WhitenedPCA, count_trainable, pad_tokens)
from zsl.text import Vocab
from zsl.train import TrainConfig, fit

CPU = torch.device("cpu")


# --------------------------------------------------------------------------- unit tests

def test_encoder_shapes_and_param_counts():
    assert ImageHead()(torch.randn(4, 2048)).shape == (4, 256)
    assert count_trainable(ImageHead()) == 2048 * 512 + 512 + 512 * 256 + 256
    assert count_trainable(ImageHead(hidden=0)) == 2048 * 256 + 256
    assert AttributeMLP()(torch.randn(3, 312)).shape == (3, 256)
    tokens = pad_tokens([[2, 3, 4], [5]])
    assert tokens.tolist() == [[2, 3, 4], [5, 0, 0]]
    assert LSTMTextEncoder(50)(tokens).shape == (2, 256)
    assert BoWTextEncoder(50)(tokens).shape == (2, 256)


def test_padding_does_not_change_text_embeddings():
    torch.manual_seed(0)
    for enc in (LSTMTextEncoder(50), BoWTextEncoder(50)):
        enc.eval()
        short = enc(torch.tensor([[5, 6, 7]]))
        padded = enc(torch.tensor([[5, 6, 7, 0, 0, 0]]))
        assert torch.allclose(short, padded, atol=1e-5), type(enc).__name__


def test_pad_tokens_truncates_to_30():
    assert pad_tokens([list(range(1, 50))]).shape == (1, 30)


def test_temperature_starts_at_0_07_and_is_clamped():
    t = Temperature()
    assert abs(float(t()) - 0.07) < 1e-6
    with torch.no_grad():
        t.log_inv_tau.fill_(10.0)
    assert abs(float(t()) - 0.01) < 1e-6
    assert count_trainable(Temperature(learnable=False)) == 0


def test_infonce_properties():
    torch.manual_seed(0)
    e = F.normalize(torch.randn(8, 256), dim=-1)
    tau = torch.tensor(0.01)
    assert float(losses.infonce(e, e, tau)) < 1e-3                       # aligned pairs
    a, b = F.normalize(torch.randn(64, 256), dim=-1), F.normalize(torch.randn(64, 256), dim=-1)
    assert abs(float(losses.infonce(a, b, torch.tensor(1.0))) - math.log(64)) < 0.1  # random ~ log B
    assert torch.allclose(losses.infonce(a, b, tau), losses.infonce(b, a, tau))       # symmetric


def test_multipositive_equals_infonce_when_species_are_distinct():
    torch.manual_seed(0)
    a, b = F.normalize(torch.randn(16, 256), dim=-1), F.normalize(torch.randn(16, 256), dim=-1)
    tau = torch.tensor(0.07)
    assert torch.allclose(losses.multi_positive_infonce(a, b, torch.arange(16), tau),
                          losses.infonce(a, b, tau), atol=1e-6)


def test_multipositive_rewards_same_species_neighbours():
    """Two images of one species with swapped descriptions: InfoNCE punishes it, multi-positive not."""
    e = F.normalize(torch.eye(4, 256), dim=-1)
    txt = e[[1, 0, 2, 3]]                     # descriptions of images 0 and 1 swapped
    y = torch.tensor([7, 7, 8, 9])            # ... but 0 and 1 are the same species
    tau = torch.tensor(0.05)
    assert float(losses.multi_positive_infonce(e, txt, y, tau)) < float(losses.infonce(e, txt, tau))


def test_class_contrastive_is_cross_entropy_over_classes():
    torch.manual_seed(0)
    img, cls = F.normalize(torch.randn(10, 256), dim=-1), F.normalize(torch.randn(5, 256), dim=-1)
    y, tau = torch.randint(0, 5, (10,)), torch.tensor(0.07)
    assert torch.allclose(losses.class_contrastive(img, cls, y, tau),
                          F.cross_entropy(img @ cls.T / tau, y))


def test_whitened_pca_has_identity_covariance_on_fit_data():
    X = np.random.default_rng(0).normal(size=(600, 300)) @ np.diag(np.linspace(0.1, 5, 300))
    u = WhitenedPCA(X.astype(np.float32), d=50)(torch.from_numpy(X).float()).numpy()
    assert np.allclose(np.cov(u.T), np.eye(50), atol=1e-2)


# --------------------------------------------------------------------------- synthetic world

def make_stage(name="val", per_class=40, seed=0) -> Stage:
    rng = np.random.default_rng(seed)
    n_attr, dim = 8, 2048
    directions = rng.normal(size=(n_attr, dim)).astype(np.float32) * 3 / math.sqrt(dim)
    combos = [(0, 1, 2), (3, 4, 5), (0, 3, 6), (1, 4, 7), (2, 5, 6), (0, 4, 5), (1, 2, 7), (3, 6, 7),
              (0, 5, 7), (1, 3, 6), (2, 4, 6), (0, 2, 4)]        # last 4 = unseen classes
    fit_classes, eval_classes = np.arange(8), np.arange(8, 12)
    attr_word, fillers = {k: 2 + k for k in range(n_attr)}, list(range(10, 20))

    def images(classes):
        X, y, D = [], [], []
        for c in classes:
            for _ in range(per_class):
                X.append(directions[list(combos[c])].sum(0) + rng.normal(scale=0.05, size=dim))
                y.append(c)
                D.append([list(rng.permutation([attr_word[k] for k in combos[c]]))
                          + list(rng.choice(fillers, 2)) for _ in range(10)])
        return np.asarray(X, dtype=np.float32), np.asarray(y), D

    Xtr, ytr, Dtr = images(fit_classes)
    Xev, yev, Dev = images(eval_classes)
    attributes = np.zeros((12, 312), dtype=np.float32)
    for c, combo in enumerate(combos):
        attributes[c, list(combo)] = 1.0
    return Stage(name=name, class_names=[f"c{i}" for i in range(12)], fit_classes=fit_classes,
                 eval_classes=eval_classes, X_train=Xtr, y_train=ytr, X_eval=Xev, y_eval=yev,
                 X_seen_heldout=Xtr[:10], y_seen_heldout=ytr[:10], attributes=attributes,
                 desc_train=Dtr, desc_eval=Dev,
                 vocab=Vocab(itos=["<pad>", "<unk>"] + [f"w{i}" for i in range(2, 20)]),
                 files_train=[""] * len(ytr), files_eval=[""] * len(yev))


def toy_accuracy(stage):
    def score(model: NeuralZSL) -> float:
        P = model.class_prototypes(stage.eval_classes)
        pred = stage.eval_classes[(model.encode_images(stage.X_eval) @ P.T).argmax(1)]
        return float(np.mean([np.mean(pred[stage.y_eval == c] == c) for c in stage.eval_classes]))
    return score


def test_every_method_learns_zero_shot_transfer():
    stage = make_stage()
    results = {}
    for method, text, floor in [("infonce", "lstm", 0.6), ("infonce", "bow", 0.6),
                                ("multipos", "lstm", 0.6), ("mse", "lstm", 0.4), ("class", "lstm", 0.6)]:
        cfg = TrainConfig(method=method, text=text, lr=3e-3, batch_size=64, max_epochs=25, patience=25)
        res = fit(cfg, stage, seed=0, eval_fn=toy_accuracy(stage), verbose=False, dev=CPU)
        results[cfg.name] = (res.best_score, floor, res.model.num_trainable())
    failing = {k: v for k, v in results.items() if v[0] < v[1]}
    assert not failing, f"below floor (score, floor, params): {failing}; all: {results}"


def test_model_contract_outputs_are_normalized():
    stage = make_stage()
    res = fit(TrainConfig(max_epochs=1, batch_size=64), stage, 0, eval_fn=toy_accuracy(stage),
              verbose=False, dev=CPU)
    m = res.model
    for arr in (m.encode_images(stage.X_eval[:5]), m.encode_texts(stage.desc_eval[0]),
                m.class_prototypes(stage.eval_classes)):
        assert np.allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-5)
    assert m.has_text and m.num_trainable() > 0


def test_test_stage_runs_fixed_epochs_and_never_evaluates():
    stage = make_stage(name="test")
    called = []
    res = fit(TrainConfig(epochs=3, batch_size=64), stage, 0, eval_fn=lambda m: called.append(1) or 0.0,
              verbose=False, dev=CPU)
    assert len(res.history) == 3 and res.best_epoch == 3 and not called


def test_early_stopping_restores_best_epoch():
    stage = make_stage()
    scores = iter([0.5, 0.9, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4])
    res = fit(TrainConfig(max_epochs=8, patience=3, batch_size=64), stage, 0,
              eval_fn=lambda m: next(scores), verbose=False, dev=CPU)
    assert res.best_epoch == 2 and res.best_score == 0.9 and len(res.history) == 5


def test_ablation_knobs_and_linear_head():
    stage = make_stage()
    cfg = TrainConfig(desc_per_image=1, image_fraction=0.5, img_hidden=0, max_epochs=2, batch_size=64)
    res = fit(cfg, stage, 0, eval_fn=toy_accuracy(stage), verbose=False, dev=CPU)
    assert cfg.name == "infonce_lstm_linear" and len(res.history) == 2


def test_same_seed_same_result():
    stage = make_stage()
    cfg = TrainConfig(max_epochs=2, batch_size=64)
    a = fit(cfg, stage, 1, eval_fn=toy_accuracy(stage), verbose=False, dev=CPU).history
    b = fit(cfg, stage, 1, eval_fn=toy_accuracy(stage), verbose=False, dev=CPU).history
    assert [h["loss"] for h in a] == [h["loss"] for h in b]


def test_record_adds_linear_head_models_for_test_runs(tmp_path):
    """b_runs record: linear-head ablation (d) models join the test-run list with median epochs."""
    from scripts.b_runs import MODELS, TEST_EXTRAS, record_training_length
    from zsl.results import save_result
    base = {m: TrainConfig(method="mse" if m.startswith("mse") else "infonce",
                           text="bow" if m.endswith("bow") else "lstm", lr=3e-4) for m in MODELS}
    experiments = {m: (m, cfg) for m, cfg in base.items()}
    for key, (experiment, parent) in TEST_EXTRAS.items():
        experiments[key] = (experiment, TrainConfig(**{**base[parent].to_dict(), "img_hidden": 0}))
    for key, (experiment, cfg) in experiments.items():
        for seed, best in zip((0, 1, 2), (9, 15, 12)):
            save_result(experiment, "val", seed, {"acc": 0.5 + seed / 100, "p50": None, "r1": None,
                        "r5": None, "r10": None}, cfg.to_dict(), 10, best_epoch=best, root=tmp_path,
                        extra={"seen_acc": 0.4, "threads": 3})
    selected = {m: {"config": cfg.to_dict()} for m, cfg in base.items()}
    out = record_training_length(selected, root=tmp_path, out=tmp_path / "b_selected.json")
    assert set(out) == set(MODELS) | set(TEST_EXTRAS)
    for key in out:
        assert out[key]["test_epochs"] == 12 and out[key]["val_best_epochs"] == [9, 15, 12]
        assert out[key]["val_threads"] == 3
    assert out["infonce_lstm_linear"]["config"]["img_hidden"] == 0
    assert out["infonce_lstm_linear"]["derived_from"] == "infonce_lstm"
    assert out["infonce_bow_linear"]["val_experiment"] == "b_ablation_d_infonce_bow_linear"
