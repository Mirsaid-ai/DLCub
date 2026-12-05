"""Role B, steps 2-4, all on the 50 validation classes (test classes are never loaded).

  select       Step 2a: pick the best tuning setting per model from results/b_tune_* (highest
               mean accuracy over seeds) and write results/b_selected.json.
  confirm      Step 2b: rerun each selected model with seeds 0, 1, 2, saving embeddings,
               predictions and checkpoints (A's helpers, so C can add retrieval metrics without
               retraining). Records unseen and seen-class accuracy.
  record       Step 2c: once all confirm runs exist, store each model's training length for the
               final test runs in b_selected.json (median best epoch over the 3 seeds). Also adds
               the linear-head models of ablation (d) once their 3 seeds exist: the team agreed on
               Dec 4 to run them on test as well, so ablation (d) has test numbers.
  ablation-a   Step 3: multi-positive InfoNCE with the selected InfoNCE-LSTM settings, seeds 0-2.
               Compared with the confirmed standard InfoNCE-LSTM runs on seen and unseen classes.
  ablation-d   Step 4: linear image head (img_hidden=0) with the selected InfoNCE settings, for
               LSTM and BoW, seeds 0-2. With BoW both sides are linear, so it isolates the
               objective (InfoNCE vs CCA) from the nonlinearity of the image head and the LSTM.

Every subcommand takes --shard i/n to split runs across processes and skips finished runs.
Seen-class accuracy: held-out images of the 100 training classes (test_seen_loc, filtered by
A's loader), classified among those 100 classes with prototypes from training descriptions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zsl.data import load_stage  # noqa: E402
from zsl.predictions import predict_classes, save_predictions  # noqa: E402
from zsl.results import RESULTS_DIR, load_results, save_result  # noqa: E402
from zsl.train import TrainConfig, fit  # noqa: E402
from scripts.run_cca import _tmp_accuracy  # noqa: E402
from scripts.tune_b import PREFIX, make_eval_fn  # noqa: E402
from scripts.validation_artifacts import collect_embeddings, save_checkpoint, save_embeddings  # noqa: E402

SELECTED = RESULTS_DIR / "b_selected.json"
MODELS = ("infonce_lstm", "infonce_bow", "mse_lstm")
SEEDS = (0, 1, 2)
# extra models for the final test runs: key -> (validation experiment, selected model it modifies)
TEST_EXTRAS = {"infonce_lstm_linear": ("b_ablation_d_infonce_lstm_linear", "infonce_lstm"),
               "infonce_bow_linear": ("b_ablation_d_infonce_bow_linear", "infonce_bow")}


# --------------------------------------------------------------------------- step 2a: select

def select(root: Path = RESULTS_DIR) -> dict:
    groups: dict[str, list] = {}
    for rec in load_results(split="val", root=root):
        if rec["experiment"].startswith(PREFIX):
            groups.setdefault(rec["experiment"], []).append(rec)
    best: dict[str, dict] = {}
    for experiment, recs in groups.items():
        cfg = TrainConfig(**recs[0]["config"])
        accs = np.array([r["metrics"]["acc"] for r in recs])
        candidate = {"tuning_experiment": experiment, "config": cfg.to_dict(),
                     "tuning_seeds": len(accs), "tuning_mean_acc": float(accs.mean()),
                     "tuning_sd_acc": float(accs.std(ddof=1)) if len(accs) > 1 else None}
        current = best.get(cfg.name)
        if current is None or (candidate["tuning_seeds"], candidate["tuning_mean_acc"]) > (
                current["tuning_seeds"], current["tuning_mean_acc"]):
            best[cfg.name] = candidate
    missing = set(MODELS) - best.keys()
    assert not missing, f"no tuning results for {sorted(missing)}"
    selected = {m: best[m] for m in MODELS}
    SELECTED.write_text(json.dumps(selected, indent=2))
    return selected


def load_selected() -> dict:
    assert SELECTED.exists(), "run `python scripts/b_runs.py select` first"
    return json.loads(SELECTED.read_text())


# --------------------------------------------------------------------------- one validation run

def val_run(experiment: str, cfg: TrainConfig, seed: int, stage, eval_fn, scope: str,
            tag: str, root: Path = RESULTS_DIR) -> dict:
    path = root / experiment / "val" / f"seed{seed}.json"
    if path.exists() and json.loads(path.read_text())["config"] == cfg.to_dict():
        print(f"keeping {experiment} seed {seed}", flush=True)
        return json.loads(path.read_text())
    started = time.perf_counter()
    result = fit(cfg, stage, seed, eval_fn=eval_fn, verbose=False)
    model = result.model
    arrays = collect_embeddings(model, stage)
    unseen_pred = arrays["proto_y"][(arrays["img_emb"] @ arrays["protos"].T).argmax(axis=1)]
    unseen_acc = _tmp_accuracy(stage.y_eval, unseen_pred, stage.eval_classes)
    seen_pred = predict_classes(model, stage.X_seen_heldout, stage.fit_classes)
    seen_acc = _tmp_accuracy(stage.y_seen_heldout, seen_pred, stage.fit_classes)
    emb_path = save_embeddings(experiment, seed, arrays, config=cfg.to_dict())
    ckpt_path = save_checkpoint(experiment, seed, result, cfg)
    pred_path = save_predictions(experiment, "val", seed, stage.files_eval, stage.y_eval,
                                 unseen_pred, root=root, class_ids=stage.eval_classes)
    save_result(experiment, "val", seed,
                {"acc": unseen_acc, "p50": None, "r1": None, "r5": None, "r10": None},
                cfg.to_dict(), model.num_trainable(), best_epoch=result.best_epoch,
                history=result.history, root=root,
                extra={"role": "B", "step": tag, "metrics_scope": scope, "test_evaluated": False,
                       "seen_acc": seen_acc, "seen_images": int(len(stage.y_seen_heldout)),
                       "seen_classes": int(len(stage.fit_classes)),
                       "chance_acc": 1.0 / len(stage.eval_classes),
                       "chance_seen_acc": 1.0 / len(stage.fit_classes),
                       "pending_metrics": ["p50", "r1", "r5", "r10"],
                       "embeddings_file": emb_path.relative_to(ROOT).as_posix(),
                       "checkpoint_file": ckpt_path.relative_to(ROOT).as_posix(),
                       "predictions_file": pred_path.name,
                       "fit_seconds": round(time.perf_counter() - started, 1),
                       "device": str(model.device), "threads": torch.get_num_threads()})
    print(f"{experiment} seed {seed}: unseen {unseen_acc:.4f} seen {seen_acc:.4f} "
          f"best epoch {result.best_epoch} ({time.perf_counter() - started:.0f}s)", flush=True)
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- run lists

def runs_for(command: str, selected: dict) -> list[tuple[str, TrainConfig, int]]:
    cfg_of = {m: TrainConfig(**selected[m]["config"]) for m in MODELS}
    if command == "confirm":
        jobs = [(m, cfg_of[m]) for m in MODELS]
    elif command == "ablation-a":
        jobs = [("b_ablation_a_multipos_lstm", replace(cfg_of["infonce_lstm"], method="multipos"))]
    elif command == "ablation-d":
        jobs = [("b_ablation_d_infonce_lstm_linear", replace(cfg_of["infonce_lstm"], img_hidden=0)),
                ("b_ablation_d_infonce_bow_linear", replace(cfg_of["infonce_bow"], img_hidden=0))]
    else:
        raise ValueError(command)
    return [(name, cfg, seed) for seed in SEEDS for name, cfg in jobs]


def _validation_summary(recs: list[dict]) -> dict:
    epochs = [r["best_epoch"] for r in sorted(recs, key=lambda r: r["seed"])]
    acc = np.array([r["metrics"]["acc"] for r in recs])
    seen = np.array([r["extra"]["seen_acc"] for r in recs])
    return {"test_epochs": int(np.median(epochs)), "val_best_epochs": epochs,
            "val_acc_mean": float(acc.mean()), "val_acc_sd": float(acc.std(ddof=1)),
            "val_seen_acc_mean": float(seen.mean()), "num_trainable": recs[0]["num_trainable"],
            # CPU results reproduce exactly only with the same thread count
            "val_threads": recs[0]["extra"].get("threads")}


def record_training_length(selected: dict, root: Path = RESULTS_DIR, out: Path = SELECTED) -> dict:
    """After confirm (and ablation-d): store each test-run model's epoch count and validation scores.

    test_epochs is the median best epoch over seeds 0-2; the test stage trains for exactly that many
    epochs (TrainConfig.epochs) with no evaluation during training."""
    for m in MODELS:
        recs = load_results(m, "val", root=root)
        if len(recs) < len(SEEDS):
            continue
        selected[m].update({"val_experiment": m, **_validation_summary(recs)})
    for key, (experiment, base) in TEST_EXTRAS.items():
        recs = load_results(experiment, "val", root=root)
        if len(recs) < len(SEEDS):
            continue
        cfg = TrainConfig(**recs[0]["config"])
        assert cfg.name == key and all(r["config"] == recs[0]["config"] for r in recs), experiment
        # same settings as the selected base model, only the image head differs
        assert {k: v for k, v in cfg.to_dict().items() if k != "img_hidden"} == \
            {k: v for k, v in selected[base]["config"].items() if k != "img_hidden"}, experiment
        selected[key] = {"val_experiment": experiment, "derived_from": base, "ablation": "d",
                         "config": cfg.to_dict(), **_validation_summary(recs)}
    out.write_text(json.dumps(selected, indent=2))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("select", "confirm", "record", "ablation-a", "ablation-d"))
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.command == "select":
        for m, s in select().items():
            sd = f" +/- {s['tuning_sd_acc'] * 100:.2f}" if s["tuning_sd_acc"] is not None else ""
            print(f"{m}: {s['tuning_experiment']}  {s['tuning_mean_acc'] * 100:.2f}{sd} "
                  f"({s['tuning_seeds']} seeds)")
        return
    if args.command == "record":          # rerun after parallel confirm shards have all finished
        for m, s in record_training_length(load_selected()).items():
            print(m, {k: s.get(k) for k in ("test_epochs", "val_best_epochs", "val_acc_mean", "val_seen_acc_mean")})
        return
    torch.set_num_threads(args.threads)
    selected = load_selected()
    index, count = (int(x) for x in args.shard.split("/"))
    jobs = [j for i, j in enumerate(runs_for(args.command, selected)) if i % count == index]
    stage = load_stage("val")
    assert stage.name == "val"
    eval_fn, scope = make_eval_fn(stage)
    for name, cfg, seed in jobs:
        val_run(name, cfg, seed, stage, eval_fn, scope, tag=args.command)


if __name__ == "__main__":
    main()
