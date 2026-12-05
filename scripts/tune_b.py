"""Role B, step 1: tune the three description models on the 50 validation classes.

Grid (every setting runs with seeds 0 and 1):
  infonce_lstm, infonce_bow   lr {1e-3, 3e-4} x img_input {l2, zscore, raw} x weight_decay {0.01, 0.1}
  mse_lstm                    lr {1e-3, 3e-4} x weight_decay {0.01, 0.1}
                              (its image side is the fixed whitened PCA, so img_input does not apply)
Everything else is the spec default: batch 256, at most 100 epochs, early stopping on validation
zero-shot accuracy with patience 5, learnable temperature starting at 0.07, all 10 descriptions.

Only load_stage("val") is used; test classes are never loaded. Each run writes
results/b_tune_<model>_<setting>/val/seed<k>.json, including its per-epoch learning curve.
A run whose JSON already exists with the same config is skipped, so the script can be stopped,
restarted and split across processes:

    python scripts/tune_b.py --shard 0/3 --threads 3      (and 1/3, 2/3 in parallel)
    python scripts/tune_b.py --summary                    (table of mean +/- sd per setting)

Selection metric: per-class top-1 accuracy. Until owner C's zsl.metrics.evaluate exists, this uses
A's temporary per-class accuracy (scripts/run_cca._tmp_accuracy); it switches automatically.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zsl import metrics  # noqa: E402
from zsl.data import load_stage  # noqa: E402
from zsl.predictions import predict_classes  # noqa: E402
from zsl.results import RESULTS_DIR, load_results, save_result  # noqa: E402
from zsl.train import TrainConfig, fit, zero_shot_accuracy  # noqa: E402
from scripts.run_cca import _tmp_accuracy  # noqa: E402

PREFIX = "b_tune_"
LRS = (1e-3, 3e-4)
IMG_INPUTS = ("l2", "zscore", "raw")
WEIGHT_DECAYS = (0.01, 0.1)
SEEDS = (0, 1)


def fmt(x: float) -> str:
    return format(x, "g").replace(".", "p")


def experiment_name(cfg: TrainConfig) -> str:
    setting = f"lr{fmt(cfg.lr)}_wd{fmt(cfg.weight_decay)}"
    if cfg.method != "mse":
        setting = f"lr{fmt(cfg.lr)}_{cfg.img_input}_wd{fmt(cfg.weight_decay)}"
    return f"{PREFIX}{cfg.name}_{setting}"


def build_runs() -> list[tuple[str, int, TrainConfig]]:
    """All (experiment, seed, config). Seed 0 of every setting comes first, so a partial sweep
    already covers the whole grid once."""
    configs = [TrainConfig(method="infonce", text=text, lr=lr, img_input=inp, weight_decay=wd)
               for text, lr, inp, wd in product(("lstm", "bow"), LRS, IMG_INPUTS, WEIGHT_DECAYS)]
    configs += [TrainConfig(method="mse", text="lstm", lr=lr, weight_decay=wd)
                for lr, wd in product(LRS, WEIGHT_DECAYS)]
    return [(experiment_name(cfg), seed, cfg) for seed in SEEDS for cfg in configs]


def c_evaluator_ready() -> bool:
    eye, labels = np.eye(50, dtype=np.float32), np.arange(50)
    try:
        return metrics.evaluate(eye, labels, eye, labels).get("acc") is not None
    except NotImplementedError:
        return False


def make_eval_fn(stage):
    if c_evaluator_ready():
        return zero_shot_accuracy(stage), "shared_evaluator"

    def temporary(model) -> float:
        predicted = predict_classes(model, stage.X_eval, stage.eval_classes)
        return _tmp_accuracy(stage.y_eval, predicted, stage.eval_classes)
    return temporary, "temporary_per_class_top1_only"


def already_done(experiment: str, seed: int, cfg: TrainConfig, root: Path) -> bool:
    path = root / experiment / "val" / f"seed{seed}.json"
    return path.exists() and json.loads(path.read_text())["config"] == cfg.to_dict()


def run(shard: tuple[int, int], threads: int, root: Path, limit_epochs: int | None) -> None:
    torch.set_num_threads(threads)
    index, count = shard
    runs = [r for i, r in enumerate(build_runs()) if i % count == index]
    runs = [r for r in runs if not already_done(*r, root)]
    print(f"shard {index}/{count}: {len(runs)} runs to do", flush=True)
    if not runs:
        return
    stage = load_stage("val")
    assert stage.name == "val"
    eval_fn, scope = make_eval_fn(stage)
    for experiment, seed, cfg in runs:
        if limit_epochs:                       # smoke tests only
            cfg = TrainConfig(**{**cfg.to_dict(), "max_epochs": limit_epochs})
        started = time.perf_counter()
        result = fit(cfg, stage, seed, eval_fn=eval_fn, verbose=False)
        seconds = time.perf_counter() - started
        save_result(experiment, "val", seed,
                    {"acc": result.best_score, "p50": None, "r1": None, "r5": None, "r10": None},
                    cfg.to_dict(), result.model.num_trainable(), best_epoch=result.best_epoch,
                    history=result.history, root=root,
                    extra={"role": "B", "step": "tuning", "metrics_scope": scope,
                           "test_evaluated": False, "fit_seconds": round(seconds, 1),
                           "device": str(result.model.device), "threads": threads,
                           "chance_acc": 1.0 / len(stage.eval_classes)})
        print(f"[{index}/{count}] {experiment} seed {seed}: acc {result.best_score:.4f} "
              f"best epoch {result.best_epoch} ({seconds:.0f}s)", flush=True)


def summary(root: Path, out: Path | None) -> str:
    rows = {}
    for rec in load_results(split="val", root=root):
        if rec["experiment"].startswith(PREFIX):
            rows.setdefault(rec["experiment"], []).append(rec)
    by_model: dict[str, list] = {}
    for experiment, recs in rows.items():
        cfg = recs[0]["config"]
        model = TrainConfig(**cfg).name
        accs = np.array([r["metrics"]["acc"] for r in recs]) * 100
        by_model.setdefault(model, []).append((
            accs.mean(), accs.std(ddof=1) if len(accs) > 1 else float("nan"), len(accs),
            cfg["lr"], cfg["img_input"] if cfg["method"] != "mse" else "-", cfg["weight_decay"],
            "/".join(str(r["best_epoch"]) for r in sorted(recs, key=lambda r: r["seed"]))))
    lines = ["# Role B tuning on validation classes (chance 2.00%)", "",
             "Mean per-class top-1 accuracy over seeds; sorted best first within each model.", ""]
    for model in sorted(by_model):
        lines += [f"## {model}", "", "| lr | image input | weight decay | accuracy (%) | seeds | best epochs |",
                  "| ---: | --- | ---: | ---: | ---: | --- |"]
        for mean, sd, n, lr, inp, wd, epochs in sorted(by_model[model], key=lambda r: -r[0]):
            spread = f" +/- {sd:.2f}" if n > 1 else ""
            lines.append(f"| {lr:g} | {inp} | {wd:g} | {mean:.2f}{spread} | {n} | {epochs} |")
        lines.append("")
    text = "\n".join(lines)
    if out:
        out.write_text(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th run starting at i")
    parser.add_argument("--threads", type=int, default=3, help="torch CPU threads for this process")
    parser.add_argument("--output-root", type=Path, default=RESULTS_DIR)
    parser.add_argument("--summary", action="store_true", help="print and save the summary table")
    parser.add_argument("--limit-epochs", type=int, default=None, help="smoke test only")
    parser.add_argument("--list", action="store_true", help="list the runs without training")
    args = parser.parse_args()
    if args.list:
        for experiment, seed, _ in build_runs():
            print(experiment, seed)
        return
    if args.summary:
        print(summary(args.output_root, args.output_root / "b_tuning_summary.md"))
        return
    index, count = (int(x) for x in args.shard.split("/"))
    run((index, count), args.threads, args.output_root, args.limit_epochs)


if __name__ == "__main__":
    main()
