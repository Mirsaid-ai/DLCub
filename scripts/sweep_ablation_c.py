"""Prepare ablation (c): LSTM/BoW x 1/2/5/10 descriptions x 25/50/100% images x seeds 0/1/2.

The 72 runs use owner B's TrainConfig and fit without changing their implementations.
Training is disabled by default. The standard --run path requires owner C's
evaluator. Explicit --accuracy-only uses the documented temporary per-class
accuracy while caching embeddings so C can add retrieval metrics without training
again. Only the val stage is supported.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zsl import metrics  # noqa: E402
from zsl.data import assert_no_test_classes, load_raw, load_stage  # noqa: E402
from zsl.predictions import predict_classes, save_predictions  # noqa: E402
from zsl.results import METRIC_KEYS, RESULTS_DIR, save_result  # noqa: E402
from zsl.train import TrainConfig, fit, subsample_images, zero_shot_accuracy  # noqa: E402
from scripts.run_cca import _tmp_accuracy  # noqa: E402
from scripts.validation_artifacts import (collect_embeddings, metric_inputs,
                                          save_checkpoint, save_embeddings)  # noqa: E402

TEXT_ENCODERS = ("lstm", "bow")
DESCRIPTION_COUNTS = (1, 2, 5, 10)
IMAGE_FRACTIONS = (0.25, 0.5, 1.0)
SEEDS = (0, 1, 2)
ROOT = Path(__file__).resolve().parents[1]


def build_runs(base: TrainConfig | None = None, batch: str = "full") -> list[tuple[str, int, TrainConfig]]:
    """Enumerate matched comparisons while preserving every nonswept training setting."""
    base = TrainConfig() if base is None else base
    if base.method == "class" or base.epochs is not None:
        raise ValueError("Ablation (c) requires a text method with validation early stopping")
    if batch not in ("full", "main", "interior"):
        raise ValueError("Unknown ablation batch")
    runs = []
    for text, count, fraction, seed in product(TEXT_ENCODERS, DESCRIPTION_COUNTS, IMAGE_FRACTIONS, SEEDS):
        on_axis = fraction == 1.0 or count == 10
        if (batch == "main" and not on_axis) or (batch == "interior" and on_axis):
            continue
        cfg = replace(base, text=text, desc_per_image=count, image_fraction=fraction)
        fraction_name = format(fraction, "g").replace(".", "p")
        experiment = f"ablation_c_{cfg.name}_d{count}_f{fraction_name}"
        runs.append((experiment, seed, cfg))
    return runs


def require_metrics_ready() -> None:
    """Check owner C's evaluator on synthetic arrays before loading data or starting training."""
    identity = np.eye(50, dtype=np.float32)
    labels = np.arange(50)
    try:
        result = metrics.evaluate(identity, labels, identity, labels)
    except NotImplementedError as exc:
        raise RuntimeError("Ablation (c) is blocked: owner C must implement zsl.metrics.evaluate first. "
                           "No training has started.") from exc
    missing = set(METRIC_KEYS) - result.keys()
    if missing or result["acc"] is None or not np.isfinite(result["acc"]):
        raise RuntimeError(f"Owner C's evaluator is incomplete (missing keys: {sorted(missing)})")


def run_ablation(base: TrainConfig, root: Path = RESULTS_DIR, *, accuracy_only: bool = False,
                 texts=TEXT_ENCODERS, counts=DESCRIPTION_COUNTS, fractions=IMAGE_FRACTIONS,
                 seeds=SEEDS, batch: str = "full", resume: bool = False) -> None:
    """Run owner A's validation comparisons; cache outputs when using temporary accuracy."""
    if not accuracy_only:
        require_metrics_ready()
    runs = [(name, seed, cfg) for name, seed, cfg in build_runs(base, batch)
            if cfg.text in texts and cfg.desc_per_image in counts
            and cfg.image_fraction in fractions and seed in seeds]
    if not runs:
        raise ValueError("No runs match the selected ablation settings")
    if resume:
        pending = []
        for name, seed, cfg in runs:
            path = Path(root) / name / "val" / f"seed{seed}.json"
            if not path.exists():
                pending.append((name, seed, cfg))
                continue
            record = json.loads(path.read_text())
            if record["config"] != cfg.to_dict():
                raise ValueError(f"Cannot resume {name}: saved configuration differs")
            for key in ("embeddings_file", "checkpoint_file"):
                if not (ROOT / record["extra"].get(key, "missing")).is_file():
                    raise ValueError(f"Cannot resume {name}: missing {key}")
            with np.load(ROOT / record["extra"]["embeddings_file"], allow_pickle=False) as cache:
                required = {"img_emb", "img_y", "protos", "proto_y", "txt_emb", "txt_img_idx",
                            "eval_classes", "stage_name", "seed", "config"}
                if not required.issubset(cache.files) or int(cache["seed"]) != seed:
                    raise ValueError(f"Cannot resume {name}: incomplete embedding metadata")
                if json.loads(str(cache["config"])) != cfg.to_dict():
                    raise ValueError(f"Cannot resume {name}: embedding configuration differs")
            print(f"Keeping completed {name}, seed={seed}", flush=True)
        runs = pending
        if not runs:
            return
    stage, raw = load_stage("val"), load_raw()
    if accuracy_only:
        def eval_fn(model):
            """Temporary accuracy-only early stopping until owner C's evaluator lands."""
            predicted = predict_classes(model, stage.X_eval, stage.eval_classes)
            return _tmp_accuracy(stage.y_eval, predicted, stage.eval_classes)
    else:
        eval_fn = zero_shot_accuracy(stage)
    for experiment, seed, cfg in runs:
        assert_no_test_classes(raw, stage.fit_classes)
        assert_no_test_classes(raw, stage.y_train)
        print(f"Starting {experiment}, seed={seed}", flush=True)
        started = time.perf_counter()
        result = fit(cfg, stage, seed, eval_fn=eval_fn)
        fit_seconds = time.perf_counter() - started
        model = result.model
        arrays = collect_embeddings(model, stage)
        prediction = arrays["proto_y"][(arrays["img_emb"] @ arrays["protos"].T).argmax(axis=1)]
        if accuracy_only:
            scores = {"acc": _tmp_accuracy(stage.y_eval, prediction, stage.eval_classes),
                      "p50": None, "r1": None, "r5": None, "r10": None,
                      "chance_acc": 1.0 / len(stage.eval_classes)}
        else:
            scores = metrics.evaluate(**metric_inputs(arrays))
        embedding_path = save_embeddings(experiment, seed, arrays, config=cfg.to_dict())
        checkpoint_path = save_checkpoint(experiment, seed, result, cfg)
        predictions_path = save_predictions(experiment, "val", seed, stage.files_eval,
                                            stage.y_eval, prediction, root=root,
                                            class_ids=stage.eval_classes)
        save_result(
            experiment, "val", seed, scores, cfg.to_dict(), model.num_trainable(),
            best_epoch=result.best_epoch, history=result.history, root=root,
            extra={
                "ablation": "c", "selection_split": "val", "test_evaluated": False,
                "best_score": result.best_score,
                "best_epoch_at_cap": result.best_epoch == cfg.max_epochs,
                "fit_images": len(subsample_images(stage.y_train, cfg.image_fraction,
                                                     np.random.default_rng(seed))),
                "fit_classes": len(stage.fit_classes), "eval_images": len(stage.y_eval),
                "predictions_file": predictions_path.name,
                "metrics_scope": "temporary_per_class_top1_only" if accuracy_only else "shared_evaluator",
                "pending_metrics": ["p50", "r1", "r5", "r10"] if accuracy_only else [],
                "embeddings_file": embedding_path.relative_to(ROOT).as_posix(),
                "checkpoint_file": checkpoint_path.relative_to(ROOT).as_posix(),
                "fit_seconds": fit_seconds,
                "wall_seconds": time.perf_counter() - started,
                "device": str(model.device),
            },
        )
        print(f"Finished {experiment}, seed={seed}, acc={scores['acc']:.6f}, "
              f"best_epoch={result.best_epoch}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Start the explicitly selected validation runs")
    parser.add_argument("--accuracy-only", action="store_true", help="Use temporary accuracy and cache retrieval inputs")
    parser.add_argument("--batch", choices=("full", "main", "interior"), default="main",
                        help="Main is the required 36-run one-factor plan; interior is optional")
    parser.add_argument("--resume", action="store_true", help="Keep matching runs with complete cached artifacts")
    parser.add_argument("--texts", nargs="+", choices=TEXT_ENCODERS, default=list(TEXT_ENCODERS))
    parser.add_argument("--desc-counts", nargs="+", type=int, choices=DESCRIPTION_COUNTS, default=list(DESCRIPTION_COUNTS))
    parser.add_argument("--image-fractions", nargs="+", type=float, choices=IMAGE_FRACTIONS, default=list(IMAGE_FRACTIONS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--method", choices=("infonce", "multipos", "mse"), default="infonce")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--output-root", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    base = TrainConfig(method=args.method, lr=args.lr, batch_size=args.batch_size,
                       max_epochs=args.max_epochs, patience=args.patience)
    if not args.run:
        plan = [{"experiment": name, "seed": seed, "config": cfg.to_dict()}
                for name, seed, cfg in build_runs(base, args.batch)
                if cfg.text in args.texts and cfg.desc_per_image in args.desc_counts
                and cfg.image_fraction in args.image_fractions and seed in args.seeds]
        print(json.dumps({"status": "plan_only", "runs": plan}, indent=2))
        return
    run_ablation(base, root=args.output_root, accuracy_only=args.accuracy_only,
                 texts=args.texts, counts=args.desc_counts,
                 fractions=args.image_fractions, seeds=args.seeds, batch=args.batch, resume=args.resume)


if __name__ == "__main__":
    main()
