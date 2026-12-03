"""Prepare ablation (c): LSTM/BoW x 1/2/5/10 descriptions x 25/50/100% images x seeds 0/1/2.

The 72 runs use owner B's TrainConfig and fit without changing their implementations.
Training is disabled by default. After owner C implements zsl.metrics.evaluate,
explicitly run: python scripts/sweep_ablation_c.py --run
Early stopping uses the real C evaluator through B's zero_shot_accuracy callback.
No temporary metric substitute is used here, and only the val stage is supported.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zsl import metrics  # noqa: E402
from zsl.data import assert_no_test_classes, load_raw, load_stage  # noqa: E402
from zsl.predictions import predict_classes, save_predictions  # noqa: E402
from zsl.results import METRIC_KEYS, RESULTS_DIR, save_result  # noqa: E402
from zsl.train import TrainConfig, fit, subsample_images, zero_shot_accuracy  # noqa: E402

TEXT_ENCODERS = ("lstm", "bow")
DESCRIPTION_COUNTS = (1, 2, 5, 10)
IMAGE_FRACTIONS = (0.25, 0.5, 1.0)
SEEDS = (0, 1, 2)


def build_runs(base: TrainConfig | None = None) -> list[tuple[str, int, TrainConfig]]:
    """Enumerate matched comparisons while preserving every nonswept training setting."""
    base = TrainConfig() if base is None else base
    if base.method == "class" or base.epochs is not None:
        raise ValueError("Ablation (c) requires a text method with validation early stopping")
    runs = []
    for text, count, fraction, seed in product(TEXT_ENCODERS, DESCRIPTION_COUNTS, IMAGE_FRACTIONS, SEEDS):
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


def run_ablation(base: TrainConfig, root: Path = RESULTS_DIR) -> None:
    """Run the planned validation comparisons only after the shared evaluator is ready."""
    require_metrics_ready()
    runs = build_runs(base)
    stage, raw = load_stage("val"), load_raw()
    eval_fn = zero_shot_accuracy(stage)
    eval_tokens = [tokens for descriptions in stage.desc_eval for tokens in descriptions]
    text_image_indices = np.repeat(np.arange(len(stage.y_eval)),
                                   [len(descriptions) for descriptions in stage.desc_eval])
    for experiment, seed, cfg in runs:
        assert_no_test_classes(raw, stage.fit_classes)
        assert_no_test_classes(raw, stage.y_train)
        print(f"Starting {experiment}, seed={seed}", flush=True)
        result = fit(cfg, stage, seed, eval_fn=eval_fn)
        model = result.model
        scores = metrics.evaluate(
            model.encode_images(stage.X_eval), stage.y_eval,
            model.class_prototypes(stage.eval_classes), stage.eval_classes,
            txt_emb=model.encode_texts(eval_tokens), txt_img_idx=text_image_indices,
        )
        prediction = predict_classes(model, stage.X_eval, stage.eval_classes)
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
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Start training only after owner C's evaluator lands")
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
                for name, seed, cfg in build_runs(base)]
        print(json.dumps({"status": "plan_only", "runs": plan}, indent=2))
        return
    run_ablation(base, root=args.output_root)


if __name__ == "__main__":
    main()
