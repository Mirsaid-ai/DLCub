"""Train and score the attribute MLP on the 100/50 validation split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Match the other experiment scripts when launched by filename.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.validation_artifacts import collect_embeddings, metric_inputs  # noqa: E402
from zsl.data import Stage, load_stage  # noqa: E402
from zsl.metrics import evaluate  # noqa: E402
from zsl.predictions import save_predictions  # noqa: E402
from zsl.results import RESULTS_DIR, save_result  # noqa: E402
from zsl.train import TrainConfig, fit, zero_shot_accuracy  # noqa: E402


def run_seed(stage: Stage, cfg: TrainConfig, seed: int, output_root: Path) -> None:
    result = fit(cfg, stage, seed, eval_fn=zero_shot_accuracy(stage), dev=torch.device("cpu"))

    # fit() has restored the weights from the best validation epoch.
    arrays = collect_embeddings(result.model, stage)
    scores = evaluate(**metric_inputs(arrays))
    similarity = arrays["img_emb"] @ arrays["protos"].T
    predicted = arrays["proto_y"][similarity.argmax(axis=1)]

    predictions = save_predictions(
        cfg.name, stage.name, seed, stage.files_eval, stage.y_eval, predicted,
        root=output_root, class_ids=stage.eval_classes,
    )
    path = save_result(
        cfg.name, stage.name, seed, scores, cfg.to_dict(), result.model.num_trainable(),
        best_epoch=result.best_epoch, history=result.history, root=output_root,
        extra={
            "role": "C",
            "attributes": "original_att / 100",
            "device": str(result.model.device),
            "threads": torch.get_num_threads(),
            "not_applicable_metrics": ["r1", "r5", "r10"],
            "predictions_file": predictions.name,
        },
    )
    print(f"Seed {seed}: top-1 {scores['acc']:.2%}, P@50 {scores['p50']:.2%}, "
          f"best epoch {result.best_epoch}. Saved {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(0, 1, 2), choices=(0, 1, 2))
    parser.add_argument("--output-root", type=Path, default=RESULTS_DIR,
                        help="Results directory (default: results/)")
    args = parser.parse_args()

    torch.set_num_threads(3)
    stage = load_stage("val")
    cfg = TrainConfig(method="class")
    for seed in dict.fromkeys(args.seeds):
        run_seed(stage, cfg, seed, args.output_root)


if __name__ == "__main__":
    main()
