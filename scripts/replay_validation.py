from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.a_result_io import load_run_records
from scripts.validation_artifacts import collect_embeddings, metric_inputs
from zsl.data import load_stage
from zsl.metrics import evaluate
from zsl.results import RESULTS_DIR, save_result
from zsl.train import TrainConfig, fit


def main():
    parser = argparse.ArgumentParser(description="Regenerate validation metrics at each saved best epoch.")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--embeddings-root", type=Path,
                        help="Save validation embeddings under the original experiment names.")
    args = parser.parse_args()
    selected = json.loads((RESULTS_DIR / "b_selected.json").read_text())
    sources = {name: entry["val_experiment"] for name, entry in selected.items()}
    sources["b_ablation_a_multipos_lstm"] = "b_ablation_a_multipos_lstm"
    names = args.models or list(sources)
    stage = load_stage("val")
    for name in names:
        experiment = sources[name]
        records = load_run_records(experiment, "val")
        if sorted(row["seed"] for row in records) != [0, 1, 2]:
            raise ValueError(f"Expected three original validation runs for {experiment}")
        for row in records:
            seed, epoch = row["seed"], row["best_epoch"]
            output = args.output_root / name / "val" / f"seed{seed}.json"
            cache = (args.embeddings_root / experiment / "val" / f"seed{seed}.npz"
                     if args.embeddings_root is not None else None)
            if output.exists() and (cache is None or cache.exists()):
                continue
            torch.set_num_threads(row["extra"]["threads"])
            cfg = TrainConfig(**{**row["config"], "max_epochs": epoch})
            trained = fit(cfg, stage, seed, verbose=False, dev=torch.device("cpu"))
            arrays = collect_embeddings(trained.model, stage)
            scores = evaluate(**metric_inputs(arrays))
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache, **arrays)
            save_result(name, "val", seed, scores, row["config"], trained.model.num_trainable(),
                        best_epoch=epoch, history=trained.history, root=args.output_root,
                        extra={"source_experiment": experiment,
                               "original_validation_acc": row["metrics"]["acc"],
                               "device": "cpu", "threads": torch.get_num_threads(),
                               "replayed_validation_epoch": True})
            print(f"{name} seed {seed}: top-1 {scores['acc']:.2%} "
                  f"(original {row['metrics']['acc']:.2%}), P@50 {scores['p50']:.2%}", flush=True)


if __name__ == "__main__":
    main()
