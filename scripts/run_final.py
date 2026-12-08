"""Rehearse the shared evaluation pipeline or run a frozen final refit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.validation_artifacts import collect_stage_embeddings, metric_inputs  # noqa: E402
from zsl.cca import PCACCA  # noqa: E402
from zsl.data import Stage, load_stage  # noqa: E402
from zsl.metrics import evaluate  # noqa: E402
from zsl.predictions import save_predictions  # noqa: E402
from zsl.results import RESULTS_DIR, load_results, save_result  # noqa: E402
from zsl.train import TrainConfig, fit, zero_shot_accuracy  # noqa: E402


SEEDS = (0, 1, 2)
CCA_KEYS = ("n_img_pca", "n_other_pca", "n_components", "reg", "side")
DRY_RUN_MODELS = ("infonce_bow", "attr_mlp")


def attribute_config(split: str, root: Path = RESULTS_DIR) -> dict:
    if split == "val":
        return TrainConfig(method="class").to_dict()
    records = load_results("attr_mlp", "val", root=root)
    if sorted(row["seed"] for row in records) != list(SEEDS):
        raise ValueError("Final attribute MLP requires saved validation runs for seeds 0, 1, and 2.")
    config = records[0]["config"]
    if TrainConfig(**config).name != "attr_mlp" or any(row["config"] != config for row in records):
        raise ValueError("Attribute validation runs must use one shared attribute MLP configuration.")
    epochs = [row["best_epoch"] for row in records]
    if any(not isinstance(epoch, int) or epoch < 1 for epoch in epochs):
        raise ValueError("Attribute validation runs must record positive best epochs.")
    return {**config, "epochs": int(median(epochs))}


def evaluation_configs(split: str, keys: list[str], b_selected: dict, a_selected: dict,
                       attribute_pca: int | None, attr_validation: Path = RESULTS_DIR) -> dict:
    configs = {}
    for key in keys:
        if key in a_selected:
            config = dict(a_selected[key]["config"])
            if split == "test" and key == "pcacca_attr":
                if attribute_pca is None:
                    raise ValueError("Confirm A's final attribute PCA size and pass --attribute-pca 99 or 128.")
                config["n_other_pca"] = attribute_pca
        elif key == "attr_mlp":
            config = attribute_config(split, attr_validation)
        else:
            entry = b_selected[key]
            config = dict(entry["config"])
            if split == "test":
                epochs = entry.get("test_epochs")
                if not isinstance(epochs, int) or epochs < 1:
                    raise ValueError(f"{key} needs a positive validation-selected test_epochs value.")
                config["epochs"] = epochs
        configs[key] = config
    return configs


def run_one(stage: Stage, name: str, config: dict, seed: int, root: Path) -> None:
    folder = root / name / stage.name
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / f".seed{seed}.running"
    lock.mkdir()
    try:
        filenames = [f"seed{seed}{suffix}" for suffix in (".json", "_predictions.npz", "_embeddings.npz")]
        if any((folder / filename).exists() for filename in filenames):
            raise FileExistsError(f"Existing artifacts for {name}/{stage.name}/seed{seed}.")
        if "side" in config:
            model = PCACCA(**{key: config[key] for key in CCA_KEYS}, name=name).fit_stage(stage)
            best_epoch, history = None, []
            extra = {"effective_img_pca": model.effective_img_pca,
                     "effective_other_pca": model.effective_other_pca,
                     "effective_components": model.effective_components}
        else:
            callback = zero_shot_accuracy(stage) if stage.name == "val" else None
            trained = fit(TrainConfig(**config), stage, seed, eval_fn=callback,
                          dev=torch.device("cpu"), verbose=False)
            model, best_epoch, history = trained.model, trained.best_epoch, trained.history
            extra = {"device": str(model.device), "threads": torch.get_num_threads()}

        arrays = collect_stage_embeddings(model, stage)
        scores = evaluate(**metric_inputs(arrays))
        predicted = arrays["proto_y"][(arrays["img_emb"] @ arrays["protos"].T).argmax(axis=1)]
        if not model.has_text:
            extra["not_applicable_metrics"] = ["r1", "r5", "r10"]

        with TemporaryDirectory(dir=folder) as tmp:
            work = Path(tmp)
            prediction_path = save_predictions(
                name, stage.name, seed, stage.files_eval, stage.y_eval, predicted,
                root=work, class_ids=stage.eval_classes,
            )
            embeddings_path = work / f"seed{seed}_embeddings.npz"
            np.savez_compressed(embeddings_path, **arrays)
            metrics_path = save_result(
                name, stage.name, seed, scores, config, model.num_trainable(),
                best_epoch=best_epoch, history=history, root=work,
                extra={**extra, "fit_classes": len(stage.fit_classes),
                       "eval_images": len(stage.y_eval), "predictions_file": prediction_path.name,
                       "embeddings_file": embeddings_path.name},
            )
            for path in (prediction_path, embeddings_path, metrics_path):
                path.replace(folder / path.name)
        print(f"{name}/{stage.name}/seed{seed}: top-1 {scores['acc']:.2%}, "
              f"P@50 {scores['p50']:.2%}", flush=True)
    finally:
        lock.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--models", nargs="+", help="Model names from the selection files, attr_mlp, or all.")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument("--attribute-pca", type=int, choices=(99, 128),
                        help="Team-confirmed attribute PCA width for the test refit.")
    parser.add_argument("--selection-root", type=Path, default=RESULTS_DIR,
                        help="Directory with b_selected.json and cca_val_selection.json.")
    parser.add_argument("--attribute-validation-root", type=Path,
                        help="Directory with attr_mlp/val runs, defaulting to --selection-root.")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()

    b_selected = json.loads((args.selection_root / "b_selected.json").read_text())
    a_entries = json.loads((args.selection_root / "cca_val_selection.json").read_text())["selected"]
    a_selected = {f"pcacca_{side}": entry for side, entry in a_entries.items()}
    names = [*a_selected, *b_selected, "attr_mlp"]
    if unknown := set(args.models or ()) - {*names, "all"}:
        parser.error(f"Unknown models: {', '.join(sorted(unknown))}. Choose from {', '.join(names)}, all.")

    requested = args.models or (["all"] if args.split == "test" else DRY_RUN_MODELS)
    keys = names if "all" in requested else list(dict.fromkeys(requested))
    seeds = list(dict.fromkeys(args.seeds or (SEEDS if args.split == "test" else (0,))))
    root = args.output_root or (RESULTS_DIR if args.split == "test"
                                else RESULTS_DIR.parent / "data" / "cache" / "final_dry_run")
    try:
        configs = evaluation_configs(args.split, keys, b_selected, a_selected, args.attribute_pca,
                                     args.attribute_validation_root or args.selection_root)
        torch.set_num_threads(3)
        stage = load_stage(args.split)
        print(f"{stage.name}: {len(stage.fit_classes)} fit species, {len(stage.eval_classes)} "
              f"evaluation species, {len(stage.y_eval)} gallery photos", flush=True)
        for name, config in configs.items():
            # A's linear fits are deterministic and have no training seeds.
            for seed in ((0,) if "side" in config else seeds):
                run_one(stage, name, config, seed, root)
    except (ValueError, FileExistsError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
