"""Validate PCA+CCA on the 100/50 training/validation class split only.

Example: python scripts/run_cca.py --side both --image-pca 32 --components 32 --reg 0.01
Retrieval metrics remain uncomputed until owner C supplies zsl.metrics.evaluate.
This script never loads the test stage or selects settings on test classes.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zsl.cca import PCACCA  # noqa: E402
from zsl.data import Raw, Stage, load_raw, load_stage  # noqa: E402
from zsl.predictions import predict_classes, save_predictions  # noqa: E402
from zsl.results import RESULTS_DIR, save_result  # noqa: E402
from scripts.a_result_io import load_run_records as load_results
from zsl.text import MAX_TOKENS, MIN_COUNT  # noqa: E402

IMAGE_GRID = (32, 64, 128, 256)
CANONICAL_GRID = (8, 16, 32, 64, 99, 128)
REG_GRID = (0.001, 0.01, 0.1)


def _tmp_accuracy(y_true: np.ndarray, y_pred: np.ndarray, class_ids: np.ndarray) -> float:
    """Temporary stand-in for zsl.metrics.evaluate (owner: C), which is still a stub.

    Computes per-class top-1 only, so the PCA+CCA pipeline can be validated end to end
    before C's module lands. Delete this and call zsl.metrics.evaluate once it exists.
    """
    y_true, y_pred, class_ids = np.asarray(y_true), np.asarray(y_pred), np.asarray(class_ids)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape or class_ids.ndim != 1:
        raise ValueError("Labels and candidate classes must be aligned one-dimensional arrays")
    if not len(class_ids) or len(np.unique(class_ids)) != len(class_ids):
        raise ValueError("Candidate classes must be nonempty and unique")
    if not np.isin(y_true, class_ids).all() or not np.isin(y_pred, class_ids).all():
        raise ValueError("Labels must belong to the evaluation classes")
    scores = []
    for class_id in class_ids:
        mask = y_true == class_id
        if not mask.any():
            raise ValueError(f"No evaluation images for class {class_id}")
        scores.append(float(np.mean(y_pred[mask] == class_id)))
    return float(np.mean(scores))


def experiment_name(side: str, n_img_pca: int, n_other_pca: int,
                    n_components: int, reg: float) -> str:
    strength = format(reg, ".8g").replace(".", "p").replace("+", "")
    return f"pcacca_{side}_i{n_img_pca}_o{n_other_pca}_k{n_components}_reg{strength}"


def save_validation(model: PCACCA, stage: Stage, root: Path, seconds: float) -> Path:
    """Save honest accuracy-only results and predictions using the shared result schema."""
    if stage.name != "val":
        raise ValueError("This development script only evaluates the validation stage")
    prediction = predict_classes(model, stage.X_eval, stage.eval_classes)
    acc = _tmp_accuracy(stage.y_eval, prediction, stage.eval_classes)
    config = {
        "side": model.side, "n_img_pca": model.n_img_pca,
        "n_other_pca": model.n_other_pca, "n_components": model.n_components,
        "reg": model.reg, "selection_split": "val", "split_files": "xlsa17_split1",
        "attributes": "original_att / 100", "text_pca": "centered",
        "max_tokens": MAX_TOKENS, "min_count": MIN_COUNT, "solver_seed": 0,
    }
    experiment = experiment_name(model.side, model.n_img_pca, model.n_other_pca,
                                 model.n_components, model.reg)
    predictions_path = save_predictions(experiment, "val", 0, stage.files_eval,
                                        stage.y_eval, prediction, root=root,
                                        class_ids=stage.eval_classes)
    path = save_result(
        experiment, "val", 0,
        {"acc": acc, "p50": None, "r1": None, "r5": None, "r10": None,
         "chance_acc": 1.0 / len(stage.eval_classes)},
        config, num_trainable=0, root=root,
        extra={
            "metrics_scope": "temporary_per_class_top1_only",
            "pending_metrics": ["p50", "r1", "r5", "r10"] if model.has_text else ["p50"],
            "not_applicable_metrics": [] if model.has_text else ["r1", "r5", "r10"],
            "effective_img_pca": model.effective_img_pca,
            "effective_other_pca": model.effective_other_pca,
            "effective_components": model.effective_components,
            "attribute_rank_bound": None if model.has_text else len(stage.fit_classes) - 1,
            "canonical_correlations": model.canonical_correlations[:model.effective_components].tolist(),
            "fit_images": len(stage.y_train), "eval_images": len(stage.y_eval),
            "fit_classes": len(stage.fit_classes), "eval_classes": len(stage.eval_classes),
            "fit_seconds": seconds, "predictions_file": predictions_path.name,
        },
    )
    print(f"{experiment}: acc={acc:.6f} ({100 * acc:.2f}%), "
          f"d={model.effective_components}, fit={seconds:.1f}s", flush=True)
    return path


def run_once(stage: Stage, raw: Raw, side: str, n_img_pca: int, n_other_pca: int,
             n_components: int, reg: float, root: Path = RESULTS_DIR) -> Path:
    if stage.name != "val":
        raise ValueError("This development script only fits the validation stage")
    started = time.perf_counter()
    model = PCACCA(n_img_pca, n_other_pca, n_components, reg, side=side).fit_stage(stage, raw)
    return save_validation(model, stage, root, time.perf_counter() - started)


def _with_components(model: PCACCA, n_components: int) -> PCACCA:
    """Reuse the first k CCA directions, renormalizing individual embeddings at inference.

    PCA and the full CCA SVD do not depend on the requested canonical truncation.
    Keeping a shallow model copy also recomputes text prototypes from the newly
    normalized sentence embeddings, rather than incorrectly slicing old prototypes.
    """
    if not 1 <= n_components <= model.effective_components:
        raise ValueError("Requested truncation exceeds the fitted canonical directions")
    result = copy.copy(model)
    result.n_components = result.effective_components = n_components
    result.Wx, result.Wy = model.Wx[:, :n_components], model.Wy[:, :n_components]
    return result


def _selection_key(record: dict) -> tuple:
    config = record["config"]
    return (-record["metrics"]["acc"], config["n_img_pca"], config["n_components"], config["reg"])


def summarize(experiments: list[str], root: Path) -> dict:
    """Generate tables and selected settings exclusively from the saved run JSON files."""
    wanted = set(experiments)
    records = [row for row in load_results(split="val", root=root) if row["experiment"] in wanted]
    if len(records) != len(wanted):
        raise ValueError("Saved results are missing or duplicated")
    records.sort(key=lambda row: (row["config"]["side"], row["config"]["n_img_pca"],
                                  row["config"]["n_components"], row["config"]["reg"]))
    fields = ["experiment", "side", "image_pca", "other_pca", "canonical_requested",
              "canonical_effective", "reg", "acc", "chance_acc", "attribute_rank_bound"]
    with (root / "cca_val_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in records:
            cfg, extra = row["config"], row["extra"]
            writer.writerow({
                "experiment": row["experiment"], "side": cfg["side"],
                "image_pca": cfg["n_img_pca"], "other_pca": extra["effective_other_pca"],
                "canonical_requested": cfg["n_components"],
                "canonical_effective": extra["effective_components"], "reg": cfg["reg"],
                "acc": row["metrics"]["acc"], "chance_acc": row["metrics"]["chance_acc"],
                "attribute_rank_bound": extra["attribute_rank_bound"],
            })
    selected = {}
    sides = sorted({row["config"]["side"] for row in records})
    for side in sides:
        best = min((row for row in records if row["config"]["side"] == side), key=_selection_key)
        selected[side] = {"experiment": best["experiment"], "config": best["config"],
                          "val_acc": best["metrics"]["acc"],
                          "effective_components": best["extra"]["effective_components"]}
    selection = {
        "selection_split": "val", "trials": len(records), "selected": selected,
        "criterion": "Maximum per-class top-1; ties prefer smaller image PCA, k, then reg",
        "image_grid": sorted({row["config"]["n_img_pca"] for row in records}),
        "canonical_grid": sorted({row["config"]["n_components"] for row in records}),
        "reg_grid": sorted({row["config"]["reg"] for row in records}),
        "metrics_scope": "temporary_per_class_top1_only", "test_evaluated": False,
    }
    (root / "cca_val_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    lines = ["# PCA+CCA validation sweep", "",
             "Generated from per-run JSON files. Accuracy is mean per-class top-1.", "",
             "| Image PCA | Description accuracy | Attribute accuracy |",
             "| --- | --- | --- |"]
    for dimension in selection["image_grid"]:
        scores = []
        for side in ("desc", "attr"):
            candidates = [row for row in records
                          if row["config"]["side"] == side and row["config"]["n_img_pca"] == dimension]
            scores.append(f"{100 * min(candidates, key=_selection_key)['metrics']['acc']:.2f}%"
                          if candidates else "Not run")
        lines.append(f"| {dimension} | {' | '.join(scores)} |")
    lines.extend(["", "Each cell selects canonical dimension and regularization on validation classes.", ""])
    for side, best in selected.items():
        cfg = best["config"]
        lines.append(f"- {side}: image PCA {cfg['n_img_pca']}, other PCA requested {cfg['n_other_pca']}, "
                     f"canonical {best['effective_components']}, reg {cfg['reg']}, "
                     f"validation accuracy {100 * best['val_acc']:.2f}%.")
    lines.extend(["", "Chance accuracy: 2%. Attribute rank bound: 99 on val, 149 after test-stage refitting.",
                  "No test metrics have been produced. Retrieval metrics await owner C.", ""])
    (root / "cca_val_sweep.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(selection, indent=2), flush=True)
    return selection


def run_sweep(stage: Stage, raw: Raw, sides: tuple[str, ...] = ("desc", "attr"),
              n_other_pca: int = 128, components: tuple[int, ...] = CANONICAL_GRID,
              regs: tuple[float, ...] = REG_GRID, image_dims: tuple[int, ...] = IMAGE_GRID,
              root: Path = RESULTS_DIR) -> dict:
    """Select PCA dimension, ridge strength and canonical truncation on validation only."""
    if stage.name != "val":
        raise ValueError("Hyperparameter selection requires the validation stage")
    if not components or min(components) < 1 or not regs or not image_dims:
        raise ValueError("Sweep grids must be nonempty with positive canonical dimensions")
    experiments = []
    for side in sides:
        for dimension in image_dims:
            for reg in regs:
                started = time.perf_counter()
                model = PCACCA(dimension, n_other_pca, max(components), reg, side=side).fit_stage(stage, raw)
                seconds = time.perf_counter() - started
                candidates = [k for k in sorted(set(components)) if k <= model.effective_components]
                if not candidates:
                    raise ValueError("No canonical grid value fits the effective dimensions")
                for k in candidates:
                    path = save_validation(_with_components(model, k), stage, root, seconds)
                    experiments.append(path.parent.parent.name)
    return summarize(experiments, Path(root))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("desc", "attr", "both"), default="both")
    parser.add_argument("--image-pca", type=int, default=32)
    parser.add_argument("--other-pca", type=int, default=128)
    parser.add_argument("--components", type=int, default=32)
    parser.add_argument("--reg", type=float, default=0.01)
    parser.add_argument("--output-root", type=Path, default=RESULTS_DIR)
    parser.add_argument("--sweep", action="store_true", help="Scan image PCA 32/64/128/256 on val")
    parser.add_argument("--canonical-grid", type=int, nargs="+", default=list(CANONICAL_GRID))
    parser.add_argument("--reg-grid", type=float, nargs="+", default=list(REG_GRID))
    args = parser.parse_args()
    stage, raw = load_stage("val"), load_raw()
    sides = ("desc", "attr") if args.side == "both" else (args.side,)
    if args.sweep:
        run_sweep(stage, raw, sides=sides, n_other_pca=args.other_pca,
                  components=tuple(args.canonical_grid), regs=tuple(args.reg_grid), root=args.output_root)
        return
    for side in sides:
        run_once(stage, raw, side, args.image_pca, args.other_pca,
                 args.components, args.reg, root=args.output_root)


if __name__ == "__main__":
    main()
