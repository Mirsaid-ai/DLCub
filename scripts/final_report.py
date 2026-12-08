"""Generate final report tables, prediction-overlap counts, and figures from saved runs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts.a_result_io import load_run_records
from scripts.make_tables import aggregate, latex_value
from zsl.data import IMAGE_DIR, TEXT_DIR
from zsl.predictions import load_predictions
from zsl.results import RESULTS_DIR


LABELS = {
    "pcacca_desc": "PCA+CCA (descriptions)",
    "pcacca_attr": "PCA+CCA (attributes)",
    "infonce_lstm": "InfoNCE + LSTM",
    "infonce_bow": "InfoNCE + BoW",
    "mse_lstm": "MSE + LSTM",
    "attr_mlp": "Attribute MLP",
    "infonce_lstm_linear": "InfoNCE + LSTM (linear)",
    "infonce_bow_linear": "InfoNCE + BoW (linear)",
}
METRICS = {"acc": "Top-1", "p50": "P@50", "r1": "R@1", "r5": "R@5", "r10": "R@10"}


def results_by_model(root: Path, split: str, replay: Path, final: Path, attr_validation: Path) -> tuple[dict, dict]:
    a_configs = json.loads((root / "cca_val_selection.json").read_text())["selected"]
    grouped = {}
    for model in LABELS:
        linear = model.startswith("pcacca_")
        if split == "val" and linear:
            experiment = a_configs[model.removeprefix("pcacca_")]["experiment"]
            records = load_run_records(experiment, split, root, include_retrieval=True)
        elif split == "test":
            records = load_run_records(model, split, final)
        else:
            source = attr_validation if model == "attr_mlp" else replay
            records = load_run_records(model, split, source)
        seeds = [0] if linear else [0, 1, 2]
        if sorted(row["seed"] for row in records) != seeds:
            raise ValueError(f"{split}/{model} needs seeds {seeds}.")
        row, = aggregate(records)
        if any(row[f"{key}_status"] == "Pending" for key in METRICS):
            raise ValueError(f"{split}/{model} is missing a metric.")
        grouped[model] = row
        if model == "infonce_lstm":
            # The text model defines chance for all metrics, including instance retrieval.
            chance = {key: records[0]["metrics"][f"chance_{key}"] for key in METRICS}
    return grouped, chance


def write_tables(val: dict, test: dict, chance: dict, root: Path) -> None:
    tables = root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    best = max(test, key=lambda model: test[model]["acc_mean"])
    numbers = [
        rf"\newcommand{{\finalBestName}}{{{LABELS[best]}}}",
        rf"\newcommand{{\finalBestAcc}}{{{100*test[best]['acc_mean']:.2f}}}",
        rf"\newcommand{{\finalDescAcc}}{{{100*test['pcacca_desc']['acc_mean']:.2f}}}",
        rf"\newcommand{{\finalAttrAcc}}{{{100*test['pcacca_attr']['acc_mean']:.2f}}}",
        rf"\newcommand{{\finalMlpP}}{{{100*test['attr_mlp']['p50_mean']:.2f}}}",
        rf"\newcommand{{\finalLstmR}}{{{100*test['infonce_lstm']['r10_mean']:.2f}}}",
        rf"\newcommand{{\finalMseR}}{{{100*test['mse_lstm']['r10_mean']:.2f}}}",
    ]
    (tables / "final_numbers.tex").write_text("\n".join(numbers) + "\n")
    for split, rows in (("val", val), ("test", test)):
        lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
                 "Model & " + " & ".join(METRICS.values()) + r" & Params \\",
                 r"\midrule"]
        for model, row in rows.items():
            values = [latex_value(row, metric) for metric in METRICS]
            lines.append(" & ".join([LABELS[model], *values, f"{row['num_trainable']:,}"]) + r" \\")
        baseline = [f"{100 * chance[split][key]:.2f}" for key in METRICS]
        lines.extend((r"\midrule", " & ".join(["Chance", *baseline, "--"]) + r" \\",
                      r"\bottomrule", r"\end{tabular}"))
        (tables / f"final_{split}.tex").write_text("\n".join(lines) + "\n")
    for key, label in METRICS.items():
        lines = [r"\begin{table}[!ht]", r"\centering\small",
                 rf"\caption{{Validation and test {label} (\%).}}",
                 r"\begin{tabular}{@{}lrr@{}}", r"\toprule", r"Model & Validation & Test \\",
                 r"\midrule"]
        for model in LABELS:
            values = [latex_value(rows[model], key) for rows in (val, test)]
            lines.append(" & ".join([LABELS[model], *values]) + r" \\")
        baseline = [f"{100 * chance[split][key]:.2f}" for split in ("val", "test")]
        lines.extend((r"\midrule", " & ".join(["Chance", *baseline]) + r" \\",
                      r"\bottomrule", r"\end{tabular}", r"\end{table}"))
        (tables / f"final_{key}.tex").write_text("\n".join(lines) + "\n")


def compare_modalities(root: Path) -> tuple[dict, dict]:
    desc = load_predictions("pcacca_desc", "test", 0, root)
    attr = load_predictions("pcacca_attr", "test", 0, root)
    attr_by_file = {name: (int(y), int(pred)) for name, y, pred in
                    zip(attr["image_files"], attr["y_true"], attr["y_pred"])}
    if not (len(attr_by_file) == len(attr["image_files"]) == len(desc["image_files"])
            and set(desc["image_files"]) == set(attr_by_file)):
        raise ValueError("Description and attribute predictions need the same unique filenames.")
    rows = np.asarray([attr_by_file[name] for name in desc["image_files"]])
    if not np.array_equal(rows[:, 0], desc["y_true"]):
        raise ValueError("Saved ground truth disagrees between modalities.")
    y = desc["y_true"]
    correct_desc = desc["y_pred"] == y
    correct_attr = rows[:, 1] == y
    counts = {
        "both_correct": int((correct_desc & correct_attr).sum()),
        "description_only_correct": int((correct_desc & ~correct_attr).sum()),
        "attribute_only_correct": int((correct_attr & ~correct_desc).sum()),
        "both_wrong": int((~correct_desc & ~correct_attr).sum()),
    }
    names = {int(c): str(desc["image_files"][y == c][0]).split("/")[0].split(".", 1)[-1]
             for c in desc["class_ids"]}
    per_class = [{"species": names[int(c)], "images": int((y == c).sum()),
                  "description_accuracy": float(correct_desc[y == c].mean()),
                  "attribute_accuracy": float(correct_attr[y == c].mean())}
                 for c in desc["class_ids"]]
    per_class.sort(key=lambda row: row["description_accuracy"] - row["attribute_accuracy"], reverse=True)
    union_size = len(y) - counts["both_correct"]
    counts["shared_error_jaccard"] = counts["both_wrong"] / union_size if union_size else 0.0
    ids = {name: class_id for class_id, name in names.items()}
    examples = []
    for row, one_correct in ((per_class[0], correct_desc & ~correct_attr),
                             (per_class[-1], correct_attr & ~correct_desc)):
        candidates = np.flatnonzero((y == ids[row["species"]]) & one_correct)
        if candidates.size == 0:
            continue
        index = min(candidates, key=lambda i: desc["image_files"][i])
        file = str(desc["image_files"][index])
        lines = (TEXT_DIR / Path(file).with_suffix(".txt")).read_text().splitlines()
        examples.append({
            "image_file": file,
            "species": row["species"],
            "description_prediction": names[int(desc["y_pred"][index])],
            "attribute_prediction": names[int(rows[index, 1])],
            "caption": next(line.strip() for line in lines if line.strip()),
        })
    return {"comparison": ["pcacca_desc", "pcacca_attr"], "counts": counts,
            "per_class": per_class, "examples": examples}, names


def modality_examples_figure(examples: list[dict], figures: Path) -> None:
    fig, axes = plt.subplots(1, len(examples), figsize=(7.2, 3.2), squeeze=False)
    fig.subplots_adjust(top=.88, bottom=.28, wspace=.15)
    for axis, example in zip(axes[0], examples):
        with Image.open(IMAGE_DIR / example["image_file"]) as photo:
            axis.imshow(photo.convert("RGB"))
        axis.set_axis_off()
        box = axis.get_position(original=True)
        center = (box.x0 + box.x1) / 2
        fig.text(center, .94, example["species"].replace("_", " "), ha="center",
                 fontsize=11, fontweight="semibold")
        for key, label, ypos in (("description_prediction", "Descriptions", .25),
                                  ("attribute_prediction", "Attributes", .19)):
            correct = example[key] == example["species"]
            prediction = example[key].replace("_", " ")
            fig.text(center, ypos, f"{label}: {prediction}", ha="center", va="top",
                     color="#176443" if correct else "#9b3329", fontsize=9)
        fig.text(center, .11, fill(f"“{example['caption']}”", 46), ha="center", va="top", fontsize=8)
    fig.savefig(figures / "final_modality_examples.pdf", bbox_inches="tight")
    plt.close(fig)


def confusion_figure(final: Path, figures: Path, names: dict) -> None:
    models = ("pcacca_desc", "pcacca_attr")
    pairs = []
    for model in models:
        p = load_predictions(model, "test", 0, final)
        confusions = Counter((int(y), int(pred)) for y, pred in zip(p["y_true"], p["y_pred"]) if y != pred)
        pairs.append((p, confusions))
    combined = pairs[0][1] + pairs[1][1]
    shown = list(dict.fromkeys(c for pair, _ in combined.most_common() for c in pair))[:6]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.35), layout="constrained")
    labels = [names[c].replace("_", " ") for c in shown]
    for axis, model, (predictions, _) in zip(axes, models, pairs):
        y, pred = predictions["y_true"], predictions["y_pred"]
        matrix = np.array([[np.mean(pred[y == c] == g) for g in shown] for c in shown])
        image = axis.imshow(matrix * 100, vmin=0, vmax=100, cmap="Blues")
        axis.set_xticks(range(len(shown)), labels, rotation=50, ha="right", fontsize=7)
        axis.set_yticks(range(len(shown)), labels, fontsize=7)
        axis.set_title(LABELS[model], fontsize=10)
        axis.set_xlabel("Predicted species")
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                if value >= .01:
                    axis.text(j, i, f"{100*value:.0f}", ha="center", va="center",
                              fontsize=7, color="white" if value >= .50 else "#12304c")
    axes[0].set_ylabel("True species")
    fig.colorbar(image, ax=axes, shrink=.78, label="Percent of true species")
    fig.savefig(figures / "final_confusion.pdf")
    plt.close(fig)


def retrieval_figure(root: Path, final: Path, figures: Path) -> None:
    cache = final / "pcacca_desc" / "test" / "seed0_embeddings.npz"
    with np.load(cache, allow_pickle=False) as archive:
        a = {key: archive[key] for key in ("txt_emb", "img_emb", "txt_img_idx", "image_files")}
    by_query = {}
    seen = np.zeros(len(a["image_files"]), dtype=int)
    for query, source in enumerate(a["txt_img_idx"]):
        caption_no = seen[source]
        seen[source] += 1
        ranked = np.argsort(-(a["txt_emb"][query] @ a["img_emb"].T), kind="stable")
        rank = int(np.flatnonzero(ranked == source)[0])
        outcome = "hit" if rank == 0 else "miss" if rank >= 4 else None
        if outcome and outcome not in by_query:
            by_query[outcome] = (source, caption_no, rank, ranked[:4])
        if len(by_query) == 2:
            break
    if len(by_query) != 2:
        raise ValueError("Could not find both a rank-1 hit and a miss for the retrieval figure.")
    fig, axes = plt.subplots(2, 5, figsize=(8.5, 4.0))
    fig.subplots_adjust(left=.02, right=.98, bottom=.04, top=.85, wspace=.06, hspace=.48)
    cases = []
    for row, (outcome, (source, caption_no, rank, top)) in enumerate(sorted(by_query.items())):
        files = a["image_files"]
        source_file = str(files[source])
        text = (TEXT_DIR / Path(source_file).with_suffix(".txt")).read_text()
        caption = [line.strip() for line in text.splitlines() if line.strip()][caption_no]
        cases.append({"query_image": source_file, "caption": caption, "rank": rank + 1,
                      "retrieved_images": files[top].tolist()})
        for col, idx in enumerate([source, *top]):
            axis = axes[row, col]
            with Image.open(IMAGE_DIR / str(files[idx])) as image:
                axis.imshow(image.convert("RGB"))
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title("Source" if col == 0 else f"Rank {col}", fontsize=8)
            for spine in axis.spines.values():
                spine.set_color("#147652" if col and idx == source else "#c5cbd4")
                spine.set_linewidth(2 if col and idx == source else .5)
        fig.text(.02, .98 - row * .47, fill(f"Caption ({outcome}, source rank {rank+1}): {caption}", 108),
                 va="top", fontsize=8)
    fig.savefig(figures / "final_retrieval.pdf")
    plt.close(fig)
    (root / "final_retrieval_examples.json").write_text(json.dumps(cases, indent=2) + "\n")


def write_overlap(analysis: dict, root: Path) -> None:
    (root / "final_error_overlap.json").write_text(json.dumps(analysis, indent=2) + "\n")
    counts = analysis["counts"]
    classes = analysis["per_class"]
    advantages = []
    for row in (classes[0], classes[-1]):
        name = row["species"].replace("_", r"\ ")
        advantages.append(f"{name} ({row['images']} photos, "
                          f"{row['description_accuracy']:.0%} vs. {row['attribute_accuracy']:.0%})"
                          .replace("%", r"\%"))
    tex = [
        rf"Both models were correct on {counts['both_correct']:,} images and both were wrong on "
        rf"{counts['both_wrong']:,}. Only descriptions were correct on {counts['description_only_correct']:,} "
        rf"images and only attributes on {counts['attribute_only_correct']:,}. "
        rf"Shared failures accounted for {100*counts['shared_error_jaccard']:.1f}\% of the union of errors.",
        "The largest per-species advantage for descriptions was " + advantages[0] +
        "; the largest advantage for attributes was " + advantages[1] + ".",
    ]
    (root / "tables" / "final_overlap.tex").write_text("\n".join(tex) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_DIR,
                        help="Directory with A's CCA selection and validation results.")
    parser.add_argument("--validation-root", type=Path, help="Directory with B's validation replays.")
    parser.add_argument("--attribute-validation-root", type=Path,
                        help="Directory with attr_mlp/val runs, defaulting to --results-root.")
    parser.add_argument("--test-root", type=Path, help="Directory with test runs and embeddings.")
    parser.add_argument("--output-root", type=Path, help="Destination, defaulting to --results-root.")
    args = parser.parse_args()
    root = args.results_root
    replay = args.validation_root or root / "validation_replay"
    final = args.test_root or root
    attr_validation = args.attribute_validation_root or root
    output = args.output_root or root
    val, val_chance = results_by_model(root, "val", replay, final, attr_validation)
    test, test_chance = results_by_model(root, "test", replay, final, attr_validation)
    write_tables(val, test, {"val": val_chance, "test": test_chance}, output)
    analysis, names = compare_modalities(final)
    write_overlap(analysis, output)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    confusion_figure(final, figures, names)
    modality_examples_figure(analysis["examples"], figures)
    retrieval_figure(output, final, figures)


if __name__ == "__main__":
    main()
