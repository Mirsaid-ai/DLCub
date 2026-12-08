"""Generate owner A's validation figures, cap audit and discussion from result JSON."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.make_tables import aggregate
from scripts.sweep_ablation_c import build_runs
from zsl.results import RESULTS_DIR
from scripts.a_result_io import load_run_records as load_results
from scripts.paired_stats import c_interpretation

COLORS = {"lstm": "#20639B", "bow": "#C56628", "desc": "#20639B", "attr": "#C56628"}


def finish(fig, name, save=True):
    folder = RESULTS_DIR / "figures"
    folder.mkdir(exist_ok=True)
    fig.tight_layout()
    if save:
        fig.savefig(folder / f"{name}.png", dpi=180)
        fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot_pca(axis, rows):
    for side, label, marker in (("desc", "Descriptions", "o"), ("attr", "Attributes", "s")):
        subset = [row for row in rows if row["config"]["side"] == side]
        dims = sorted({row["config"]["n_img_pca"] for row in subset})
        best = [100 * max(row["metrics"]["acc"] for row in subset
                         if row["config"]["n_img_pca"] == dim) for dim in dims]
        axis.plot(dims, best, marker=marker, color=COLORS[side], label=label)
    axis.set_xscale("log", base=2)
    axis.set_xticks(dims, labels=[str(dim) for dim in dims])
    axis.set(xlabel="Image PCA dimensions", title="Image PCA sweep")
    axis.legend()


def plot_ridge(axis, rows):
    attr = [row for row in rows if row["config"]["side"] == "attr"]
    regs = sorted({row["config"]["reg"] for row in attr})
    axis.semilogx(regs, [100 * max(row["metrics"]["acc"] for row in attr
                                  if row["config"]["reg"] == reg) for reg in regs],
                  "s-", color=COLORS["attr"])
    axis.set(xlabel="Ridge strength", title="Attribute PCA+CCA ridge sweep")


def plot_training_ablation(axis, rows, variable, values, fixed, xlabel):
    for encoder, label, marker in (("lstm", "LSTM", "o"), ("bow", "BoW", "s")):
        means, stds = [], []
        for value in values:
            chosen = [row["metrics"]["acc"] for row in rows
                      if row["config"]["text"] == encoder and row["config"][variable] == value
                      and row["config"][fixed[0]] == fixed[1]]
            assert len(chosen) == 3
            means.append(100 * np.mean(chosen))
            stds.append(100 * np.std(chosen, ddof=1))
        axis.errorbar(values, means, yerr=stds, fmt=f"{marker}-", capsize=3,
                      color=COLORS[encoder], label=label)
    axis.set(xlabel=xlabel, xticks=values)
    axis.legend()


def plot_report_panels(cca, neural, save):
    with plt.rc_context({
        "font.size": 8.5, "axes.titlesize": 9, "axes.titlelocation": "left",
        "axes.titleweight": "bold", "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.5, "lines.markersize": 4.5,
    }):
        for control, filename in ((False, "a_report_pca_captions"), (True, "a_report_validation_controls")):
            fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.35), sharey=True)
            if control:
                plot_ridge(axes[0], cca)
                plot_training_ablation(axes[1], neural, "image_fraction", (0.25, 0.5, 1.0),
                                       ("desc_per_image", 10), "Training images retained")
                axes[1].set_xticks((0.25, 0.5, 1.0), labels=("25%", "50%", "100%"))
                axes[1].set_title("Training image fraction")
            else:
                plot_pca(axes[0], cca)
                plot_training_ablation(axes[1], neural, "desc_per_image", (1, 2, 5, 10),
                                       ("image_fraction", 1.0), "Captions per training image")
                axes[1].set_title("Training caption count")
            axes[0].set_ylabel("Validation top-1 (%)")
            for axis in axes:
                axis.set_axisbelow(True)
                axis.grid(axis="y", color="#dbe2ea", linewidth=0.6)
            finish(fig, filename, save)


def main(*, render_figures=True):
    rows = load_results(split="val", include_retrieval=True)
    cca = [row for row in rows if row["experiment"].startswith("pcacca_")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    plot_pca(axes[0], cca)
    plot_ridge(axes[1], cca)
    for axis in axes:
        axis.set_ylabel("Validation per-class top-1 (%)")
        axis.grid(alpha=0.2)
    finish(fig, "a_pca_validation", render_figures)

    planned = {(name, seed) for name, seed, _ in build_runs(batch="main")}
    neural = [row for row in rows if (row["experiment"], row["seed"]) in planned]
    actual = {(row["experiment"], row["seed"]) for row in neural}
    if actual != planned:
        raise ValueError(f"Main batch is incomplete: {len(actual)}/36; PCA figure was generated")
    plot_report_panels(cca, neural, render_figures)
    summaries = {row["experiment"]: row for row in aggregate(neural)}
    groups = defaultdict(list)
    for row in neural:
        groups[row["experiment"]].append(row)
    for variable, values, fixed, figure, xlabel in [
        ("desc_per_image", (1, 2, 5, 10), ("image_fraction", 1.0),
         "a_ablation_descriptions", "Descriptions available per training image"),
        ("image_fraction", (0.25, 0.5, 1.0), ("desc_per_image", 10),
         "a_ablation_images", "Fraction of training images"),
    ]:
        fig, axis = plt.subplots(figsize=(6, 4))
        plot_training_ablation(axis, neural, variable, values, fixed, xlabel)
        axis.set(ylabel="Validation per-class top-1 (%)",
                 title="Mean and sample SD across seeds 0, 1, 2")
        axis.grid(alpha=0.2)
        finish(fig, figure, render_figures)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for axis, encoder in zip(axes, ("lstm", "bow")):
        for count in (1, 2, 5, 10):
            selected = [row for row in neural if row["config"]["text"] == encoder
                        and row["config"]["desc_per_image"] == count
                        and row["config"]["image_fraction"] == 1.0]
            stop = min(len(row["history"]) for row in selected)
            scores = 100 * np.asarray([[epoch["score"] for epoch in row["history"][:stop]]
                                      for row in selected])
            x = np.arange(1, stop + 1)
            line, = axis.plot(x, scores.mean(0), label=f"{count} descriptions")
            axis.fill_between(x, scores.mean(0) - scores.std(0, ddof=1),
                              scores.mean(0) + scores.std(0, ddof=1), color=line.get_color(), alpha=0.12)
        axis.set(xlabel="Epoch (common prefix of all three seeds)", title=encoder.upper())
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Validation per-class top-1 (%)")
    finish(fig, "a_ablation_learning_curves", render_figures)

    cap = {"stage": "val", "runs": len(neural), "max_epochs": 100, "by_encoder": {}}
    for encoder in ("lstm", "bow"):
        selected = [row for row in neural if row["config"]["text"] == encoder]
        cap["by_encoder"][encoder] = {
            "runs": len(selected), "best_epoch_equals_100": sum(row["best_epoch"] == 100 for row in selected),
            "stopped_at_cap": sum(len(row["history"]) == row["config"]["max_epochs"] for row in selected),
            "min_best_epoch": min(row["best_epoch"] for row in selected),
            "max_best_epoch": max(row["best_epoch"] for row in selected),
            "max_last_epoch": max(len(row["history"]) for row in selected)}
    (RESULTS_DIR / "ablation_c_cap_audit.json").write_text(json.dumps(cap, indent=2))
    audit = json.loads((RESULTS_DIR / "a_prototype_audit.json").read_text())
    counts = list(audit["description_sentences_per_class"].values())
    full = {encoder: summaries[f"ablation_c_infonce_{encoder}_d10_f1"] for encoder in ("lstm", "bow")}
    five = {encoder: summaries[f"ablation_c_infonce_{encoder}_d5_f1"] for encoder in ("lstm", "bow")}
    quarter = {encoder: summaries[f"ablation_c_infonce_{encoder}_d10_f0p25"] for encoder in ("lstm", "bow")}
    paired = json.loads((RESULTS_DIR / "a_paired_stats.json").read_text())
    interpretation = c_interpretation(paired) + [
        f"At ten descriptions and all training images, LSTM averages {100 * full['lstm']['acc_mean']:.2f}% "
        f"and BoW {100 * full['bow']['acc_mean']:.2f}% (LSTM minus BoW "
        f"{100 * (full['lstm']['acc_mean'] - full['bow']['acc_mean']):+.2f} percentage points).",
        "Increasing descriptions from one to five improves the mean by "
        + " and ".join(
            f"{100 * (five[encoder]['acc_mean'] - summaries[f'ablation_c_infonce_{encoder}_d1_f1']['acc_mean']):.2f} "
            f"points for {encoder.upper() if encoder == 'lstm' else 'BoW'}"
            for encoder in ("lstm", "bow")) + ".",
        f"Increasing training images from 25% to 100% with ten descriptions improves LSTM by "
        f"{100 * (full['lstm']['acc_mean'] - quarter['lstm']['acc_mean']):.2f} points and BoW by "
        f"{100 * (full['bow']['acc_mean'] - quarter['bow']['acc_mean']):.2f} points."
    ]
    selection = json.loads((RESULTS_DIR / "cca_val_selection.json").read_text())
    retrieval = {side: json.loads((RESULTS_DIR / entry["experiment"] / "val" /
                                   "seed0_retrieval.json").read_text())
                 for side, entry in selection["selected"].items()}
    desc, attr = retrieval["desc"], retrieval["attr"]
    recall_means = [item["r1_mean"] for item in aggregate(rows)
                    if item["r1_mean"] is not None]
    retrieval_discussion = [
        (r"\paragraph{Recognition and class-retrieval rankings.}",
         f"Description PCA+CCA leads attribute PCA+CCA in recognition "
         f"({100 * desc['acc']:.2f}% versus {100 * attr['acc']:.2f}%), "
         f"but attribute PCA+CCA leads in P@50 "
         f"({100 * attr['p50']:.2f}% versus {100 * desc['p50']:.2f}%). "
         "Recognition compares candidate prototypes for each image; P@50 compares images for each "
         "prototype. Their rankings can differ because they measure different ordering tasks."),
        (r"\paragraph{Instance retrieval scale.}",
         f"Across models and settings with cached text embeddings, mean R@1 ranges from "
         f"{100 * min(recall_means):.2f}% to {100 * max(recall_means):.2f}%, "
         f"above the random-ranking reference {100 * desc['chance_r1']:.4f}% "
         f"(one image out of {desc['n_images']:,}). "
         f"Each validation species has {desc['n_images'] / desc['n_classes']:.1f} images on average. "
         "Descriptions often emphasize shared species features, which can explain why class recognition "
         "is easier than identifying the exact source image. This is a possible explanation for the metric gap."),
        (r"\paragraph{P@50 ceiling and metric provenance.}",
         f"The smallest validation class contains {desc['smallest_class']} images, so its maximum P@50 "
         f"is {100 * desc['p50_ceiling']:.0f}%. The class-averaged ceiling, computed as "
         f"the mean of min(class size, 50)/50, is {100 * desc['mean_p50_ceiling']:.2f}%. "
         "These retrieval values come from the temporary scripts/compute_retrieval.py evaluator on "
         "saved validation embeddings. The shared evaluator agreed with the offline evaluator on the "
         "validation rehearsal across all applicable metrics.")
    ]
    lines = ["# Owner A validation results", "", "Generated from saved run JSON. No test evaluation.",
             "Accuracy is mean per-class top-1; error bars and +/- are sample SD over three seeds.",
             "", "| Encoder | Descriptions | Image fraction | Accuracy (%) | Best epochs (seeds 0/1/2) |",
             "| --- | ---: | ---: | ---: | --- |"]
    for name, group in sorted(groups.items()):
        row, cfg = summaries[name], group[0]["config"]
        epochs = "/".join(str(item["best_epoch"]) for item in sorted(group, key=lambda x: x["seed"]))
        lines.append(f"| {cfg['text']} | {cfg['desc_per_image']} | {cfg['image_fraction']:g} | "
                     f"{100 * row['acc_mean']:.2f} +/- {100 * row['acc_std']:.2f} | {epochs} |")
    lines.extend(["", "## Ablation (c) interpretation", "", *interpretation,
                  "", "## Retrieval interpretation", "",
                  *[paragraph for _, paragraph in retrieval_discussion],
                  "", "## Epoch cap evidence", ""])
    for encoder, stats in cap["by_encoder"].items():
        lines.append(f"- {encoder}: best_epoch == 100 in {stats['best_epoch_equals_100']}/{stats['runs']} runs; "
                     f"stopped at the cap in {stats['stopped_at_cap']}/{stats['runs']}; "
                     f"best epochs {stats['min_best_epoch']} to {stats['max_best_epoch']}.")
    lines.extend(["", "## Prototype and fitting audit", "",
                  f"- Description PCA+CCA: {100 * audit['description_acc']:.2f}%; "
                  f"leave-one-image-out: {100 * audit['leave_one_image_out_acc']:.2f}%; "
                  f"change {audit['leave_one_image_out_delta_pp']:+.2f} percentage points.",
                  f"- Uniform-class chance: {100 * audit['chance_acc']:.2f}%.",
                  f"- Validation prototypes use {np.mean(counts):g} descriptions per class on average "
                  f"(range {min(counts)} to {max(counts)}).",
                  "- Actual fitting inputs were intercepted and matched to training-only rows for vocabulary, "
                  "TF-IDF, image PCA, text PCA and CCA. Full class IDs are in a_fit_scope_audit.json.",
                  f"- Attributes at the same selected configuration: original_att/100 "
                  f"{100 * audit['attribute_fraction_acc']:.2f}%; att "
                  f"{100 * audit['attribute_l2_acc']:.2f}%. The L2 input was not retuned.",
                  "", "## Scope and handoff", "",
                  "36 required one-factor runs are complete. The 36 optional interior grid points are not run.",
                  "P@50 and R@1/5/10 have been recovered for A's 38 cached runs with the temporary evaluator. "
                  "These are the development retrieval sidecars used for the selected PCA+CCA baselines. "
                  "Every neural run has a model checkpoint and "
                  "normalized image/text embeddings, prototypes, labels, txt_img_idx and run metadata.",
                  ""])
    (RESULTS_DIR / "a_validation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    report = RESULTS_DIR.parent / "report"
    report.mkdir(exist_ok=True)
    discussion = [
        "% Generated by scripts/make_a_figures.py from saved validation results.",
        r"\paragraph{Ablation (c): encoder and data amount.}",
        *[paragraph.replace("%", r"\%") for paragraph in interpretation],
        *[part.replace("%", r"\%").replace("scripts/compute_retrieval.py", r"\texttt{compute\_retrieval.py}")
          for pair in retrieval_discussion for part in pair],
        r"\paragraph{Validation leakage and prototype audit.}",
        "We intercepted the actual fitting inputs to the vocabulary, TF-IDF, image PCA, text PCA, "
        "and CCA routines. Each matched the training split exactly and covered the same 100 training "
        "classes; no validation or test class entered these fits. The class-description prototype "
        "does use the descriptions attached to validation images, as specified by the evaluation protocol.",
        f"Description PCA+CCA obtained {100 * audit['description_acc']:.2f}\\% per-class top-1 accuracy, "
        f"compared with {100 * audit['chance_acc']:.2f}\\% uniform-class chance. Removing each query image's "
        f"own descriptions from its class prototype gave {100 * audit['leave_one_image_out_acc']:.2f}\\%, "
        f"a change of {audit['leave_one_image_out_delta_pp']:+.2f} percentage points.",
        "The query's own ten descriptions therefore account for about one point of the "
        "reported accuracy.",
        f"Validation class prototypes average {np.mean(counts):g} descriptions "
        f"(range {min(counts)}--{max(counts)}).",
        r"\paragraph{Training cap and uncertainty.}",
    ]
    for encoder, stats in cap["by_encoder"].items():
        discussion.append(f"For {encoder.upper()}, {stats['best_epoch_equals_100']} of {stats['runs']} runs "
                          f"selected epoch 100, and {stats['stopped_at_cap']} reached the epoch cap.")
    discussion.extend(["We report the mean and sample standard deviation across three seeds. "
                       "The paired comparisons above use the seed-level differences.",
                       r"\paragraph{Attribute representation control.}",
                       f"Using the configuration selected for the fraction input, annotator fractions gave "
                       f"{100 * audit['attribute_fraction_acc']:.2f}\\%, while class-normalized attributes "
                       f"gave {100 * audit['attribute_l2_acc']:.2f}\\%.", ""])
    (report / "a_validation_discussion.tex").write_text("\n".join(discussion), encoding="utf-8")
    print(json.dumps(cap, indent=2))
    print("Generated validation summary and discussion; figures saved:", render_figures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-only", action="store_true",
                        help="Regenerate prose and audits without rewriting unchanged figures")
    main(render_figures=not parser.parse_args().text_only)
