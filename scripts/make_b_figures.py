"""Role B, step 5: learning curves and ablation (a)/(d) table, from saved validation JSON only.

    python scripts/make_b_figures.py

Writes
  results/figures/b_learning_curves.{png,pdf}   validation accuracy and training loss per epoch,
                                                selected models, mean and sample SD over seeds 0-2
  results/figures/b_ablations.{png,pdf}         per-seed unseen and seen accuracy for every B variant
  results/tables/b_ablations.tex                LaTeX table (longtable-free tabular)
  results/b_ablation_summary.md                 the same numbers as markdown, with interpretation

No model is trained or evaluated here. Test classes are never touched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zsl.results import RESULTS_DIR, load_results  # noqa: E402

# A's hues for LSTM and BoW, plus one validated third slot for MSE (all pairs pass CVD checks)
COLORS = {"infonce_lstm": "#20639B", "infonce_bow": "#C56628", "mse_lstm": "#00a888"}
LABELS = {"infonce_lstm": "InfoNCE + LSTM", "infonce_bow": "InfoNCE + BoW", "mse_lstm": "MSE + LSTM"}
INK, MUTED = "#191919", "#666666"

# (experiment, short label, text encoder, image head, objective)
VARIANTS = [
    ("infonce_lstm", "InfoNCE + LSTM", "LSTM", "MLP", "InfoNCE"),
    ("b_ablation_a_multipos_lstm", "Multi-positive + LSTM", "LSTM", "MLP", "Multi-positive InfoNCE"),
    ("b_ablation_d_infonce_lstm_linear", "InfoNCE + LSTM, linear head", "LSTM", "Linear", "InfoNCE"),
    ("infonce_bow", "InfoNCE + BoW", "BoW", "MLP", "InfoNCE"),
    ("b_ablation_d_infonce_bow_linear", "InfoNCE + BoW, linear head", "BoW", "Linear", "InfoNCE"),
    ("mse_lstm", "MSE + LSTM", "LSTM", "Fixed PCA", "MSE to whitened PCA"),
]
GROUP_COLOR = {"LSTM": COLORS["infonce_lstm"], "BoW": COLORS["infonce_bow"]}


def finish(fig, name: str) -> None:
    folder = RESULTS_DIR / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def style(axis) -> None:
    axis.grid(alpha=0.2, linewidth=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelcolor=INK)


def runs(experiment: str) -> list[dict]:
    recs = sorted(load_results(experiment, "val"), key=lambda r: r["seed"])
    assert [r["seed"] for r in recs] == [0, 1, 2], f"{experiment}: seeds {[r['seed'] for r in recs]}"
    assert all(r["config"] == recs[0]["config"] for r in recs), f"{experiment}: mixed configs"
    assert not any(r["extra"].get("test_evaluated") for r in recs)
    return recs


def pca_cca_reference() -> float | None:
    """A's selected description PCA+CCA validation accuracy (results/cca_val_selection.json)."""
    path = RESULTS_DIR / "cca_val_selection.json"
    if not path.exists():
        return None
    return float(json.loads(path.read_text())["selected"]["desc"]["val_acc"])


def stats(values) -> tuple[float, float]:
    values = 100 * np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1))


# --------------------------------------------------------------------------- learning curves

def learning_curves(cca: float | None) -> dict:
    fig, (acc_ax, loss_ax) = plt.subplots(1, 2, figsize=(10, 3.8))
    out = {}
    for model in ("infonce_lstm", "infonce_bow", "mse_lstm"):
        recs = runs(model)
        stop = min(len(r["history"]) for r in recs)          # common prefix of all seeds
        score = 100 * np.array([[h["score"] for h in r["history"][:stop]] for r in recs])
        loss = np.array([[h["loss"] for h in r["history"][:stop]] for r in recs])
        loss = loss / loss[:, :1]                              # index to epoch 1: objectives differ
        x = np.arange(1, stop + 1)
        for axis, y in ((acc_ax, score), (loss_ax, loss)):
            mean, sd = y.mean(0), y.std(0, ddof=1)
            axis.plot(x, mean, color=COLORS[model], linewidth=2, label=LABELS[model])
            axis.fill_between(x, mean - sd, mean + sd, color=COLORS[model], alpha=0.15, linewidth=0)
        best = [r["best_epoch"] for r in recs]
        median_best = int(np.median(best))
        acc_ax.plot(median_best, score.mean(0)[median_best - 1], "o", markersize=8,
                    color=COLORS[model], markeredgecolor="white", markeredgewidth=2, zorder=5)
        out[model] = {"best_epochs": best, "median_best_epoch": median_best, "epochs_shown": stop,
                      "acc_at_epoch1": float(score.mean(0)[0]), "acc_peak_mean": float(score.mean(0).max())}
    if cca is not None:
        acc_ax.axhline(100 * cca, color=MUTED, linestyle="--", linewidth=1.2)
        acc_ax.text(1, 100 * cca + 0.4, f"PCA+CCA (descriptions) {100 * cca:.2f}%",
                    color=MUTED, fontsize=8, va="bottom")
    acc_ax.set(xlabel="Epoch", ylabel="Validation per-class top-1 (%)",
               title="Unseen-class accuracy (dot: median best epoch)")
    loss_ax.set(xlabel="Epoch", ylabel="Training loss / epoch-1 loss",
                title="Training loss, indexed to epoch 1")
    for axis in (acc_ax, loss_ax):
        style(axis)
        axis.title.set_fontsize(10)
    acc_ax.legend(frameon=False, fontsize=8, loc="lower right")
    loss_ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Selected description models on the 50 validation classes, "
                 "mean and sample SD over seeds 0, 1, 2", fontsize=10, color=INK)
    fig.tight_layout()
    finish(fig, "b_learning_curves")
    return out


# --------------------------------------------------------------------------- ablation table/figure

def ablation_rows() -> list[dict]:
    rows = []
    for experiment, label, text, head, objective in VARIANTS:
        recs = runs(experiment)
        unseen = [r["metrics"]["acc"] for r in recs]
        seen = [r["extra"]["seen_acc"] for r in recs]
        rows.append({"experiment": experiment, "label": label, "text": text, "head": head,
                     "objective": objective, "unseen": unseen, "seen": seen,
                     "unseen_mean_sd": stats(unseen), "seen_mean_sd": stats(seen),
                     "best_epochs": [r["best_epoch"] for r in recs],
                     "params": recs[0]["num_trainable"]})
    return rows


def ablation_figure(rows: list[dict], cca: float | None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    y = np.arange(len(rows))[::-1]
    for axis, key, title in ((axes[0], "unseen", "Unseen: 50 validation classes (chance 2%)"),
                             (axes[1], "seen", "Seen: held-out images, 100 training classes (chance 1%)")):
        for yi, row in zip(y, rows):
            color = COLORS["mse_lstm"] if row["objective"].startswith("MSE") else GROUP_COLOR[row["text"]]
            values = 100 * np.asarray(row[key])
            mean = values.mean()
            axis.plot([values.min(), values.max()], [yi, yi], color=color, linewidth=2, alpha=0.35)
            axis.scatter(values, [yi] * len(values), s=22, color=color, edgecolor="white",
                         linewidth=1, zorder=3)
            axis.scatter([mean], [yi], s=70, marker="D", color=color, edgecolor="white",
                         linewidth=2, zorder=4)
            axis.text(mean, yi + 0.28, f"{mean:.1f}", ha="center", va="bottom", fontsize=8, color=INK,
                      bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=6)
        if key == "unseen" and cca is not None:
            axis.axvline(100 * cca, color=MUTED, linestyle="--", linewidth=1.2)
            axis.text(100 * cca, y[-1] - 0.75, f"PCA+CCA {100 * cca:.1f}", color=MUTED, fontsize=8,
                      ha="center", va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1),
                      zorder=6)
        axis.set(title=title, xlabel="Per-class top-1 (%)")
        axis.title.set_fontsize(9)
        style(axis)
    axes[0].set_yticks(y, [row["label"] for row in rows])
    axes[0].set_ylim(y[-1] - 1.2, y[0] + 0.7)
    fig.text(0.01, -0.02, "Small dots: seeds 0, 1, 2. Diamond: mean. Seen and unseen are different tasks "
             "(100-way vs 50-way) and are not directly comparable.", fontsize=8, color=MUTED)
    fig.tight_layout()
    finish(fig, "b_ablations")


def latex_table(rows: list[dict], cca: float | None) -> str:
    def cell(mean_sd):
        return f"${mean_sd[0]:.2f} \\pm {mean_sd[1]:.2f}$"
    lines = [r"% Generated by scripts/make_b_figures.py from saved validation JSON. Do not edit numbers.",
             r"\begin{tabular}{llllrrr}", r"\hline",
             r"Text & Image map & Objective & Unseen acc. & Seen acc. & Best epochs & Params \\", r"\hline"]
    for row in rows:
        lines.append(f"{row['text']} & {row['head']} & {row['objective']} & {cell(row['unseen_mean_sd'])} & "
                     f"{cell(row['seen_mean_sd'])} & {'/'.join(map(str, row['best_epochs']))} & "
                     f"{row['params']:,} \\\\")
    if cca is not None:
        lines.append(r"\hline")
        lines.append(f"TF-IDF & Linear & PCA+CCA (closed form) & {100 * cca:.2f} & -- & -- & 0 \\\\")
    lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines)


def interpretation(rows: list[dict], cca: float | None) -> list[str]:
    by = {row["experiment"]: row for row in rows}

    def diff(a, b, key="unseen"):
        return 100 * (np.mean(by[a][key]) - np.mean(by[b][key]))

    std, multi = by["infonce_lstm"], by["b_ablation_a_multipos_lstm"]
    lines = [
        "**Ablation (a), standard vs multi-positive InfoNCE (LSTM, MLP head).** "
        f"Unseen: {std['unseen_mean_sd'][0]:.2f} +/- {std['unseen_mean_sd'][1]:.2f} vs "
        f"{multi['unseen_mean_sd'][0]:.2f} +/- {multi['unseen_mean_sd'][1]:.2f} "
        f"({diff('b_ablation_a_multipos_lstm', 'infonce_lstm'):+.2f} points). "
        f"Seen: {std['seen_mean_sd'][0]:.2f} +/- {std['seen_mean_sd'][1]:.2f} vs "
        f"{multi['seen_mean_sd'][0]:.2f} +/- {multi['seen_mean_sd'][1]:.2f} "
        f"({diff('b_ablation_a_multipos_lstm', 'infonce_lstm', 'seen'):+.2f} points).",
        "**Ablation (d), linear vs MLP image head (InfoNCE).** "
        f"LSTM: linear minus MLP {diff('b_ablation_d_infonce_lstm_linear', 'infonce_lstm'):+.2f} points unseen. "
        f"BoW: linear minus MLP {diff('b_ablation_d_infonce_bow_linear', 'infonce_bow'):+.2f} points unseen. "
        "With BoW and a linear head both encoders are linear maps, like PCA+CCA. The remaining gap "
        "to PCA+CCA reflects the objective (InfoNCE by SGD vs closed-form CCA) together with the text "
        "input (learned word embeddings averaged vs TF-IDF), not nonlinearity.",
    ]
    if cca is not None:
        lines.append(f"Fully linear InfoNCE (BoW, linear head) minus PCA+CCA: "
                     f"{100 * np.mean(by['b_ablation_d_infonce_bow_linear']['unseen']) - 100 * cca:+.2f} points. "
                     f"MSE + LSTM minus PCA+CCA: {100 * np.mean(by['mse_lstm']['unseen']) - 100 * cca:+.2f} points.")
    lines.append("Differences smaller than about two seed SDs are not distinguishable with three seeds.")
    return lines


def main() -> None:
    cca = pca_cca_reference()
    curves = learning_curves(cca)
    rows = ablation_rows()
    ablation_figure(rows, cca)
    tables = RESULTS_DIR / "tables"
    tables.mkdir(exist_ok=True)
    (tables / "b_ablations.tex").write_text(latex_table(rows, cca), encoding="utf-8")
    md = ["# Role B validation summary", "",
          "Generated by scripts/make_b_figures.py. Validation classes only; no test evaluation.",
          "Per-class top-1 accuracy, mean +/- sample SD over seeds 0, 1, 2.", "",
          "| Variant | Text | Image map | Objective | Unseen (%) | Seen (%) | Best epochs | Params |",
          "| --- | --- | --- | --- | ---: | ---: | --- | ---: |"]
    for row in rows:
        u, s = row["unseen_mean_sd"], row["seen_mean_sd"]
        md.append(f"| {row['label']} | {row['text']} | {row['head']} | {row['objective']} | "
                  f"{u[0]:.2f} +/- {u[1]:.2f} | {s[0]:.2f} +/- {s[1]:.2f} | "
                  f"{'/'.join(map(str, row['best_epochs']))} | {row['params']:,} |")
    if cca is not None:
        md.append(f"| PCA+CCA (A) | TF-IDF | Linear | Closed-form CCA | {100 * cca:.2f} | - | - | 0 |")
    md += ["", "## Interpretation", "", "\n\n".join(interpretation(rows, cca)), "", "## Learning curves", ""]
    for model, info in curves.items():
        md.append(f"- {LABELS[model]}: best epochs {info['best_epochs']}, median {info['median_best_epoch']} "
                  f"(= test-stage epochs); mean accuracy {info['acc_at_epoch1']:.2f}% after epoch 1, "
                  f"peak {info['acc_peak_mean']:.2f}%.")
    (RESULTS_DIR / "b_ablation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
