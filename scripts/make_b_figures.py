"""Role B, step 5: learning curves and ablation (a)/(d) table, from saved validation JSON only.

    python scripts/make_b_figures.py

Writes
  results/figures/b_learning_curves.{png,pdf}   validation accuracy and training loss per epoch,
                                                selected models, mean and sample SD over seeds 0-2
  results/figures/b_ablations.{png,pdf}         per-seed unseen and seen accuracy for every B variant
  results/tables/b_ablations.tex                LaTeX table (longtable-free tabular)
  results/b_ablation_summary.md                 the same numbers as markdown, with interpretation
  report/b_numbers.tex                          LaTeX macros for every number cited in B's sections

Embedding diagnostics for ablation (a) read the normalized validation embeddings that
scripts/b_runs.py saved under data/cache/validation_embeddings (rerun b_runs.py to recreate them).

No model is trained or evaluated here. Test classes are never touched.
"""
from __future__ import annotations

import argparse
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
TEXT_WIDTH = 5.5                                     # ICLR text width in inches: fonts print at size
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "lines.linewidth": 1.5})
SHORT = {"infonce_lstm": "LSTM, InfoNCE", "b_ablation_a_multipos_lstm": "LSTM, multi-positive",
         "b_ablation_d_infonce_lstm_linear": "LSTM, linear head", "infonce_bow": "BoW, InfoNCE",
         "b_ablation_d_infonce_bow_linear": "BoW, linear head", "mse_lstm": "LSTM, MSE"}

# (experiment, short label, text encoder, image head, objective)
VARIANTS = [
    ("infonce_lstm", "InfoNCE + LSTM", "LSTM", "MLP", "InfoNCE"),
    ("b_ablation_a_multipos_lstm", "Multi-positive + LSTM", "LSTM", "MLP", "Multi-positive"),
    ("b_ablation_d_infonce_lstm_linear", "InfoNCE + LSTM, linear head", "LSTM", "Linear", "InfoNCE"),
    ("infonce_bow", "InfoNCE + BoW", "BoW", "MLP", "InfoNCE"),
    ("b_ablation_d_infonce_bow_linear", "InfoNCE + BoW, linear head", "BoW", "Linear", "InfoNCE"),
    ("mse_lstm", "MSE + LSTM", "LSTM", "Fixed PCA", "MSE"),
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
    fig, (acc_ax, loss_ax) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.5))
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
            axis.plot(x, mean, color=COLORS[model], label=LABELS[model])
            axis.fill_between(x, mean - sd, mean + sd, color=COLORS[model], alpha=0.15, linewidth=0)
        best = [r["best_epoch"] for r in recs]
        median_best = int(np.median(best))
        acc_ax.plot(median_best, score.mean(0)[median_best - 1], "o", markersize=5,
                    color=COLORS[model], markeredgecolor="white", markeredgewidth=1.2, zorder=5)
        out[model] = {"best_epochs": best, "median_best_epoch": median_best, "epochs_shown": stop,
                      "acc_at_epoch1": float(score.mean(0)[0]), "acc_peak_mean": float(score.mean(0).max())}
    if cca is not None:
        acc_ax.axhline(100 * cca, color=MUTED, linestyle="--", linewidth=1.2)
        acc_ax.text(1, 100 * cca + 0.4, f"PCA+CCA (descriptions) {100 * cca:.2f}%",
                    color=MUTED, fontsize=6.5, va="bottom")
    acc_ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)",
               title="Unseen-class accuracy")
    loss_ax.set(xlabel="Epoch", ylabel="Loss / epoch-1 loss",
                title="Training loss, relative to epoch 1")
    for axis in (acc_ax, loss_ax):
        style(axis)
    acc_ax.legend(frameon=False, loc="lower right")
    loss_ax.legend(frameon=False, loc="lower left")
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
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.4), sharey=True)
    y = np.arange(len(rows))[::-1]
    for axis, key, title in ((axes[0], "unseen", "Unseen: 50 classes (chance 2%)"),
                             (axes[1], "seen", "Seen: 100 classes (chance 1%)")):
        for yi, row in zip(y, rows):
            color = COLORS["mse_lstm"] if row["objective"].startswith("MSE") else GROUP_COLOR[row["text"]]
            values = 100 * np.asarray(row[key])
            mean = values.mean()
            axis.plot([values.min(), values.max()], [yi, yi], color=color, linewidth=1.5, alpha=0.35)
            axis.scatter(values, [yi] * len(values), s=10, color=color, edgecolor="white",
                         linewidth=0.6, zorder=3)
            axis.scatter([mean], [yi], s=30, marker="D", color=color, edgecolor="white",
                         linewidth=1, zorder=4)
            axis.text(mean, yi + 0.2, f"{mean:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK,
                      bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=6)
        if key == "unseen" and cca is not None:
            axis.axvline(100 * cca, color=MUTED, linestyle="--", linewidth=1.2)
            axis.text(100 * cca, y[-1] - 0.75, f"PCA+CCA {100 * cca:.1f}", color=MUTED, fontsize=6.5,
                      ha="center", va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1),
                      zorder=6)
        axis.set(title=title, xlabel="Per-class top-1 (%)")
        style(axis)
    axes[0].set_yticks(y, [SHORT[row["experiment"]] for row in rows])
    axes[0].set_ylim(y[-1] - 1.2, y[0] + 0.7)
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
        lines.append(f"TF-IDF & Linear & CCA & {100 * cca:.2f} & -- & -- & 0 \\\\")
    lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines)


def selected_table() -> str:
    """Validation-selected settings and test-stage training length (results/b_selected.json)."""
    selected = json.loads((RESULTS_DIR / "b_selected.json").read_text())
    label = {"infonce_lstm": "InfoNCE + LSTM", "infonce_bow": "InfoNCE + BoW", "mse_lstm": "MSE + LSTM",
             "infonce_lstm_linear": "InfoNCE + LSTM (linear)", "infonce_bow_linear": "InfoNCE + BoW (linear)"}
    image_input = {"l2": "L2", "raw": "raw", "zscore": "z-score"}
    lines = [r"% Generated by scripts/make_b_figures.py from results/b_selected.json. Do not edit numbers.",
             r"\begin{tabular}{lrlrlr}", r"\hline",
             r"Model & LR & Input & WD & Val best epochs & Test epochs \\", r"\hline"]
    for key in label:
        entry, cfg = selected[key], selected[key]["config"]
        lr = r"$3{\times}10^{-4}$" if cfg["lr"] == 3e-4 else r"$10^{-3}$"
        inp = "PCA" if cfg["method"] == "mse" else image_input[cfg["img_input"]]
        lines.append(f"{label[key]} & {lr} & {inp} & {cfg['weight_decay']:g} & "
                     f"{'/'.join(map(str, entry['val_best_epochs']))} & {entry['test_epochs']} \\\\")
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


# --------------------------------------------------------------------------- embedding diagnostics

EMBEDDINGS = RESULTS_DIR.parent / "data" / "cache" / "validation_embeddings"


def embedding_diagnostics(experiment: str, embeddings: Path) -> dict:
    """Geometry of unseen-class image embeddings and description-to-image retrieval, mean over
    seeds. Diagnostic only: the official retrieval metrics come from the shared evaluator."""
    per_seed = []
    for seed in (0, 1, 2):
        path = embeddings / experiment / "val" / f"seed{seed}.npz"
        assert path.exists(), f"{path} missing: see README.md for the validation embedding replay command"
        z = np.load(path, allow_pickle=False)
        img, txt, idx, y = z["img_emb"], z["txt_emb"], z["txt_img_idx"], z["img_y"]
        sim = txt @ img.T
        rank = (sim > sim[np.arange(len(idx)), idx][:, None]).sum(1)
        classes = np.unique(y)
        cent = np.stack([img[y == c].mean(0) for c in classes])
        cent /= np.linalg.norm(cent, axis=1, keepdims=True)
        to_cent = img @ cent.T
        row, own = np.arange(len(y)), np.searchsorted(classes, y)
        own_cos = to_cent[row, own].copy()
        to_cent[row, own] = -np.inf
        gram = img @ img.T
        same = y[:, None] == y[None, :]
        np.fill_diagonal(same, False)
        other = ~(y[:, None] == y[None, :])
        per_seed.append({"r1": (rank < 1).mean(), "r10": (rank < 10).mean(),
                         "within_cos": gram[same].mean(), "between_cos": gram[other].mean(),
                         "margin": (own_cos - to_cent.max(1)).mean()})
    return {k: float(np.mean([d[k] for d in per_seed])) for k in per_seed[0]}


def ablation_c_reading() -> dict:
    """A's ablation (c) runs: LSTM minus BoW at every data level, mean over seeds (percent)."""
    acc: dict = {}
    for rec in load_results(split="val"):
        if rec["experiment"].startswith("ablation_c_"):
            c = rec["config"]
            acc.setdefault((c["text"], c["desc_per_image"], c["image_fraction"]), []).append(
                (rec["metrics"]["acc"], rec["best_epoch"]))
    out = {}
    for d, f in [(1, 1.0), (2, 1.0), (5, 1.0), (10, 1.0), (10, 0.25), (10, 0.5)]:
        lstm, bow = acc[("lstm", d, f)], acc[("bow", d, f)]
        assert len(lstm) == len(bow) == 3, (d, f)
        out[(d, f)] = {"lstm": stats([a for a, _ in lstm]), "bow": stats([a for a, _ in bow]),
                       "gap": 100 * (np.mean([a for a, _ in lstm]) - np.mean([a for a, _ in bow])),
                       "lstm_best": [e for _, e in lstm], "bow_best": [e for _, e in bow]}
    return out


def batch_false_negatives(batch: int = 256) -> dict:
    """Validation stage (100 training classes): how often InfoNCE treats a same-species image as a
    negative. Batches are uniform without replacement; only training labels are read."""
    from math import exp, lgamma
    from zsl.data import load_stage

    def log_comb(a, b):
        return lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1)

    y = load_stage("val").y_train
    total, sizes = len(y), np.unique(y, return_counts=True)[1]
    expected = float(sum(n / total * (batch - 1) * (n - 1) / (total - 1) for n in sizes))
    at_least_one = float(sum(n / total * (1 - exp(log_comb(total - n, batch - 1) - log_comb(total - 1, batch - 1)))
                             for n in sizes))
    return {"expected_same_species": expected, "share_with_same_species": at_least_one,
            "images": total, "classes": len(sizes), "batch": batch}


def test_text_gaps() -> dict | None:
    """Reporting only, after the final runs: LSTM minus BoW on the test classes (C's run_final
    results). Nothing here feeds back into selection. None until all four test models exist."""
    acc = {}
    for model in ("infonce_lstm", "infonce_bow", "infonce_lstm_linear", "infonce_bow_linear"):
        recs = load_results(model, "test")
        if sorted(r["seed"] for r in recs) != [0, 1, 2]:
            return None
        acc[model] = stats([r["metrics"]["acc"] for r in recs])
    return {"acc": acc,
            "mlp_gap": acc["infonce_lstm"][0] - acc["infonce_bow"][0],
            "linear_gap": acc["infonce_lstm_linear"][0] - acc["infonce_bow_linear"][0]}


def tuning_lr_effect() -> dict:
    """InfoNCE-LSTM tuning at l2 input, weight decay 0.01: mean and SD for the two learning rates."""
    out = {}
    for lr, tag in ((1e-3, "0p001"), (3e-4, "0p0003")):
        recs = load_results(f"b_tune_infonce_lstm_lr{tag}_l2_wd0p01", "val")
        out[lr] = stats([r["metrics"]["acc"] for r in recs])
    return out


def latex_macros(rows: list[dict], cca: float | None, curves: dict, diag: dict, c: dict,
                 tune: dict, fneg: dict, test_gaps: dict | None) -> str:
    names = {"infonce_lstm": "InfoLstm", "b_ablation_a_multipos_lstm": "MultiLstm",
             "b_ablation_d_infonce_lstm_linear": "LinLstm", "infonce_bow": "InfoBow",
             "b_ablation_d_infonce_bow_linear": "LinBow", "mse_lstm": "MseLstm"}
    by = {row["experiment"]: row for row in rows}
    defs: list[tuple[str, str]] = []

    def pm(mean_sd):
        return f"{mean_sd[0]:.2f} \\pm {mean_sd[1]:.2f}"

    def signed(x):
        return f"{x:+.2f}"

    for exp, short in names.items():
        row = by[exp]
        defs += [(f"b{short}Unseen", pm(row["unseen_mean_sd"])), (f"b{short}Seen", pm(row["seen_mean_sd"])),
                 (f"b{short}Params", f"{row['params']:,}".replace(",", "{,}")),
                 (f"b{short}BestEpochs", "/".join(map(str, row["best_epochs"])))]
    for model, short in (("infonce_lstm", "InfoLstm"), ("infonce_bow", "InfoBow"), ("mse_lstm", "MseLstm")):
        defs.append((f"b{short}TestEpochs", str(curves[model]["median_best_epoch"])))

    def d(a, b, key="unseen"):
        return 100 * (np.mean(by[a][key]) - np.mean(by[b][key]))

    defs += [("bMultiMinusInfoUnseen", signed(d("b_ablation_a_multipos_lstm", "infonce_lstm"))),
             ("bMultiMinusInfoSeen", signed(d("b_ablation_a_multipos_lstm", "infonce_lstm", "seen"))),
             ("bLinMinusMlpLstm", signed(d("b_ablation_d_infonce_lstm_linear", "infonce_lstm"))),
             ("bLinMinusMlpBow", signed(d("b_ablation_d_infonce_bow_linear", "infonce_bow"))),
             ("bLstmMinusBow", signed(d("infonce_lstm", "infonce_bow"))),
             ("bLstmMinusBowLinear", signed(d("b_ablation_d_infonce_lstm_linear",
                                              "b_ablation_d_infonce_bow_linear")))]
    if cca is not None:
        defs += [("bCcaDesc", f"{100 * cca:.2f}"),
                 ("bLinBowMinusCca", signed(100 * np.mean(by["b_ablation_d_infonce_bow_linear"]["unseen"]) - 100 * cca)),
                 ("bLinLstmMinusCca", signed(100 * np.mean(by["b_ablation_d_infonce_lstm_linear"]["unseen"]) - 100 * cca)),
                 ("bMseMinusCca", signed(100 * np.mean(by["mse_lstm"]["unseen"]) - 100 * cca))]
    for exp, short in names.items():
        if exp in diag:
            g = diag[exp]
            defs += [(f"b{short}Rone", f"{100 * g['r1']:.2f}"), (f"b{short}Rten", f"{100 * g['r10']:.2f}"),
                     (f"b{short}WithinCos", f"{g['within_cos']:.2f}"),
                     (f"b{short}BetweenCos", f"{g['between_cos']:.2f}"),
                     (f"b{short}Margin", f"{g['margin']:.3f}")]
    # separate tables: 1 == 1.0 in Python, so one dict would merge "one description" and "full data"
    desc_word = {1: "DOne", 2: "DTwo", 5: "DFive"}
    frac_word = {0.25: "FQuarter", 0.5: "FHalf"}
    for (dpi, frac), v in c.items():
        tag = "Full" if (dpi, frac) == (10, 1.0) else desc_word[dpi] if frac == 1.0 else frac_word[frac]
        defs += [(f"c{tag}Lstm", pm(v["lstm"])), (f"c{tag}Bow", pm(v["bow"])), (f"c{tag}Gap", signed(v["gap"])),
                 (f"c{tag}LstmSd", f"{v['lstm'][1]:.2f}")]
    defs += [("cLstmBestDOne", "/".join(map(str, c[(1, 1.0)]["lstm_best"]))),
             ("cBowBestDOne", "/".join(map(str, c[(1, 1.0)]["bow_best"]))),
             ("cQuarterToFullLstm", signed(c[(10, 1.0)]["lstm"][0] - c[(10, 0.25)]["lstm"][0])),
             ("cQuarterToFullBow", signed(c[(10, 1.0)]["bow"][0] - c[(10, 0.25)]["bow"][0]))]
    defs += [("bTuneLstmFastLr", pm(tune[1e-3])), ("bTuneLstmSlowLr", pm(tune[3e-4])),
             ("bSameSpeciesPerBatch", f"{fneg['expected_same_species']:.1f}"),
             ("bAnchorsWithSameSpecies", f"{100 * fneg['share_with_same_species']:.0f}")]
    if test_gaps is None:                      # before the final runs: keep the report compilable
        defs += [(name, "\\text{--}") for name in ("bTestInfoLstm", "bTestInfoBow", "bTestLinLstm",
                                                    "bTestLinBow", "bTestLstmMinusBow", "bTestLstmMinusBowLinear")]
    else:
        a = test_gaps["acc"]
        defs += [("bTestInfoLstm", pm(a["infonce_lstm"])), ("bTestInfoBow", pm(a["infonce_bow"])),
                 ("bTestLinLstm", pm(a["infonce_lstm_linear"])), ("bTestLinBow", pm(a["infonce_bow_linear"])),
                 ("bTestLstmMinusBow", signed(test_gaps["mlp_gap"])),
                 ("bTestLstmMinusBowLinear", signed(test_gaps["linear_gap"]))]
    lines = ["% Generated by scripts/make_b_figures.py from saved validation results. Do not edit.",
             "% Values are percentages unless named Cos/Margin (cosine) or Params/Epochs (counts)."]
    for name, value in defs:
        assert name.isalpha(), name
        lines.append(f"\\newcommand{{\\{name}}}{{\\ensuremath{{{value}}}}}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-root", type=Path, default=EMBEDDINGS)
    args = parser.parse_args()
    cca = pca_cca_reference()
    curves = learning_curves(cca)
    rows = ablation_rows()
    ablation_figure(rows, cca)
    tables = RESULTS_DIR / "tables"
    tables.mkdir(exist_ok=True)
    (tables / "b_ablations.tex").write_text(latex_table(rows, cca), encoding="utf-8")
    (tables / "b_selected.tex").write_text(selected_table(), encoding="utf-8")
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
    diag = {exp: embedding_diagnostics(exp, args.embeddings_root) for exp in
            ("infonce_lstm", "b_ablation_a_multipos_lstm", "b_ablation_d_infonce_lstm_linear")}
    md += ["", "## Embedding diagnostics (unseen validation images, mean over seeds)", "",
           "Description-to-image R@1/R@10 among all 2,355 validation images (chance R@1 0.04%); "
           "mean cosine between image embeddings of the same and of different classes; mean margin "
           "between an image's own class centroid and the nearest other centroid. Diagnostic only.", "",
           "| Variant | R@1 (%) | R@10 (%) | Same-class cos | Other-class cos | Centroid margin |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for exp, g in diag.items():
        md.append(f"| {exp} | {100 * g['r1']:.2f} | {100 * g['r10']:.2f} | {g['within_cos']:.3f} | "
                  f"{g['between_cos']:.3f} | {g['margin']:.3f} |")
    (RESULTS_DIR / "b_ablation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    report = RESULTS_DIR.parent / "report"
    report.mkdir(exist_ok=True)
    (report / "b_numbers.tex").write_text(
        latex_macros(rows, cca, curves, diag, ablation_c_reading(), tuning_lr_effect(),
                     batch_false_negatives(), test_text_gaps()), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
