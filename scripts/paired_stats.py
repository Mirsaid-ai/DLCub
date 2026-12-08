"""Recompute validation paired comparisons from saved run JSON, in percentage points."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.a_result_io import load_run_records
from zsl.results import RESULTS_DIR

BOOTSTRAP_RESAMPLES = 99999
BOOTSTRAP_SEED = 0


def exact_sign_flip(differences):
    """Enumerate the two-sided mean statistic under all paired sign assignments."""
    d = np.asarray(differences, dtype=float)
    if not 1 <= len(d) <= 20:
        raise ValueError("Exact enumeration supports 1 to 20 differences")
    observed = abs(d.sum())
    extreme = 0
    for start in range(0, 1 << len(d), 16384):
        bits = (np.arange(start, min(start + 16384, 1 << len(d)))[:, None]
                >> np.arange(len(d))) & 1
        sums = (2 * bits - 1) @ d
        extreme += int(np.count_nonzero(np.abs(sums) >= observed - 1e-12))
    return extreme / (1 << len(d))


def summarize(differences, *, resamples=BOOTSTRAP_RESAMPLES):
    """Test a zero mean/location; intervals describe variation across supplied units."""
    d = np.asarray(differences, dtype=float)
    if len(d) < 2 or not np.isfinite(d).all():
        raise ValueError("At least two finite differences are required")
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    width = float(stats.t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", stats.DegenerateDataWarning)
        boot = stats.bootstrap((d,), np.mean, method="BCa", confidence_level=0.95,
                               n_resamples=resamples, batch=4096,
                               rng=np.random.default_rng(BOOTSTRAP_SEED))
    interval = [float(boot.confidence_interval.low), float(boot.confidence_interval.high)]
    finite = np.isfinite(interval).all()
    all_zero = bool(np.all(d == 0))
    t_result = stats.ttest_1samp(d, 0) if sd else None
    return {
        "n": len(d), "differences_pp": d.tolist(), "mean_pp": mean, "sample_sd_pp": sd,
        "positive": int((d > 0).sum()), "negative": int((d < 0).sum()),
        "t_ci95_pp": [mean - width, mean + width],
        "t_statistic": float(t_result.statistic) if t_result is not None else None,
        "t_p": float(t_result.pvalue) if t_result is not None else (1.0 if all_zero else 0.0),
        "wilcoxon_p": (1.0 if all_zero else float(stats.wilcoxon(
            d, alternative="two-sided", method="exact" if np.all(d != 0) else "approx").pvalue)),
        "sign_flip_p": exact_sign_flip(d),
        "bca_ci95_pp": interval if finite else None,
        "bca_status": "finite" if finite else "degenerate resampling distribution",
    }


def seed_pairs(records, left, right, differing_key):
    """Match seeds explicitly and require every other configuration field to agree."""
    groups = []
    for name in (left, right):
        group = [row for row in records if row["experiment"] == name]
        by_seed = {row["seed"]: row for row in group}
        if len(by_seed) != len(group) or set(by_seed) != {0, 1, 2}:
            raise ValueError(f"Expected exactly seeds 0, 1, 2 for {name}")
        groups.append(by_seed)
    pairs = []
    for seed in (0, 1, 2):
        a, b = (group[seed] for group in groups)
        if a["split"] != "val" or b["split"] != "val":
            raise ValueError("Statistics only accept validation results")
        ca = {k: v for k, v in a["config"].items() if k != differing_key}
        cb = {k: v for k, v in b["config"].items() if k != differing_key}
        if ca != cb:
            raise ValueError(f"Uncontrolled configuration difference: {left} versus {right}")
        pairs.append({"seed": seed, "left_acc": a["metrics"]["acc"],
                      "right_acc": b["metrics"]["acc"],
                      "difference_pp": 100 * (a["metrics"]["acc"] - b["metrics"]["acc"])})
    return pairs


def comparison(records, left, right, differing_key):
    pairs = seed_pairs(records, left, right, differing_key)
    return {"left": left, "right": right, "pairs": pairs,
            "left_mean_pct": 100 * float(np.mean([p["left_acc"] for p in pairs])),
            "right_mean_pct": 100 * float(np.mean([p["right_acc"] for p in pairs])),
            **summarize([p["difference_pp"] for p in pairs])}


def data_amount_trend(records, by_configuration):
    """Correlate the LSTM-minus-BoW gap with the paired text each configuration fitted.

    Ablation (c) asks whether the LSTM is limited by the amount of data, which is a
    question about the slope across configurations rather than any one of them. Training
    pairs come from each run's recorded fit_images times its descriptions per image, so
    the predictor is the data actually fitted rather than the nominal setting.
    """
    points = []
    for suffix, group in by_configuration.items():
        pairs = set()
        for name in (group["left"], group["right"]):
            rows = [row for row in records if row["experiment"] == name]
            pairs.update(row["extra"]["fit_images"] * row["config"]["desc_per_image"]
                         for row in rows)
        if len(pairs) != 1:
            raise ValueError(f"Training-pair count is not shared within {suffix}: {sorted(pairs)}")
        points.append({"configuration": suffix, "training_pairs": pairs.pop(),
                       "gap_pp": group["mean_pp"]})
    points.sort(key=lambda row: row["training_pairs"])
    pairs = np.asarray([row["training_pairs"] for row in points], dtype=float)
    gaps = np.asarray([row["gap_pp"] for row in points], dtype=float)
    spearman = stats.spearmanr(pairs, gaps)
    # Log pairs because the settings span a decade and are spaced geometrically.
    pearson = stats.pearsonr(np.log10(pairs), gaps)
    # Early stopping chooses the epoch count, so total gradient steps are an outcome of the
    # ablation rather than a controlled quantity. Record them: steps per epoch are fixed by
    # desc_per_image, but the selected epoch is not.
    budget = []
    for suffix, group in by_configuration.items():
        for name in (group["left"], group["right"]):
            rows = sorted((row for row in records if row["experiment"] == name),
                          key=lambda row: row["seed"])
            images = rows[0]["extra"]["fit_images"]
            steps_per_epoch = -(-images // rows[0]["config"]["batch_size"])
            epochs = [row["best_epoch"] for row in rows]
            # Final training loss and the fall from the validation peak separate an arm that
            # memorised its pairs from one that was still improving when patience ran out.
            losses = [row["history"][-1]["loss"] for row in rows]
            drops = [100 * (row["history"][-1]["score"]
                            - max(entry["score"] for entry in row["history"])) for row in rows]
            budget.append({"configuration": suffix, "encoder": rows[0]["config"]["text"],
                           "descriptions": rows[0]["config"]["desc_per_image"],
                           "fit_images": images, "steps_per_epoch": steps_per_epoch,
                           "patience": rows[0]["config"]["patience"],
                           "selected_epochs": epochs,
                           "mean_selected_epoch": float(np.mean(epochs)),
                           "mean_total_steps": float(np.mean(epochs)) * steps_per_epoch,
                           "mean_final_train_loss": float(np.mean(losses)),
                           "mean_val_drop_from_peak_pp": float(np.mean(drops))})

    # Mean gap in the sparsest and richest third, as a shape check on the correlation.
    edge = max(1, len(points) // 3)
    return {
        "question": "Does the LSTM advantage over BoW grow as training data grows?",
        "points": points,
        "training_pairs_range": [float(pairs.min()), float(pairs.max())],
        "training_pairs_ratio": float(pairs.max() / pairs.min()),
        "spearman_rho": float(spearman.statistic), "spearman_p": float(spearman.pvalue),
        "log_pearson_r": float(pearson.statistic), "log_pearson_p": float(pearson.pvalue),
        "training_budget": budget,
        "edge_group_size": edge,
        "mean_gap_smallest_pp": float(gaps[:edge].mean()),
        "mean_gap_largest_pp": float(gaps[-edge:].mean()),
    }


def build_statistics(root=RESULTS_DIR):
    records = load_run_records(split="val", root=root)
    configs = [(d, "1") for d in (1, 2, 5, 10)] + [(10, f) for f in ("0p25", "0p5")]
    c = {}
    for descriptions, fraction in configs:
        suffix = f"d{descriptions}_f{fraction}"
        c[suffix] = comparison(records, f"ablation_c_infonce_lstm_{suffix}",
                               f"ablation_c_infonce_bow_{suffix}", "text")
    pooled = summarize([value for group in c.values() for value in group["differences_pp"]])
    sensitivity = summarize([group["mean_pp"] for group in c.values()])
    amount = {encoder: comparison(records, f"ablation_c_infonce_{encoder}_d5_f1",
                                  f"ablation_c_infonce_{encoder}_d10_f1", "desc_per_image")
              for encoder in ("lstm", "bow")}
    d = {encoder: comparison(records, f"b_ablation_d_infonce_{encoder}_linear",
                             f"infonce_{encoder}", "img_hidden") for encoder in ("lstm", "bow")}
    d_pooled = summarize([value for group in d.values() for value in group["differences_pp"]])
    selection = json.loads((Path(root) / "cca_val_selection.json").read_text())
    name = selection["selected"]["desc"]["experiment"]
    baseline = [row for row in records if row["experiment"] == name]
    if len(baseline) != 1:
        raise ValueError("Expected one deterministic description PCA+CCA result")
    fixed = baseline[0]["metrics"]["acc"]
    vs_cca = {}
    for name in ("b_ablation_d_infonce_lstm_linear", "b_ablation_d_infonce_bow_linear", "mse_lstm"):
        rows = sorted((row for row in records if row["experiment"] == name), key=lambda row: row["seed"])
        if [row["seed"] for row in rows] != [0, 1, 2]:
            raise ValueError(f"Missing or duplicate seeds: {name}")
        vs_cca[name] = {"reference_acc": fixed, "seeds": [row["seed"] for row in rows],
                        "mean_acc_pct": 100 * float(np.mean([row["metrics"]["acc"] for row in rows])),
                        **summarize([100 * (row["metrics"]["acc"] - fixed) for row in rows])}
    return {
        "split": "val", "units": "percentage points", "alternative": "two-sided",
        "bootstrap": {"method": "BCa", "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        "notes": [
            "Pairs match seed and configuration, except the named ablation factor.",
            "The 18 pooled differences reuse seeds and configurations; they are not 18 independent datasets.",
            "The six configuration means are a sensitivity analysis, not independent dataset replications.",
            "All tests are exploratory and unadjusted for multiple comparisons.",
            "Comparisons with deterministic PCA+CCA use one-sample seed differences against a fixed reference.",
            "With three nonzero pairs, the smallest two-sided exact sign-flip p-value is 0.25; BCa intervals are fragile.",
            "The pooled ablation (d) row combines both encoders under one intervention; it pools an effect, not independent datasets.",
            "The data-amount correlation has six configuration means and correspondingly low power.",
            "Steps per epoch are independent of desc_per_image, but early stopping selects more epochs at more descriptions, so total gradient steps are not held fixed across the (c) arms.",
        ],
        "ablation_c": {"by_configuration": c, "pooled": pooled,
                       "configuration_means": sensitivity, "five_minus_ten": amount,
                       "data_amount_trend": data_amount_trend(records, c)},
        "ablation_d": d, "ablation_d_pooled": d_pooled, "against_fixed_cca": vs_cca,
    }


def pvalue(value):
    return f"{value:.4f}"


def interval(value):
    return "unavailable" if value is None else f"[{value[0]:.2f}, {value[1]:.2f}]"


def write_outputs(result, root):
    (root / "a_paired_stats.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    rows = [(f"(c) LSTM - BoW: {name}", group)
            for name, group in result["ablation_c"]["by_configuration"].items()]
    rows += [("(c) pooled", result["ablation_c"]["pooled"]),
             ("(c) configuration means", result["ablation_c"]["configuration_means"])]
    rows += [(f"(c) {name}: 5 - 10 descriptions", group)
             for name, group in result["ablation_c"]["five_minus_ten"].items()]
    rows += [(f"(d) {name}: linear - MLP", group) for name, group in result["ablation_d"].items()]
    rows += [("(d) pooled over encoders", result["ablation_d_pooled"])]
    rows += [(f"{name} - fixed CCA", group) for name, group in result["against_fixed_cca"].items()]
    lines = ["# Validation paired statistics", "", *result["notes"], "",
             "| Comparison | n | Differences (pp) | Mean (pp) | t 95% CI | BCa 95% CI | t p | Wilcoxon p | Sign-flip p |",
             "| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: |"]
    tex = [r"% Generated by scripts/paired_stats.py; validation only.",
           r"\begingroup\scriptsize\setlength{\tabcolsep}{3pt}",
           r"\begin{longtable}{p{0.29\linewidth}rrrrr}",
           r"Comparison & $n$ & Mean (pp) & $p_t$ & $p_W$ & $p_{\rm flip}$ \\\hline"]
    for name, group in rows:
        differences = ", ".join(f"{value:.2f}" for value in group["differences_pp"])
        lines.append(f"| {name} | {group['n']} | {differences} | {group['mean_pp']:.2f} | "
                     f"{interval(group['t_ci95_pp'])} | {interval(group['bca_ci95_pp'])} | "
                     f"{pvalue(group['t_p'])} | {pvalue(group['wilcoxon_p'])} | {pvalue(group['sign_flip_p'])} |")
        label = name.replace("_", r"\_\allowbreak ")
        tex.append(f"{label} & {group['n']} & {group['mean_pp']:.2f} & "
                   f"{pvalue(group['t_p'])} & {pvalue(group['wilcoxon_p'])} & "
                   f"{pvalue(group['sign_flip_p'])}" + r" \\")
    tex += [r"\hline\end{longtable}\endgroup",
            r"\noindent Exploratory two-sided tests; no multiplicity correction. "
            r"Repeated configurations share seeds. Fixed-CCA comparisons are one-sample tests.", ""]
    (root / "a_paired_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root.parent / "report" / "a_paired_stats.tex").write_text("\n".join(tex), encoding="utf-8")


def c_interpretation(result):
    c = result["ablation_c"]
    pooled, sensitivity = c["pooled"], c["configuration_means"]
    paragraphs = [
        f"Across six configurations and three matched seeds, LSTM minus BoW averages "
        f"{pooled['mean_pp']:+.2f} percentage points "
        f"(BCa 95% CI {interval(pooled['bca_ci95_pp'])}; exact sign-flip p={pvalue(pooled['sign_flip_p'])}; "
        f"paired t p={pvalue(pooled['t_p'])}; Wilcoxon p={pvalue(pooled['wilcoxon_p'])}). "
        f"{pooled['positive']}/{pooled['n']} differences are positive. "
        f"The paired-difference sample SD is {pooled['sample_sd_pp']:.2f} points.",
        f"At the configuration-mean level, {sensitivity['positive']}/{sensitivity['n']} differences are positive "
        f"(t p={pvalue(sensitivity['t_p'])}; sign-flip p={pvalue(sensitivity['sign_flip_p'])}). "
        "This supports an average LSTM advantage within this sweep, with dependence from reused seeds "
        "and configurations. None of the six individual three-seed comparisons reaches p<0.05 "
        "under the paired t test or exact sign-flip test.",
    ]
    for name, group in c["five_minus_ten"].items():
        paragraphs.append(
            f"For {name.upper() if name == 'lstm' else 'BoW'}, five minus ten descriptions gives "
            f"{group['mean_pp']:+.2f} points (paired t 95% CI {interval(group['t_ci95_pp'])}; "
            f"p={pvalue(group['t_p'])}; exact sign-flip p={pvalue(group['sign_flip_p'])}).")
    paragraphs.append(
        "The five-to-ten comparisons detect no change at the available sample size, consistent with a plateau. "
        "Three seeds do not establish equivalence or an optimum at five descriptions.")
    trend = c["data_amount_trend"]
    paragraphs.append(
        f"We correlate the per-configuration LSTM-minus-BoW gap with the paired text each "
        f"configuration actually fitted. Over {trend['training_pairs_range'][0]:,.0f} to "
        f"{trend['training_pairs_range'][1]:,.0f} image-description pairs, a "
        f"{trend['training_pairs_ratio']:.0f}-fold range, Spearman "
        f"rho={trend['spearman_rho']:+.2f} (p={pvalue(trend['spearman_p'])}) and Pearson r on log "
        f"pairs {trend['log_pearson_r']:+.2f} (p={pvalue(trend['log_pearson_p'])}). The "
        f"{trend['edge_group_size']} sparsest configurations average "
        f"{trend['mean_gap_smallest_pp']:+.2f} percentage points and the "
        f"{trend['edge_group_size']} richest {trend['mean_gap_largest_pp']:+.2f}. The gap does not "
        f"track text quantity when the two axes are pooled this way, which is compatible with the "
        f"per-axis reading in Section 5: the gap is smallest at the sparsest settings, but the "
        f"richest configuration, ten descriptions at every training image, also has one of the "
        f"smaller gaps. {len(trend['points'])} configuration means give the test little power, so "
        f"neither the pooled null nor the per-axis trend is resolved here.")
    budget = {row["descriptions"]: row for row in trend["training_budget"]
              if row["encoder"] == "lstm" and row["fit_images"] == max(
                  entry["fit_images"] for entry in trend["training_budget"])}
    paragraphs.extend([
        f"The training curves show how the extra descriptions act. With one description per image "
        f"the LSTM drives its training loss to {budget[1]['mean_final_train_loss']:.2f} and gives "
        f"back {abs(budget[1]['mean_val_drop_from_peak_pp']):.1f} percentage points from its "
        f"validation peak, which is the behaviour of an encoder that has memorised the "
        f"{budget[1]['fit_images'] * 1:,} fixed pairs available to it. With five descriptions the "
        f"sampled sentence changes between epochs, the training loss settles at "
        f"{budget[5]['mean_final_train_loss']:.2f}, and the fall from the peak is "
        f"{abs(budget[5]['mean_val_drop_from_peak_pp']):.1f} points. Early stopping accordingly "
        f"selects {budget[1]['mean_selected_epoch']:.1f} epochs at one description and "
        f"{budget[5]['mean_selected_epoch']:.1f} at five, so mean total gradient steps rise from "
        f"{budget[1]['mean_total_steps']:.0f} to {budget[5]['mean_total_steps']:.0f} even though "
        f"steps per epoch are the same. The one-to-five improvement therefore reflects both the "
        f"additional sentences and the longer run they permit, and these runs cannot separate the "
        f"two.",
        f"At ten descriptions the training loss is the highest of the three "
        f"({budget[10]['mean_final_train_loss']:.2f} against "
        f"{budget[5]['mean_final_train_loss']:.2f} at five), so that arm is the least converged at "
        f"any given epoch while early stopping selects no more epochs for it "
        f"({budget[10]['mean_selected_epoch']:.1f}). Its shortfall against five descriptions is "
        f"consistent with the patience of {budget[10]['patience']} epochs ending it early rather "
        f"than with an optimum at five."])
    return paragraphs


def write_discussion_d(result, path):
    d, fixed = result["ablation_d"], result["against_fixed_cca"]
    paragraphs = [r"% Generated by scripts/paired_stats.py from saved validation JSON.",
                  r"\paragraph{Ablation (d): image-head nonlinearity.}"]
    for name, group in d.items():
        label = "LSTM" if name == "lstm" else "BoW"
        paragraphs.append(
            f"Replacing the MLP image head with a single linear projection raises {label} InfoNCE accuracy "
            f"from {group['right_mean_pct']:.2f}\\% to {group['left_mean_pct']:.2f}\\%, a mean paired gain "
            f"of {group['mean_pp']:.2f} percentage points "
            f"(t 95\\% CI {interval(group['t_ci95_pp'])}; paired t $p={pvalue(group['t_p'])}$; "
            f"Wilcoxon $p={pvalue(group['wilcoxon_p'])}$; exact sign-flip $p={pvalue(group['sign_flip_p'])}$).")
    pooled = result["ablation_d_pooled"]
    positive = sum(1 for value in pooled["differences_pp"] if value > 0)
    paragraphs.append(
        f"Both encoders undergo the same intervention, so the six matched differences can be pooled: the linear "
        f"head gains {pooled['mean_pp']:.2f} percentage points "
        f"(t 95\\% CI {interval(pooled['t_ci95_pp'])}; BCa 95\\% CI {interval(pooled['bca_ci95_pp'])}; "
        f"paired t $p={pvalue(pooled['t_p'])}$; Wilcoxon $p={pvalue(pooled['wilcoxon_p'])}$; "
        f"exact sign-flip $p={pvalue(pooled['sign_flip_p'])}$), with {positive} of {pooled['n']} pairs favouring "
        f"the linear head. Pooling raises an effect across two encoders rather than replicating a dataset, and "
        f"the exact test is at its {pooled['n']}-pair floor, but the direction is consistent in every run: the "
        f"extra image-head nonlinearity costs accuracy in these configurations.")
    bow = fixed["b_ablation_d_infonce_bow_linear"]
    paragraphs += [
        r"\paragraph{What remains different from PCA+CCA.}",
        f"The fully linear BoW model reaches {bow['mean_acc_pct']:.2f}\\%, still "
        f"{-bow['mean_pp']:.2f} points below description PCA+CCA "
        f"({100 * bow['reference_acc']:.2f}\\%). Treating the deterministic CCA score as a fixed reference "
        f"gives a one-sample t 95\\% CI of {interval(bow['t_ci95_pp'])} points for BoW minus CCA "
        f"($p={pvalue(bow['t_p'])}$; exact sign-flip $p={pvalue(bow['sign_flip_p'])}$). "
        "The t test detects a negative gap; the three-seed exact test remains inconclusive.",
        "Both the objective/optimization and the text representation differ: InfoNCE uses a learned "
        "mean of word embeddings, whereas CCA uses TF-IDF followed by PCA. The current experiment "
        "cannot separate these contributions. A fixed TF-IDF input with a linear InfoNCE projection "
        "would isolate the objective/optimization difference more directly.",
        r"\paragraph{The MSE branch.}",
    ]
    mse = fixed["mse_lstm"]
    paragraphs.append(
        f"The MSE model averages {mse['mean_acc_pct']:.2f}\\%, "
        f"{mse['mean_pp']:.2f} points above description PCA+CCA "
        f"(one-sample t 95\\% CI {interval(mse['t_ci95_pp'])}; $p={pvalue(mse['t_p'])}$; "
        f"Wilcoxon $p={pvalue(mse['wilcoxon_p'])}$; exact sign-flip $p={pvalue(mse['sign_flip_p'])}$). "
        "Its mean advantage is not statistically resolved with three seeds. "
        "The observed shortfall relative to CCA concerns the InfoNCE branch; the MSE branch has the higher mean. "
        "These are exploratory validation comparisons without a multiple-testing correction.")
    path.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS_DIR)
    parser.add_argument("--discussion-d-only", action="store_true")
    args = parser.parse_args()
    if args.discussion_d_only:
        result = json.loads((args.root / "a_paired_stats.json").read_text())
        write_discussion_d(result, args.root.parent / "report" / "a_discussion_d.tex")
    else:
        result = build_statistics(args.root)
        write_outputs(result, args.root)
        # Regenerate the prose in the same run, so the discussion can never go stale
        # against the table it cites.
        write_discussion_d(result, args.root.parent / "report" / "a_discussion_d.tex")
    print(json.dumps({"pooled_c": result["ablation_c"]["pooled"],
                      "ablation_d": {key: {k: value[k] for k in ("mean_pp", "t_p", "sign_flip_p")}
                                     for key, value in result["ablation_d"].items()}}, indent=2))


if __name__ == "__main__":
    main()
