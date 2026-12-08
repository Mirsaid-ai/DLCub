"""McNemar test, per-class paired test, and an oracle for choosing between predictions for the two PCA+CCA modalities.

scripts/final_report.py records the 2x2 contingency of the description and attribute
predictions. This script adds three quantities that table does not state: the McNemar
exact p-value on the discordant images, a paired test on the 50 per-class accuracies,
and the accuracy of an oracle that chooses between the two predicted labels. It
recomputes the contingency from the saved predictions and checks it against the
committed JSON so the two scripts cannot drift apart silently.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zsl.predictions import load_predictions
from zsl.results import RESULTS_DIR

MODALITIES = ("pcacca_desc", "pcacca_attr")


def per_class_top1(correct: np.ndarray, y: np.ndarray, class_ids: np.ndarray) -> float:
    """Macro-average over classes, matching the metric reported in the tables."""
    return float(np.mean([correct[y == c].mean() for c in class_ids]))


def analyse(root: Path) -> dict:
    desc, attr = (load_predictions(name, "test", 0, root) for name in MODALITIES)
    order = {name: i for i, name in enumerate(attr["image_files"])}
    if (len(order) != len(attr["image_files"]) or len(desc["image_files"]) != len(order)
            or set(desc["image_files"]) != set(order)):
        raise ValueError("The two modalities must cover the same unique filenames.")
    index = np.asarray([order[name] for name in desc["image_files"]])
    if not np.array_equal(attr["y_true"][index], desc["y_true"]):
        raise ValueError("Saved ground truth disagrees between modalities.")
    y, class_ids = desc["y_true"], np.sort(desc["class_ids"])
    right_desc = desc["y_pred"] == y
    attr_predictions = attr["y_pred"][index]
    right_attr = attr_predictions == y

    both = int((right_desc & right_attr).sum())
    only_desc = int((right_desc & ~right_attr).sum())
    only_attr = int((right_attr & ~right_desc).sum())
    neither = int((~right_desc & ~right_attr).sum())
    discordant = only_desc + only_attr

    # Exact rather than chi-square: 926 discordant pairs is enough for either, and the
    # exact test needs no continuity correction.
    mcnemar = stats.binomtest(only_desc, discordant, 0.5, alternative="two-sided")

    # The headline metric is a per-class macro average, so also test the 50 per-class
    # differences. McNemar pools images and so ignores that class structure.
    per_class = np.asarray([[float(right_desc[y == c].mean()), float(right_attr[y == c].mean())]
                            for c in class_ids])
    class_diff_pp = 100 * (per_class[:, 0] - per_class[:, 1])

    # The oracle chooses between the two already predicted labels using ground truth.
    oracle = right_desc | right_attr
    both_required = right_desc & right_attr
    acc = {"description": per_class_top1(right_desc, y, class_ids),
           "attribute": per_class_top1(right_attr, y, class_ids),
           "oracle_union": per_class_top1(oracle, y, class_ids),
           "intersection": per_class_top1(both_required, y, class_ids)}

    expected = json.loads((root / "final_error_overlap.json").read_text())["counts"]
    recomputed = {"both_correct": both, "description_only_correct": only_desc,
                  "attribute_only_correct": only_attr, "both_wrong": neither}
    mismatch = {k: [expected.get(k), v] for k, v in recomputed.items() if expected.get(k) != v}
    if mismatch:
        raise ValueError(f"Prediction counts disagree with final_error_overlap.json: {mismatch}")

    return {
        "comparison": list(MODALITIES),
        "split": "test",
        "seed": 0,
        "images": int(len(y)),
        "classes": int(len(class_ids)),
        "counts": recomputed,
        "cross_check_against_final_error_overlap": "agrees",
        "disagreement_rate": float(np.mean(desc["y_pred"] != attr_predictions)),
        "correctness_disagreement_rate": discordant / len(y),
        "mcnemar": {"test": "exact binomial on discordant pairs",
                    "discordant_pairs": discordant,
                    "favouring_description": only_desc,
                    "favouring_attribute": only_attr,
                    "p": float(mcnemar.pvalue),
                    "ci95_share_favouring_description":
                        [float(v) for v in mcnemar.proportion_ci(0.95)]},
        "per_class_difference_pp": {
            "n": int(len(class_diff_pp)),
            "mean_pp": float(class_diff_pp.mean()),
            "sample_sd_pp": float(class_diff_pp.std(ddof=1)),
            "positive": int((class_diff_pp > 0).sum()),
            "negative": int((class_diff_pp < 0).sum()),
            "wilcoxon_p": float(stats.wilcoxon(class_diff_pp, alternative="two-sided").pvalue),
            "t_p": float(stats.ttest_1samp(class_diff_pp, 0).pvalue),
        },
        "per_class_top1_pct": {k: 100 * v for k, v in acc.items()},
        "oracle_headroom_pp": 100 * (acc["oracle_union"] - max(acc["description"], acc["attribute"])),
        "notes": [
            "The oracle is an upper bound for selectors restricted to the two predicted labels.",
            "McNemar conditions on the discordant pairs only and treats images as exchangeable.",
            "The per-class differences are 50 paired values on the metric the tables report.",
        ],
    }


def write_tex(result: dict, path: Path) -> None:
    mcnemar = result["mcnemar"]
    acc = result["per_class_top1_pct"]
    per_class = result["per_class_difference_pp"]
    lines = [
        r"% Generated by scripts/modality_overlap.py from saved test predictions.",
        rf"McNemar's exact test over the {mcnemar['discordant_pairs']:,} discordant images gives "
        rf"$p={mcnemar['p']:.4f}$, and on per-class top-1 the mean difference across the "
        rf"{per_class['n']} test species is {per_class['mean_pp']:+.2f} percentage points "
        rf"(Wilcoxon $p={per_class['wilcoxon_p']:.4f}$).",
        rf"The description and attribute predictions differ on "
        rf"{100 * result['disagreement_rate']:.1f}\% of images. Exactly one prediction is correct on "
        rf"{100 * result['correctness_disagreement_rate']:.1f}\%. Taking an image as correct when "
        rf"either model is correct gives {acc['oracle_union']:.2f}\% per-class top-1, against "
        rf"{acc['description']:.2f}\% for descriptions and {acc['attribute']:.2f}\% for "
        rf"attributes alone; requiring both gives {acc['intersection']:.2f}\%. The union is "
        rf"{result['oracle_headroom_pp']:.1f} points above the better single model.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    result = analyse(args.results_root)
    (args.results_root / "final_modality_overlap_tests.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_tex(result, args.results_root / "tables" / "final_modality_tests.tex")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
