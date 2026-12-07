"""Refit A's selected transforms on trainval and stop before any test inference."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zsl.cca import PCACCA
from zsl.data import load_raw, load_stage
from zsl.results import RESULTS_DIR


def forbidden_inference(*args, **kwargs):
    """Fail closed if the fit-only check ever starts inference."""
    raise AssertionError("The trainval dry run must stop before inference or evaluation")


def main():
    selection = json.loads((RESULTS_DIR / "cca_val_selection.json").read_text())
    raw = load_raw()
    val = load_stage("val")
    stage = load_stage("test")
    assert stage.vocab is not val.vocab
    assert len(stage.fit_classes) == 150 and len(stage.y_train) == 7057
    assert len(stage.y_seen_heldout) == 1764
    np.testing.assert_array_equal(np.unique(stage.y_train), stage.fit_classes)
    assert not np.intersect1d(stage.fit_classes, stage.eval_classes).size
    assert np.isin(stage.y_seen_heldout, stage.fit_classes).all()
    attributes = stage.attributes[stage.fit_classes]
    rank = int(np.linalg.matrix_rank(attributes - attributes.mean(axis=0)))
    result = {
        "scope": "trainval fitting only; stopped before all test inference and metrics",
        "fit_images": len(stage.y_train), "fit_classes": len(stage.fit_classes),
        "seen_heldout_images": len(stage.y_seen_heldout),
        "vocabulary_size": len(stage.vocab), "validation_vocabulary_size": len(val.vocab),
        "fresh_vocabulary_object": stage.vocab is not val.vocab,
        "centered_fit_class_attribute_rank": rank,
        "test_inference_performed": False, "test_metrics_computed": False, "models": {},
    }
    with patch.object(PCACCA, "encode_images", forbidden_inference), \
         patch.object(PCACCA, "encode_texts", forbidden_inference), \
         patch.object(PCACCA, "encode_other", forbidden_inference), \
         patch.object(PCACCA, "class_prototypes", forbidden_inference):
        for side, entry in selection["selected"].items():
            source = RESULTS_DIR / entry["experiment"] / "val" / "seed0.json"
            config = json.loads(source.read_text())["config"]
            model = PCACCA(**{key: config[key] for key in
                             ("n_img_pca", "n_other_pca", "n_components", "reg", "side")})
            model.fit_stage(stage, raw)
            assert model._fitted
            assert np.isfinite(model.Wx).all() and np.isfinite(model.Wy).all()
            assert model.effective_components == config["n_components"]
            result["models"][side] = {
                "selected_validation_experiment": entry["experiment"],
                "requested_other_pca": model.n_other_pca,
                "effective_image_pca": model.effective_img_pca,
                "effective_other_pca": model.effective_other_pca,
                "effective_cca": model.effective_components,
                "fresh_tfidf_fitted": model.tfidf is not None,
                "attribute_rank_bound": len(stage.fit_classes) - 1 if side == "attr" else None,
            }
            print(f"{side}: fitted image/other/CCA dimensions "
                  f"{model.effective_img_pca}/{model.effective_other_pca}/{model.effective_components}",
                  flush=True)
    result["dimension_note"] = (
        "The selected attribute configuration requests 128 directions, so the trainval fit uses "
        "128, bounded by the centered class-attribute rank of 149. "
        "149 is a rank ceiling, not the selected effective dimension; hyperparameters were preserved.")
    target = RESULTS_DIR / "a_trainval_fit_dry_run.json"
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
