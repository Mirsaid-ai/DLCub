"""Audit owner A's fitted inputs and validation prototypes, without evaluating test classes."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_cca import _tmp_accuracy, summarize
from scripts.validation_artifacts import collect_embeddings, save_embeddings
from zsl import cca, data
from zsl.predictions import load_predictions, save_predictions
from zsl.results import RESULTS_DIR, save_result
from scripts.a_result_io import load_run_records as load_results
from zsl.text import Vocab


def normalize(values):
    return values / np.linalg.norm(values, axis=1, keepdims=True).clip(min=1e-12)


def leave_one_image_out(arrays: dict) -> np.ndarray:
    """Remove a query image's own descriptions from its class prototype only.

    All other candidate prototypes remain unchanged. No transform is refitted;
    cached normalized sentence embeddings are summed, subtracted and normalized.
    This is a validation diagnostic, not an alternative hyperparameter search.
    """
    images, texts = arrays["img_emb"], arrays["txt_emb"]
    labels, classes = arrays["img_y"], arrays["proto_y"]
    owners = arrays["txt_img_idx"]
    row_of = {int(c): i for i, c in enumerate(classes)}
    rows = np.asarray([row_of[int(c)] for c in labels])
    image_sums = np.zeros_like(images)
    np.add.at(image_sums, owners, texts)
    class_sums = np.zeros_like(arrays["protos"])
    np.add.at(class_sums, rows, image_sums)
    if np.any(np.bincount(rows, minlength=len(classes)) < 2):
        raise ValueError("Leave-one-image-out requires at least two images per class")
    np.testing.assert_allclose(normalize(class_sums), arrays["protos"], atol=2e-6)
    without_self = normalize(class_sums[rows] - image_sums)
    scores = images @ arrays["protos"].T
    scores[np.arange(len(images)), rows] = np.einsum("ij,ij->i", images, without_self)
    return classes[scores.argmax(axis=1)]


def audited_description_fit(config: dict):
    """Intercept all five fitting calls and compare actual inputs with the train split."""
    raw = data.load_raw()
    fit_idx = raw.locs["train"]
    expected_ids = np.unique(raw.labels[fit_idx])
    expected_sentences = [s for descriptions in data.read_descriptions(raw, fit_idx) for s in descriptions]
    observations = {}

    def record(name, labels, count):
        ids = np.unique(labels)
        np.testing.assert_array_equal(ids, expected_ids)
        data.assert_no_test_classes(raw, ids)
        observations[name] = {"class_ids": ids.tolist(), "rows": int(count),
                              "actual_inputs_match_train_split": True}

    original_vocab = Vocab.build

    def build_vocab(sentences, *args, **kwargs):
        assert sentences == expected_sentences, "Vocabulary saw non-training descriptions"
        record("vocab", raw.labels[fit_idx], len(sentences))
        return original_vocab(sentences, *args, **kwargs)

    with patch.object(Vocab, "build", side_effect=build_vocab):
        stage = data.load_stage("val")
    np.testing.assert_array_equal(stage.fit_classes, expected_ids)
    np.testing.assert_array_equal(stage.X_train, raw.features[fit_idx])
    np.testing.assert_array_equal(stage.y_train, raw.labels[fit_idx])
    assert stage.files_train == [raw.image_files[i] for i in fit_idx]
    assert not np.intersect1d(stage.fit_classes, stage.eval_classes).size
    tokens = [s for descriptions in stage.desc_train for s in descriptions]
    assert tokens == [stage.vocab.encode(s) for s in expected_sentences], "Training token sources differ"
    counts = [len(descriptions) for descriptions in stage.desc_train]
    pair_labels = np.repeat(stage.y_train, counts)
    captured = {}
    original_tfidf = cca.fit_tfidf
    original_pca = cca._CenteredPCA.fit_transform
    original_cca = cca.PCACCA._fit_cca

    def fit_tfidf(actual):
        assert actual == tokens, "TF-IDF saw non-training token sequences"
        record("tfidf", pair_labels, len(actual))
        vectorizer = original_tfidf(actual)
        captured["tfidf"] = vectorizer.transform(tokens)
        return vectorizer

    def fit_pca(self, values, dimension):
        if sparse.issparse(values):
            assert values.shape == captured["tfidf"].shape
            assert (values != captured["tfidf"]).nnz == 0, "Text PCA input mismatch"
            record("text_pca", pair_labels, values.shape[0])
            captured["text_scores"] = original_pca(self, values, dimension)
            return captured["text_scores"]
        np.testing.assert_array_equal(values, stage.X_train)
        record("image_pca", stage.y_train, len(values))
        captured["image_scores"] = original_pca(self, values, dimension)
        return captured["image_scores"]

    def fit_cca(self, images, texts):
        np.testing.assert_array_equal(images, np.repeat(captured["image_scores"], counts, axis=0))
        np.testing.assert_array_equal(texts, captured["text_scores"])
        record("cca", pair_labels, len(images))
        return original_cca(self, images, texts)

    with patch.object(cca, "fit_tfidf", fit_tfidf), \
            patch.object(cca._CenteredPCA, "fit_transform", fit_pca), \
            patch.object(cca.PCACCA, "_fit_cca", fit_cca):
        model = cca.PCACCA(config["n_img_pca"], config["n_other_pca"], config["n_components"],
                          config["reg"], side="desc").fit_stage(stage, raw)
    assert set(observations) == {"vocab", "tfidf", "image_pca", "text_pca", "cca"}
    for name, observation in observations.items():
        print(f"{name}: rows={observation['rows']} class_ids={observation['class_ids']}", flush=True)
    return raw, stage, model, observations


def save_diagnostic(experiment, stage, prediction, config, extra):
    path = save_predictions(experiment, "val", 0, stage.files_eval, stage.y_eval,
                            prediction, class_ids=stage.eval_classes)
    scores = {"acc": _tmp_accuracy(stage.y_eval, prediction, stage.eval_classes),
              "p50": None, "r1": None, "r5": None, "r10": None,
              "chance_acc": 1 / len(stage.eval_classes)}
    save_result(experiment, "val", 0, scores, config, 0,
                extra=dict(extra, predictions_file=path.name, test_evaluated=False,
                           metrics_scope="temporary_per_class_top1_only"))
    return scores["acc"]


def main():
    rows = load_results(split="val")
    selection = summarize([row["experiment"] for row in rows
                           if row["experiment"].startswith("pcacca_")], RESULTS_DIR)
    best = selection["selected"]
    raw, stage, description, observations = audited_description_fit(best["desc"]["config"])
    audit = {"stage": "val", "fit_classes": stage.fit_classes.tolist(),
             "eval_classes": stage.eval_classes.tolist(), "objects": observations,
             "test_evaluated": False, "all_fitted_scopes_verified": True}
    (RESULTS_DIR / "a_fit_scope_audit.json").write_text(json.dumps(audit, indent=2))
    arrays = collect_embeddings(description, stage)
    original = load_predictions(best["desc"]["experiment"], "val", 0)
    predicted = arrays["proto_y"][(arrays["img_emb"] @ arrays["protos"].T).argmax(axis=1)]
    np.testing.assert_array_equal(predicted, original["y_pred"])
    np.testing.assert_array_equal(arrays["img_y"], original["y_true"])
    path = save_embeddings(best["desc"]["experiment"], 0, arrays, config=best["desc"]["config"])
    loo_prediction = leave_one_image_out(arrays)
    loo_acc = save_diagnostic("audit_pcacca_desc_leave_one_image_out", stage, loo_prediction,
                             dict(best["desc"]["config"], prototype="leave_one_image_out"),
                             {"baseline_experiment": best["desc"]["experiment"]})
    cfg = best["attr"]["config"]
    attribute = cca.PCACCA(cfg["n_img_pca"], cfg["n_other_pca"], cfg["n_components"],
                           cfg["reg"], side="attr").fit_stage(stage, raw)
    attr_arrays = collect_embeddings(attribute, stage)
    attr_prediction = attr_arrays["proto_y"][(attr_arrays["img_emb"] @ attr_arrays["protos"].T).argmax(axis=1)]
    np.testing.assert_array_equal(attr_prediction, load_predictions(best["attr"]["experiment"], "val", 0)["y_pred"])
    attr_path = save_embeddings(best["attr"]["experiment"], 0, attr_arrays, config=cfg)
    normalized_stage = replace(stage, attributes=stage.attributes_l2)
    control = cca.PCACCA(cfg["n_img_pca"], cfg["n_other_pca"], cfg["n_components"],
                         cfg["reg"], side="attr").fit_stage(normalized_stage, raw)
    control_arrays = collect_embeddings(control, normalized_stage)
    control_prediction = control_arrays["proto_y"][(control_arrays["img_emb"] @ control_arrays["protos"].T).argmax(axis=1)]
    control_acc = save_diagnostic("control_pcacca_attr_l2", stage, control_prediction,
                                 dict(cfg, attributes="att (per-class L2 normalized)"),
                                 {"baseline_experiment": best["attr"]["experiment"],
                                  "retuned": False})
    from scripts.validation_artifacts import ROOT
    summary = {"stage": "val", "chance_acc": 1 / len(stage.eval_classes),
               "description_acc": best["desc"]["val_acc"], "leave_one_image_out_acc": loo_acc,
               "leave_one_image_out_delta_pp": 100 * (loo_acc - best["desc"]["val_acc"]),
               "attribute_fraction_acc": best["attr"]["val_acc"], "attribute_l2_acc": control_acc,
               "attribute_l2_retuned": False, "test_evaluated": False,
               "description_sentences_per_class": {str(int(c)): int(sum(len(d) for d, y in
                    zip(stage.desc_eval, stage.y_eval) if y == c)) for c in stage.eval_classes},
               "embeddings": {best["desc"]["experiment"]: path.relative_to(ROOT).as_posix(),
                              best["attr"]["experiment"]: attr_path.relative_to(ROOT).as_posix()}}
    (RESULTS_DIR / "a_prototype_audit.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
