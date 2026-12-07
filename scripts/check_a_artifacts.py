"""Verify owner A's saved validation predictions, retrieval inputs and checkpoint restoration."""
from __future__ import annotations

import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_cca import _tmp_accuracy
from scripts.validation_artifacts import ROOT
from zsl.data import load_stage
from zsl.predictions import load_predictions
from zsl.results import RESULTS_DIR
from scripts.a_result_io import load_run_records as load_results
from zsl.train import TrainConfig, build_model, subsample_images


def main():
    stage = load_stage("val")
    records = [row for row in load_results(split="val")
               if row["experiment"].startswith(("pcacca_", "ablation_c_", "audit_pcacca_", "control_pcacca_"))]
    neural = [row for row in records if row["extra"].get("ablation") == "c"]
    cache_count = 0
    for row in records:
        predictions = load_predictions(row["experiment"], "val", row["seed"])
        np.testing.assert_array_equal(predictions["y_true"], stage.y_eval)
        np.testing.assert_array_equal(predictions["image_files"], stage.files_eval)
        np.testing.assert_array_equal(predictions["class_ids"], stage.eval_classes)
        score = _tmp_accuracy(predictions["y_true"], predictions["y_pred"], stage.eval_classes)
        np.testing.assert_allclose(score, row["metrics"]["acc"], rtol=0, atol=1e-12)
        if row["extra"].get("ablation") != "c":
            continue
        with np.load(ROOT / row["extra"]["embeddings_file"], allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        assert str(arrays["stage_name"]) == "val" and int(arrays["seed"]) == row["seed"]
        assert json.loads(str(arrays["config"])) == row["config"]
        np.testing.assert_array_equal(arrays["img_y"], stage.y_eval)
        np.testing.assert_array_equal(arrays["eval_classes"], stage.eval_classes)
        np.testing.assert_array_equal(arrays["proto_y"], stage.eval_classes)
        np.testing.assert_array_equal(arrays["image_files"], stage.files_eval)
        owners = arrays["txt_img_idx"]
        np.testing.assert_array_equal(owners, np.repeat(np.arange(len(stage.y_eval)), 10))
        assert len(arrays["txt_emb"]) == len(owners)
        for key in ("img_emb", "txt_emb", "protos"):
            assert np.isfinite(arrays[key]).all()
            np.testing.assert_allclose(np.linalg.norm(arrays[key], axis=1), 1, atol=2e-6)
        cached_prediction = arrays["proto_y"][(arrays["img_emb"] @ arrays["protos"].T).argmax(axis=1)]
        np.testing.assert_array_equal(cached_prediction, predictions["y_pred"])
        assert (ROOT / row["extra"]["checkpoint_file"]).is_file()
        cache_count += 1

    restored = []
    for encoder in ("lstm", "bow"):
        row = next(row for row in neural if row["config"]["text"] == encoder
                   and row["config"]["desc_per_image"] == 10
                   and row["config"]["image_fraction"] == 1.0 and row["seed"] == 0)
        saved = torch.load(ROOT / row["extra"]["checkpoint_file"], map_location="cpu", weights_only=True)
        assert saved["best_epoch"] == row["best_epoch"] and saved["config"] == row["config"]
        cfg = TrainConfig(**saved["config"])
        subset = subsample_images(stage.y_train, cfg.image_fraction, np.random.default_rng(row["seed"]))
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(cfg, stage, stage.X_train[subset], dev)
        for name, state in saved["module_states"].items():
            getattr(model, name).load_state_dict(state, strict=True)
        with np.load(ROOT / row["extra"]["embeddings_file"], allow_pickle=False) as cache:
            # Match the original device and batching; CPU and cuDNN arithmetic can differ.
            images = model.encode_images(stage.X_eval)
            tokens = [s for descriptions in stage.desc_eval for s in descriptions]
            texts = model.encode_texts(tokens)
            tolerance = 1e-6 if dev.type == "cuda" else 1e-4
            np.testing.assert_allclose(images, cache["img_emb"], rtol=0, atol=tolerance)
            np.testing.assert_allclose(texts, cache["txt_emb"], rtol=0, atol=tolerance)
            image_error = float(np.max(np.abs(images - cache["img_emb"])))
            text_error = float(np.max(np.abs(texts - cache["txt_emb"])))
        restored.append({"experiment": row["experiment"], "seed": 0,
                         "best_epoch": row["best_epoch"], "restored_embeddings_match": True,
                         "device": str(dev), "max_image_error": image_error, "max_text_error": text_error})
    result = {"stage": "val", "predictions_verified": len(records), "neural_caches_verified": cache_count,
              "checkpoint_restore_checks": restored, "test_evaluated": False,
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "torch": torch.__version__, "cuda": torch.version.cuda,
                              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
    (RESULTS_DIR / "a_artifact_checks.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
