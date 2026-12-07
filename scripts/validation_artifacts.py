"""Save owner A's validation outputs for later evaluation by owner C.

Only fixed embeddings and model states are saved here. Retrieval metrics remain
the responsibility of zsl.metrics; no retrieval implementation is duplicated.
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_DIR = ROOT / "data" / "cache" / "validation_embeddings"
CHECKPOINT_DIR = ROOT / "checkpoints"


def collect_embeddings(model, stage) -> dict[str, np.ndarray]:
    """Collect normalized validation embeddings without fitting any transform."""
    if stage.name != "val":
        raise ValueError("Development artifacts must use the validation stage")
    return collect_stage_embeddings(model, stage)


def collect_stage_embeddings(model, stage) -> dict[str, np.ndarray]:
    """Encode one stage's evaluation gallery and preserve caption-to-image row indices."""
    arrays = {
        "img_emb": model.encode_images(stage.X_eval), "img_y": np.asarray(stage.y_eval),
        "protos": model.class_prototypes(stage.eval_classes),
        "proto_y": np.asarray(stage.eval_classes),
        "image_files": np.asarray(stage.files_eval, dtype=str),
        "class_names": np.asarray([stage.class_names[c] for c in stage.eval_classes], dtype=str),
        "split": np.asarray(stage.name), "stage_name": np.asarray(stage.name),
        "eval_classes": np.asarray(stage.eval_classes), "format_version": np.asarray(1),
    }
    if model.has_text:
        sentences = [tokens for descriptions in stage.desc_eval for tokens in descriptions]
        arrays["txt_emb"] = model.encode_texts(sentences)
        arrays["txt_img_idx"] = np.repeat(np.arange(len(stage.y_eval)),
                                           [len(descriptions) for descriptions in stage.desc_eval])
        if arrays["txt_emb"].shape != (len(sentences), arrays["img_emb"].shape[1]):
            raise ValueError("Text embeddings do not align with their source images")
    return arrays


def metric_inputs(arrays: dict[str, np.ndarray]) -> dict:
    """Arguments for the existing owner C evaluate contract; no metrics are computed."""
    return {key: arrays.get(key) for key in
            ("img_emb", "img_y", "protos", "proto_y", "txt_emb", "txt_img_idx")}


def save_embeddings(experiment: str, seed: int, arrays: dict[str, np.ndarray],
                    root: Path = EMBEDDING_DIR, *, config: dict | None = None) -> Path:
    """Save pickle-free arrays in the gitignored cache, preserving floating-point precision."""
    if str(arrays["split"]) != "val":
        raise ValueError("Only validation embeddings may be saved by this helper")
    path = Path(root) / experiment / "val" / f"seed{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(arrays, seed=np.asarray(seed), stage_name=np.asarray("val"),
                   eval_classes=np.asarray(arrays["proto_y"]),
                   config=np.asarray(json.dumps(config or {}, sort_keys=True)))
    np.savez_compressed(path, **payload)
    return path


def save_checkpoint(experiment: str, seed: int, result, config,
                    root: Path = CHECKPOINT_DIR) -> Path:
    """Save named CPU module states and metadata; exclude raw data and Stage objects."""
    import torch

    states = {}
    for name in ("image_encoder", "text_encoder", "attr_encoder", "tau"):
        module = getattr(result.model, name)
        if module is not None:
            states[name] = {key: value.detach().cpu() for key, value in module.state_dict().items()}
    path = Path(root) / experiment / "val" / f"seed{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": 1, "stage": "val", "seed": seed,
                "model_name": result.model.name, "config": config.to_dict(),
                "best_epoch": result.best_epoch, "module_states": states}, path)
    return path
