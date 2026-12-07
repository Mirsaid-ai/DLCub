"""Compute P@50 and R@1/5/10 offline from the cached validation embeddings.

Owner C's zsl.metrics.evaluate is the project's shared evaluator and is still a stub, so the
retrieval columns of every results table read "Pending". Every neural run already stored the
arrays those metrics need (image embeddings, class prototypes, text embeddings and the
text-to-image row map), so the metrics can be recovered without retraining anything.

This script is a stand-in and deliberately lives outside the zsl package: it does not import,
modify or replace zsl/metrics.py. When owner C lands evaluate(), run
tests/test_a_tmp_accuracy.py (its cross-check activates automatically) and compare the numbers
written here against the shared evaluator before deleting this file.

Metric definitions follow Sec. 4.4 of the project description:
  acc      per-class top-1: accuracy computed per class, then averaged over classes.
  p50      class retrieval: each class prototype queries all evaluation images; the fraction of
           its 50 highest-ranked images belonging to that class, averaged over classes.
  r1/5/10  instance retrieval: each single description queries all evaluation images; whether its
           own image appears in the top k, averaged over descriptions.

Chance levels: 1/C for acc and p50 (a uniformly random ranking retrieves class c with
probability n_c/N, and the class-averaged value of n_c/N is 1/C), and k/N for R@k.

Usage:  python scripts/compute_retrieval.py [--split val] [--out results/retrieval_val.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache" / "validation_embeddings"
RESULTS_DIR = ROOT / "results"
TOP_P = 50                       # P@50, fixed by the project description
RECALL_KS = (1, 5, 10)
CHUNK = 4096                     # text rows scored per block, to bound peak memory


def _check_normalized(name: str, arr: np.ndarray) -> None:
    """The ZSLModel contract stores L2-normalized rows; cosine is then a plain dot product."""
    norms = np.linalg.norm(arr, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(f"{name} rows are not L2-normalized (min {norms.min():.4f}, "
                         f"max {norms.max():.4f})")


def per_class_top1(img_emb: np.ndarray, img_y: np.ndarray,
                   protos: np.ndarray, proto_y: np.ndarray) -> float:
    """Nearest-prototype accuracy computed per class, then averaged over classes."""
    pred = proto_y[(img_emb @ protos.T).argmax(axis=1)]
    return float(np.mean([np.mean(pred[img_y == c] == c) for c in proto_y]))


def precision_at_k(img_emb: np.ndarray, img_y: np.ndarray, protos: np.ndarray,
                   proto_y: np.ndarray, k: int = TOP_P) -> tuple[float, int]:
    """Class retrieval P@k, averaged over classes. Also returns the smallest class size, because
    a class with fewer than k images caps its own P@k at n_c / k."""
    sims = protos @ img_emb.T                       # (C, N)
    k = min(k, sims.shape[1])
    top = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    hits = [np.mean(img_y[row] == c) for row, c in zip(top, proto_y)]
    smallest = int(min(np.sum(img_y == c) for c in proto_y))
    return float(np.mean(hits)), smallest


def recall_at_ks(txt_emb: np.ndarray, txt_img_idx: np.ndarray, img_emb: np.ndarray,
                 ks=RECALL_KS) -> dict[int, float]:
    """Instance retrieval: each description queries all evaluation images for its own image."""
    kmax = min(max(ks), img_emb.shape[0])
    found = {k: 0 for k in ks}
    for start in range(0, txt_emb.shape[0], CHUNK):
        block = txt_emb[start:start + CHUNK]
        target = txt_img_idx[start:start + CHUNK]
        sims = block @ img_emb.T                    # (B, N)
        top = np.argpartition(-sims, kth=kmax - 1, axis=1)[:, :kmax]
        order = np.take_along_axis(sims, top, axis=1).argsort(axis=1)[:, ::-1]
        ranked = np.take_along_axis(top, order, axis=1)
        match = ranked == target[:, None]           # (B, kmax)
        for k in ks:
            found[k] += int(match[:, :k].any(axis=1).sum())
    n = txt_emb.shape[0]
    return {k: found[k] / n for k in ks}


def evaluate_archive(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["split"]) != "val" or str(archive["stage_name"]) != "val":
            raise ValueError("This temporary evaluator only accepts validation archives")
        z = {key: archive[key] for key in archive.files}
    img_emb, img_y = z["img_emb"].astype(np.float32), z["img_y"]
    protos, proto_y = z["protos"].astype(np.float32), z["proto_y"]
    _check_normalized("img_emb", img_emb)
    _check_normalized("protos", protos)

    n_images, n_classes = img_emb.shape[0], protos.shape[0]
    if img_y.shape != (n_images,) or proto_y.shape != (n_classes,):
        raise ValueError("Embedding rows and labels must align")
    if len(np.unique(proto_y)) != n_classes or set(img_y) != set(proto_y):
        raise ValueError("Each candidate class must occur exactly once in proto_y and have images")
    acc = per_class_top1(img_emb, img_y, protos, proto_y)
    p50, smallest = precision_at_k(img_emb, img_y, protos, proto_y)

    out = {"acc": acc, "p50": p50, "r1": None, "r5": None, "r10": None,
           "chance_acc": 1.0 / n_classes, "chance_p50": 1.0 / n_classes,
           "chance_r1": None, "chance_r5": None, "chance_r10": None,
           "n_images": n_images, "n_classes": n_classes,
           "smallest_class": smallest, "p50_ceiling": min(1.0, smallest / TOP_P),
           "mean_p50_ceiling": float(np.mean([min(1.0, np.sum(img_y == c) / TOP_P)
                                              for c in proto_y])),
           "source": "scripts/compute_retrieval.py"}

    if "txt_emb" in z and z["txt_emb"].ndim == 2 and z["txt_emb"].size:
        txt_emb = z["txt_emb"].astype(np.float32)
        _check_normalized("txt_emb", txt_emb)
        indices = z["txt_img_idx"]
        if (indices.shape != (len(txt_emb),) or not np.issubdtype(indices.dtype, np.integer)
                or (indices < 0).any() or (indices >= n_images).any()):
            raise ValueError("txt_img_idx must map every description to a valid image row")
        rec = recall_at_ks(txt_emb, z["txt_img_idx"], img_emb)
        out.update({f"r{k}": rec[k] for k in RECALL_KS})
        out.update({f"chance_r{k}": k / n_images for k in RECALL_KS})
        out["n_descriptions"] = int(txt_emb.shape[0])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val",), default="val")
    ap.add_argument("--out", default=None, help="markdown summary path")
    args = ap.parse_args()

    archives = sorted(CACHE_DIR.glob(f"*/{args.split}/seed*.npz"))
    if not archives:
        raise SystemExit(f"no cached embeddings under {CACHE_DIR}/*/{args.split}/")

    rows = []
    for path in archives:
        experiment, seed = path.parents[1].name, int(path.stem.replace("seed", ""))
        metrics = evaluate_archive(path)
        metrics.update({"experiment": experiment, "split": args.split, "seed": seed})

        # cross-check: the stored accuracy came from the temporary selection function
        run_json = RESULTS_DIR / experiment / args.split / f"seed{seed}.json"
        stored = json.loads(run_json.read_text())["metrics"]["acc"]
        if stored is None or abs(stored - metrics["acc"]) >= 1e-6:
            raise ValueError(f"Accuracy mismatch for {experiment} seed{seed}: "
                             f"stored {stored}, recomputed {metrics['acc']}")

        target = RESULTS_DIR / experiment / args.split / f"seed{seed}_retrieval.json"
        target.write_text(json.dumps(metrics, indent=2, default=float))
        rows.append(metrics)
        print(f"{experiment:<42} seed{seed}  acc {100 * metrics['acc']:5.2f}  "
              f"p50 {100 * metrics['p50']:5.2f}  "
              + ("  ".join(f"r{k} {100 * metrics[f'r{k}']:5.2f}" for k in RECALL_KS)
                 if metrics["r1"] is not None else "r@k n/a"), flush=True)

    print(f"\nRecomputed accuracy matches the stored value for all {len(rows)} runs.")

    by_experiment: dict[str, list[dict]] = {}
    for row in rows:
        by_experiment.setdefault(row["experiment"], []).append(row)

    def agg(group: list[dict], key: str) -> str:
        vals = [g[key] for g in group if g[key] is not None]
        if not vals:
            return "n/a"
        mean = 100 * float(np.mean(vals))
        if len(vals) == 1:
            return f"{mean:.2f}"
        return f"{mean:.2f} +/- {100 * float(np.std(vals, ddof=1)):.2f}"

    lines = [f"# Retrieval metrics ({args.split} classes), computed offline from cached embeddings",
             "",
             "Produced by scripts/compute_retrieval.py while zsl/metrics.py is a stub. "
             "Replace with owner C's evaluate() once it lands.",
             "",
             f"Chance: acc and P@50 {100 / rows[0]['n_classes']:.2f}%, "
             + ", ".join(f"R@{k} {100 * k / rows[0]['n_images']:.2f}%" for k in RECALL_KS),
             f"Smallest evaluation class: {rows[0]['smallest_class']} images "
             f"(that class's P@50 ceiling {100 * rows[0]['p50_ceiling']:.1f}%). "
             f"The class-averaged P@50 ceiling is {100 * rows[0]['mean_p50_ceiling']:.2f}%.",
             "",
             "| Experiment | Seeds | acc (%) | P@50 (%) | R@1 (%) | R@5 (%) | R@10 (%) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for experiment, group in sorted(by_experiment.items()):
        lines.append(f"| {experiment} | {len(group)} | " +
                     " | ".join(agg(group, k) for k in ("acc", "p50", "r1", "r5", "r10")) + " |")

    out_path = Path(args.out) if args.out else RESULTS_DIR / f"retrieval_{args.split}.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path.relative_to(ROOT)} and {len(rows)} per-run retrieval JSON files.")


if __name__ == "__main__":
    main()
