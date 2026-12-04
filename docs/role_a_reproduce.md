# Reproduce Role A's validation work

Run commands from the repository root after installing requirements and providing the existing data. This guide never invokes test-stage evaluation. The 36 required one-factor runs are complete; the optional 36 interior runs remain unexecuted.

## Environment and checks

The verified local interpreter is `../.venv310/Scripts/python.exe`; replace `python` below with that path on this Windows checkout. Versions and the GPU are recorded in `results/a_artifact_checks.json`. Limit BLAS threads to avoid oversubscription.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTEST_DEBUG_TEMPROOT = (Resolve-Path ../.work/pytest-temp).Path
python -m pytest -q tests
python scripts/check_alignment.py
```

The temporary-accuracy comparison test intentionally skips only while C's evaluator raises NotImplementedError. All real-data tests run. The temporary pytest directory is a local workaround; other machines can omit that environment setting.

## PCA+CCA and audit

```sh
python scripts/run_cca.py --sweep --side both
python scripts/run_cca.py --sweep --side attr --reg-grid 0.3 1 3 10 30 100
python scripts/audit_a_validation.py
```

The first command reproduces 108 trials. The second adds 102 attribute trials because the original optimum was at the ridge boundary. The audit combines all 210 saved trials before selecting configurations, records the actual fitting inputs of all five transforms, reproduces the selected predictions, caches embeddings, evaluates leave-one-image-out prototypes, and compares the alternate attribute normalization without retuning it.

The combined selections live in `results/cca_val_selection.json`. The two sides have different regularization-search budgets. `a_fit_scope_audit.json` contains exact class IDs; `a_prototype_audit.json` contains the diagnostic scores and selected CCA cache paths.

## Ablation (c)

```sh
# Preview the required 36 runs; no training starts.
python scripts/sweep_ablation_c.py --batch main

# Time a single full-data LSTM run first.
python scripts/sweep_ablation_c.py --run --accuracy-only --texts lstm --desc-counts 10 --image-fractions 1 --seeds 0

# Complete the one-factor plan, keeping matching completed runs and their caches.
python scripts/sweep_ablation_c.py --run --accuracy-only --batch main --resume
```

The pilot's `extra.wall_seconds` includes fitting, validation inference, and saving artifacts, excluding common stage loading and the final JSON write. It measured 25.55 seconds here; multiplying by 72 gives a rough 30.7-minute budget, not a runtime guarantee. Five initial baseline runs predate the wall-timer addition; their epoch timings remain available in history. They were not retrained just to fill timing metadata.

`--batch interior` selects the optional remaining 36 runs. `--batch full` selects all 72. Neither is needed to reproduce the current required figures. The standard path without `--accuracy-only` still checks C's evaluator before loading data or training.

Run names identify method, encoder, description count and image fraction. Resume rejects configurations that differ from the saved JSON. To compare a new learning rate or cap, extend the experiment names before running. The output-root option separates JSON and predictions only; it does not rename the embedding or checkpoint directories. No learning-rate search was performed in this batch.

## Artifact contract and handoff to C

Each neural run has:

- `results/<experiment>/val/seed<k>.json`: metrics, configuration, history, best epoch, parameter count and paths.
- `results/<experiment>/val/seed<k>_predictions.npz`: ordered filenames, true labels, predicted labels and candidate classes.
- `data/cache/validation_embeddings/<experiment>/val/seed<k>.npz`: normalized `img_emb`, `txt_emb`, `protos`; `img_y`, `proto_y`, `txt_img_idx`; filenames, class names, `eval_classes`, `stage_name`, `seed`, and `config` as a JSON string.
- `checkpoints/<experiment>/val/seed<k>.pt`: named CPU state dictionaries for the restored best model, configuration, seed and best epoch.

Load NPZ archives with `allow_pickle=False`. `txt_img_idx[j]` is the row in `img_emb` for the image described by sentence `j`; it is not a class ID. The full validation cache has 2,355 images and 23,550 descriptions. Attribute CCA archives omit text arrays; `scripts.validation_artifacts.metric_inputs` maps their absence to None.

Checkpoints and large embedding caches are ignored by Git. The tracked paths refer to this checkout, so C needs a separately agreed copy of those artifacts to evaluate on another computer. The raw archives are retained untouched.

After C implements the evaluator, first run `python -m pytest -q tests/test_a_tmp_accuracy.py`. Once the accuracy comparison passes, C can load an archive and call `evaluate(**metric_inputs(arrays))`. This requires no training. Replace temporary accuracy callers with the shared evaluator and remove the temporary helper after migration; retain the imbalanced accuracy regression test.

## Tables, figures and report fragments

```sh
python scripts/check_a_artifacts.py
python scripts/make_tables.py
python scripts/make_a_figures.py
```

All numerical tables and figures read saved per-run JSON; the diagnostic discussion also reads the audit JSON. Means use seeds 0/1/2 and standard deviations use the sample formula with divisor n-1. A deterministic one-run CCA result has no estimated seed standard deviation. Pending retrieval scores remain labelled Pending, while undefined attribute instance-retrieval scores are N/A.

Outputs:

- `results/figures/a_pca_validation.{png,pdf}`.
- `results/figures/a_ablation_descriptions.{png,pdf}` and `a_ablation_images.{png,pdf}`.
- `results/figures/a_ablation_learning_curves.{png,pdf}`; means stop at the shortest history among the three seeds, without inventing epochs after early stopping.
- `results/tables/all_val.csv`, LaTeX aggregate tables, and one selected-model table per metric.
- `results/ablation_c_cap_audit.json` and `results/a_validation_summary.md`.
- `report/a_related_work.tex`: literature items (iii), CCA/PCA/factor models, and (iv), pretraining-class isolation.
- `report/a_methods.tex` and `report/a_references.bib`.
- `report/a_validation_discussion.tex`, generated from measurements.

The text files are report fragments for the existing ICLR template, not a completed final report. Merge the bibliography and include the fragments in the team's document. Use natbib for citations and longtable for the full aggregate tables. Final test tables and retrieval figures remain pending their owners and the hyperparameter freeze.
