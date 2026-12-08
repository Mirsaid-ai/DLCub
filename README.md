# CLIP-like zero-shot bird recognition on CUB

ECE 685D Fall 2026, Project 4, **Option F** (frozen ResNet-101 features from xlsa17).
The neural models align images, sentences and attributes in a 256-d space; PCA+CCA uses its
selected canonical dimension. We recognize unseen bird species from their descriptions or
attributes alone. The team plan, roles and schedule are in
the shared team doc. Due Mon Dec 7, 11:59 pm ET.

## Setup

```bash
pip install -r requirements.txt
bash scripts/download_data.sh        # ~2.9 GB download, ~11 GB extracted, into data/raw/
python scripts/check_alignment.py
python -m pytest -q tests
```

## Layout and owners

| Path | What | Owner | Status |
| --- | --- | --- | --- |
| `zsl/data.py` | raw loading, splits, test-class guard, `load_stage()` | A | implemented and tested on real data |
| `zsl/text.py` | tokenizer, vocabulary, TF-IDF | A | implemented and tested |
| `zsl/cca.py` | PCA + regularized CCA | A | implemented; validation sweep complete |
| `zsl/models.py` | image head, LSTM, bag-of-words, attribute MLP, `NeuralZSL` wrapper | B | done, tested |
| `zsl/losses.py` | InfoNCE, multi-positive InfoNCE, MSE, class-level contrastive | B | done, tested |
| `zsl/train.py` | `TrainConfig` + `fit()` for all four methods, early stopping, seeds | B | done, tested |
| `zsl/metrics.py` | prototypes, per-class top-1, P@50, R@1/5/10, chance | C | implemented |
| `zsl/api.py` | the `ZSLModel` contract every method implements | all | done |
| `zsl/results.py` | results JSON schema: `save_result` / `load_results` | all | done |
| `zsl/predictions.py` | cosine predictions and pickle-free per-image archives | A | implemented and tested |
| `scripts/` | download, alignment check; later experiment and figure scripts | all | |
| `results/<experiment>/<val\|test>/seed<k>.json` | one file per run; tables and figures read only these | all | |
| `report/` | A's literature, methods and generated validation discussion | A edits, all write | draft sections; template remains in `iclr2024/` |

## Rules

- Test classes never touch fitting or model selection: no vocabulary, PCA, CCA, normalization
  statistics or early stopping on them. Call `assert_no_test_classes` on anything you fit.
- Choose hyperparameters on `load_stage("val")`. Final numbers come from refitting on
  `load_stage("test")` (150 classes) with those settings, evaluated once.
- Seeds 0, 1, 2. Every reported number is produced by a script in this repo from `results/`.

## Data facts (checked 2026-12-03)

- train 4702 images / 100 classes, val 2355 / 50, test (unseen) 2967 / 50.
- 1764 held-out images of the 150 seen classes (`test_seen_loc`): use them for seen-class
  accuracy (ablation a). For the val stage, keep only the 100 train classes.
- `allclasses_names` is not in CUB's numeric order; always map labels through it.
- `att` is L2-normalized per class; `original_att` is the 0–100 annotator percentage.
- Every image has exactly 10 descriptions in `data/raw/reed/text_c10/<class>/<image>.txt`.

## Role A validation reproduction

See [the reproduction guide](docs/role_a_reproduce.md) for exact commands, artifact schemas,
validation retrieval sidecars, and report integration.
[Technical decisions](docs/decisions.md) record the choices that affect other owners.
[Validation results](results/a_validation_summary.md) contain the 36-run one-factor ablation,
epoch-cap counts and the prototype audit. These are development results.

## Role B description models (validation)

Everything here uses the 50 validation classes only. B's tables, figures and report numbers are
generated from the saved runs and nine validation embedding archives. The embedding replay
command in the report workflow below regenerates those archives from the saved settings and
best epochs. If you already have the original embedding caches, use
`python scripts/make_b_figures.py` without arguments.

| Output | What it shows |
| --- | --- |
| `results/tables/b_selected.tex` | selected settings, validation best epochs, test epochs (report appendix) |
| `results/tables/b_ablations.tex` | ablations (a) and (d), seen and unseen accuracy (report, Ablations section) |
| `results/figures/b_learning_curves.{pdf,png}` | accuracy and training loss per epoch, selected models |
| `results/figures/b_ablations.{pdf,png}` | every seed of every B variant |
| `results/b_ablation_summary.md` | the same numbers with interpretation and embedding diagnostics |
| `report/b_numbers.tex` | LaTeX macros for every number in B's report sections |

To retrain, run these in order. Each run is CPU-only and seeded, and records its thread count in
`extra.threads`; with the same seed, results match exactly only on the same thread count, so the
thread settings below are the ones used. Shards of one command can run in parallel.

```bash
# 1. Tuning grid: 28 settings x seeds 0, 1 (56 runs) -> results/b_tune_*/ and results/b_tuning_summary.md
python scripts/tune_b.py --shard 0/3 --threads 3
python scripts/tune_b.py --shard 1/3 --threads 3
python scripts/tune_b.py --shard 2/3 --threads 3
python scripts/tune_b.py --summary
# 2. Pick the best setting per model -> results/b_selected.json
python scripts/b_runs.py select
# 3. Confirm with seeds 0, 1, 2 (shard 0 = InfoNCE+LSTM, 1 = InfoNCE+BoW, 2 = MSE+LSTM)
python scripts/b_runs.py confirm --shard 0/3 --threads 5
python scripts/b_runs.py confirm --shard 1/3 --threads 1
python scripts/b_runs.py confirm --shard 2/3 --threads 5
# 4. Ablation (a) multi-positive and ablation (d) linear image heads, seeds 0, 1, 2
python scripts/b_runs.py ablation-a --threads 5
python scripts/b_runs.py ablation-d --threads 5
# 5. Store test-stage epoch counts (median best epoch) for all five test models in b_selected.json
python scripts/b_runs.py record
# 6. Tables, figures and report numbers
python scripts/make_b_figures.py
```

A run is skipped when its result JSON already exists with the same configuration, so in a clone that
already contains `results/`, delete B's validation folders first to retrain them
(`results/b_tune_*`, `results/b_ablation_*`, and the `val/` folders of `results/infonce_lstm`,
`results/infonce_bow` and `results/mse_lstm`). The final test runs of these models are C's
`scripts.run_final` (below), which reads `results/b_selected.json`.

## Role C attribute validation

From the repository root, run `python -m scripts.run_attr` for seeds 0, 1, and 2,
or pass `--seeds 0` to run one seed. The runner uses class-level contrastive loss,
learning rate `1e-3`, L2-normalized image inputs and weight decay `0.01` with no
separate hyperparameter grid search. It evaluates the 50 validation species. It
writes one metrics JSON and one per-image prediction archive per seed under
`results/attr_mlp/val/`. Caption-to-image recall is N/A for the attribute model.

## Final evaluation runner

Run `python -m scripts.run_final` for a validation rehearsal with BoW + InfoNCE
and the attribute MLP, seed 0. Add `--models all` to include both PCA+CCA models
and every description configuration in `results/b_selected.json`. Rehearsals
write to `data/cache/final_dry_run/` by default. Use `--output-root` to choose a
fresh destination for a repeat run.

## Reproduce the final report

### Build the released PDF

The repository includes the tables, plots, and LaTeX fragments used in the report.
From the repository root, with TeX and BibTeX installed, run:

```bash
python scripts/build_report.py
```

### Regenerate report inputs

Run the setup above first. The A guide and the B section above contain the commands
to repeat validation sweeps from scratch. The commands here start from the tracked
validation runs and selection files. Neural result rows use seeds **0, 1, 2**.
The deterministic PCA+CCA fits use seed **0** for saved-run naming. The attribute
MLP uses three CPU threads on both splits. Description validation replays read each
run's original CPU thread count (one for standard BoW and five for the other
selected models and the multi-positive ablation). The final neural refits use
three CPU threads. Exact reproducibility also depends on the software and hardware.

```bash
# Rebuild the A figures, validation discussion, and paired ablation analysis.
python scripts/paired_stats.py
python scripts/make_a_figures.py

# Replay saved best epochs to regenerate B metrics and the embeddings used by its figures.
python -m scripts.replay_validation --output-root data/cache/validation_reproduced \
  --embeddings-root data/cache/report_validation_embeddings
python scripts/make_b_figures.py --embeddings-root data/cache/report_validation_embeddings

# Repeat attribute validation into a separate directory.
python -m scripts.run_attr --output-root data/cache/attr_replay
```

The official results were produced by a frozen refit on 150 train-plus-validation
species and scored on the 50 test species after fitting. During project work, reuse
the official outputs. When replaying the frozen experiment for reproducibility, use
the following command in a fresh output directory. Attribute PCA uses **99**
directions (`n_other_pca`), and description PCA uses **128** text directions.

```bash
python -m scripts.run_final --split test --attribute-pca 99 \
  --attribute-validation-root data/cache/attr_replay \
  --output-root data/cache/test_reproduced

python -m scripts.final_report \
  --validation-root data/cache/validation_reproduced \
  --attribute-validation-root data/cache/attr_replay \
  --test-root data/cache/test_reproduced \
  --output-root data/cache/report_reproduced
```

Generate the modality comparison from the released predictions with
`python -m scripts.modality_overlap`. It reads `results/final_error_overlap.json`
and the two PCA+CCA test prediction archives and regenerates
`results/tables/final_modality_tests.tex`.

The final report generator reads the original CCA selection and validation records
from `--results-root` (default `results/`). It reads per-image predictions, the
description CCA test embedding archive, and downloaded CUB photos and Reed captions
to build the qualitative figures. If you have the original test embedding archive,
use `--test-root results` to regenerate those figures from the released runs.
In a separate checkout intended for PDF reproduction, use `--output-root results`
to place the generated tables and figures at the paths used by LaTeX, then run
`python scripts/build_report.py` again.
