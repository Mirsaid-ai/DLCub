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
python scripts/check_alignment.py    # 13 checks, all must print [ok]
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
| `zsl/metrics.py` | prototypes, per-class top-1, P@50, R@1/5/10, chance | C | stub |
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
the temporary-accuracy transition to C, and report integration.
[Technical decisions](docs/decisions.md) record the choices that affect other owners.
[Validation results](results/a_validation_summary.md) contain the 36-run one-factor ablation,
epoch-cap counts and the prototype audit. These are development results; test evaluation is pending.
