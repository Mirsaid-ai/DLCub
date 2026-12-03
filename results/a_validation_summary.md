# Owner A validation results

Generated from saved run JSON. No test evaluation.
Accuracy is mean per-class top-1; error bars and +/- are sample SD over three seeds.

| Encoder | Descriptions | Image fraction | Accuracy (%) | Best epochs (seeds 0/1/2) |
| --- | ---: | ---: | ---: | --- |
| bow | 10 | 0.25 | 44.59 +/- 1.06 | 25/32/15 |
| bow | 10 | 0.5 | 48.32 +/- 1.29 | 28/21/8 |
| bow | 10 | 1 | 51.26 +/- 2.03 | 17/7/15 |
| bow | 1 | 1 | 45.51 +/- 1.94 | 5/3/4 |
| bow | 2 | 1 | 48.82 +/- 1.44 | 7/8/6 |
| bow | 5 | 1 | 51.47 +/- 1.04 | 8/12/12 |
| lstm | 10 | 0.25 | 44.43 +/- 1.70 | 19/20/18 |
| lstm | 10 | 0.5 | 51.02 +/- 4.19 | 25/12/38 |
| lstm | 10 | 1 | 52.35 +/- 2.43 | 8/11/15 |
| lstm | 1 | 1 | 47.25 +/- 1.18 | 7/5/7 |
| lstm | 2 | 1 | 51.59 +/- 0.96 | 6/10/8 |
| lstm | 5 | 1 | 54.40 +/- 1.53 | 13/18/10 |

## Ablation (c) interpretation

At ten descriptions and all training images, LSTM averages 52.35% and BoW 51.26% (LSTM minus BoW +1.09 percentage points).
With five descriptions, the means are 54.40% and 51.47%. More descriptions are not monotonically better: both observed means decrease from five to ten.
Increasing training images from 25% to 100% with ten descriptions improves LSTM by 7.92 points and BoW by 6.67 points.
Both encoders benefit from more training images. These three-seed results do not establish a consistent LSTM advantage or prove that lack of data is its only limitation. The vocabulary and validation-description pool stay fixed; this ablation changes training exposure.

## Epoch cap evidence

- lstm: best_epoch == 100 in 0/18 runs; stopped at the cap in 0/18; best epochs 5 to 38.
- bow: best_epoch == 100 in 0/18 runs; stopped at the cap in 0/18; best epochs 3 to 32.

This checks the cap only; it does not establish that patience 5 is optimal.

## Prototype and fitting audit

- Description PCA+CCA: 59.20%; leave-one-image-out: 58.17%; change -1.03 percentage points.
- Uniform-class chance: 2.00%.
- Validation prototypes use 471 descriptions per class on average (range 320 to 530).
- Actual fitting inputs were intercepted and matched to training-only rows for vocabulary, TF-IDF, image PCA, text PCA and CCA. Full class IDs are in a_fit_scope_audit.json.
- Attributes at the same selected configuration: original_att/100 54.83%; att 54.38%. The L2 input was not retuned.

## Scope and handoff

36 required one-factor runs are complete. The 36 optional interior grid points are not run.
P@50 and R@1/5/10 remain pending owner C. Every neural run has a model checkpoint and normalized image/text embeddings, prototypes, labels, txt_img_idx and run metadata.
These are validation-selected development numbers, not held-out test performance.
A full class prototype uses class-labelled descriptions of evaluation images; leave-one-image-out diagnoses the contribution of the query's own descriptions.
It does not prove comparability with attribute-only or external test benchmarks.
