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

Across six configurations and three matched seeds, LSTM minus BoW averages +1.84 percentage points (BCa 95% CI [0.61, 3.17]; exact sign-flip p=0.0130; paired t p=0.0135; Wilcoxon p=0.0139). 13/18 differences are positive. The paired-difference sample SD is 2.84 points.
At the configuration-mean level, 5/6 differences are positive (t p=0.0136; sign-flip p=0.0625). This supports an average LSTM advantage within this sweep, with dependence from reused seeds and configurations. None of the six individual three-seed comparisons reaches p<0.05 under the paired t test or exact sign-flip test.
For LSTM, five minus ten descriptions gives +2.05 points (paired t 95% CI [-7.76, 11.85]; p=0.4639; exact sign-flip p=0.5000).
For BoW, five minus ten descriptions gives +0.21 points (paired t 95% CI [-5.57, 6.00]; p=0.8892; exact sign-flip p=0.7500).
The five-to-ten comparisons detect no change at the available sample size, consistent with a plateau. Three seeds do not establish equivalence or an optimum at five descriptions.
We correlate the per-configuration LSTM-minus-BoW gap with the paired text each configuration actually fitted. Over 4,702 to 47,020 image-description pairs, a 10-fold range, Spearman rho=+0.03 (p=0.9572) and Pearson r on log pairs +0.04 (p=0.9454). The 2 sparsest configurations average +2.26 percentage points and the 2 richest +2.01. The gap does not track text quantity when the two axes are pooled this way, which is compatible with the per-axis reading in Section 5: the gap is smallest at the sparsest settings, but the richest configuration, ten descriptions at every training image, also has one of the smaller gaps. 6 configuration means give the test little power, so neither the pooled null nor the per-axis trend is resolved here.
The training curves show how the extra descriptions act. With one description per image the LSTM drives its training loss to 0.29 and gives back 5.5 percentage points from its validation peak, which is the behaviour of an encoder that has memorised the 4,702 fixed pairs available to it. With five descriptions the sampled sentence changes between epochs, the training loss settles at 2.76, and the fall from the peak is 1.6 points. Early stopping accordingly selects 6.3 epochs at one description and 13.7 at five, so mean total gradient steps rise from 120 to 260 even though steps per epoch are the same. The one-to-five improvement therefore reflects both the additional sentences and the longer run they permit, and these runs cannot separate the two.
At ten descriptions the training loss is the highest of the three (3.38 against 2.76 at five), so that arm is the least converged at any given epoch while early stopping selects no more epochs for it (11.3). Its shortfall against five descriptions is consistent with the patience of 5 epochs ending it early rather than with an optimum at five.
At ten descriptions and all training images, LSTM averages 52.35% and BoW 51.26% (LSTM minus BoW +1.09 percentage points).
Increasing descriptions from one to five improves the mean by 7.15 points for LSTM and 5.96 points for BoW.
Increasing training images from 25% to 100% with ten descriptions improves LSTM by 7.92 points and BoW by 6.67 points.

## Retrieval interpretation

Description PCA+CCA leads attribute PCA+CCA in recognition (59.20% versus 54.83%), but attribute PCA+CCA leads in P@50 (47.44% versus 44.36%). Recognition compares candidate prototypes for each image; P@50 compares images for each prototype. Their rankings can differ because they measure different ordering tasks.
Across models and settings with cached text embeddings, mean R@1 ranges from 0.58% to 1.17%, above the random-ranking reference 0.0425% (one image out of 2,355). Each validation species has 47.1 images on average. Descriptions often emphasize shared species features, which can explain why class recognition is easier than identifying the exact source image. This is a possible explanation for the metric gap.
The smallest validation class contains 32 images, so its maximum P@50 is 64%. The class-averaged ceiling, computed as the mean of min(class size, 50)/50, is 93.64%. These retrieval values come from the temporary scripts/compute_retrieval.py evaluator on saved validation embeddings. The shared evaluator agreed with the offline evaluator on the validation rehearsal across all applicable metrics.

## Epoch cap evidence

- lstm: best_epoch == 100 in 0/18 runs; stopped at the cap in 0/18; best epochs 5 to 38.
- bow: best_epoch == 100 in 0/18 runs; stopped at the cap in 0/18; best epochs 3 to 32.

## Prototype and fitting audit

- Description PCA+CCA: 59.20%; leave-one-image-out: 58.17%; change -1.03 percentage points.
- Uniform-class chance: 2.00%.
- Validation prototypes use 471 descriptions per class on average (range 320 to 530).
- Actual fitting inputs were intercepted and matched to training-only rows for vocabulary, TF-IDF, image PCA, text PCA and CCA. Full class IDs are in a_fit_scope_audit.json.
- Attributes at the same selected configuration: original_att/100 54.83%; att 54.38%. The L2 input was not retuned.

## Scope and handoff

36 required one-factor runs are complete. The 36 optional interior grid points are not run.
P@50 and R@1/5/10 have been recovered for A's 38 cached runs with the temporary evaluator. These are the development retrieval sidecars used for the selected PCA+CCA baselines. Every neural run has a model checkpoint and normalized image/text embeddings, prototypes, labels, txt_img_idx and run metadata.
