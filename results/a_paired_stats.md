# Validation paired statistics

Pairs match seed and configuration, except the named ablation factor.
The 18 pooled differences reuse seeds and configurations; they are not 18 independent datasets.
The six configuration means are a sensitivity analysis, not independent dataset replications.
All tests are exploratory and unadjusted for multiple comparisons.
Comparisons with deterministic PCA+CCA use one-sample seed differences against a fixed reference.
With three nonzero pairs, the smallest two-sided exact sign-flip p-value is 0.25; BCa intervals are fragile.
The pooled ablation (d) row combines both encoders under one intervention; it pools an effect, not independent datasets.
The data-amount correlation has six configuration means and correspondingly low power.
Steps per epoch are independent of desc_per_image, but early stopping selects more epochs at more descriptions, so total gradient steps are not held fixed across the (c) arms.

| Comparison | n | Differences (pp) | Mean (pp) | t 95% CI | BCa 95% CI | t p | Wilcoxon p | Sign-flip p |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: |
| (c) LSTM - BoW: d1_f1 | 3 | 5.20, -0.32, 0.34 | 1.74 | [-5.75, 9.23] | [-0.10, 5.20] | 0.4229 | 0.5000 | 0.5000 |
| (c) LSTM - BoW: d2_f1 | 3 | 1.62, 3.93, 2.77 | 2.77 | [-0.10, 5.64] | [1.62, 3.93] | 0.0533 | 0.2500 | 0.2500 |
| (c) LSTM - BoW: d5_f1 | 3 | 5.28, 3.32, 0.18 | 2.92 | [-3.47, 9.31] | [0.18, 4.62] | 0.1879 | 0.2500 | 0.2500 |
| (c) LSTM - BoW: d10_f1 | 3 | -2.12, 2.41, 2.98 | 1.09 | [-5.85, 8.03] | [-2.12, 2.79] | 0.5689 | 0.5000 | 0.5000 |
| (c) LSTM - BoW: d10_f0p25 | 3 | -1.59, 1.83, -0.73 | -0.16 | [-4.58, 4.26] | [-1.30, 1.83] | 0.8906 | 1.0000 | 1.0000 |
| (c) LSTM - BoW: d10_f0p5 | 3 | 2.97, -2.86, 7.99 | 2.70 | [-10.78, 16.18] | [-2.86, 7.99] | 0.4796 | 0.5000 | 0.5000 |
| (c) pooled | 18 | 5.20, -0.32, 0.34, 1.62, 3.93, 2.77, 5.28, 3.32, 0.18, -2.12, 2.41, 2.98, -1.59, 1.83, -0.73, 2.97, -2.86, 7.99 | 1.84 | [0.43, 3.26] | [0.61, 3.17] | 0.0135 | 0.0139 | 0.0130 |
| (c) configuration means | 6 | 1.74, 2.77, 2.92, 1.09, -0.16, 2.70 | 1.84 | [0.57, 3.12] | [0.78, 2.60] | 0.0136 | 0.0625 | 0.0625 |
| (c) lstm: 5 - 10 descriptions | 3 | 5.18, 3.34, -2.38 | 2.05 | [-7.76, 11.85] | [-2.38, 4.57] | 0.4639 | 0.5000 | 0.5000 |
| (c) bow: 5 - 10 descriptions | 3 | -2.21, 2.43, 0.42 | 0.21 | [-5.57, 6.00] | [-2.21, 2.43] | 0.8892 | 0.7500 | 0.7500 |
| (d) lstm: linear - MLP | 3 | 2.64, 1.71, 3.96 | 2.77 | [-0.04, 5.58] | [1.71, 3.96] | 0.0514 | 0.2500 | 0.2500 |
| (d) bow: linear - MLP | 3 | 2.01, 2.92, 3.69 | 2.87 | [0.79, 4.96] | [2.01, 3.69] | 0.0273 | 0.2500 | 0.2500 |
| (d) pooled over encoders | 6 | 2.64, 1.71, 3.96, 2.01, 2.92, 3.69 | 2.82 | [1.88, 3.76] | [2.17, 3.48] | 0.0006 | 0.0312 | 0.0312 |
| b_ablation_d_infonce_lstm_linear - fixed CCA | 3 | 0.08, -0.47, 0.36 | -0.01 | [-1.06, 1.04] | [-0.47, 0.27] | 0.9787 | 1.0000 | 1.0000 |
| b_ablation_d_infonce_bow_linear - fixed CCA | 3 | -3.98, -3.98, -4.54 | -4.17 | [-4.98, -3.36] | [-4.54, -3.98] | 0.0020 | 0.2500 | 0.2500 |
| mse_lstm - fixed CCA | 3 | 0.61, -0.10, 2.69 | 1.07 | [-2.53, 4.67] | [0.14, 2.69] | 0.3289 | 0.5000 | 0.5000 |
