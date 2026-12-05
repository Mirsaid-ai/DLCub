# Retrieval metrics (val classes), computed offline from cached embeddings

Produced by scripts/compute_retrieval.py while zsl/metrics.py is a stub. Replace with owner C's evaluate() once it lands.

Chance: acc and P@50 2.00%, R@1 0.04%, R@5 0.21%, R@10 0.42%
Smallest evaluation class: 32 images (that class's P@50 ceiling 64.0%). The class-averaged P@50 ceiling is 93.64%.

| Experiment | Seeds | acc (%) | P@50 (%) | R@1 (%) | R@5 (%) | R@10 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ablation_c_infonce_bow_d10_f0p25 | 3 | 44.59 +/- 1.06 | 38.47 +/- 0.69 | 0.67 +/- 0.07 | 3.01 +/- 0.16 | 5.62 +/- 0.07 |
| ablation_c_infonce_bow_d10_f0p5 | 3 | 48.32 +/- 1.29 | 41.69 +/- 0.61 | 0.74 +/- 0.04 | 3.44 +/- 0.10 | 6.29 +/- 0.24 |
| ablation_c_infonce_bow_d10_f1 | 3 | 51.26 +/- 2.03 | 44.59 +/- 0.61 | 0.96 +/- 0.04 | 4.05 +/- 0.22 | 7.40 +/- 0.51 |
| ablation_c_infonce_bow_d1_f1 | 3 | 45.51 +/- 1.94 | 37.09 +/- 1.53 | 0.58 +/- 0.04 | 2.56 +/- 0.22 | 4.89 +/- 0.41 |
| ablation_c_infonce_bow_d2_f1 | 3 | 48.82 +/- 1.44 | 39.88 +/- 2.20 | 0.65 +/- 0.04 | 2.98 +/- 0.09 | 5.45 +/- 0.19 |
| ablation_c_infonce_bow_d5_f1 | 3 | 51.47 +/- 1.04 | 42.31 +/- 1.20 | 0.85 +/- 0.05 | 3.70 +/- 0.13 | 6.76 +/- 0.18 |
| ablation_c_infonce_lstm_d10_f0p25 | 3 | 44.43 +/- 1.70 | 37.03 +/- 1.51 | 0.80 +/- 0.05 | 3.53 +/- 0.10 | 6.39 +/- 0.17 |
| ablation_c_infonce_lstm_d10_f0p5 | 3 | 51.02 +/- 4.19 | 42.13 +/- 2.66 | 1.01 +/- 0.16 | 4.43 +/- 0.60 | 8.21 +/- 1.07 |
| ablation_c_infonce_lstm_d10_f1 | 3 | 52.35 +/- 2.43 | 45.73 +/- 2.77 | 1.11 +/- 0.23 | 4.92 +/- 0.69 | 8.86 +/- 0.86 |
| ablation_c_infonce_lstm_d1_f1 | 3 | 47.25 +/- 1.18 | 37.68 +/- 1.54 | 0.76 +/- 0.06 | 3.20 +/- 0.17 | 5.84 +/- 0.30 |
| ablation_c_infonce_lstm_d2_f1 | 3 | 51.59 +/- 0.96 | 41.41 +/- 1.60 | 0.97 +/- 0.11 | 4.08 +/- 0.23 | 7.15 +/- 0.23 |
| ablation_c_infonce_lstm_d5_f1 | 3 | 54.40 +/- 1.53 | 44.65 +/- 1.66 | 1.17 +/- 0.06 | 4.96 +/- 0.10 | 8.67 +/- 0.19 |
| pcacca_attr_i256_o128_k64_reg3 | 1 | 54.83 | 47.44 | n/a | n/a | n/a |
| pcacca_desc_i128_o128_k64_reg0p01 | 1 | 59.20 | 44.36 | 0.63 | 2.75 | 4.83 |
