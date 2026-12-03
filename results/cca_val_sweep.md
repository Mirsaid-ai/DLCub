# PCA+CCA validation sweep

Generated from per-run JSON files. Accuracy is mean per-class top-1.

| Image PCA | Description accuracy | Attribute accuracy |
| --- | --- | --- |
| 32 | 48.42% | 47.16% |
| 64 | 54.43% | 50.81% |
| 128 | 59.20% | 53.24% |
| 256 | 58.06% | 54.83% |

Each cell selects canonical dimension and regularization on validation classes.

- attr: image PCA 256, other PCA requested 128, canonical 64, reg 3.0, validation accuracy 54.83%.
- desc: image PCA 128, other PCA requested 128, canonical 64, reg 0.01, validation accuracy 59.20%.

Chance accuracy: 2%. Attribute rank bound: 99 on val, 149 after test-stage refitting.
No test metrics have been produced. Retrieval metrics await owner C.
