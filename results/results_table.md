Patients: 312 | visits: 1945 | 5-fold patient-level CV | neural models = mean of 3 seeds

### Death within 2 years (per visit)

| Method | AUROC | 95% CI (patient bootstrap) | AUPRC | n visits |
|---|---|---|---|---|
| gbm | 0.893 | [0.862, 0.921] | 0.701 | 1754 |
| logreg | 0.910 | [0.878, 0.937] | 0.727 | 1754 |
| mayo_score | 0.910 | [0.879, 0.937] | 0.747 | 1754 |
| transformer | 0.913 | [0.886, 0.936] | 0.718 | 1754 |
| gru | 0.915 | [0.888, 0.939] | 0.711 | 1754 |

### Log-bilirubin ~1 year ahead

| Method | MAE (log) | 95% CI | median fold-error | n visits |
|---|---|---|---|---|
| gbm | 0.323 | [0.303, 0.345] | x1.27 | 1222 |
| carry_forward | 0.316 | [0.293, 0.340] | x1.25 | 1222 |
| ridge | 0.312 | [0.293, 0.333] | x1.26 | 1222 |
| transformer | 0.311 | [0.291, 0.333] | x1.26 | 1222 |
| gru | 0.309 | [0.289, 0.330] | x1.27 | 1222 |

### Histologic stage ~1 year ahead (4 classes)

| Method | Accuracy | Macro-F1 | 95% CI (F1) | n visits |
|---|---|---|---|---|
| gbm | 0.769 | 0.658 | [0.608, 0.697] | 1222 |
| logreg | 0.769 | 0.680 | [0.620, 0.726] | 1222 |
| gru | 0.814 | 0.747 | [0.694, 0.788] | 1222 |
| transformer | 0.815 | 0.749 | [0.694, 0.788] | 1222 |
| carry_forward | 0.815 | 0.749 | [0.695, 0.788] | 1222 |

Runtime: 1.4 min
