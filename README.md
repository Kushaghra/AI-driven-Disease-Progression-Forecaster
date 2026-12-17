# AI-driven Disease Progression Forecaster

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kushaghra/AI-driven-Disease-Progression-Forecaster/blob/main/notebooks/run_experiment.ipynb)

Causal sequence models (GRU and Transformer) that read a patient's visit history and, **at every
visit**, forecast where the disease is heading. They are evaluated on real longitudinal data from the
Mayo Clinic primary biliary cirrhosis (PBC) trial, against a published clinical risk score and
classical ML baselines.

## Data

**Mayo Clinic PBC sequential data** (`pbcseq`, from the R `survival` package): 312 patients with
primary biliary cirrhosis, a chronic liver disease, followed for up to 14 years. That gives 1,945 visits with lab
biomarkers (bilirubin, albumin, alkaline phosphatase, AST, cholesterol, platelets, prothrombin time),
clinical signs (ascites, hepatomegaly, spiders, edema), histologic stage 1–4, and outcomes
(death, transplant, censoring). A copy is in `data/pbcseq.csv`. If it's missing, the loader downloads it.

Each visit becomes 28 input features: 11 biomarkers, the current stage, age, sex, treatment arm,
time since enrolment, the gap since the previous visit, and 11 missingness flags. Labs are
forward-filled within a patient. Remaining gaps get training-fold medians. Scaling is fit on
training patients only.

## Tasks (one prediction per visit, using only the visits so far)

| Task | Target | Metric |
|---|---|---|
| Mortality | death within 2 years of the visit (transplant/censoring before 2 y → excluded) | AUROC, AUPRC |
| Biomarker forecast | log-bilirubin at the visit ~1 year later (270–455 days) | MAE |
| Stage forecast | histologic stage at that same visit | accuracy, macro-F1 |

## Models

- **GRU** (time-aware, using the visit gap as an input) and **Transformer** (causal mask plus a sinusoidal
  encoding of the *actual* visit time in years, so irregular spacing is modelled). Both are multi-task,
  with one shared encoder and three heads.
- **Residual forecasting:** the bilirubin head predicts the change from the current value, and the stage
  head adds a learned stage-transition prior. "No change" is the default the model has to beat.
- **Baselines** (current visit only):
  - The **Mayo PBC risk score** (Dickson et al., 1989), a clinically used formula.
  - Carry-forward of the current value.
  - Logistic/ridge regression and gradient boosting.

## Evaluation protocol

- 5-fold cross-validation **split by patient**, stratified by outcome. No patient is ever in both train and test.
- 15% of each training fold is held out for early stopping.
- Neural models are the mean of 3 seeds.
- 95% CIs come from a **patient-level bootstrap** (1,000 resamples).
- A unit test checks the models are causal: changing a later visit never changes an earlier prediction.

## Results

Out-of-fold predictions for all 312 patients (`results/`):

**Death within 2 years** (1,754 visits, 15% positive)

| Method | AUROC | 95% CI | AUPRC |
|---|---|---|---|
| Gradient boosting | 0.893 | [0.862, 0.921] | 0.701 |
| Logistic regression | 0.910 | [0.878, 0.937] | 0.727 |
| Mayo risk score (clinical) | 0.910 | [0.879, 0.937] | 0.747 |
| Transformer | 0.913 | [0.886, 0.936] | 0.718 |
| **GRU** | **0.915** | [0.888, 0.939] | 0.711 |

**Log-bilirubin ~1 year ahead** (1,222 visits)

| Method | MAE (log) | 95% CI |
|---|---|---|
| Gradient boosting | 0.323 | [0.303, 0.345] |
| Carry-forward | 0.316 | [0.293, 0.340] |
| Ridge | 0.312 | [0.293, 0.333] |
| Transformer | 0.311 | [0.291, 0.333] |
| **GRU** | **0.309** | [0.289, 0.330] |

**Histologic stage ~1 year ahead** (1,222 visits, stage changes in 18.5% of them)

| Method | Accuracy | Macro-F1 |
|---|---|---|
| Gradient boosting | 0.769 | 0.658 |
| Logistic regression | 0.769 | 0.680 |
| GRU | 0.814 | 0.747 |
| Transformer | 0.815 | 0.749 |
| Carry-forward | 0.815 | 0.749 |

![ROC](results/roc_death_2y.png)
![Risk trajectories](results/risk_trajectories.png)

### What the results say

- On 2-year mortality, the sequence models **match the established Mayo clinical score**
  (0.915 vs 0.910 AUROC). The confidence intervals overlap, so this is parity, not a clear win. With
  312 patients, the hand-built clinical formula is a strong prior that is hard to beat.
- Bilirubin and stage forecasts barely move past simply carrying the current value forward. For stage,
  the models learn exactly the carry-forward rule. The learned models never predict a stage change
  better than chance, even though stage changes in 18.5% of 1-year windows. Before the residual
  formulation, the neural models were clearly *worse* than carry-forward (MAE about 0.39–0.41).
- Honest takeaway: on small clinical cohorts, strong simple baselines matter. Any claimed gain
  should be checked against them with patient-level CIs.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests        # 5 tests
python train.py                  # full experiment, ~1.5 min on CPU (no GPU needed)
python train.py --quick          # smoke test
```

Outputs go to `results/`: `metrics.json`, `results_table.md`, `fold_metrics.csv`,
`oof_predictions.csv`, and the two plots.

## Project structure

```
data/pbcseq.csv          Mayo PBC sequential data
src/data.py              features, labels, fold-wise scaler, padding
src/models.py            GRU + Transformer multi-task forecasters
src/training.py          masked multi-task loss, early stopping
src/baselines.py         Mayo score, carry-forward, logistic/ridge, gradient boosting
src/metrics.py           metrics + patient-level bootstrap CIs
src/plots.py             ROC + risk trajectories
train.py                 cross-validated experiment
tests/test_units.py      label, data and causality tests
notebooks/run_experiment.ipynb
```

## Limitations

- One cohort from 1974–1984, with no external validation.
- Small sample (312 patients), so differences of ~0.01 AUROC are within noise.
- Stage needs a biopsy and is recorded sparsely, so it is a noisy forecasting target.

## Reference

Dickson ER, Grambsch PM, Fleming TR, Fisher LD, Langworthy A. *Prognosis in primary biliary
cirrhosis: model for decision making.* Hepatology 1989;10:1–7.
Data: Therneau & Grambsch, *Modeling Survival Data* (2000); R package `survival`.

## License

MIT
