"""
Baselines that only look at the CURRENT visit (no history):
  - clinical rules: Mayo PBC risk score (death), last value carried forward
    (bilirubin), current stage carried forward (stage)
  - logistic / ridge regression
  - gradient-boosted trees (sklearn HistGradientBoosting)
"""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


def mayo_risk_score(df):
    """Mayo model for PBC (Dickson et al., 1989). Higher = worse prognosis.
    R = 0.871 ln(bili) - 2.53 ln(albumin) + 0.039 age + 2.38 ln(protime) + 0.859 edema
    (`bili` in our frame is already log-transformed)."""
    return (0.871 * df["bili"] - 2.53 * np.log(df["albumin"]) + 0.039 * df["age_now"]
            + 2.38 * np.log(df["protime"]) + 0.859 * df["edema"]).values


def run_baselines(train_df, test_df, Xtr, Xte, seed=0):
    preds = {}
    # ---- death within 2 years
    m = ~np.isnan(train_df["death2y"].values)
    ytr = train_df["death2y"].values[m]
    preds["death/mayo_score"] = mayo_risk_score(test_df)
    lr = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced").fit(Xtr[m], ytr)
    preds["death/logreg"] = lr.predict_proba(Xte)[:, 1]
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                        random_state=seed).fit(Xtr[m], ytr)
    preds["death/gbm"] = gb.predict_proba(Xte)[:, 1]

    # ---- log-bilirubin 1 year ahead
    m = ~np.isnan(train_df["bili_1y"].values)
    ytr = train_df["bili_1y"].values[m]
    preds["bili/carry_forward"] = test_df["bili"].values
    # residual target (change from current value), same as the neural models
    dtr = ytr - train_df["bili"].values[m]
    now = test_df["bili"].values
    preds["bili/ridge"] = now + Ridge(alpha=1.0).fit(Xtr[m], dtr).predict(Xte)
    preds["bili/gbm"] = now + HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=300, random_state=seed).fit(Xtr[m], dtr).predict(Xte)

    # ---- stage 1 year ahead (0..3)
    m = ~np.isnan(train_df["stage_1y"].values)
    ytr = train_df["stage_1y"].values[m].astype(int)
    cf = np.zeros((len(test_df), 4))
    cf[np.arange(len(test_df)), test_df["stage"].values.astype(int) - 1] = 1.0
    preds["stage/carry_forward"] = cf
    preds["stage/logreg"] = LogisticRegression(max_iter=2000, C=0.5).fit(Xtr[m], ytr).predict_proba(Xte)
    preds["stage/gbm"] = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                                        random_state=seed).fit(Xtr[m], ytr).predict_proba(Xte)
    return preds
