import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, mean_absolute_error,
                             accuracy_score, f1_score, brier_score_loss)


def death_metrics(y, p):
    m = ~np.isnan(y)
    y, p = y[m], p[m]
    out = {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p), "n": int(m.sum())}
    if p.min() >= 0 and p.max() <= 1:
        out["brier"] = brier_score_loss(y, p)
    return out


def bili_metrics(y, p):
    m = ~np.isnan(y)
    y, p = y[m], p[m]
    return {"mae_log": mean_absolute_error(y, p),
            # error as a multiplicative factor on the original mg/dl scale
            "median_fold_error": float(np.exp(np.median(np.abs(y - p)))),
            "n": int(m.sum())}


def stage_metrics(y, proba):
    m = ~np.isnan(y)
    y, pred = y[m].astype(int), proba[m].argmax(1)
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "n": int(m.sum())}


def patient_bootstrap_ci(metric_fn, y, p, groups, n_boot=1000, seed=0):
    """95% CI by resampling PATIENTS (visits of one patient stay together)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([pos[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        try:
            vals.append(metric_fn(y[idx], p[idx]))
        except ValueError:
            continue
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
