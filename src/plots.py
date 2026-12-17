import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score


def make_plots(df, pred_df, out_dir):
    # 1) ROC curves for 2-year mortality
    y = pred_df["death2y"].values
    m = ~np.isnan(y)
    fig, ax = plt.subplots(figsize=(5, 5))
    for col, label in [("death_gru", "GRU"), ("death_transformer", "Transformer"),
                       ("death_gbm", "Gradient boosting"), ("death_mayo_score", "Mayo risk score")]:
        fpr, tpr, _ = roc_curve(y[m], pred_df[col].values[m])
        ax.plot(fpr, tpr, label=f"{label} (AUROC {roc_auc_score(y[m], pred_df[col].values[m]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Death within 2 years (out-of-fold)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "roc_death_2y.png"), dpi=150)
    plt.close(fig)

    # 2) Risk trajectories for patients who died vs. survived
    status = df.groupby("id")["status"].first()
    died = status.eq(2)
    outcome = {0: "alive at end", 1: "liver transplant", 2: "died"}
    counts = df.groupby("id").size()
    long_ids = counts[counts >= 8].index
    picks = [i for i in long_ids if died[i]][:2] + [i for i in long_ids if not died[i]][:2]
    fig, ax = plt.subplots(figsize=(7, 4))
    for pid in picks:
        g = pred_df[pred_df["id"] == pid]
        ax.plot(g["day"] / 365.25, g["death_gru"], marker="o",
                label=f"patient {pid} ({outcome[status[pid]]})")
    ax.set_xlabel("Years since enrolment")
    ax.set_ylabel("Predicted 2-year death risk (GRU)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("Risk updated at every visit")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "risk_trajectories.png"), dpi=150)
    plt.close(fig)
