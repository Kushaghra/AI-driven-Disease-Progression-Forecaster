"""
Run the full experiment:
  5-fold cross-validation split by PATIENT (no patient appears in both train
  and test), GRU + Transformer (3 seeds each, averaged) vs. clinical and
  classical-ML baselines, on 3 forecasting tasks.

Usage:  python train.py            (about 5-10 min on a laptop CPU)
        python train.py --quick    (1 seed, fewer epochs: smoke test)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit

from src.data import load_dataset, FoldScaler, to_sequences, FEATURES
from src.training import train_model, predict
from src.baselines import run_baselines
from src.metrics import death_metrics, bili_metrics, stage_metrics, patient_bootstrap_ci
from sklearn.metrics import roc_auc_score, mean_absolute_error, f1_score

MODELS = ["gru", "transformer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.epochs = 1, 40

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    df = load_dataset()
    print(f"Loaded {df['id'].nunique()} patients, {len(df)} visits; "
          f"{len(FEATURES)} input features per visit")
    pat_died = df.groupby("id")["status"].first().eq(2).astype(int)
    pids = pat_died.index.values

    oof = {}           # method -> array of predictions aligned to df rows
    fold_of = np.full(len(df), -1)
    fold_metrics = []
    skf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
    for fold, (tr_p, te_p) in enumerate(skf.split(pids, pat_died.values, groups=pids)):
        tr_ids, te_ids = set(pids[tr_p]), set(pids[te_p])
        train_df = df[df["id"].isin(tr_ids)]
        test_df = df[df["id"].isin(te_ids)]
        fold_of[test_df["rid"].values] = fold

        scaler = FoldScaler().fit(train_df)
        Xtr, Xte = scaler.transform(train_df), scaler.transform(test_df)

        # --- baselines (current visit only)
        for name, p in run_baselines(train_df, test_df, Xtr, Xte).items():
            oof.setdefault(name, np.full((len(df),) + p.shape[1:], np.nan))[test_df["rid"].values] = p

        # --- sequence models: hold out 15% of training patients for early stopping
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=fold)
        fit_idx, val_idx = next(gss.split(train_df, groups=train_df["id"]))
        fit_df, val_df = train_df.iloc[fit_idx], train_df.iloc[val_idx]
        fit_seq = to_sequences(fit_df, scaler.transform(fit_df))
        val_seq = to_sequences(val_df, scaler.transform(val_df))
        test_seq = to_sequences(test_df, Xte)

        for mname in MODELS:
            runs = []
            for seed in range(args.seeds):
                model, ep = train_model(mname, fit_seq, val_seq, len(FEATURES), seed=seed,
                                        epochs=args.epochs, device=device)
                runs.append(predict(model, test_seq, device))
            rows = runs[0]["row"]
            for task, key in [("death", "death"), ("bili", "bili"), ("stage", "stage_proba")]:
                p = np.mean([r[key] for r in runs], axis=0)
                oof.setdefault(f"{task}/{mname}", np.full((len(df),) + p.shape[1:], np.nan))[rows] = p

        # per-fold headline numbers
        r = test_df["rid"].values
        fm = {"fold": fold, "n_patients": len(te_ids)}
        for meth in [k for k in oof if k.startswith("death/")]:
            fm[meth + "/auroc"] = death_metrics(df["death2y"].values[r], oof[meth][r])["auroc"]
        for meth in [k for k in oof if k.startswith("bili/")]:
            fm[meth + "/mae"] = bili_metrics(df["bili_1y"].values[r], oof[meth][r])["mae_log"]
        for meth in [k for k in oof if k.startswith("stage/")]:
            fm[meth + "/macro_f1"] = stage_metrics(df["stage_1y"].values[r], oof[meth][r])["macro_f1"]
        fold_metrics.append(fm)
        print(f"fold {fold}: death AUROC  gru={fm['death/gru/auroc']:.3f}  "
              f"transformer={fm['death/transformer/auroc']:.3f}  mayo={fm['death/mayo_score/auroc']:.3f}  "
              f"({time.time() - t0:.0f}s)")

    # ---------------- pooled out-of-fold metrics
    groups = df["id"].values
    results = {"dataset": {"patients": int(df["id"].nunique()), "visits": int(len(df)),
                           "features": len(FEATURES), "folds": args.folds, "seeds": args.seeds},
               "death_2y": {}, "bili_1y": {}, "stage_1y": {}}
    fm_df = pd.DataFrame(fold_metrics)

    y = df["death2y"].values
    for meth in [k for k in oof if k.startswith("death/")]:
        name = meth.split("/")[1]
        res = death_metrics(y, oof[meth])
        m = ~np.isnan(y)
        res["auroc_95ci"] = patient_bootstrap_ci(roc_auc_score, y[m], oof[meth][m], groups[m])
        res["auroc_fold_sd"] = float(fm_df[meth + "/auroc"].std())
        results["death_2y"][name] = res

    y = df["bili_1y"].values
    for meth in [k for k in oof if k.startswith("bili/")]:
        name = meth.split("/")[1]
        res = bili_metrics(y, oof[meth])
        m = ~np.isnan(y)
        res["mae_95ci"] = patient_bootstrap_ci(mean_absolute_error, y[m], oof[meth][m], groups[m])
        results["bili_1y"][name] = res

    y = df["stage_1y"].values
    for meth in [k for k in oof if k.startswith("stage/")]:
        name = meth.split("/")[1]
        res = stage_metrics(y, oof[meth])
        m = ~np.isnan(y)
        res["macro_f1_95ci"] = patient_bootstrap_ci(
            lambda a, b: f1_score(a.astype(int), b.argmax(1), average="macro"), y[m], oof[meth][m], groups[m])
        results["stage_1y"][name] = res

    results["runtime_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    fm_df.to_csv(os.path.join(args.out, "fold_metrics.csv"), index=False)

    pred_df = df[["id", "day", "death2y", "bili_1y", "stage_1y"]].copy()
    pred_df["fold"] = fold_of
    for meth, p in oof.items():
        if p.ndim == 1:
            pred_df[meth.replace("/", "_")] = p
        else:
            pred_df[meth.replace("/", "_") + "_pred"] = p.argmax(1)
    pred_df.to_csv(os.path.join(args.out, "oof_predictions.csv"), index=False)

    write_table(results, os.path.join(args.out, "results_table.md"))
    print(open(os.path.join(args.out, "results_table.md")).read())

    try:
        from src.plots import make_plots
        make_plots(df, pred_df, args.out)
    except Exception as e:  # plotting is optional
        print("plotting skipped:", e)


def write_table(r, path):
    def ci(t):
        return f"[{t[0]:.3f}, {t[1]:.3f}]"
    L = [f"Patients: {r['dataset']['patients']} | visits: {r['dataset']['visits']} | "
         f"{r['dataset']['folds']}-fold patient-level CV | neural models = mean of {r['dataset']['seeds']} seeds\n",
         "### Death within 2 years (per visit)\n",
         "| Method | AUROC | 95% CI (patient bootstrap) | AUPRC | n visits |",
         "|---|---|---|---|---|"]
    for k, v in sorted(r["death_2y"].items(), key=lambda kv: kv[1]["auroc"]):
        L.append(f"| {k} | {v['auroc']:.3f} | {ci(v['auroc_95ci'])} | {v['auprc']:.3f} | {v['n']} |")
    L += ["\n### Log-bilirubin ~1 year ahead\n",
          "| Method | MAE (log) | 95% CI | median fold-error | n visits |", "|---|---|---|---|---|"]
    for k, v in sorted(r["bili_1y"].items(), key=lambda kv: -kv[1]["mae_log"]):
        L.append(f"| {k} | {v['mae_log']:.3f} | {ci(v['mae_95ci'])} | x{v['median_fold_error']:.2f} | {v['n']} |")
    L += ["\n### Histologic stage ~1 year ahead (4 classes)\n",
          "| Method | Accuracy | Macro-F1 | 95% CI (F1) | n visits |", "|---|---|---|---|---|"]
    for k, v in sorted(r["stage_1y"].items(), key=lambda kv: kv[1]["macro_f1"]):
        L.append(f"| {k} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} | {ci(v['macro_f1_95ci'])} | {v['n']} |")
    L.append(f"\nRuntime: {r['runtime_sec'] / 60:.1f} min")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
