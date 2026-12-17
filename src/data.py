"""
Load the Mayo Clinic PBC sequential dataset (pbcseq) and turn it into
per-patient visit sequences with forecasting labels.

Dataset: 312 patients with primary biliary cirrhosis (a chronic liver disease)
from the Mayo Clinic randomized trial (1974-1984), 1,945 follow-up visits.
Source: R `survival` package (`pbcseq`), mirrored by Rdatasets.
"""
import os
import numpy as np
import pandas as pd

DATA_URL = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
            "master/csv/survival/pbcseq.csv")
LOCAL_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "pbcseq.csv")

# Continuous labs that are log-transformed (they are heavily right-skewed)
LOG_LABS = ["bili", "alk.phos", "ast", "chol"]
LINEAR_LABS = ["albumin", "platelet", "protime"]
BINARY_SIGNS = ["ascites", "hepato", "spiders"]
BIOMARKERS = LOG_LABS + LINEAR_LABS + BINARY_SIGNS + ["edema"]

HORIZON_DEATH_DAYS = 730          # predict death within 2 years
AHEAD_WINDOW = (270, 455)         # "about 1 year ahead" visit window (days)


def load_raw(path: str = LOCAL_PATH) -> pd.DataFrame:
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(DATA_URL)
    df = df.drop(columns=[c for c in ["rownames"] if c in df.columns])
    return df.sort_values(["id", "day"]).reset_index(drop=True)


def add_visit_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-visit model inputs (before scaling). Missing values are
    forward-filled within a patient; remaining gaps are filled later with
    training-fold medians, and a missingness flag is kept."""
    df = df.copy()
    for c in BIOMARKERS:
        df[f"miss_{c}"] = df[c].isna().astype(float)
        df[c] = df.groupby("id")[c].ffill()
    for c in LOG_LABS:
        df[c] = np.log(df[c])
    df["sex"] = (df["sex"] == "f").astype(float)
    df["trt"] = (df["trt"] == 1).astype(float)  # 1 = D-penicillamine, 2 = placebo
    df["age_now"] = df["age"] + df["day"] / 365.25
    df["years"] = df["day"] / 365.25
    df["dt"] = df.groupby("id")["day"].diff().fillna(0) / 365.25
    df["stage_now"] = df["stage"].astype(float)
    return df


FEATURES = (BIOMARKERS + ["stage_now", "age_now", "sex", "trt", "years", "dt"]
            + [f"miss_{c}" for c in BIOMARKERS])


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Forecasting targets for every visit t of a patient.

    death2y   : 1 if the patient dies within 2 years of visit t, 0 if they are
                known to be alive 2 years later, NaN if censored / transplanted
                before that (excluded from the loss and the metrics).
    bili_1y   : log-bilirubin at the visit ~1 year later (270-455 days), NaN if none.
    stage_1y  : histologic stage (0-3) at that same visit, NaN if none.
    """
    df = df.copy()
    remaining = df["futime"] - df["day"]
    death = np.where(remaining > HORIZON_DEATH_DAYS, 0.0,
                     np.where(df["status"] == 2, 1.0, np.nan))
    df["death2y"] = death

    bili_1y = np.full(len(df), np.nan)
    stage_1y = np.full(len(df), np.nan)
    for _, g in df.groupby("id"):
        days = g["day"].values
        idx = g.index.values
        for k, d in enumerate(days):
            later = np.where((days >= d + AHEAD_WINDOW[0]) & (days <= d + AHEAD_WINDOW[1]))[0]
            if len(later):
                j = later[np.argmin(np.abs(days[later] - (d + 365)))]
                bili_1y[idx[k]] = g["bili"].values[j]          # already log
                stage_1y[idx[k]] = g["stage"].values[j] - 1    # 0..3
    df["bili_1y"] = bili_1y
    df["stage_1y"] = stage_1y
    return df


def load_dataset(path: str = LOCAL_PATH) -> pd.DataFrame:
    df = add_labels(add_visit_features(load_raw(path)))
    df["rid"] = np.arange(len(df))   # stable row id across folds
    return df


class FoldScaler:
    """Median-impute + standardize, fitted on training patients only."""

    def fit(self, df: pd.DataFrame):
        x = df[FEATURES]
        self.median = x.median()
        filled = x.fillna(self.median)
        self.mean = filled.mean()
        self.std = filled.std().replace(0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = df[FEATURES].fillna(self.median)
        return ((x - self.mean) / self.std).values.astype(np.float32)


def to_sequences(df: pd.DataFrame, X: np.ndarray):
    """Pad per-patient sequences. Returns dict of numpy arrays
    (n_patients, max_len, ...) plus the row index of every cell."""
    groups = [np.where(df["id"].values == pid)[0] for pid in df["id"].unique()]
    n, T, F = len(groups), max(len(g) for g in groups), X.shape[1]
    out = {
        "x": np.zeros((n, T, F), np.float32),
        "years": np.zeros((n, T), np.float32),
        "mask": np.zeros((n, T), bool),
        "death": np.full((n, T), np.nan, np.float32),
        "bili": np.full((n, T), np.nan, np.float32),
        "stage": np.full((n, T), np.nan, np.float32),
        "bili_now": np.zeros((n, T), np.float32),   # current log-bilirubin (unscaled)
        "stage_now": np.zeros((n, T), np.int64),     # current stage 0..3
        "row": np.full((n, T), -1, np.int64),
    }
    for i, g in enumerate(groups):
        L = len(g)
        out["x"][i, :L] = X[g]
        out["years"][i, :L] = df["years"].values[g]
        out["mask"][i, :L] = True
        out["death"][i, :L] = df["death2y"].values[g]
        out["bili"][i, :L] = df["bili_1y"].values[g]
        out["stage"][i, :L] = df["stage_1y"].values[g]
        out["bili_now"][i, :L] = df["bili"].values[g]
        out["stage_now"][i, :L] = df["stage"].values[g] - 1
        out["row"][i, :L] = df["rid"].values[g]
    return out
