import numpy as np
import pandas as pd
import torch

from src.data import load_dataset, add_labels, FoldScaler, to_sequences, FEATURES
from src.models import build_model
from src.training import to_tensors


def _toy():
    # one patient, visits at day 0, 365, 800; died at day 900
    return pd.DataFrame({"id": [1, 1, 1], "day": [0, 365, 800], "futime": [900] * 3,
                         "status": [2] * 3, "bili": np.log([1.0, 2.0, 4.0]),
                         "stage": [2, 3, 3]})


def test_death_label():
    d = add_labels(_toy())
    # day 0: dies 900 days later (> 730) -> known alive at 2y -> 0
    # day 365 and 800: dies within 2 years -> 1
    assert list(d["death2y"]) == [0.0, 1.0, 1.0]


def test_censored_is_masked():
    t = _toy().assign(status=0)
    d = add_labels(t)
    assert d["death2y"].iloc[0] == 0.0 and np.isnan(d["death2y"].iloc[1])


def test_one_year_ahead_targets():
    d = add_labels(_toy())
    assert np.isclose(d["bili_1y"].iloc[0], np.log(2.0))   # day 365 is ~1y after day 0
    assert d["stage_1y"].iloc[0] == 2                      # stage 3 -> index 2
    assert np.isclose(d["bili_1y"].iloc[1], np.log(4.0))   # 435 days later: inside the 270-455 window
    assert np.isnan(d["bili_1y"].iloc[2])                  # last visit has no future visit


def test_dataset_shape():
    df = load_dataset()
    assert df["id"].nunique() == 312 and len(df) == 1945


def test_models_are_causal():
    """Changing a later visit must not change predictions at earlier visits."""
    df = load_dataset()
    sub = df[df["id"].isin(df["id"].unique()[:8])]
    seq = to_sequences(sub, FoldScaler().fit(sub).transform(sub))
    for name in ["gru", "transformer"]:
        torch.manual_seed(0)
        model = build_model(name, len(FEATURES)).eval()
        b = to_tensors(seq, "cpu")
        with torch.no_grad():
            before = model(b)["death"].clone()
            b2 = dict(b)
            b2["x"] = b["x"].clone()
            b2["x"][:, 3:] += 5.0          # perturb visits 4, 5, ...
            after = model(b2)["death"]
        assert torch.allclose(before[:, :3], after[:, :3], atol=1e-5), name
