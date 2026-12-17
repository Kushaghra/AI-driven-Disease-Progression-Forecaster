"""
Sequence models that read a patient's visit history and, at EVERY visit,
forecast three things using only the visits up to that point (causal):
  - risk of death within 2 years            (binary)
  - log-bilirubin about 1 year ahead         (regression)
  - histologic stage about 1 year ahead      (4 classes)
"""
import math
import torch
import torch.nn as nn


class MultiTaskHeads(nn.Module):
    def __init__(self, hidden: int, n_stages: int = 4, dropout: float = 0.2):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.death = nn.Linear(hidden, 1)
        self.bili = nn.Linear(hidden, 1)
        self.stage = nn.Linear(hidden, n_stages)
        # learned stage-transition prior: logits[current_stage -> future_stage]
        self.transition = nn.Parameter(torch.eye(n_stages) * 3.0)

    def forward(self, h, bili_now, stage_now):
        """Residual forecasting: the network predicts the CHANGE from the
        current visit, so 'no change' is the default it has to beat."""
        h = self.drop(h)
        return {"death": self.death(h).squeeze(-1),
                "bili": bili_now + self.bili(h).squeeze(-1),
                "stage": self.stage(h) + self.transition[stage_now]}


class GRUForecaster(nn.Module):
    """Time-aware GRU: the gap since the previous visit (dt) is an input
    feature, so irregular visit spacing is modelled explicitly."""

    def __init__(self, n_features: int, hidden: int = 64, layers: int = 1,
                 dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.heads = MultiTaskHeads(hidden, dropout=dropout)

    def forward(self, b):
        h, _ = self.gru(self.inp(b["x"]))   # unidirectional => causal
        return self.heads(h, b["bili_now"], b["stage_now"])


class ContinuousTimeEncoding(nn.Module):
    """Sinusoidal encoding of the actual visit time in years (not the visit
    index), so the Transformer sees real, irregular spacing."""

    def __init__(self, d_model: int, max_period: float = 20.0):
        super().__init__()
        freqs = torch.exp(torch.linspace(0, -math.log(max_period * 10), d_model // 2))
        self.register_buffer("freqs", freqs)

    def forward(self, years):
        ang = years.unsqueeze(-1) * self.freqs * 2 * math.pi
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class TransformerForecaster(nn.Module):
    def __init__(self, n_features: int, d_model: int = 64, nhead: int = 4,
                 layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Linear(n_features, d_model)
        self.time = ContinuousTimeEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=2 * d_model,
                                           dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers)
        self.heads = MultiTaskHeads(d_model, dropout=dropout)

    def forward(self, b):
        x, years = b["x"], b["years"]
        T = x.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        h = self.inp(x) + self.time(years)
        # padding is only ever AFTER the real visits, and the causal mask means a
        # real visit never attends to it, so no key-padding mask is needed
        h = self.enc(h, mask=causal)
        return self.heads(h, b["bili_now"], b["stage_now"])


def build_model(name: str, n_features: int):
    if name == "gru":
        return GRUForecaster(n_features)
    if name == "transformer":
        return TransformerForecaster(n_features)
    raise ValueError(name)
