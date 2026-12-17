"""Plain PyTorch training loop with masked multi-task loss and early stopping."""
import copy
import numpy as np
import torch
import torch.nn.functional as F

from .models import build_model


def to_tensors(seq, device):
    t = {k: torch.as_tensor(v, device=device) for k, v in seq.items() if k != "row"}
    t["row"] = seq["row"]
    return t


def multitask_loss(out, b, pos_weight, w=(1.0, 1.0, 1.0)):
    losses = []
    m = b["mask"] & ~torch.isnan(b["death"])
    losses.append(F.binary_cross_entropy_with_logits(
        out["death"][m], b["death"][m], pos_weight=pos_weight) if m.any() else out["death"].sum() * 0)
    m = b["mask"] & ~torch.isnan(b["bili"])
    losses.append(F.smooth_l1_loss(out["bili"][m], b["bili"][m]) if m.any() else out["bili"].sum() * 0)
    m = b["mask"] & ~torch.isnan(b["stage"])
    losses.append(F.cross_entropy(out["stage"][m], b["stage"][m].long()) if m.any() else out["stage"].sum() * 0)
    return sum(wi * li for wi, li in zip(w, losses)), [l.item() for l in losses]


def _batches(n, bs, rng):
    idx = rng.permutation(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def _slice(b, idx):
    return {k: v[idx] for k, v in b.items() if k != "row"}


def train_model(name, train_seq, val_seq, n_features, seed=0, epochs=300,
                lr=1e-3, weight_decay=1e-4, batch_size=32, patience=30, device="cpu"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(name, n_features).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    tr, va = to_tensors(train_seq, device), to_tensors(val_seq, device)
    d = tr["death"][tr["mask"] & ~torch.isnan(tr["death"])]
    pos_weight = ((d == 0).sum() / (d == 1).sum().clamp(min=1)).float()

    best, best_state, bad = float("inf"), None, 0
    n = tr["x"].shape[0]
    for ep in range(epochs):
        model.train()
        for idx in _batches(n, batch_size, rng):
            b = _slice(tr, torch.as_tensor(idx, device=device))
            out = model(b)
            loss, _ = multitask_loss(out, b, pos_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss, _ = multitask_loss(model(va), va, pos_weight)
        if vloss.item() < best - 1e-4:
            best, best_state, bad = vloss.item(), copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, ep + 1


@torch.no_grad()
def predict(model, seq, device="cpu"):
    """Returns per-visit predictions keyed by global row id."""
    b = to_tensors(seq, device)
    out = model(b)
    m = seq["mask"]
    rows = seq["row"][m]
    return {
        "row": rows,
        "death": torch.sigmoid(out["death"]).cpu().numpy()[m],
        "bili": out["bili"].cpu().numpy()[m],
        "stage_proba": torch.softmax(out["stage"], -1).cpu().numpy()[m],
    }
