"""Learned deletion-risk score (paper 3.2), implemented in PyTorch.

    f_i = (s_i, e_i, l_i)        cosine, directional entailment, standardized candidate length
    p_i = sigmoid(w . f_i + b)   estimated probability that deleting i LOSES information (y = 1)
    L   = -(1/N) sum [y log p + (1 - y) log(1 - p)]   (binary cross-entropy)

Fit offline once (full-batch L-BFGS), freeze, then at deployment each eligible pair costs a
3-feature dot product and a sigmoid. Delete iff H_i = 1 (screening + all vetoes pass) and p_i <= lambda.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FEATURES = ("cosine", "entailment", "length_z")


class LogisticRisk(nn.Module):
    def __init__(self, n_features: int = 3):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.linear(f).squeeze(-1)       # logits


@dataclass
class RiskModel:
    w: list
    b: float
    len_mean: float
    len_std: float
    lam: float | None = None                    # calibrated risk threshold (lambda)
    screen: float | None = None                 # calibrated cosine screening threshold (tau)
    meta: dict = field(default_factory=dict)

    def features(self, cos, ent, length) -> torch.Tensor:
        cos, ent, length = (torch.as_tensor(np.asarray(a, dtype=np.float32)) for a in (cos, ent, length))
        lz = (length - self.len_mean) / self.len_std
        return torch.stack([cos, ent, lz], -1)

    def prob(self, cos, ent, length) -> torch.Tensor:
        f = self.features(cos, ent, length)
        return torch.sigmoid(f @ torch.tensor(self.w) + self.b)

    def save(self, path: Path):
        path.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "RiskModel":
        return RiskModel(**json.loads(path.read_text(encoding="utf-8")))


def fit_logistic(cos, ent, length, y, l2: float = 1e-3, max_iter: int = 500,
                 class_weight: str | None = None) -> tuple[RiskModel, dict]:
    """Fit the 3 weights + bias by minimizing BCE (+ tiny L2 for numerical stability)."""
    length = np.asarray(length, dtype=np.float64)
    mu, sd = float(length.mean()), float(length.std() + 1e-8)
    tmp = RiskModel([0, 0, 0], 0.0, mu, sd)
    X = tmp.features(cos, ent, length).double()
    Y = torch.as_tensor(np.asarray(y, dtype=np.float64))
    model = LogisticRisk(X.shape[1]).double()
    pos_w = None
    if class_weight == "balanced":
        pos_w = torch.tensor((len(Y) - Y.sum()) / Y.sum().clamp_min(1))
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=max_iter,
                            tolerance_grad=1e-10, tolerance_change=1e-12, line_search_fn="strong_wolfe")
    hist = []

    def closure():
        opt.zero_grad()
        loss = lossf(model(X), Y) + l2 * model.linear.weight.pow(2).sum()
        loss.backward()
        hist.append(float(loss.detach()))
        return loss

    opt.step(closure)
    with torch.no_grad():
        bce = float(nn.functional.binary_cross_entropy_with_logits(model(X), Y))
    rm = RiskModel(model.linear.weight.detach().squeeze(0).tolist(), float(model.linear.bias),
                   mu, sd, meta={"features": FEATURES, "l2": l2, "n_train": int(len(Y)),
                                 "n_pos": int(Y.sum()), "train_bce": bce, "iters": len(hist)})
    return rm, {"loss_history": hist, "train_bce": bce}
