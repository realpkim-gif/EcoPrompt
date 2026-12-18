"""Exact binomial threshold selection, Brier score and reliability curves (paper 3.2).

b(s, m) = sum_{j=s}^{m} C(m, j) 0.99^j 0.01^(m-j)   one-sided exact p-value for H0: p <= 0.99
With zero failures this reduces to 0.99^m <= 0.05, i.e. m >= 299.
"""
import math

import numpy as np
from scipy.stats import binom

from .config import ALPHA, TARGET_P


def b(s: int, m: int, p0: float = TARGET_P) -> float:
    """P(X >= s) for X ~ Binomial(m, p0)."""
    if m <= 0:
        return 1.0
    return float(binom.sf(s - 1, m, p0))


def min_trials_zero_failures(p0: float = TARGET_P, alpha: float = ALPHA) -> int:
    return math.ceil(math.log(alpha) / math.log(p0))


def clopper_pearson(s: int, m: int, conf: float = 0.95) -> tuple[float, float]:
    from scipy.stats import beta
    if m == 0:
        return (0.0, 1.0)
    a = 1 - conf
    lo = 0.0 if s == 0 else beta.ppf(a / 2, s, m - s + 1)
    hi = 1.0 if s == m else beta.ppf(1 - a / 2, s + 1, m - s)
    return float(lo), float(hi)


def one_sided_lower(s: int, m: int, alpha: float = ALPHA) -> float:
    """One-sided (1-alpha) Clopper-Pearson lower bound on the success probability."""
    from scipy.stats import beta
    if m == 0 or s == 0:
        return 0.0
    return float(beta.ppf(alpha, s, m - s + 1))


def select_screen_threshold(cos, safe, veto_pass, grid, needs_verif=None, p0: float = TARGET_P):
    """Largest tau in grid with b(B_tau, P) <= alpha (screening recall >= 0.99 at 95%).

    cos: cosine of each candidate/reference pair; safe: bool truly-redundant label;
    veto_pass: bool all hard checks pass. B_tau = #safe pairs with cos >= tau and veto_pass.
    """
    cos, safe, veto_pass = map(np.asarray, (cos, safe, veto_pass))
    P = int(safe.sum())
    rows = []
    for t in grid:
        passing = (cos >= t) & veto_pass
        B = int((passing & safe).sum())
        rows.append({"tau": t, "P": P, "B": B, "recall": B / P if P else float("nan"),
                     "p_value": b(B, P, p0), "verif_fraction": float(passing.mean()) if len(cos) else 0.0,
                     "n_pass": int(passing.sum())})
    ok = [r for r in rows if P > 0 and r["p_value"] <= ALPHA]
    chosen = max(ok, key=lambda r: r["tau"]) if ok else None
    return chosen, rows


def select_risk_threshold(p_risk, safe, grid, p0: float = TARGET_P):
    """Largest lambda with b(a, m) <= alpha where m = #deletions (p <= lambda), a = #safe among them."""
    p_risk, safe = np.asarray(p_risk), np.asarray(safe).astype(bool)
    rows = []
    for lam in grid:
        dele = p_risk <= lam
        m, a = int(dele.sum()), int((dele & safe).sum())
        rows.append({"lambda": float(lam), "m": m, "a": a,
                     "precision": a / m if m else float("nan"),
                     "p_value": b(a, m, p0), "lower95": one_sided_lower(a, m)})
    ok = [r for r in rows if r["m"] > 0 and r["p_value"] <= ALPHA]
    chosen = max(ok, key=lambda r: r["lambda"]) if ok else None
    return chosen, rows


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2)) if len(p) else float("nan")


def reliability(p, y, bins: int = 10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if mask.sum():
            out.append({"bin_lo": lo, "bin_hi": hi, "n": int(mask.sum()),
                        "mean_pred": float(p[mask].mean()), "frac_pos": float(y[mask].mean())})
    ece = sum(r["n"] * abs(r["mean_pred"] - r["frac_pos"]) for r in out) / max(1, len(p))
    return out, float(ece)


def prf(pred_delete, truly_safe):
    """Deletion precision / recall / F1 where positives = truly safe (redundant) deletions."""
    pd_, ts = np.asarray(pred_delete, bool), np.asarray(truly_safe, bool)
    tp = int((pd_ & ts).sum()); fp = int((pd_ & ~ts).sum()); fn = int((~pd_ & ts).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp and (prec + rec) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1,
            "coverage": float(pd_.mean()) if len(pd_) else float("nan"), "n": int(len(pd_))}
