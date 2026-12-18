"""Adaptive PCA branch (paper Section 3.3).

Offline: fit mean mu and top-k orthonormal eigenvectors W_k (d x k) on TRAINING embeddings.
Online: u_i = W_k^T (v_i - mu), normalized; rank retained references in k dims,
shortlist at most h, rescore the shortlist in full d dims, take the best.
Shortlisting may miss the true nearest neighbour; recall is measured, not assumed.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from .cosine import EPS, Decide, MatchResult, never_delete, normalize_rows


@dataclass
class PCABasis:
    mean: torch.Tensor          # (d,)
    W: torch.Tensor             # (d, k) orthonormal columns
    explained: torch.Tensor     # explained-variance ratio of each kept component
    total_explained: float

    @property
    def k(self) -> int:
        return self.W.shape[1]

    def project(self, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """n sets of k length-d dot products, then row-normalize. Returns (U, nonzero)."""
        U = (V - self.mean) @ self.W
        return normalize_rows(U)

    def save(self, path: Path):
        torch.save({"mean": self.mean, "W": self.W, "explained": self.explained,
                    "total_explained": self.total_explained}, path)

    @staticmethod
    def load(path: Path) -> "PCABasis":
        d = torch.load(path, map_location="cpu")
        return PCABasis(d["mean"], d["W"], d["explained"], d["total_explained"])


def fit_pca(X: torch.Tensor, k: int) -> PCABasis:
    """Exact PCA via eigendecomposition of the d x d covariance (offline, once)."""
    X = X.double()
    mu = X.mean(0)
    Xc = X - mu
    cov = Xc.T @ Xc / max(1, X.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov)           # ascending
    evals, evecs = evals.flip(0), evecs.flip(1)
    evals = evals.clamp_min(0)
    ratio = evals / evals.sum()
    return PCABasis(mu.float(), evecs[:, :k].float().contiguous(), ratio[:k].float(),
                    float(ratio[:k].sum()))


def greedy_pca(V: torch.Tensor, basis: PCABasis, h: int, decide: Decide = never_delete,
               nonzero: Optional[torch.Tensor] = None, U: Optional[torch.Tensor] = None) -> MatchResult:
    """PCA branch: reduced-space shortlist of size h, full-dimensional rescoring.

    Sentences whose projection is zero fall back to full matching (paper 3.3)."""
    n = V.shape[0]
    if nonzero is None:
        nonzero = V.norm(dim=-1) > EPS
    if U is None:
        U, unz = basis.project(V)
    else:
        unz = U.norm(dim=-1) > EPS
    nz, unzl = nonzero.tolist(), unz.tolist()
    keep, ref, score = [True] * n, [-1] * n, [float("nan")] * n
    R: list[int] = []
    ubuf = torch.empty_like(U)                           # retained projections, contiguous
    vbuf = torch.empty_like(V)                           # retained full vectors (for fallback)
    Mk = J = M_fallback = D = 0
    for i in range(n):
        if not nz[i]:
            continue
        r = len(R)
        if r:
            if unzl[i]:
                red = ubuf[:r] @ U[i]                    # |R| dot products of length k
                Mk += r
                hh = min(h, r)
                top = torch.topk(red, hh).indices
                full = vbuf[top] @ V[i]                  # h dot products of length d (rescoring)
                J += hh
                kk = int(torch.argmax(full))
                j = R[int(top[kk])]
            else:                                        # zero projection -> full matching
                full = vbuf[:r] @ V[i]
                M_fallback += r
                kk = int(torch.argmax(full))
                j = R[kk]
            s = float(full[kk])
            ref[i], score[i] = j, s
            D += 1
            if decide(i, j, s):
                keep[i] = False
                continue
        ubuf[r] = U[i]
        vbuf[r] = V[i]
        R.append(i)
    return MatchResult(keep, ref, score, comparisons=M_fallback, rescored=J,
                       reduced_comparisons=Mk, decisions=D, extra={"k": basis.k, "h": h})


def theoretical_crossover(d: int, k: int) -> float:
    """Paper Section 3.3 unit-cost model with M = n(n-1)/2, J = n, equal verification:
    PCA favourable iff n > 1 + 2d(k+1)/(d-k)."""
    return 1 + 2 * d * (k + 1) / (d - k)


def modeled_work(n: int, d: int, k: int) -> tuple[float, float]:
    """Arithmetic work (multiply-adds) for full vs PCA matching in the worst case."""
    M = n * (n - 1) / 2
    return M * d, n * d * k + M * k + n * d
