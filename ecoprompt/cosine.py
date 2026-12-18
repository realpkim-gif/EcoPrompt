"""Cosine similarity and full-dimensional greedy matching (paper Section 3.2).

    v_i = x_i / ||x_i||_2,     s(i, j) = v_i . v_j

Greedy pass: keep the first eligible sentence; for each later sentence i find
    j* = argmax_{j in R} s(i, j)
over the set R of previously *retained* eligible sentences, ask a decision
function whether to delete i, and add i to R only if it is retained.
Pairwise filtering is order-dependent (documented limitation).
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

EPS = 1e-12


def normalize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (unit-norm rows, nonzero mask). Zero rows stay zero and are flagged."""
    norms = x.norm(dim=-1, keepdim=True)
    nonzero = norms.squeeze(-1) > EPS
    v = torch.where(nonzero.unsqueeze(-1), x / norms.clamp_min(EPS), torch.zeros_like(x))
    return v, nonzero


def cosine(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """s(x, y) = x.y / (||x|| ||y||) for matching leading shapes; 0 if either is zero."""
    num = (x * y).sum(-1)
    den = x.norm(dim=-1) * y.norm(dim=-1)
    return torch.where(den > EPS, num / den.clamp_min(EPS), torch.zeros_like(num))


def cosine_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """All-pairs cosine similarity, shape (len(a), len(b))."""
    va, _ = normalize_rows(a)
    vb, _ = normalize_rows(b)
    return va @ vb.T


@dataclass
class MatchResult:
    keep: list                    # bool per sentence
    ref: list                     # index of closest retained sentence (or -1)
    score: list                   # s_i* (nan if no reference)
    comparisons: int = 0          # M: number of full-dimensional cosine comparisons
    rescored: int = 0             # J: full-dimensional rescoring comparisons (PCA branch)
    reduced_comparisons: int = 0  # comparisons in the reduced k-dim space (PCA branch)
    decisions: int = 0            # D: candidate decisions made
    extra: dict = field(default_factory=dict)


# decide(i, j, s) -> True to DELETE sentence i given reference j with cosine s
Decide = Callable[[int, int, float], bool]


def never_delete(i: int, j: int, s: float) -> bool:
    return False


def greedy_full(V: torch.Tensor, decide: Decide = never_delete,
                nonzero: Optional[torch.Tensor] = None) -> MatchResult:
    """Standard branch: compare each sentence with every retained sentence in d dims.

    V must be row-normalized (use normalize_rows). Zero rows are always retained and
    never used as references.
    """
    n = V.shape[0]
    if nonzero is None:
        nonzero = V.norm(dim=-1) > EPS
    nz = nonzero.tolist()
    keep, ref, score = [True] * n, [-1] * n, [float("nan")] * n
    R: list[int] = []
    buf = torch.empty_like(V)                       # retained vectors, contiguous (no per-step copies)
    M = D = 0
    for i in range(n):
        if not nz[i]:
            continue
        r = len(R)
        if r:
            sims = buf[:r] @ V[i]                   # |R| dot products of length d
            M += r
            k = int(torch.argmax(sims))
            j, s = R[k], float(sims[k])
            ref[i], score[i] = j, s
            D += 1
            if decide(i, j, s):
                keep[i] = False
                continue
        buf[r] = V[i]
        R.append(i)
    return MatchResult(keep, ref, score, comparisons=M, decisions=D)


def greedy_full_gram(V: torch.Tensor, decide: Decide = never_delete,
                     nonzero: Optional[torch.Tensor] = None) -> MatchResult:
    """Same decisions as greedy_full, but precomputes the full Gram matrix V V^T with one
    BLAS call (n^2 d work regardless of deletions). Used to show that implementation,
    not only asymptotic counts, determines the real crossover."""
    n = V.shape[0]
    if nonzero is None:
        nonzero = V.norm(dim=-1) > EPS
    G = V @ V.T
    keep, ref, score = [True] * n, [-1] * n, [float("nan")] * n
    R: list[int] = []
    D = 0
    for i in range(n):
        if not bool(nonzero[i]):
            continue
        if R:
            sims = G[i, R]
            k = int(torch.argmax(sims))
            j, s = R[k], float(sims[k])
            ref[i], score[i] = j, s
            D += 1
            if decide(i, j, s):
                keep[i] = False
                continue
        R.append(i)
    return MatchResult(keep, ref, score, comparisons=n * n, decisions=D, extra={"gram": True})
