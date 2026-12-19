"""End-to-end EcoPrompt compressor (paper Figure B).

original prompt
 -> structure-aware cleanup + exact duplicates           (text.py)
 -> frozen MPNet embeddings                              (encoder.py)
 -> calibrated runtime gate: full matching | PCA + rescoring   (cosine.py / pca.py)
 -> cosine screening + hard vetoes                       (vetoes.py)
 -> directional entailment + logistic risk  p <= lambda  (verifier.py / risk.py)
 -> delete or retain, continue greedy pass, reconstruct original spans in order
"""
import math
import time
from dataclasses import dataclass, field

import torch

from . import vetoes
from .cosine import greedy_full, normalize_rows
from .encoder import encode
from .pca import PCABasis, greedy_pca
from .risk import RiskModel
from .text import Segment, exact_dedup, reconstruct, segment
from .tokens import count_tokens
from .verifier import entailment


@dataclass
class Policy:
    """Which deletion rule to use after the greedy match.

    kind: 'none' | 'exact' | 'cosine' (cos >= tau + vetoes) | 'fixed' (cos >= tau, ent >= eps, vetoes)
          | 'learned' (cos >= screen, vetoes, p <= lambda)
          | 'learned_noent' (ablation: cos >= screen, vetoes, logistic risk on cosine + length only, NO NLI call)
    """
    kind: str = "learned"
    tau: float = 0.9
    eps: float = 0.9
    risk: RiskModel | None = None
    use_vetoes: bool = True
    noent: dict | None = None    # learned_noent: {"w_cos", "w_len", "b", "lam", "len_mean", "len_std", "screen"}


@dataclass
class Gate:
    """Activate PCA only when n_eligible >= n_min (frozen after calibration); None = never."""
    n_min: int | None = None
    basis: PCABasis | None = None
    h: int = 4

    def use_pca(self, n: int) -> bool:
        return self.basis is not None and self.n_min is not None and n >= self.n_min


@dataclass
class Result:
    text: str
    tokens_in: int
    tokens_out: int
    segments: list = field(default_factory=list)
    keep: list = field(default_factory=list)
    decisions: list = field(default_factory=list)     # per candidate decision record
    timings: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)


def compress(context: str, question: str = "", policy: Policy = Policy(), gate: Gate = Gate(),
             protect_context: bool = False, sep: str = "\n\n") -> Result:
    T = {}
    t0 = time.perf_counter()
    segs: list[Segment] = segment(context, protect_all=protect_context)
    keep = exact_dedup(segs) if policy.kind != "none" else [True] * len(segs)
    T["cleanup"] = time.perf_counter() - t0
    decisions = []
    counts = {"segments": len(segs), "eligible": sum(s.eligible for s in segs),
              "exact_removed": keep.count(False), "M": 0, "J": 0, "Mk": 0, "D": 0, "A": 0,
              "semantic_removed": 0, "pca": False}

    if policy.kind not in ("none", "exact"):
        idx = [i for i, s in enumerate(segs) if s.eligible and keep[i]]
        t1 = time.perf_counter()
        X = encode([segs[i].core for i in idx])
        T["encode"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        V, nz = normalize_rows(X)
        n = len(idx)
        ent_time = [0.0]

        def decide(a: int, j: int, s: float) -> bool:
            cand, ref = segs[idx[a]].core, segs[idx[j]].core
            rec = {"cand": idx[a], "ref": idx[j], "cos": s, "veto": [], "ent": None, "p": None, "delete": False}
            decisions.append(rec)
            screen = (policy.risk.screen if policy.kind == "learned"
                      else policy.noent["screen"] if policy.kind == "learned_noent" else policy.tau)
            if s < screen:
                return False
            if policy.use_vetoes:
                ok, why = vetoes.check(ref, cand)
                rec["veto"] = why
                if not ok:
                    return False
            if policy.kind == "cosine":
                rec["delete"] = True
                return True
            if policy.kind == "learned_noent":
                q = policy.noent
                lz = (count_tokens(cand) - q["len_mean"]) / q["len_std"]
                p = 1.0 / (1.0 + math.exp(-(q["w_cos"] * s + q["w_len"] * lz + q["b"])))
                rec["p"] = p
                rec["delete"] = p <= q["lam"]
                return rec["delete"]
            counts["A"] += 1
            te = time.perf_counter()
            e = float(entailment([ref], [cand])[0])
            ent_time[0] += time.perf_counter() - te
            rec["ent"] = e
            if policy.kind == "fixed":
                rec["delete"] = e >= policy.eps
                return rec["delete"]
            p = float(policy.risk.prob([s], [e], [count_tokens(cand)])[0])
            rec["p"] = p
            rec["delete"] = p <= policy.risk.lam
            return rec["delete"]

        if gate.use_pca(n):
            mr = greedy_pca(V, gate.basis, gate.h, decide, nz)
            counts["pca"] = True
        else:
            mr = greedy_full(V, decide, nz)
        T["match_verify"] = time.perf_counter() - t2
        T["verify"] = ent_time[0]
        T["match"] = T["match_verify"] - ent_time[0]
        counts.update(M=mr.comparisons, J=mr.rescored, Mk=mr.reduced_comparisons, D=mr.decisions)
        for a, k in enumerate(mr.keep):
            if not k:
                keep[idx[a]] = False
                counts["semantic_removed"] += 1

    t3 = time.perf_counter()
    out = reconstruct(segs, keep)
    if question:
        out = out.rstrip() + sep + question if out.strip() else question
    T["reconstruct"] = time.perf_counter() - t3
    T["total"] = time.perf_counter() - t0
    full = context.rstrip() + sep + question if question else context
    return Result(out, count_tokens(full), count_tokens(out), segs, keep, decisions, T, counts)
