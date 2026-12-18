"""Unit tests for the math in the paper. Run: python -m pytest -q"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt import calibration as cal, vetoes  # noqa: E402
from ecoprompt.cosine import cosine, greedy_full, greedy_full_gram, normalize_rows  # noqa: E402
from ecoprompt.pca import fit_pca, greedy_pca, modeled_work, theoretical_crossover  # noqa: E402
from ecoprompt.risk import fit_logistic  # noqa: E402
from ecoprompt.text import exact_dedup, reconstruct, segment  # noqa: E402


def test_cosine_matches_definition():
    x, y = torch.randn(5, 768), torch.randn(5, 768)
    ref = (x * y).sum(-1) / (x.norm(dim=-1) * y.norm(dim=-1))
    assert torch.allclose(cosine(x, y), ref, atol=1e-6)
    v, nz = normalize_rows(torch.cat([x, torch.zeros(1, 768)]))
    assert not nz[-1] and torch.allclose(v[:5].norm(dim=-1), torch.ones(5), atol=1e-6)


def test_paper_crossover_143():
    n_star = theoretical_crossover(768, 64)
    assert abs(n_star - 142.818) < 1e-3 and math.ceil(n_star) == 143
    full, pca = modeled_work(143, 768, 64)
    assert pca < full
    full, pca = modeled_work(142, 768, 64)
    assert pca > full


def test_binomial_299():
    assert cal.min_trials_zero_failures() == 299
    assert cal.b(299, 299) <= 0.05 < cal.b(298, 298)
    assert abs(cal.b(5, 5) - 0.99 ** 5) < 1e-12


def test_greedy_variants_agree():
    torch.manual_seed(0)
    V, _ = normalize_rows(torch.randn(60, 768))
    f, g = greedy_full(V), greedy_full_gram(V)
    assert f.ref == g.ref and f.comparisons == 60 * 59 // 2
    basis = fit_pca(V, 768)                     # full rank + h = n  ==> identical neighbours
    p = greedy_pca(V, basis, h=60)
    assert p.ref == f.ref


def test_vetoes():
    assert not vetoes.check("Take 10 mg daily.", "Take 20 mg daily.")[0]
    assert not vetoes.check("The cache is enabled.", "The cache is not enabled.")[0]
    assert not vetoes.check("You must log in.", "You may log in.")[0]
    assert vetoes.check("Paris is the capital of France.", "The capital of France is Paris.")[0]


def test_segment_reconstruct_exact_dedup():
    t = "The dose is 10 mg. The dose is 10 mg. See `x.py` now.\n```\ncode\ncode\n```\nDone here now."
    segs = segment(t)
    assert reconstruct(segs, [True] * len(segs)) == t
    keep = exact_dedup(segs)
    assert keep.count(False) == 1
    assert any(s.reason == "code_block" for s in segs)


def test_logistic_recovers_weights():
    rng = np.random.default_rng(0)
    n = 20000
    cos, ent, ln = rng.uniform(0.5, 1, n), rng.uniform(0, 1, n), rng.integers(5, 60, n).astype(float)
    lz = (ln - ln.mean()) / ln.std()
    w_true, b_true = np.array([-4.0, -3.0, 0.5]), 4.0
    p = 1 / (1 + np.exp(-(w_true[0] * cos + w_true[1] * ent + w_true[2] * lz + b_true)))
    y = rng.random(n) < p
    rm, _ = fit_logistic(cos, ent, ln, y, l2=0.0)
    assert np.allclose(rm.w, w_true, atol=0.25) and abs(rm.b - b_true) < 0.3
