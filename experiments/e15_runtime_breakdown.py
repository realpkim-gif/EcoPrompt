"""E15 - Where EcoPrompt's preprocessing time goes, per component, and what cosine screening saves.

Inputs (already measured, nothing re-run): the high-redundancy set's per-prompt stage timings
(e09 e2e_rows, method 'learned') and the NLI call counts / with-vs-without-NLI wall times from E14.
  * Stage shares: encode (MPNet), verify (NLI, minus the logistic score), match (cosine), cleanup + reconstruct.
  * Logistic score: timed directly here (median of 20,000 calls of the frozen model), times the NLI call count.
  * Without cosine pre-selection every ordered sentence pair would need an NLI call: n(n-1) per prompt. Its cost is
    estimated as (measured seconds per NLI call in E14) x n(n-1). Single-pair calls, as in the pipeline; batching
    would lower the constant, not the quadratic growth.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt.config import ARTIFACTS, DATA_CACHE, ROOT  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json  # noqa: E402
from ecoprompt.risk import RiskModel  # noqa: E402
from ecoprompt.text import segment  # noqa: E402

log = get_logger("e15_runtime_breakdown")
D = DATA_CACHE / "derived" / "redundant"
NAMES = {"msmarco": "Search results (MS MARCO)", "multinews": "News clusters (Multi-News)",
         "rag_overlap": "Overlapping RAG chunks", "all": "All 340 prompts"}
PARTS = [("encode", "Sentence embeddings (MPNet)", "#2a6f97"), ("nli", "NLI entailment model", "#d0703c"),
         ("match", "Cosine matching", "#7fb069"), ("cleanup", "Cleanup + rebuild text", "#b8b8b8"),
         ("lr", "Logistic regression", "#e5c13b")]


def main():
    rm = RiskModel.load(ARTIFACTS / "risk_model.json")
    ts = []
    for _ in range(20):
        t = time.perf_counter()
        for _ in range(1000):
            float(rm.prob([0.9], [0.95], [20])[0])
        ts.append((time.perf_counter() - t) / 1000)
    lr_s = float(np.median(ts))
    log.info("logistic score: %.4f ms per call", 1000 * lr_s)

    R = pd.read_csv(D / "e2e_rows.csv", keep_default_na=False)
    R = R[R.method == "learned"].copy()
    for c in ("t_cleanup", "t_reconstruct", "t_encode", "t_verify", "t_match", "t_total"):
        R[c] = pd.to_numeric(R[c], errors="coerce").fillna(0.0)
    E = pd.read_csv(ROOT / "results" / "e14_rows.csv")
    L = E[E.variant == "learned"].set_index("prompt_id")
    N = E[E.variant == "learned_noent"].set_index("prompt_id")
    L["nli_s"] = (L.wall_s - N.wall_s).clip(lower=0)
    P = pd.read_csv(D / "prompts.csv", keep_default_na=False).set_index("id")
    L["n_sent"] = [sum(s.eligible for s in segment(P.loc[i, "context"])) for i in L.index]
    R = R.join(L[["nli_calls", "nli_s", "n_sent"]], on="prompt_id")

    out = {"logistic_ms_per_call": 1000 * lr_s, "shares_pct": {}, "without_cosine": {}}
    for src, g in list(R.groupby("source")) + [("all", R)]:
        lr = g.nli_calls.sum() * lr_s
        parts = {"encode": g.t_encode.sum(), "nli": g.t_verify.sum() - lr, "match": g.t_match.sum(),
                 "cleanup": g.t_cleanup.sum() + g.t_reconstruct.sum(), "lr": lr}
        tot = g.t_total.sum()
        out["shares_pct"][src] = {k: 100 * v / tot for k, v in parts.items()}
        per_call = g.nli_s.sum() / g.nli_calls.sum()
        pairs = (g.n_sent * (g.n_sent - 1)).mean()
        out["without_cosine"][src] = {"median_sentences": float(g.n_sent.median()),
                                      "nli_calls_per_prompt_now": float(g.nli_calls.mean()),
                                      "nli_calls_per_prompt_all_pairs": float(pairs),
                                      "ms_per_nli_call": 1000 * per_call,
                                      "seconds_per_prompt_now": float(g.t_total.mean()),
                                      "seconds_per_prompt_all_pairs_est": float(per_call * pairs)}
        log.info("%-12s %s | NLI calls %.1f -> %.0f, %.3f s -> ~%.1f s", src,
                 " ".join(f"{k} {v:.2f}%" for k, v in out["shares_pct"][src].items()), g.nli_calls.mean(), pairs,
                 g.t_total.mean(), per_call * pairs)
    save_json(out, "e15_runtime_breakdown.json")
    figure(out)


def figure(out):
    import matplotlib.pyplot as plt
    keys = ["msmarco", "multinews", "rag_overlap", "all"]
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=200)
    y = np.arange(len(keys))[::-1]
    left = np.zeros(len(keys))
    for k, lab, col in PARTS:
        v = np.array([out["shares_pct"][s][k] for s in keys])
        ax.barh(y, v, left=left, color=col, label=lab, height=0.6, edgecolor="white", linewidth=0.6)
        for yi, li, vi in zip(y, left, v):
            if vi >= 5:
                ax.text(li + vi / 2, yi, f"{vi:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if k in ("encode", "nli") else "#222")
        left += v
    ax.set_yticks(y, [NAMES[s] for s in keys], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of EcoPrompt preprocessing time (%)", fontsize=9)
    ax.set_title("Where EcoPrompt's time goes (laptop RTX 4060). Logistic regression = "
                 f"{out['shares_pct']['all']['lr']:.2f}% ({out['logistic_ms_per_call']:.2f} ms per call)", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.45, -0.22))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig_runtime_breakdown.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
