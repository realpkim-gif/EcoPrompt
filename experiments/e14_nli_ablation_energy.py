"""E14 - Is the NLI (entailment) model worth its energy? Full-system energy with vs without it.

Variants compared on every prompt of the high-redundancy set (E09: MS MARCO, Multi-News, RAG overlap):
  none          original prompt
  exact         exact deduplication only (no neural model)
  learned       EcoPrompt: cosine screen + vetoes + NLI entailment + logistic risk (the released system)
  learned_noent ablation: cosine screen + vetoes + logistic risk on cosine + length only (NLI never called)

1. Safety: the no-NLI logistic model is fitted exactly like E04 (same eligible train pairs, same L2, same
   calibration ladder) and both models are evaluated on the held-out test pairs.
2. Local cost: EcoPrompt's own GPU energy (NVML counter, median of REPS runs), wall time and process CPU time.
   CPU energy is not visible to NVML; it is ESTIMATED as CPU-seconds x CPU_W_PER_BUSY_THREAD (band).
3. Datacenter cost of the prompt: Claude's own input/output token counts (E12, usage.input_tokens) times an
   energy-per-token band (see K_IN_WH_PER_1K). The no-NLI variant has no Claude run; its Claude input tokens are
   the original count scaled by its tiktoken reduction (EcoPrompt's tiktoken and Claude reductions agree within
   +-0.5 points, E12).
Total energy per prompt = datacenter input + datacenter output + local GPU + local CPU.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecoprompt import calibration as cal  # noqa: E402
from ecoprompt.config import ARTIFACTS, DATA_CACHE, ROOT  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json, set_seed  # noqa: E402
from ecoprompt.pipeline import Gate, Policy, compress  # noqa: E402
from ecoprompt.risk import RiskModel  # noqa: E402

log = get_logger("e14_nli_ablation_energy")
D = DATA_CACHE / "derived" / "redundant"
REPS = 3
LAMBDA_GRID = np.round(np.concatenate([np.linspace(0.001, 0.05, 50), np.linspace(0.055, 0.5, 90)]), 4)
P0_LADDER = [0.99, 0.975, 0.95, 0.90]

# Datacenter energy per 1,000 INPUT tokens for a frontier model, whole serving stack (Wh). Band:
#  low  0.0124 = our MEASURED Qwen2.5-3B prefill energy on a laptop GPU (E10: 0.0445 J/token). A frontier model is
#               far larger, so this is a floor.
#  mid  0.10   consistent with published per-query medians of 0.24 Wh (Google, arXiv:2508.15734, whole stack)
#               and 0.34 Wh (Microsoft Research, frontier >200B models on H100) for typical prompts of ~1-2k tokens
#               with roughly half the energy input-driven.
#  high 0.30   prefill energy grows super-linearly with model width (SIMPLE law, arXiv:2611.03330); long-context
#               frontier inference.
K_IN_WH_PER_1K = {"low": 0.0124, "mid": 0.10, "high": 0.30}
K_OUT_OVER_IN = 5.0            # decode costs more per token than prefill (memory-bound); same factor in every band
CPU_W_PER_BUSY_THREAD = {"low": 3.0, "mid": 5.0, "high": 7.0}   # i9-14900HX, ~157 W turbo / 32 threads
PROMPTS_PER_DAY = 1e9


def fit_noent():
    """Refit the E04 logistic model without the entailment feature (identical procedure)."""
    from sklearn.linear_model import LogisticRegression
    rm = RiskModel.load(ARTIFACTS / "risk_model.json")
    d = pd.read_csv(DATA_CACHE / "derived" / "pairs_features.csv", keep_default_na=False)
    d["veto_pass"] = d.veto_pass.astype(str) == "True"
    d["label"] = d.label.astype(int)
    d["lz"] = (d.length - rm.len_mean) / rm.len_std
    tr, ca, te = (d[d.split == s].copy() for s in ("train", "calib", "test"))
    el = tr[(tr.cos >= 0.50) & tr.veto_pass]
    for x in (ca, te):
        x["H"] = (x.cos >= rm.screen) & x.veto_pass
    out = {}
    nsafe = int((te.label == 0).sum())
    for name, cols in (("with_nli", ["cos", "ent", "lz"]), ("without_nli", ["cos", "lz"])):
        m = LogisticRegression(C=1 / (2 * 1e-3 * len(el)), max_iter=5000).fit(el[cols], el.label)
        pc = m.predict_proba(ca[ca.H][cols])[:, 1]
        pick = None
        for p0 in P0_LADDER:
            ch, _ = cal.select_risk_threshold(pc, ca[ca.H].label.values == 0, LAMBDA_GRID, p0=p0)
            if ch:
                pick = (p0, ch["lambda"])
                break
        t = te[te.H]
        dl = t[m.predict_proba(t[cols])[:, 1] <= pick[1]]
        mm, a = len(dl), int((dl.label == 0).sum())
        out[name] = {"w": m.coef_[0].tolist(), "b": float(m.intercept_[0]), "p0": pick[0], "lambda": pick[1],
                     "test_deletions": mm, "test_unsafe": mm - a, "precision": a / mm, "recall": a / nsafe,
                     "lower95": cal.one_sided_lower(a, mm), "supports_95": bool(cal.b(a, mm, 0.95) <= 0.05)}
        log.info("%-11s w=%s b=%.3f | calib tier p0=%.3f lambda=%.3f | test m=%d unsafe=%d precision=%.3f "
                 "LB=%.3f", name, np.round(m.coef_[0], 3), m.intercept_[0], pick[0], pick[1], mm, mm - a,
                 a / mm, out[name]["lower95"])
    w = out["without_nli"]
    noent = {"w_cos": w["w"][0], "w_len": w["w"][1], "b": w["b"], "lam": w["lambda"],
             "len_mean": rm.len_mean, "len_std": rm.len_std, "screen": rm.screen}
    (ARTIFACTS / "risk_model_noent.json").write_text(json.dumps(noent, indent=1))
    return rm, noent, out


def main():
    set_seed()
    rm, noent, safety = fit_noent()
    from e10_energy import Meter
    meter = Meter()
    P = pd.read_csv(D / "prompts.csv", keep_default_na=False)
    pols = {"exact": Policy(kind="exact"), "learned": Policy(kind="learned", risk=rm),
            "learned_noent": Policy(kind="learned_noent", noent=noent)}
    for pol in pols.values():                                   # warm up encoder + NLI
        compress(P.iloc[0].context, P.iloc[0].question, pol, Gate())
    idle = meter.idle_watts()
    log.info("GPU %s idle %.2f W; prompts %d", meter.name, idle, len(P))
    rows = []
    for k, r in enumerate(P.itertuples()):
        if k % 50 == 0:
            log.info("prompt %d/%d", k, len(P))
        for name, pol in pols.items():
            res = None
            ms = []
            for _ in range(REPS):
                res, e, t, c = meter.measure(lambda: compress(r.context, r.question, pol, Gate()))
                ms.append((e, t, c))
            e, t, c = np.median(np.array(ms), 0)
            rows.append({"prompt_id": r.id, "source": r.source, "variant": name, "tok_in": res.tokens_in,
                         "tok_out": res.tokens_out, "semantic_removed": res.counts["semantic_removed"],
                         "nli_calls": res.counts["A"], "gpu_J": e, "gpu_dyn_J": e - idle * t, "wall_s": t,
                         "cpu_s": c})
    E = pd.DataFrame(rows)
    E.to_csv(ROOT / "results" / "e14_rows.csv", index=False)
    summarize(E, safety, meter.name, idle)


def summarize(E, safety, gpu, idle):
    Q = pd.read_csv(DATA_CACHE / "derived" / "claude" / "quality_rows.csv", keep_default_na=False)
    Q = Q[Q.set == "e09"]
    cl = {m: Q[Q.method == m].set_index("prompt_id")[["claude_in", "claude_out"]].astype(float)
          for m in ("none", "exact", "learned")}
    rows = []
    for r in E.itertuples():
        base = cl["none"].loc[r.prompt_id]
        if r.variant in cl:
            cin = cl[r.variant].loc[r.prompt_id, "claude_in"]
            cout = cl[r.variant].loc[r.prompt_id, "claude_out"]
        else:                                                   # no Claude run for the ablation: scale tokens
            cin = base.claude_in * r.tok_out / r.tok_in
            cout = base.claude_out
        rows.append({**r._asdict(), "claude_in_orig": base.claude_in, "claude_out_orig": base.claude_out,
                     "claude_in": cin, "claude_out": cout})
    F = pd.DataFrame(rows).drop(columns=["Index"])
    out = {"gpu": gpu, "idle_W": idle, "reps": REPS, "assumptions": {
        "datacenter_Wh_per_1k_input_tokens": K_IN_WH_PER_1K, "output_over_input_energy_per_token": K_OUT_OVER_IN,
        "cpu_W_per_busy_thread": CPU_W_PER_BUSY_THREAD, "prompts_per_day": PROMPTS_PER_DAY},
        "safety_test_pairs": safety, "per_source": {}}
    for src, g in F.groupby("source"):
        res = {}
        n = g.prompt_id.nunique()
        for var, gv in g.groupby("variant"):
            red = 100 * (1 - gv.claude_in.sum() / gv.claude_in_orig.sum())
            r = {"n": n, "claude_input_reduction_pct": red, "semantic_deletions": int(gv.semantic_removed.sum()),
                 "nli_calls": int(gv.nli_calls.sum()), "median_wall_ms": 1000 * float(gv.wall_s.median()),
                 "mean_wall_ms": 1000 * float(gv.wall_s.mean()), "mean_gpu_J": float(gv.gpu_J.mean()),
                 "mean_cpu_s": float(gv.cpu_s.mean()), "bands": {}}
            for band in ("low", "mid", "high"):
                k = K_IN_WH_PER_1K[band] / 1000
                dc0 = (gv.claude_in_orig * k + gv.claude_out_orig * k * K_OUT_OVER_IN).mean()
                dc1 = (gv.claude_in * k + gv.claude_out * k * K_OUT_OVER_IN).mean()
                loc = (gv.gpu_J / 3600 + gv.cpu_s * CPU_W_PER_BUSY_THREAD[band] / 3600).mean()
                net = dc0 - dc1 - loc
                r["bands"][band] = {"Wh_without": dc0, "Wh_datacenter_with": dc1, "Wh_local": loc,
                                    "Wh_total_with": dc1 + loc, "net_saved_Wh": net,
                                    "net_saved_pct": 100 * net / dc0,
                                    "MWh_per_day_per_1e9_prompts": net * PROMPTS_PER_DAY / 1e6}
            res[var] = r
            log.info("%-11s %-13s red %5.2f%% | wall %6.1f ms | GPU %5.2f J | CPU %.3f s | net saved low/mid/high "
                     "%6.2f%% %6.2f%% %6.2f%%", src, var, red, r["median_wall_ms"], r["mean_gpu_J"], r["mean_cpu_s"],
                     *[r["bands"][b]["net_saved_pct"] for b in ("low", "mid", "high")])
        out["per_source"][src] = res
    F.to_csv(ROOT / "results" / "e14_rows.csv", index=False)
    save_json(out, "e14_nli_ablation_energy.json")
    figure(out)


def figure(out):
    import matplotlib.pyplot as plt
    srcs = [("msmarco", "Web search results\n(MS MARCO)"), ("multinews", "Multi-source news\n(Multi-News)"),
            ("rag_overlap", "Overlapping RAG chunks\n(LongBench)")]
    vars_ = [("exact", "Exact dedup only", "#9ecae1"), ("learned", "EcoPrompt (with NLI)", "#2a6f97"),
             ("learned_noent", "EcoPrompt without NLI", "#d0703c")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=200)
    ax = axes[0]
    x = np.arange(len(srcs))
    for i, (v, lab, col) in enumerate(vars_):
        mid = [out["per_source"][s][v]["bands"]["mid"]["net_saved_pct"] for s, _ in srcs]
        lo = [out["per_source"][s][v]["bands"]["low"]["net_saved_pct"] for s, _ in srcs]
        hi = [out["per_source"][s][v]["bands"]["high"]["net_saved_pct"] for s, _ in srcs]
        xs = x + (i - 1) * 0.27
        ax.bar(xs, mid, 0.25, color=col, label=lab)
        ax.errorbar(xs, mid, yerr=[np.array(mid) - np.minimum(lo, hi), np.maximum(lo, hi) - np.array(mid)],
                    fmt="none", ecolor="#333", lw=0.8, capsize=2)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x, [s[1] for s in srcs], fontsize=8)
    ax.set_ylabel("Net total energy saved per prompt (%)", fontsize=9)
    ax.set_title("Total energy (datacenter + your computer), net of EcoPrompt's own use\n"
                 "bars = mid estimate, whiskers = low/high datacenter energy per token", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    for i, (v, lab, col) in enumerate(vars_):
        ms = [out["per_source"][s][v]["median_wall_ms"] for s, _ in srcs]
        ax.bar(x + (i - 1) * 0.27, ms, 0.25, color=col, label=lab)
    ax.set_xticks(x, [s[1] for s in srcs], fontsize=8)
    ax.set_ylabel("EcoPrompt time per prompt, median (ms)", fontsize=9)
    ax.set_title("Speed on a laptop RTX 4060", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig_nli_ablation_energy.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--summarize":
        E = pd.read_csv(ROOT / "results" / "e14_rows.csv")
        E = E[[c for c in E.columns if c not in ("claude_in_orig", "claude_out_orig", "claude_in", "claude_out")]]
        rm, noent, safety = fit_noent()
        summarize(E, safety, "saved", float("nan"))
    else:
        main()
