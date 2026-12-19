"""E14b - MEASURED total energy (EcoPrompt + answering LLM) with vs without the NLI model, short to long prompts.

Nothing in the decision is modeled: every number is read from the GPU's energy counter (NVML) on one machine.
For each prompt and each variant v in {none, exact, learned (with NLI), learned_noent (without NLI)}:
  E_eco(v)   GPU energy of EcoPrompt's compress() on the original prompt (0 for 'none'), median of REPS runs
  E_llm(v)   GPU energy of Qwen2.5-3B-Instruct answering the variant's OUTPUT text: prefill + exactly
             DECODE_TOKENS greedy tokens (same output length everywhere, so only the input differs), median of REPS
  total(v) = E_eco(v) + E_llm(v)
CPU time is recorded and a CPU-energy ESTIMATE is reported separately (NVML cannot see the CPU).

Prompt sets (all held-out test data, never used for tuning):
  squad2      97 SQuAD 2.0 paragraphs + question         short (median ~150 tokens), little redundancy
  longbench   96 LongBench documents + question           long (~3,700 tokens), little redundancy
  msmarco    200 query + 10 retrieved web passages        medium, natural redundancy
  multinews   80 news-article clusters                   long, paraphrased redundancy
  rag_overlap 60 documents as overlapping 6-sentence chunks long, heavy redundancy
Statistics: per-prompt paired differences, bootstrap 95% CI (10,000 resamples) of the mean, by set and by length.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecoprompt.config import DATA, DATA_CACHE, QA_LLM_NAME, ROOT, SEED  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json, set_seed  # noqa: E402
from ecoprompt.pipeline import Gate, Policy, compress  # noqa: E402

log = get_logger("e14b_total_energy_measured")
REPS = 3
VARIANTS = ("exact", "learned", "learned_noent")
BINS = [(0, 300, "<300"), (300, 1000, "300-1k"), (1000, 3000, "1k-3k"), (3000, 10**9, ">3k")]
CPU_W = {"low": 3.0, "mid": 5.0, "high": 7.0}
OUT = ROOT / "results" / "e14b_rows.csv"


def load_prompts():
    P = pd.read_csv(DATA / "prompts_public.csv", keep_default_na=False)
    P = P[(P.split == "test")][["id", "source", "context", "question"]]
    R = pd.read_csv(DATA_CACHE / "derived" / "redundant" / "prompts.csv", keep_default_na=False)
    return pd.concat([P, R[["id", "source", "context", "question"]]], ignore_index=True)


def boot(x, n=10000, seed=SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


@torch.inference_mode()
def main():
    set_seed()
    from e07_quality import INSTR
    from e10_energy import Meter, run_llm
    from e14_nli_ablation_energy import fit_noent
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rm, noent, _ = fit_noent()
    pols = {"exact": Policy(kind="exact"), "learned": Policy(kind="learned", risk=rm),
            "learned_noent": Policy(kind="learned_noent", noent=noent)}
    P = load_prompts()
    log.info("prompts: %s", P.source.value_counts().to_dict())
    meter = Meter()
    tok = AutoTokenizer.from_pretrained(QA_LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(QA_LLM_NAME, dtype=torch.bfloat16, device_map="cuda",
                                                 use_kernels=False).eval()
    for pol in pols.values():
        compress(P.iloc[0].context, P.iloc[0].question, pol, Gate())
    run_llm(model, tok("warm up " * 200, return_tensors="pt").input_ids.cuda())
    idle = meter.idle_watts()
    log.info("GPU %s idle %.2f W", meter.name, idle)
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    seen = set(done.prompt_id) if len(done) else set()
    llm_cache = {}

    def llm(text, src):
        key = (src, text)
        if key not in llm_cache:
            instr = INSTR.get(src, INSTR["longbench"])
            msg = [{"role": "user", "content": f"{instr}\n\n{text}\n\nAnswer:"}]
            ids = tok(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True),
                      return_tensors="pt").input_ids.cuda()
            ms = [meter.measure(lambda: run_llm(model, ids))[1:3] for _ in range(REPS)]
            e, t = np.median(np.array(ms), 0)
            llm_cache[key] = (int(ids.shape[1]), float(e), float(t))
        return llm_cache[key]

    rows = []
    for k, r in enumerate(P.itertuples()):
        if r.id in seen:
            continue
        if k % 25 == 0:
            log.info("prompt %d/%d", k, len(P))
        orig = r.context.rstrip() + "\n\n" + r.question
        n0, e0, t0 = llm(orig, r.source)
        rows.append({"prompt_id": r.id, "source": r.source, "variant": "none", "tok_in": None, "tok_out": None,
                     "semantic_removed": 0, "llm_tokens": n0, "E_llm_J": e0, "t_llm_s": t0, "E_eco_J": 0.0,
                     "t_eco_s": 0.0, "cpu_eco_s": 0.0})
        for name, pol in pols.items():
            ms, res = [], None
            for _ in range(REPS):
                res, e, t, c = meter.measure(lambda: compress(r.context, r.question, pol, Gate()))
                ms.append((e, t, c))
            e, t, c = np.median(np.array(ms), 0)
            n1, e1, t1 = (n0, e0, t0) if res.text.strip() == orig.strip() else llm(res.text, r.source)
            rows.append({"prompt_id": r.id, "source": r.source, "variant": name, "tok_in": res.tokens_in,
                         "tok_out": res.tokens_out, "semantic_removed": res.counts["semantic_removed"],
                         "llm_tokens": n1, "E_llm_J": e1, "t_llm_s": t1, "E_eco_J": float(e), "t_eco_s": float(t),
                         "cpu_eco_s": float(c)})
        if len(rows) >= 200:                                   # checkpoint
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(OUT, index=False)
            rows = []
    done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    done.to_csv(OUT, index=False)
    summarize(done, meter.name, idle)


def summarize(E, gpu, idle):
    E = E.copy()
    E["total_J"] = E.E_llm_J + E.E_eco_J
    base = E[E.variant == "none"].set_index("prompt_id")
    tin = E[E.variant == "learned"].set_index("prompt_id").tok_in
    out = {"gpu": gpu, "idle_W": idle, "reps": REPS, "answering_model": QA_LLM_NAME, "groups": {}}

    def group(name, ids):
        b0 = base.loc[ids, "total_J"]
        g = {"n": len(ids), "median_tokens": float(tin.loc[ids].median()), "mean_baseline_J": float(b0.mean())}
        for v in VARIANTS:
            gv = E[(E.variant == v) & E.prompt_id.isin(ids)].set_index("prompt_id").loc[ids]
            saved = b0 - gv.total_J                               # paired, per prompt
            cpu_wh = gv.cpu_eco_s * CPU_W["mid"] / 3600
            g[v] = {"token_reduction_pct": float(100 * (1 - gv.tok_out.sum() / gv.tok_in.sum())),
                    "mean_E_llm_J": float(gv.E_llm_J.mean()), "mean_E_eco_J": float(gv.E_eco_J.mean()),
                    "median_eco_ms": float(1000 * gv.t_eco_s.median()),
                    "net_saved_J": boot(saved), "net_saved_pct": 100 * float(saved.sum() / b0.sum()),
                    "net_saved_pct_incl_cpu_est": 100 * float((saved - cpu_wh * 3600).sum() / b0.sum()),
                    "share_of_prompts_saving": float((saved > 0).mean())}
        a = E[(E.variant == "learned") & E.prompt_id.isin(ids)].set_index("prompt_id").loc[ids].total_J
        b = E[(E.variant == "learned_noent") & E.prompt_id.isin(ids)].set_index("prompt_id").loc[ids].total_J
        g["noent_minus_learned_J"] = boot(b - a)               # negative = removing NLI saves energy
        g["noent_minus_learned_pct_of_baseline"] = 100 * float((b - a).sum() / b0.sum())
        out["groups"][name] = g
        log.info("%-14s n=%3d tok~%5.0f | net saved %%: exact %6.2f  NLI %6.2f  noNLI %6.2f | noNLI-NLI %+.2f J "
                 "[%+.2f, %+.2f] (%+.2f%% of baseline) | eco ms NLI %.0f noNLI %.0f", name, len(ids),
                 g["median_tokens"], g["exact"]["net_saved_pct"], g["learned"]["net_saved_pct"],
                 g["learned_noent"]["net_saved_pct"], *g["noent_minus_learned_J"],
                 g["noent_minus_learned_pct_of_baseline"], g["learned"]["median_eco_ms"],
                 g["learned_noent"]["median_eco_ms"])

    for src in ["squad2", "longbench", "msmarco", "multinews", "rag_overlap"]:
        ids = list(base[base.source == src].index)
        if ids:
            group(src, ids)
    for lo, hi, lab in BINS:
        ids = list(tin[(tin >= lo) & (tin < hi)].index)
        if ids:
            group("len " + lab, ids)
    group("all", list(base.index))
    save_json(out, "e14b_total_energy_measured.json")
    figure(out)


def figure(out):
    import matplotlib.pyplot as plt
    G = out["groups"]
    sets = [("squad2", "Short QA\n(SQuAD)"), ("longbench", "Long documents\n(LongBench)"),
            ("msmarco", "Search results\n(MS MARCO)"), ("multinews", "News clusters\n(Multi-News)"),
            ("rag_overlap", "Overlapping\nRAG chunks")]
    lens = [k for k in G if k.startswith("len ")]
    vars_ = [("exact", "Exact dedup only", "#9ecae1"), ("learned", "EcoPrompt (with NLI)", "#2a6f97"),
             ("learned_noent", "EcoPrompt without NLI", "#d0703c")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=200, gridspec_kw={"width_ratios": [5, 4]})
    for ax, keys, labels, title in ((axes[0], [s for s, _ in sets], [l for _, l in sets], "By workload"),
                                    (axes[1], lens, [k[4:] + " tokens" for k in lens], "By prompt length")):
        x = np.arange(len(keys))
        for i, (v, lab, col) in enumerate(vars_):
            m = np.array([G[k][v]["net_saved_J"][0] for k in keys])
            lo = np.array([G[k][v]["net_saved_J"][1] for k in keys])
            hi = np.array([G[k][v]["net_saved_J"][2] for k in keys])
            b0 = np.array([G[k]["mean_baseline_J"] for k in keys])
            pct, plo, phi = 100 * m / b0, 100 * lo / b0, 100 * hi / b0
            xs = x + (i - 1) * 0.27
            ax.bar(xs, pct, 0.25, color=col, label=lab)
            ax.errorbar(xs, pct, yerr=[pct - plo, phi - pct], fmt="none", ecolor="#333", lw=0.8, capsize=2)
        ax.axhline(0, color="#333", lw=0.8)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Net measured energy saved (%)\nEcoPrompt + answering model, GPU counter", fontsize=9)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("MEASURED total GPU energy vs no compression (Qwen2.5-3B answering, laptop RTX 4060); "
                 "whiskers = paired bootstrap 95% CI", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig_total_energy_measured.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--summarize":
        summarize(pd.read_csv(OUT), "saved", float("nan"))
    else:
        main()
