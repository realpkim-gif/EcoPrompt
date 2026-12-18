"""E13 - Energy figures: measured (E10) and a clearly-labelled datacenter SCENARIO projection.

MEASURED (E10, NVML GPU counter, laptop RTX 4060, Qwen2.5-3B): energy of answering original vs EcoPrompt-compressed
prompts, plus EcoPrompt's own GPU energy.

PROJECTED (scenario, not a measurement). Per-prompt energy of a large served model, full serving stack:
  E_prompt = 0.24 Wh   (median Gemini Apps text prompt, Google, arXiv:2508.15734, May-2025 data; includes idle
                        machines and datacenter overhead)
  alpha    = share of E_prompt that scales with INPUT tokens (prefill). Unknown publicly -> band 0.25 / 0.50 / 0.75.
  s        = EcoPrompt input-token reduction for the workload (measured: E06 natural, E09 sets; Claude tokenizer
             from E12 when available, else tiktoken)
  o        = EcoPrompt overhead per prompt in Wh = MEASURED laptop-GPU energy of compress() (an over-estimate for
             datacenter accelerators, so this is conservative)
  net saving per prompt = alpha * s * E_prompt - o
Scaled to 1 billion prompts/day.  Context: IEA (Energy and AI, 2025) puts all datacenters at ~415 TWh in 2024.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt.config import FIGURES, RESULTS  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json  # noqa: E402

log = get_logger("e13_energy_projection")
E_PROMPT_WH = 0.24
ALPHAS = (0.25, 0.50, 0.75)
PROMPTS_PER_DAY = 1e9
C_BASE, C_ECO, C_LLM = "#8a8f98", "#2a9d6b", "#d1495b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def reductions():
    """Workload -> token reduction (fraction). Prefers Claude-tokenizer numbers from E12."""
    red, src = {}, "tiktoken cl100k_base"
    e12 = RESULTS / "e12_claude_quality.json"
    if e12.exists():
        src = "Claude tokenizer (usage.input_tokens)"
        for r in json.loads(e12.read_text())["rows"]:
            if r["method"] == "learned":
                red[(r["set"], r["source"], r["version"])] = r["claude_input_reduction_pct"] / 100
    e06 = pd.DataFrame(json.loads((RESULTS / "e06_e2e_summary.json").read_text())["aggregate"])
    e09 = pd.DataFrame(json.loads((RESULTS / "e09_redundant_summary.json").read_text())["aggregate"])
    out, exact = {}, {}
    gx = e06[(e06.split == "test") & (e06.version == "natural") & (e06.method == "exact")].iloc[0]
    exact["Benchmark prompts\n(SQuAD/LongBench/code)"] = gx.token_reduction_pct / 100
    for s_, lab in (("multinews", "Multi-source news\n(Multi-News)"), ("msmarco", "Web search results\n(MS MARCO)"),
                    ("rag_overlap", "Overlapping RAG chunks\n(LongBench)")):
        exact[lab] = e09[(e09.source == s_) & (e09.method == "exact")].iloc[0].token_reduction_pct / 100
    g = e06[(e06.split == "test") & (e06.version == "natural") & (e06.method == "learned")].iloc[0]
    out["Benchmark prompts\n(SQuAD/LongBench/code)"] = g.token_reduction_pct / 100
    for s, lab in (("multinews", "Multi-source news\n(Multi-News)"), ("msmarco", "Web search results\n(MS MARCO)"),
                   ("rag_overlap", "Overlapping RAG chunks\n(LongBench)")):
        row = e09[(e09.source == s) & (e09.method == "learned")].iloc[0]
        out[lab] = red.get(("e09", s, "natural"), row.token_reduction_pct / 100)
    return out, src, exact


def main():
    E = pd.read_csv(RESULTS / "e10_energy_rows.csv")
    S = json.loads((RESULTS / "e10_energy.json").read_text())
    names = {"msmarco": "Web search\n(MS MARCO)", "multinews": "Multi-news", "rag_overlap": "RAG overlap"}

    # --- Fig 1: measured GPU energy per prompt (mean), original vs EcoPrompt (LLM + overhead) ---
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    src = list(names)
    x = np.arange(len(src))
    g = E[E.random_sample].groupby("source")[["E_llm_orig_J", "E_llm_comp_J", "E_eco_J"]].mean().loc[src]
    ax.bar(x - 0.2, g.E_llm_orig_J, 0.38, color=C_BASE, label="Without EcoPrompt (LLM answers original)")
    ax.bar(x + 0.2, g.E_llm_comp_J, 0.38, color=C_ECO, label="With EcoPrompt: LLM on compressed prompt")
    ax.bar(x + 0.2, g.E_eco_J, 0.38, bottom=g.E_llm_comp_J, color=C_LLM, label="  + EcoPrompt's own compute")
    for i, s in enumerate(src):
        net = 100 * (1 - (g.E_llm_comp_J[s] + g.E_eco_J[s]) / g.E_llm_orig_J[s])
        ax.text(x[i] + 0.2, g.E_llm_comp_J[s] + g.E_eco_J[s],
                f"{net:.1f}% saved" if net >= 0 else f"{-net:.1f}% more", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [names[s] for s in src])
    ax.set_ylabel("GPU energy per prompt (J)")
    ax.set_title(f"Measured GPU energy per prompt (mean of 40 random prompts per source)\n"
                 f"{S['gpu'].replace('NVIDIA GeForce ', '')}, Qwen2.5-3B, NVML counter, median of {S['reps']} runs", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_energy_measured.png", dpi=180)
    plt.close(fig)

    # --- Fig 2: energy vs input tokens, overhead and break-even ---
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for s, gg in E.groupby("source"):
        ax.scatter(gg.qwen_tokens_orig, gg.E_llm_orig_J, s=10, alpha=0.6, label=f"LLM, {names[s].split(chr(10))[0]}")
    ax.scatter(E.qwen_tokens_orig, E.E_eco_J, s=10, marker="x", color=C_LLM, label="EcoPrompt compress()")
    n = np.linspace(0, E.qwen_tokens_orig.max(), 100)
    ax.plot(n, np.polyval(S["llm_fit_quadratic"][::-1], n), color="k", lw=1)
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("GPU energy (J)")
    ax.set_title(f"Break-even (marginal per-token energy): EcoPrompt must remove > "
                 f"{S['breakeven_reduction_pct']:.1f}% of tokens\nwhen the answering model is 3B on the same GPU", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_energy_breakeven.png", dpi=180)
    plt.close(fig)

    # --- Fig 3: datacenter scenario ---
    red, red_src, exact = reductions()
    o_wh = float(E.E_eco_J.median()) / 3600      # measured overhead per prompt (laptop GPU, conservative)
    labs = list(red)
    base = PROMPTS_PER_DAY * E_PROMPT_WH / 1e6   # MWh/day
    rows = []
    for lab in labs:
        nets = [PROMPTS_PER_DAY * (a * red[lab] * E_PROMPT_WH - o_wh) / 1e6 for a in ALPHAS]
        rows.append({"workload": lab.replace("\n", " "), "token_reduction_pct": 100 * red[lab],
                     "baseline_MWh_day": base, "net_saved_MWh_day": nets, "net_saved_pct": [100 * v / base for v in nets],
                     "with_ecoprompt_MWh_day": [base - v for v in nets],
                     "net_saved_GWh_year_mid": nets[1] * 365 / 1e3})
    for r, lab in zip(rows, labs):
        r["exact_only_net_saved_pct"] = [100 * a * exact[lab] for a in ALPHAS]   # exact dedup: ~0 compute
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    x = np.arange(len(labs))
    w = 0.27
    full_mid = [base - r["net_saved_MWh_day"][1] for r in rows]
    full_err = [[r["net_saved_MWh_day"][1] - r["net_saved_MWh_day"][0] for r in rows],
                [r["net_saved_MWh_day"][2] - r["net_saved_MWh_day"][1] for r in rows]]
    ex_mid = [base * (1 - r["exact_only_net_saved_pct"][1] / 100) for r in rows]
    ex_err = [[base * (r["exact_only_net_saved_pct"][1] - r["exact_only_net_saved_pct"][0]) / 100 for r in rows],
              [base * (r["exact_only_net_saved_pct"][2] - r["exact_only_net_saved_pct"][1]) / 100 for r in rows]]
    ax.bar(x - w, [base] * len(labs), w, color=C_BASE, label="Without EcoPrompt")
    ax.bar(x, ex_mid, w, color="#8fd3b0", label="Exact-duplicate removal only (~0 extra compute)",
           yerr=ex_err, capsize=3, ecolor="#333")
    ax.bar(x + w, full_mid, w, color=C_ECO, label="Full EcoPrompt (net of its own compute)",
           yerr=full_err, capsize=3, ecolor="#333")
    def tag(v):
        return f"{v:.1f}% saved" if v >= 0 else f"{-v:.1f}% more"
    for i, r in enumerate(rows):
        ax.text(x[i], ex_mid[i] + ex_err[1][i] + 4, tag(r["exact_only_net_saved_pct"][1]).replace(" ", "\n"),
                ha="center", fontsize=7, va="bottom")
        ax.text(x[i] + w, full_mid[i] + full_err[1][i] + 4, tag(r["net_saved_pct"][1]).replace(" ", "\n"),
                ha="center", fontsize=7, va="bottom")
    ax.set_ylim(0, base * 1.2)
    ax.set_xticks(x, labs, fontsize=8.5)
    ax.set_ylabel("Electricity per day (MWh)\nfor 1 billion prompts")
    ax.set_title("SCENARIO, not a measurement: 0.24 Wh/prompt (Google 2025); bars = 50% of energy input-driven,\n"
                 "whiskers = 25%-75%; EcoPrompt overhead = measured laptop-GPU energy (conservative)", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_energy_datacenter_scenario.png", dpi=180)
    plt.close(fig)

    # --- Fig 4: net saving vs redundancy ---
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    s = np.linspace(0, 0.35, 100)
    for a, ls in zip(ALPHAS, (":", "-", "--")):
        ax.plot(100 * s, 100 * (a * s * E_PROMPT_WH - o_wh) / E_PROMPT_WH, ls, color=C_ECO, label=f"input share {a:.0%}")
    for i, (lab, v) in enumerate(red.items()):
        ax.axvline(100 * v, color="#bbb", lw=0.8)
        ax.text(100 * v + (0.9 if i % 2 else -0.2), 25, lab.split("\n")[0], rotation=90, fontsize=7, va="top", ha="right")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Token reduction achieved by EcoPrompt (%)")
    ax.set_ylabel("Net datacenter energy saved (%)")
    ax.set_title("Net saving = input share x reduction - EcoPrompt overhead (scenario)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_energy_net_vs_redundancy.png", dpi=180)
    plt.close(fig)

    # energy constant for the plugin's estimates: measured, conservative per-token value (3B model, laptop GPU)
    wh_per_1k = 1000 * S["llm_fit_linear_J_per_token"] / 3600
    asset = {"wh_per_1k_input_tokens": wh_per_1k,
             "source": (f"measured lower bound: Qwen2.5-3B on {S['gpu']} (E10, NVML), "
                        f"{S['llm_fit_linear_J_per_token']:.3f} J per input token; larger models use more")}
    (Path(__file__).resolve().parent.parent / "ecoprompt" / "assets" / "energy.json").write_text(json.dumps(asset, indent=2))
    save_json({"assumptions": {"E_prompt_Wh": E_PROMPT_WH, "alphas": ALPHAS, "prompts_per_day": PROMPTS_PER_DAY,
                               "ecoprompt_overhead_Wh_per_prompt_measured": o_wh, "token_reduction_source": red_src},
               "scenarios": rows, "plugin_energy_asset": asset}, "e13_energy_projection.json")
    for r in rows:
        log.info("%-40s red %.2f%% net saved %s%%", r["workload"], r["token_reduction_pct"],
                 [round(v, 2) for v in r["net_saved_pct"]])


if __name__ == "__main__":
    main()
