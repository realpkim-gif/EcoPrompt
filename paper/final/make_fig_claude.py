"""Figure: Claude Opus 5.5 answer-quality retention (EcoPrompt vs LLMLingua-2 @0.7), from results/e12_claude_quality.json."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
rows = json.loads((ROOT / "results" / "e12_claude_quality.json").read_text())["rows"]
sets = [("e06", "squad2", "natural", "SQuAD 2.0"), ("e06", "squad2", "redundant", "SQuAD 2.0 + redundancy"),
        ("e06", "longbench", "natural", "LongBench"), ("e06", "longbench", "redundant", "LongBench + redundancy"),
        ("e09", "msmarco", "natural", "MS MARCO search results"), ("e09", "multinews", "natural", "Multi-News"),
        ("e09", "rag_overlap", "natural", "Overlapping RAG chunks")]
get = lambda s, src, v, m: next(r for r in rows if (r["set"], r["source"], r["version"], r["method"]) == (s, src, v, m))
fig, ax = plt.subplots(figsize=(7.0, 3.3), dpi=200)
for k, (s, src, v, lab) in enumerate(sets):
    for dy, m, col, name in [(-0.15, "learned", "#2a6f97", "EcoPrompt"), (0.15, "llmlingua2@0.7", "#d0703c", "LLMLingua-2 @0.7")]:
        r = get(s, src, v, m); lo, hi = r["retention_ci95"]
        y = k + dy
        ax.plot([lo, hi], [y, y], color=col, lw=1.6)
        ax.plot(r["retention_pct"], y, "o", color=col, ms=4.5, label=name if k == 0 else None)
ax.axvline(100, color="#555", lw=0.8, ls="--")
ax.axvline(95, color="#999", lw=0.8, ls=":")
ax.set_yticks(range(len(sets)), [x[3] for x in sets], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Answer-quality retention with Claude Opus 5.5 (%), paired bootstrap 95% CI", fontsize=8)
ax.tick_params(axis="x", labelsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(ROOT / "paper" / "final" / "fig" / "fig_claude_retention.pdf")
print("ok")
