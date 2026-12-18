# EcoPrompt lab notebook

A dated record of what was run, what was found and what changed, so every number in the paper can be traced
to a script and a log. All runs use the conda env `EcoPrompt` (Python 3.12, torch 2.11 + CUDA 12.8) on a laptop
RTX 4060 (8 GB). Logs: `logs/<script>.log` (git-ignored). Results: `results/*.json`. Figures: `figures/`.

## 2026-12-17 to 18: first full run (E00–E08)

Detail is in [RESULTS.md](../RESULTS.md) §1–10.

- Data: 228 private Claude Code prompts (redacted, never committed) + LongBench + SQuAD 2.0, split by source
  group (train / calib / test).
- E04: risk model fit with PyTorch L-BFGS; τ = 0.51 (p0 = 0.99), λ = 0.105 (the pre-declared fallback p0 = 0.975,
  because 0.99 abstained).
- Test deletions were 98.8% safe (one-sided 95% lower bound 97.7%, m = 572).
- E05: PCA crossover is ~1,250 sentences (CPU, one thread) or ~2,375 (GPU), not 143. The gate never fires.
- E06: natural token reduction is 0.45%; with injected redundancy, 3.70%.
- E07 (local Qwen): quality retained.

## 2026-12-18: follow-up round (E09–E13, human labelling, plugin)

**Why:** the first run left five open items: human labels, revised claims, quality on the real Claude API, a
test set with natural redundancy, and an energy measurement.

| Time | Step | Outcome |
|---|---|---|
| 14:20 | `tools/label_tool.py build` | Blind labelling page with 1,303 items in 4 priority sections (A: 570 test deletions → the headline). Saved to `data/private/labeling/label.html`, never committed. Public demo: `docs/showcase/label_demo.html`. |
| 14:21 | Screenshot of the label tool | Found a bug: all buttons showed as selected on load (`classList.toggle` with `undefined`). Fixed and re-shot. |
| 14:21–14:26 | **E09** high-redundancy set | 340 held-out prompts with *natural* redundancy, nothing injected. MS MARCO 6.3%, Multi-News 0.9%, RAG-overlap 29.5% token reduction. Most of it comes from the **exact** stage; the verified semantic stage adds +1.6 pts on MS MARCO. |
| 14:26 | E12 dry run | 2,677 unique prompts, ~5.2 M input tokens, est. **$14** on Claude Opus 5.5 via Message Batches. Waiting for an API credential. |
| 14:27 | **E10** energy (NVML) | Running. Idle GPU 6.15 W. |
| 14:28 | Showcase | Before/after renders for 3 public prompts and a CLI demo screenshot (`docs/showcase/img/`). |
| 14:29 | Plugin | `ecoprompt-plugin/` + `.claude-plugin/marketplace.json`; MCP server round trip passed (3 tools; compress_file 1,158 → 851 tokens). |

### Observations worth keeping

- Paraphrased news (Multi-News) rarely passes the checks. Outlets reword with different numbers, quotes and
  entities, so the vetoes block those deletions, as designed. The redundancy is real but not *verifiably* deletable
  at the sentence level.
- The two showcase deletions in `example_msmarco` are figures restated with the countries' order swapped ("Canada X,
  US Y" vs "US Y, Canada X"). Entailment accepts them and the vetoes see the same numbers, so they are correctly
  deleted.
- RAG chunk overlap is where the 30% target is reached. That is the exact-deduplication stage at work, which any
  pipeline could adopt.
