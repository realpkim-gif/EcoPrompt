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

| 14:41 | Package install test | `uvx --from "ecoprompt[mcp] @ file://…" ecoprompt compress` in a clean environment: installs and runs (41 s). `claude plugin validate` passes for the plugin and the marketplace. |
| 15:58 | **E10** done | 250 prompts × 3 repetitions. **Bug found:** pandas 3 `groupby().apply` dropped the `source` column for the 120 randomly sampled prompts. The measurements were unaffected; the source was restored from the prompt id, the sampling code fixed (`groupby().sample`), and the summary recomputed (`e10_energy.py --summarize`). |
| 16:01 | **E13** figures | Energy is saved only on RAG overlap (11% measured, 13% scenario). On ordinary prompts EcoPrompt costs energy (~10% measured with a 3B answering model, ~1.5% scenario). **Exact-dedup alone beats full EcoPrompt on energy in every workload.** |
| 16:01 | E09b local quality | Started (1,146 unique texts). |
| 17:12 | E09b interrupted | The process died at 750/1,146 when the Claude session that launched it ended. Answers are cached every 50 prompts, so 751 were kept. |
| 17:55 | E09b resumed | Resumed from the cache and finished at 18:28. EcoPrompt quality retention: 105.1% MS MARCO, 100.0% Multi-News, 103.2% RAG overlap. No drop on any source (RESULTS §12). |
| 21:40 | **E12** submitted | Claude Opus 5.5, effort low, 2,677 requests in one Message Batch. A one-request test first confirmed the settings. The first API key was replaced after it had been pasted into chat. |
| 21:44 | **E12** done | Finished in 4 minutes: 2,677 end_turn, 0 refusals, 8.26M input tokens, about $19.30 (estimate was $14; Claude's tokenizer counts about 60% more tokens than tiktoken). Quality holds on 6/7 sets. RAG overlap drops to 93.4% [83.9, 99.2], equal to exact-only removal. Inspection: the answer text survived; one multi-hop question flipped to "unanswerable" (RESULTS §14). |
| 21:45 | E13 rerun | Energy scenario now uses Claude-counted reductions; numbers moved by ≤0.2 points. |
| Dec 18 | **E11** human labels | One annotator, 154 section-A items: 150 safe, 1 unsafe, 3 unsure. Precision 99.3%, one-sided 95% LB 96.9% (RESULTS §15). |
| Dec 18 | E04 convergent validation | Learned rule vs calib-tuned fixed rule: 97.1% decision agreement, equal precision (RESULTS §4). |
| Dec 18 22:20 | **E14** no-NLI ablation (safety) | Refit the logistic model on cosine + length only, same procedure. Qualifies only at p0 = 0.90; test unsafe deletions 7 → 46, precision 93.3%. Fails ≥ 95%. |
| Dec 18 22:35 | E14 EcoPrompt's own energy | 340 high-redundancy prompts × 3 variants × 3 reps. Without NLI: 20–33% faster, 20–30% less GPU energy for EcoPrompt itself. |
| Dec 18 22:45 | **E14b** started | Fully measured total energy (EcoPrompt + Qwen2.5-3B answering) on 533 held-out prompts, short (SQuAD) to long (RAG). |
| Dec 18 23:31 | **E15** runtime breakdown | Embeddings 66.5%, NLI 25.4%, cosine 6.8%, cleanup 1.1%, logistic regression 0.16% (0.04 ms per call). Without cosine pre-selection NLI would need ~13,000 calls per prompt instead of ~7. |
| Dec 19 01:05 | **E14b** done | Removing NLI saves 4.5 J per prompt [2.7, 6.5] = 1.4% of total. EcoPrompt overall +16.9% saved, without NLI +18.3%, **exact dedup alone +26.0%**. 300–3,000-token prompts cost 4–10% more with either EcoPrompt variant. Verdict: keep NLI (safety); the energy option is exact dedup. Idle GPU draw was 64 W during this run (noted as a caveat). |

### Observations worth keeping

- Paraphrased news (Multi-News) rarely passes the checks. Outlets reword with different numbers, quotes and
  entities, so the vetoes block those deletions, as designed. The redundancy is real but not *verifiably* deletable
  at the sentence level.
- The two showcase deletions in `example_msmarco` are figures restated with the countries' order swapped ("Canada X,
  US Y" vs "US Y, Canada X"). Entailment accepts them and the vetoes see the same numbers, so they are correctly
  deleted.
- Energy has a large fixed per-call cost: about 92 J for a 3B model generating 32 tokens on this GPU, against
  0.044 J per input token. So token reduction overstates energy reduction for short prompts: 4.6% fewer tokens
  gave 0.6% less energy on MS MARCO.
- RAG chunk overlap is where the 30% target is reached. That is the exact-deduplication stage at work, which any
  pipeline could adopt.
