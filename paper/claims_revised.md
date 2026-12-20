# Revised claims for the EcoPrompt paper

Each original claim is paired with the evidence and with wording that the data supports. **Status:**
✅ supported · ⚠️ supported only in a narrower form · ❌ not supported (remove or reverse) · ⏳ pending (human
labels or the Claude API run).

| # | Original claim | Evidence | Status | Revised wording |
|---|---|---|---|---|
| 1 | Deletions are safe with ≥ 99% probability | E04: λ abstains at p0 = 0.99; the pre-declared p0 = 0.975 tier selected λ = 0.105. Test: 98.8% safe, one-sided 95% LB 97.7% (m = 572, model-labeled). E11 human labels: 150/151 safe = 99.3%, LB 96.9%, p = 0.004 vs 95%. The one "unsafe" pair is the same sentence differing only in capitalization; counting it as safe gives 151/151, LB 98.0%. | ⚠️ | "On held-out data, at least 95% of deletions are safe at 95% confidence (observed 98.8%, n = 572; human-labeled 99.3%, n = 151, lower bound 96.9%; the single pair judged unsafe differed only in capitalization); the 99% target was not certifiable." |
| 2 | The verification stack makes cosine deletion safe | Cosine-only (τ = 0.90, no vetoes): 57.8% precise. Full stack: 98.8%. | ✅ | Keep. This is the main contribution. |
| 3 | The learned risk model beats fixed thresholds | A calib-tuned fixed rule (cos ≥ 0.82, entailment ≥ 0.94, vetoes) has the same precision (0.987 vs 0.988). The two independently chosen rules agree on 97.1% of 1,773 held-out decisions (540 shared deletions, Jaccard 0.91). AUC 0.943, ECE 0.067. | ❌ as worded · ✅ reframed | "The learned logistic model and an independently tuned fixed threshold converge on nearly the same deletions (97.1% decision agreement) with equal precision, so each validates the other; the logistic model additionally gives calibrated risk probabilities and a principled threshold selection." |
| 4 | 30% input-token reduction | E06 natural: 0.45%. E09: RAG overlap 29.5%, MS MARCO 6.3%, Multi-News 0.9%. | ❌ in general · ⚠️ RAG | "Token reduction tracks the input's verifiable redundancy: ≈ 0.5% on clean benchmark prompts, 6% on web search results, 30% on overlapping RAG chunks (mostly exact duplicates)." |
| 5 | 20% cost reduction | E12 (Claude Opus 5.5, Claude-counted tokens): RAG overlap 27.6% cheaper; MS MARCO 3.3%; Multi-News and LongBench 0.6%. | ❌ in general · ✅ RAG | "API cost falls in proportion to verified redundancy: 28% on overlapping retrieval chunks, 3% on web search results, under 1% on clean documents." |
| 6 | Quality is preserved | E12 (Claude Opus 5.5): CI includes 100% on 6 of 7 sets (LongBench natural: significant gain, 103.0%). RAG overlap: 93.4% [83.9, 99.2], equal to exact-only removal; no information lost, but fewer repeated copies hurt one multi-hop question. Local proxies (E07/E09b) agree everywhere except RAG overlap. | ✅ · ⚠️ RAG | "With Claude Opus 5.5, answer quality is statistically indistinguishable from the original prompt on clean, injected-redundancy, search-result and multi-document inputs (retention 99.7–103.0%); on heavily overlapping retrieval chunks it fell 6.6% (CI 83.9–99.2%), as much as exact deduplication alone." |
| 7 | PCA speeds matching past ~143 sentences | The unit-cost crossover is 143. Measured crossovers: ~1,250 (CPU, one thread), ~2,375 (GPU), none (CPU, all threads). Matching is ~6% of pipeline time. | ❌ as worded | "PCA reduces matching cost only for very large inputs (≥ 1,000–2,400 eligible sentences on our hardware); below that, full matching is faster. The runtime gate must be measured per device." |
| 8 | EcoPrompt reduces datacenter energy | E10 measured: RAG overlap 11% net saved; MS MARCO / Multi-News ~10% *more* energy (3B answering model, same GPU). E14b (533 prompts): 300–3,000-token prompts 4–10% *more*; short prompts ±0.1%. E14b's long-prompt savings (RAG +61%, overall 16.9%) are inflated: originals over 5,000 tokens ran ~3× slower per token than in E10. On the 482 prompts under 5,000 tokens: exact +1.9%, EcoPrompt −9.3%. Exact dedup never costs energy. | ⚠️ | "EcoPrompt reduces measured inference energy on long, redundant inputs (11% net on overlapping retrieval chunks); on ordinary prompts its own compute outweighs the saving, so the semantic stage is enabled only for RAG context built from overlapping chunks, and exact deduplication runs on every prompt. Most of the energy benefit comes from exact deduplication; the verified semantic stage contributes safety-checked token (cost) savings." |
| 9 | The NLI model is needed | E14: without NLI, held-out unsafe deletions rise 7 → 46 (precision 98.8% → 93.3%, fails ≥ 95%). E14b: removing NLI saves 4.5 J per prompt [2.7, 6.5], about 2% of total energy (compressed-vs-compressed, unaffected by the E14b slowdown). | ✅ | "The entailment check is what makes deletions safe; removing it saves only about 2% of measured energy while raising unsafe deletions more than sixfold." |

## Suggested abstract

> Prompt compressors that delete tokens can silently drop facts. We present EcoPrompt, which removes a whole
> sentence only when a kept sentence is a near-duplicate, passes rule-based vetoes for numbers, negation,
> entities and constraints, entails it, and a calibrated logistic model puts its risk below a threshold
> selected with an exact binomial test. On held-out data, 98.8% of deletions are safe (one-sided 95% lower bound
> 97.7%; human-labeled 99.3%, lower bound 96.9%, with the one
> pair judged unsafe differing only in capitalization), against 58% for cosine-only deletion. With Claude Opus 5.5, answer quality is
> retained on six of seven test sets (99.7–103.0%, every CI including 100%); on heavily overlapping retrieval chunks it
> fell 6.6%, the same as exact deduplication alone. Savings depend on how redundant the input is: ≈0.5% of tokens on clean benchmark prompts, 6% on
> web search results and 30% on overlapping retrieval chunks. EcoPrompt's own compute costs energy, so it saves
> energy only above a measured break-even (13% token reduction when the answering model is a 3B model on the same
> GPU, lower for larger models); measured net energy saving is 11% on overlapping retrieval chunks, and we recommend
> gating the semantic stage on retrieval-style inputs. An optional PCA branch helps only beyond ~1,000–2,400 sentences on commodity hardware.

## Energy

Measured on a laptop RTX 4060 with Qwen2.5-3B (NVML counter, E10): break-even 13% token reduction; net +11% saved
on RAG overlap, about 10% *more* energy on MS MARCO and Multi-News. Datacenter figures (E13) are a scenario
anchored to Google's 0.24 Wh per median Gemini prompt (arXiv:2508.15734), not a measurement: RAG overlap 13.1%
saved (5.7–20.4%), MS MARCO 1.4% (−0.1 to 3.0%), ordinary prompts 1.5% more. Details: RESULTS.md §13.
