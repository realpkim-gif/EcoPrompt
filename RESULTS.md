# EcoPrompt — experimental results (E00–E15)

All numbers below come from the scripts in `experiments/`. They are regenerated into
[results/tables.md](results/tables.md) and [figures/](figures/), and each one is backed by a JSON file in
[results/](results/) and a log in [logs/](logs/). Hardware: RTX 4060 Laptop (8 GB), i9-14900HX, 32 GB RAM,
PyTorch 2.11 + CUDA 12.8. Seed 42 throughout.

> **Label provenance (read first).** Pair labels are either (a) *by construction* for synthetic variants or
> (b) assigned by **Claude** for natural sentence pairs and for the natural deletions the pipelines made.
> Training and calibration labels were not human-reviewed, but **the final held-out deletions were**: one
> annotator labeled 154 EcoPrompt test deletions blind (Section 15: 99.3% safe). Every row carries
> `label_source`, and a label audit (Section 2) estimates how noisy the LLM-generated variants are.

## 1. Data

| Source | Prompts (train / calib / test) | Notes |
|---|---|---|
| LongBench (qasper, multifieldqa_en, hotpotqa, 2wikimqa, musique, narrativeqa) | 193 / 71 / 96 | 60 per subset, contexts middle-truncated to 4,000 cl100k tokens at sentence boundaries |
| SQuAD 2.0 dev | 233 / 70 / 97 | one question per paragraph, split by article |
| Claude Code history (owner's own prompts) | 111 / 66 / 51 | 573 raw → 345 excluded by a privacy screen → 228 kept; text stays in git-ignored `data/private/` |

Splits are source-disjoint: by article title, LongBench item, or session, using a SHA-1 hash of the group.
Nothing tuned on test.

**Pairs.**
- 4,754 synthetic (reference, variant) pairs. Rule edits: number, negation, entity, constraint, filler,
  surface. Qwen2.5-3B rewrites: paraphrase, compress, add-detail.
- 430 natural pairs (nearest retained sentence, cosine ≥ 0.5), stratified by cosine bin and veto outcome,
  each labeled by Claude. Only **46/430 (10.7%)** of natural high-cosine neighbours were truly redundant.
  Most are list entries, narrative beats, or near-duplicates with a different name, number, or date.
- Calib/test variant counts were raised before any test evaluation (paper §3.4 "expand if needed")
  because the zero-failure test needs ≥ 299 safe deletions per split.
- Final: train 2,016 (920 safe), calib 1,395 (679 safe), test 1,773 (831 safe).

## 2. Label audit of LLM-generated variants (e03b)

150 random public-text pairs were re-read, and each construction label was checked.

| Variant | Construction label | Correct | Agreement [95% CI] |
|---|---|---|---|
| add_detail | unsafe | 50/50 | 1.000 [0.929, 1.000] |
| paraphrase | safe | 54/60 | 0.900 [0.795, 0.962] |
| compress | safe | 35/40 | 0.875 [0.732, 0.958] |

About 10–12% of LLM "safe" rewrites drift in meaning. Examples: "Members" → "Citizens", "by" → "with",
"most" → "all", "had been intended to promote" → "promoted". Because test labels come from the same
process, **precision measured on synthetic pairs is optimistic** by up to that amount for those
variant types. The rule-based variants are exact edits and need no audit.

## 3. Hard vetoes (train-only design iteration)

The original vetoes (v1) rejected **36%** of *safe* training pairs. Error analysis on the **train split only**
led to v2, which is kept in `vetoes.py` next to v1 for the ablation:
- units count only when attached to a number;
- sentence-initial discourse words are not entities;
- constraint markers are directional (veto only when the candidate *adds* a constraint) and modal synonyms
  are merged;
- "non-" negation is recognised.

| Rule set | Safe pairs passing (train) | Unsafe pairs passing (train) | Test recall of learned rule (same precision) |
|---|---|---|---|
| v1 | 63.8% | 19.7% | 0.552 (P = 0.987) |
| v2 | 82.4% | 21.2% | **0.680** (P = 0.988) |

v2 still rejects 17.8% of safe calibration pairs: constraint 41, entity 35, negation 17, identifier 7, mixed others.

## 4. Logistic deletion-risk model and calibration (e04)

**Fit.** PyTorch, full-batch L-BFGS, BCE, small L2, 989 rule-eligible training pairs (230 unsafe):

  p = σ(−2.091·s − 4.060·e − 0.292·ℓ_z + 3.383)

scikit-learn recovers the same weights to 3 decimals. Higher cosine *s* and higher entailment *e* both lower
risk; longer candidates are slightly safer.

**Probability quality** (held-out eligible test pairs, n = 791): Brier 0.043 (base rate 0.100), ECE 0.067,
AUC 0.943. Reliability plot: `figures/fig_reliability.png`.

**Threshold selection (exact binomial, α = 0.05).** The paper's primary rule was run first. A
pre-declared fallback ladder was used only where it abstained, and every tier is logged.
- **Screening τ.** The strict rule (screening *and* vetoes reach 99% recall of safe pairs) abstains at every
  target, because vetoes alone reject 17.8% of safe pairs and τ cannot fix that. The cosine-only recall rule
  gives **τ = 0.51** at p0 = 0.99.
- **Risk λ.** At p0 = 0.99 no λ qualifies: with 558 safe of 640 calibration candidates, the deletions at
  any λ include too many failures. At the next tier, p0 = 0.975, **λ = 0.105** (calib m = 462, a = 457,
  precision 0.989, b = 0.026).

**Held-out pair-level decisions (test).** Full table in `results/tables.md`.

| Rule | Precision | Recall | Deletions m | Safe a | 95% lower bound | ≥99% claim | ≥95% claim |
|---|---|---|---|---|---|---|---|
| **EcoPrompt learned (τ=0.51, vetoes v2, λ=0.105)** | **0.988** | 0.680 | 572 | 565 | 0.977 | no | **yes** |
| cosine ≥ 0.90 + vetoes | 0.943 | 0.682 | 601 | 567 | 0.925 | no | no |
| cosine ≥ 0.90, no vetoes | 0.578 | 0.791 | 1137 | 657 | 0.553 | no | no |
| fixed cos ≥ 0.82 & ent ≥ 0.94 + vetoes (tuned on calib) | 0.987 | 0.664 | 559 | 552 | 0.977 | no | yes |
| fixed cos ≥ 0.80 & ent ≥ 0.50 + vetoes | 0.980 | 0.765 | 649 | 636 | 0.968 | no | yes |
| entailment ≥ 0.90 + vetoes | 0.984 | 0.736 | 622 | 612 | 0.973 | no | yes |
| learned, no vetoes (ablation) | 0.935 | 0.776 | 690 | 645 | 0.917 | no | no |

Honest reading:
1. **Verification is what makes deletion safe.** Cosine alone at 0.90 deletes 42% wrongly. Vetoes plus an
   entailment check raise precision to about 0.98–0.99.
2. **The learned score is not clearly better than a well-chosen fixed entailment threshold.** Feature
   ablations show entailment alone has AUC 0.946, against 0.943 for all three features. What the learned
   rule adds is a calibrated probability and a principled threshold-selection procedure, not extra
   ranking power.
   **Convergent validation.** The two rules were chosen independently: logistic regression fitted on training
   pairs, and fixed cosine/entailment cutoffs tuned on calibration pairs with the binomial test. They make the
   same keep/delete decision on **97.1% of 1,773 held-out pairs** and share 540 deletions (94% of the learned
   rule's 572; Jaccard 0.91). Each deletes exactly one unsafe pair the other keeps. Two independent methods landing
   on nearly the same decision boundary with the same precision (0.988 vs 0.987) is evidence the boundary is not
   an artifact of either method: the learned model validates the fixed thresholds, and vice versa.
3. **No method supports a 99% safety claim** on this data. That would need ≥ 299 deletions with zero
   failures. EcoPrompt's held-out precision is 98.8% with a 95% lower bound of 97.7%, so the supportable
   claim is **≥ 95% (and ≥ 97.5% at the calibration target)**.
4. One-decision-per-prompt confirmatory draws (20 seeds) yield a median m = 145 deletions. That is below 299, so
   no draw can support 99%, as the paper's sample-size analysis predicts.
5. On the 86 *natural* test pairs only, the rule deleted 10 (8 safe).

## 5. Adaptive PCA (e05)

- PCA (k = 64) fitted on train embeddings keeps 50.2% of variance. k = 128 keeps 69.2%, k = 256 keeps 89.3%.
- **Shortlist recall** of the true nearest retained sentence with similarity ≥ 0.8 (calib, k = 64):
  h = 1: 0.908, h = 2: 0.981, **h = 4: 0.997**, h = 8: 0.998, h = 16: 1.000.
- **Theoretical crossover** for d = 768, k = 64 is n > 142.8, i.e. **143** (unit-cost model; verified in `tests/`).
- **Measured crossover is far higher.** Median of repeated runs, quadratic fit, PCA counted as faster
  only with a ≥ 10% margin:
  - CPU, 1 thread: fitted crossover ≈ 1,250 sentences; PCA ≥ 10% faster at n ≥ 2,000 (n = 3,500: 0.19 s vs 0.45 s).
  - GPU: fitted crossover ≈ 2,375; faster at n ≥ 3,500 (n = 5,000: 0.95 s vs 1.56 s).
  - CPU, all 24 threads: never faster in the measured range.
  - Per-step overheads (top-k, gathers, kernel launches) dominate the d·n vs k·n arithmetic.
- **Frozen gate:** k = 64, h = 4, n_min = 2,000 (CPU 1-thread profile).
- **Consequence:** held-out prompts have at most 336 eligible sentences (median 6.5), so the gate
  never fires. Forcing PCA on every test prompt gives identical deletions and token counts to full
  matching, so shortlist approximation cost nothing in quality.
- **Matching is not the bottleneck.** In the end-to-end runs, encoding is 62% of preprocessing time and
  NLI verification 31%. Greedy matching, PCA or not, is about 6%.

## 6. End-to-end compression (e06, held-out test prompts)

Two versions of each test prompt:
- **natural**, as written;
- **redundant**: each prompt's held-out synthetic variants (safe and unsafe) inserted as extra lines.
  This gives ground truth for what *should* and *must not* be removed.

| Method | Natural: input-token reduction | Redundant: token reduction | Injected safe removed | Injected unsafe removed (semantic) | Median latency |
|---|---|---|---|---|---|
| exact dedup | 0.35% | 0.41% | 19 / 822 | 0 | <1 ms |
| cosine ≥ 0.90 + vetoes | 0.47% | 3.89% | 553 / 822 | 25 | 25 ms |
| fixed (calib-tuned) | 0.44% | 3.49% | 542 / 822 | 5 | 25 ms |
| **EcoPrompt learned** | **0.45%** | **3.70%** | **550 / 822 (66.9%)** | **6** | 24 ms |
| EcoPrompt adaptive (gate) | 0.45% | 3.70% | 550 / 822 | 6 | 17 ms |
| LLMLingua-2 @ rate 0.9 | 9.2% | 9.4% | – | – | 64 ms |
| LLMLingua-2 @ rate 0.7 | 29.9% | 30.0% | – | – | 72 ms |

Latency is per prompt with a GPU encoder; 95th percentile ≈ 0.6 s. Separately, 4 unsafe injected items lost a
sentence to *exact* deduplication: their second sentence copied an original one that stayed in the prompt,
so nothing was lost.

**Deletion safety of every semantic deletion on test.** Injected deletions are judged by construction;
natural deletions were Claude-labeled, and all 37 unique natural pairs are labeled.

| Method | Deletions | Unsafe | Precision |
|---|---|---|---|
| **EcoPrompt learned / adaptive** | 587 | 10 (6 injected, 4 natural) | **0.983** |
| fixed (calib-tuned) | 583 | 11 | 0.981 |
| cosine ≥ 0.90 + vetoes | 625 | 57 | 0.909 |

**Failure analysis** of the 6 injected unsafe deletions EcoPrompt made:
- 2 are construction-label noise: the "add-detail" rewrite added nothing.
- 3 are **real negation flips the polarity veto missed**, because the sentence still contained another
  negative word: "do not believe" → "do believe" with "nonliving" elsewhere; "not even" → "even" with
  "nothing" present.
- 1 is a garbled double negative.

The polarity check counts *presence*, not *count or scope*, of negation. This was found on test data, so
the veto was **not** changed; it is listed as future work.

**Against the paper's targets.**
- **≥ 30% token reduction: not met by EcoPrompt on these benchmarks.** Real LongBench / SQuAD /
  Claude-Code prompts contain very little sentence-level redundancy that is safe to delete: 0.45% of
  input tokens. Even with injected redundancy it removes 3.7%, which is two-thirds of the safe
  redundancy actually present.
- Token-level compression (LLMLingua-2) easily reaches 30%. That is a different trade-off: it deletes
  words everywhere instead of only verified-redundant sentences. Section 7 shows what that costs in
  answer quality.
- **≥ 20% cost reduction: not met.** Input-cost savings track token savings. At $3/M input tokens, the
  244 natural test prompts go from $1.1422 to $1.1370 (−0.45%).
- The energy model S_E(q) (paper Figure C) is plotted for reference only. With q ≈ 1.005 the modeled
  energy saving is below the preprocessing overhead h, so it is net negative on natural prompts.

## 7. Downstream answer quality (e07)

Every unique test prompt text (1,531) was answered by local Qwen2.5-3B-Instruct with identical settings
(pure greedy decoding, 40 new tokens, chunked prefill), then scored with token F1 / EM (SQuAD v2
rules; unanswerable handled). Retention = 100 · F1_compressed / F1_original on the same prompts, with
a paired-bootstrap 95% CI (2,000 resamples). Generation took 28 min.

| Source | Version | Method | Input-token reduction | F1 original → compressed | Retention [95% CI] |
|---|---|---|---|---|---|
| SQuAD 2.0 | natural | **EcoPrompt** | 0.0% | 0.774 → 0.774 | 100.0% (nothing deleted) |
| SQuAD 2.0 | natural | LLMLingua-2 @0.9 | 8.2% | 0.774 → 0.759 | 98.0% [90.4, 105.8] |
| SQuAD 2.0 | natural | LLMLingua-2 @0.7 | 27.7% | 0.774 → 0.737 | 95.2% [85.2, 105.8] |
| SQuAD 2.0 | redundant | **EcoPrompt** | 11.8% | 0.743 → 0.733 | **98.7% [92.3, 106.1]** |
| SQuAD 2.0 | redundant | cosine ≥ 0.90 + vetoes | 12.9% | 0.743 → 0.735 | 98.9% [92.9, 104.7] |
| SQuAD 2.0 | redundant | LLMLingua-2 @0.9 | 9.0% | 0.743 → 0.686 | 92.3% [83.9, 100.4] |
| SQuAD 2.0 | redundant | LLMLingua-2 @0.7 | 29.1% | 0.743 → 0.698 | 94.0% [83.4, 105.5] |
| LongBench | natural | **EcoPrompt** | 0.5% | 0.256 → 0.258 | **100.4% [97.5, 104.2]** |
| LongBench | natural | LLMLingua-2 @0.9 | 9.3% | 0.256 → 0.253 | 98.8% [86.4, 114.3] |
| LongBench | natural | LLMLingua-2 @0.7 | 30.0% | 0.256 → 0.214 | **83.4% [66.3, 102.1]** |
| LongBench | redundant | **EcoPrompt** | 3.2% | 0.211 → 0.227 | 107.2% [97.1, 122.3] |
| LongBench | redundant | cosine ≥ 0.90 + vetoes | 3.3% | 0.211 → 0.209 | 99.2% [91.0, 108.8] |
| LongBench | redundant | LLMLingua-2 @0.7 | 30.0% | 0.211 → 0.212 | 100.4% [80.2, 129.0] |

All methods, including exact / fixed / adaptive / PCA-forced, are in `results/tables.md`.
Adaptive and PCA-forced give answers identical to learned.

Reading:
- **EcoPrompt meets the paper's ≥ 95% quality-retention target on every point estimate** (98.7–107%).
  The lower CI bound is ≥ 95% only where it deletes little. On redundant SQuAD, n = 92 is too small to
  exclude 92%.
- **Injected redundancy hurts the model** (LongBench F1 0.256 → 0.211). Removing it with EcoPrompt
  recovers part of the loss (→ 0.227). Cosine-only deletion, which also removes unsafe variants, does not.
- **LLMLingua-2 at 30% compression loses 17% of LongBench F1** (point estimate; wide CI) and 5% on SQuAD.
  That is the cost of token-level deletion that EcoPrompt avoids by design, at the price of much smaller
  reductions.
- Caveats: the 3B proxy's absolute LongBench F1 is low (0.21–0.26), and n ≈ 92–97 per cell gives wide
  intervals. These are a proxy for, not a measurement of, Claude's behaviour.

## 8. Deviations from the paper's protocol (all deliberate, all logged)

| Paper | This run | Why |
|---|---|---|
| Human / expert labels | Synthetic construction labels plus Claude labels, no human review yet | Owner's decision for an overnight first run; audit in §2 |
| Claude as the downstream model | Local Qwen2.5-3B-Instruct, pure greedy, chunked prefill | No API key in the first run; identical settings for every method. Later run with Claude Opus 5.5 (Section 14) |
| Claude tokenizer for token counts | tiktoken cl100k_base | Claude's tokenizer is not public; used only as a proxy |
| 99% safety target | Primary rule run first; it abstained; pre-declared fallback to 97.5% | Exact test needs ≥ 299 zero-failure deletions, and calibration data could not support 99% |
| Strict screening rule (screen ∧ vetoes) | Cosine-only screening recall | Vetoes reject 17.8% of safe pairs; τ cannot fix that |
| Hard vetoes as specified | v2 vetoes, revised on train split only | v1 rejected 36% of safe training pairs |

Other notes:
- The first e06 run counted multi-sentence injected items as "natural" deletions. This was fixed by
  matching at segment level and rerunning before any reporting.
- The e00 run log was accidentally overwritten while testing a refactor. Its numbers are preserved in
  `results/e00_data_summary.json`, and the refactor was verified to keep exactly the same 228 prompts.

## 9. What this means for the paper

1. The **verification stack** (vetoes + directional NLI + calibrated risk) is the defensible contribution.
   It turns cosine deletion from 58% precise into ~98–99% precise at the same scale, with an explicit,
   auditable statistical claim (≥ 95% held-out; 97.5% at calibration).
2. The **adaptive PCA claim needs rewording.** The 143-sentence crossover is a unit-cost model.
   Measured crossovers on real hardware are 1,250–2,400 sentences or never, and matching is ~6% of
   pipeline time. Present PCA as an option for very large inputs with a hardware-measured gate, not as
   a general speed-up.
3. The **30% / 20% headline targets are not reachable** by safe sentence deletion on standard QA
   benchmarks: there isn't that much redundancy. The paper should either target redundancy-heavy
   inputs (agent transcripts, RAG with overlapping chunks, multi-document QA) or report verified safe
   deletion as complementary to token-level compressors like LLMLingua-2.

4. **Where the time goes, and what each part is for (e15).** Measured stage times on the 340 high-redundancy
   prompts (laptop RTX 4060); the logistic score was timed directly (0.04 ms per call).

   ![Runtime breakdown](figures/fig_runtime_breakdown.png)

   | Component | MS MARCO | Multi-News | RAG chunks | **All** |
   |---|---|---|---|---|
   | Sentence embeddings (MPNet transformer) | 71.9% | 74.1% | 58.5% | **66.5%** |
   | NLI entailment transformer | 23.0% | 18.1% | 31.0% | **25.4%** |
   | Cosine matching | 4.2% | 6.5% | 9.0% | **6.8%** |
   | Cleanup + rebuild text | 0.8% | 1.3% | 1.3% | **1.1%** |
   | Logistic regression | 0.15% | 0.12% | 0.19% | **0.16%** |

   (The first held-out set, LongBench + SQuAD, gave a similar split: 62 / 31 / 6 / ≈0%.)

   - **Cosine similarity is for speed: it filters out the obvious cases so the expensive check runs rarely.**
     Every sentence is embedded once, so comparing vectors is cheap. For each sentence cosine picks only its
     closest kept sentence, and the screen and vetoes discard the rest, so the NLI model runs about 7 times per
     prompt. Without cosine, NLI would have to check every ordered pair of sentences. Estimated from the measured
     cost per NLI call:

     | Workload | Median sentences | NLI calls now | NLI calls without cosine | Time now | Estimated without cosine |
     |---|---|---|---|---|---|
     | MS MARCO | 27 | 4.0 | 759 | 0.09 s | ~3.5 s |
     | Multi-News | 50 | 4.7 | 3,944 | 0.15 s | ~30 s |
     | RAG chunks | 184 | 20.7 | 66,506 | 0.40 s | ~10 min |

     Cosine itself costs only 6.8% of the time, so removing it could never save much; it would instead multiply
     the NLI work by about 100 to 3,000 times. This is why no "without cosine" ablation was run: the cost is
     already clear from these counts. Cosine likely saved time in general: it is what makes the NLI safety check
     affordable at all. As a score inside the risk formula it adds little (entailment alone: AUC 0.946; all
     three features: 0.943).
   - **Entailment is the actual safety check.** Removing it raises unsafe deletions on held-out pairs from 7 to
     46 (precision 98.8% → 93.3%; see §16).
   - **Logistic regression does not matter for speed or energy, either way.** Its weights were fitted once,
     offline, on the training pairs (E04) and then frozen. At run time it is three multiplications, an addition
     and a sigmoid: 0.16% of the time. Its decisions agree with the fixed calibration-tuned threshold rule on
     97.1% of held-out pairs, at the same precision (98.8% vs 98.7%; §4). Keeping it or replacing it with fixed
     thresholds changes neither cost nor safety in a measurable way. It is kept because it gives one calibrated
     risk number per deletion.
   - **Smaller embeddings would cut computation but lose meaning.** Our own PCA experiment (e05) shows the loss
     directly. Keeping 64 of the 768 dimensions retains only 50% of the variance, and the reduced vectors find
     the true closest sentence only 62.5% of the time (35% at 16 dimensions, 90% at 256), so the full vectors are
     still needed for the final comparison. Kusupati et al. (Matryoshka Representation Learning, NeurIPS 2022)
     likewise find that ordinary embeddings lose accuracy when shortened; short embeddings stay accurate only
     when the model is specifically trained for that. Shrinking the output dimension also speeds up only the
     cosine matching (6.8% of the time), not the encoder network that produces the vectors (66.5%). A smaller
     encoder model would save more time, but smaller models generally capture less meaning, so it would need its
     own safety test.

## 11. High-redundancy held-out set (e09)

The first run's prompts had almost no deletable redundancy, so this set uses workloads where redundancy occurs
**naturally**; nothing is injected. All thresholds are frozen; nothing is re-tuned.

| Source | Prompts | Mean tokens | What the redundancy is |
|---|---|---|---|
| MS MARCO v2.1 (validation) | 200 | 679 | A web query plus its 10 retrieved passages, often several sites stating the same fact |
| Multi-News (test) | 80 | 1,890 | 2–10 news articles on the same event |
| RAG overlap (LongBench test) | 60 | 5,468 | The document as 6-sentence retrieval chunks with a 2-sentence overlap |

| Source | Exact only | **EcoPrompt** | LLMLingua-2 @ same budget | LLMLingua-2 @ 0.7 | Semantic deletions | Median time |
|---|---|---|---|---|---|---|
| MS MARCO | 4.69% | **6.26%** | 5.86% | 29.6% | 88 | 0.07 s |
| Multi-News | 0.49% | **0.86%** | 1.04% | 30.8% | 23 | 0.13 s |
| RAG overlap | 29.40% | **29.50%** | 28.8% | 29.8% | 17 | 0.35 s |

Per-prompt EcoPrompt reduction on MS MARCO: median 4.0%, 90th percentile 14.7%, maximum 49.7%.

Reading:
- **The 30% target is reached on overlapping retrieval chunks, but by the exact stage.** Verified semantic
  deletion adds 0.1 pts there.
- **On search results, the semantic stage adds a third on top of exact deduplication** (4.7% → 6.3%).
- **Paraphrased multi-source news is redundant but not verifiably so** at the sentence level: outlets restate events
  with different numbers, quotes and attributions, which the vetoes block by design.
- **All 128 semantic deletions are in section C of the labelling tool** for human review.
- **Quality:** e09b (local model) and e12 (Claude API).

## 12. Answer quality on the high-redundancy set (e09b, local Qwen2.5-3B)

Same protocol as e07. Every answer comes from Qwen2.5-3B with greedy decoding.
- MS MARCO and RAG-overlap questions are scored by token F1 against the reference answer.
- Multi-News summaries are scored by ROUGE-L against the reference summary.

Retention is the score on the compressed prompt divided by the score on the original prompt. The brackets give
a paired bootstrap 95% CI.

| Source (n) | Method | Tokens removed | Retention [95% CI] |
|---|---|---|---|
| MS MARCO (200) | exact only | 4.7% | 102.9% [99.2, 107.1] |
| | **EcoPrompt** | 6.3% | **105.1% [100.2, 110.9]** |
| | LLMLingua-2, matched rate | 5.9% | 101.4% [94.6, 109.1] |
| | LLMLingua-2 @0.7 | 29.6% | 101.5% [94.3, 109.3] |
| Multi-News (80) | exact only | 0.5% | 99.8% [98.6, 100.9] |
| | **EcoPrompt** | 0.9% | **100.0% [98.5, 101.4]** |
| | LLMLingua-2, matched rate | 1.0% | 97.4% [94.5, 99.5] |
| | LLMLingua-2 @0.7 | 30.8% | 101.1% [97.8, 104.4] |
| RAG overlap (60) | exact only | 29.4% | 103.2% [88.1, 125.5] |
| | **EcoPrompt** | 29.5% | **103.2% [88.1, 125.5]** |
| | LLMLingua-2, matched rate | 28.8% | 96.7% [81.4, 118.5] |
| | LLMLingua-2 @0.7 | 29.8% | 91.5% [71.7, 115.1] |

**Reading.**
- EcoPrompt never lowered quality. Every CI includes or exceeds 100%. On MS MARCO the small *gain* is
  significant: removing repeated passages appears to help a 3B model focus.
- LLMLingua-2 at the same removal rate is significantly *worse* on Multi-News (CI upper bound 99.5%). On RAG
  overlap at 0.7 it has the lowest point estimate.
- At 0.7, LLMLingua-2 holds up on MS MARCO and Multi-News for this small model. The proxy is weak on
  long-summary tasks, which is a reason to repeat this with a real Claude model (e12).
- RAG overlap has only 60 prompts, so its CIs are wide. Do not rank methods on it.

## 13. Energy: measured (e10) and datacenter scenario (e13)

**Measured.**
- Hardware: the GPU's own energy counter (NVML) on a laptop RTX 4060, idle draw 6.15 W.
- Answering model: Qwen2.5-3B, answering each prompt with exactly 32 output tokens, so only input length differs.
- EcoPrompt's own GPU energy is measured on the same device.
- Each value is the median of 3 runs, over 250 prompts: 40 random prompts per source, plus every prompt with a
  deletion. CPU energy is not visible to NVML, so it is not included.

| 40 random prompts per source | Token reduction | LLM energy saved | EcoPrompt's own energy | **Net** |
|---|---|---|---|---|
| MS MARCO | 4.6% | 0.6% | 11% of baseline | **10.5% more** |
| Multi-News | 0.9% | 0.4% | 10% | **9.8% more** |
| RAG overlap | 28.7% | 22.7% | 12% | **11.0% saved** |

- **Answering model:** 0.044 J per extra input token, plus a large fixed cost per call. That fixed cost is why a
  4.6% token cut gives only 0.6% energy on short prompts.
- **EcoPrompt itself:** 0.0058 J per token, plus about 7 J per call; the median is 14.5 J per prompt.
- **Break-even** (marginal per-token energy): EcoPrompt must remove more than **13%** of tokens before it saves
  energy **when the answering model is as small as 3B on the same GPU**. Prefill energy per token grows with model
  size, so the break-even falls roughly in proportion for larger served models.

![measured](figures/fig_energy_measured.png)
![break-even](figures/fig_energy_breakeven.png)

**Datacenter scenario. This is not a measurement; every assumption is written on the figure.**
- Per-prompt energy is 0.24 Wh: the median Gemini text prompt, measured across the whole serving stack (Google,
  [arXiv:2508.15734](https://arxiv.org/abs/2508.15734)).
- 25 / 50 / 75% of that energy is assumed to scale with input tokens. This share is not public.
- EcoPrompt's overhead is the measured laptop value of 0.004 Wh per prompt. Datacenter accelerators would make it
  smaller, so this is conservative.
- Volume: 1 billion prompts per day, i.e. 240 MWh/day without EcoPrompt. For scale, all datacenters used about
  415 TWh in 2024 ([IEA, Energy and AI](https://www.iea.org/reports/energy-and-ai/energy-demand-from-ai)).

| Workload | Exact-dedup only (~0 compute) | Full EcoPrompt, net (range) |
|---|---|---|
| Benchmark prompts | 0.2% saved | **1.5% more** (1.3–1.6) |
| Multi-News | 0.2% saved | **1.3% more** |
| MS MARCO | 2.3% saved | **1.4% saved** (−0.1 to 3.0) |
| RAG overlap | 14.7% saved | **13.1% saved** (5.7–20.4); ≈ 31 MWh/day per billion prompts |

![scenario](figures/fig_energy_datacenter_scenario.png)
![net vs redundancy](figures/fig_energy_net_vs_redundancy.png)

**Exact-copy check alone: cost against saving** (from the saved e06 and e09 rows, Dec 25). The check runs on the user's
computer. Its energy is an estimate: measured time x 15 W. The saving is an estimate too: 0.8 J per token that a large
data center model does not read (Epoch AI).

| Prompts as collected | n | With an exact copy | Mean tokens removed | Check | Saved in the data center |
|---|---|---|---|---|---|
| RAG overlap | 60 | 100% | 1,607.6 | 0.076 J | 1,286 J |
| MS MARCO | 200 | 51% | 31.9 | 0.011 J | 25.5 J |
| Multi-News | 80 | 25% | 9.2 | 0.027 J | 7.3 J |
| LongBench | 96 | 27% | 13.9 | 0.050 J | 11.1 J |
| Claude Code | 51 | 2% | 0.4 | 0.002 J | 0.3 J |
| SQuAD 2.0 | 97 | 0% | 0 | 0.004 J | 0 |

This covers only the exact-copy check, not MiniLM (rewordings and matching) and not longer or shorter answers.

**What this means.**
1. **Energy is saved only where redundancy is high.** Overlapping retrieval chunks save about 11% (measured) and
   about 13% (scenario). On ordinary prompts EcoPrompt *costs* energy.
2. **Most of the energy saving comes from the cheap exact-duplicate stage.** At this overhead, the verified
   semantic stage costs more energy than its extra token savings in every workload measured. Its value is
   *safety-checked* reduction of API tokens and dollars. It becomes energy-positive only when its overhead drops
   (batched, server-side) or the answering model is large (high per-token energy).
3. **Recommendation for the paper and the plugin:**
   - Always run exact deduplication; it is free.
   - Gate the semantic stage on input size and likely redundancy (retrieved passages, transcripts).
   - Never claim energy savings for ordinary prompts.

## 14. Answer quality with Claude Opus 5.5 (e12, Message Batches API)

Setup:
- **Model and settings:** `claude-opus-5-5`, effort `low`, sent through the Message Batches API.
- **Volume:** 2,677 unique prompts, all with `stop_reason: end_turn`. No refusals and no errors.
- **Tokens and cost:** 8.26M input and 0.28M output tokens counted by Claude, about **$19.30** at batch prices.
  The tiktoken estimate was 5.17M tokens and $14; Claude's tokenizer counts about 60% more tokens on this text.
- **Scoring:** same metrics and paired bootstrap as §7/§12. Token reductions below are counted by Claude
  (`usage.input_tokens`).

| Set (n) | EcoPrompt: Claude tokens removed | EcoPrompt retention [95% CI] | Exact-only retention | LLMLingua-2 @0.7 (tokens removed) |
|---|---|---|---|---|
| SQuAD 2.0 natural (97) | 0.0% | 100.0% [100, 100] | 100.0% | 98.2% [93.7, 102.5] (16.6%) |
| SQuAD 2.0 + injected redundancy (92) | 10.7% | 100.4% [98.6, 102.1] | 100.0% | 100.9% [95.6, 107.5] (17.6%) |
| LongBench natural (96) | 0.5% | **103.0% [100.1, 106.9]** | 100.8% | 102.9% [94.3, 113.0] (20.4%) |
| LongBench + injected redundancy (96) | 3.2% | 103.0% [98.8, 109.5] | 99.2% | **92.0% [84.7, 97.7]** (20.4%) |
| MS MARCO search results (200) | 5.9% | 100.7% [97.8, 103.5] | 102.3% | 97.2% [92.8, 101.4] (19.9%) |
| Multi-News (80) | 0.9% | 99.7% [98.2, 101.1] | 99.3% | 98.9% [96.4, 101.7] (24.2%) |
| RAG overlap (60) | 29.2% | **93.4% [83.9, 99.2]** | 93.4% | 99.1% [87.0, 112.4] (20.3%) |

Cosine-only deletion (LongBench + redundancy) scored 94.0% [85.2, 101.1]. LLMLingua-2 at EcoPrompt's own removal
rate scored 100.1% on MS MARCO, 98.9% [97.8, 100.0] on Multi-News and 95.1% on RAG overlap.

**Cost with Claude** (standard prices; savings are the same share at batch prices):

| Workload | Original | EcoPrompt | Saved |
|---|---|---|---|
| RAG overlap (60 prompts) | $2.11 | $1.53 | **27.6%** |
| MS MARCO (200) | $1.23 | $1.19 | 3.3% |
| Multi-News (80) | $1.62 | $1.61 | 0.6% |
| LongBench natural (96) | $2.35 | $2.34 | 0.6% |

**Reading.**
1. **Quality holds with Claude on 6 of 7 sets.** Every CI includes 100% except LongBench natural, where the
   significant difference is a *gain*. Claude needs no special handling.
2. **RAG overlap is the exception: −6.6%, CI [83.9, 99.2], n = 60.** Exact-only removal gives the same 93.4%, so
   the semantic stage is not the cause. No information was lost:
   - 50 of 60 prompts score identically.
   - In the one large drop (a multi-hop MuSiQue question), the answer sentence is still present twice after
     deduplication, but Claude replied "unanswerable" instead of the answer it gave with the extra copies.
   - The other 7 drops are mostly phrasing ("In 1964" vs "1964") or wrong both ways.

   This suggests that repeated evidence can help Claude find the answer on multi-hop questions. Report it as a
   measured cost of deduplication, not noise. The local 3B model showed the opposite (103%), so proxy results do
   not transfer here.
3. **LLMLingua-2 at 0.7 is significantly worse on LongBench with redundancy (92.0%).** On the other sets it holds
   up on Claude better than on the local model.
4. **Tokenizer.** Reductions counted by Claude match tiktoken to within ±0.5 points for EcoPrompt (MS MARCO 5.9%
   vs 6.3%, RAG 29.2% vs 29.5%), so the earlier token results stand.

## 15. Human labels of test deletions (e11)

- **Who and what:** one annotator labeled 154 deletions from section A (test-set deletions made by EcoPrompt at
  λ = 0.105). The labeling page hid the model's own label and risk score.
- **Question per pair:** "Is deleting this sentence safe, given the kept sentence?" The answer could be safe,
  unsafe or unsure.
- **Scoring:** 3 items marked unsure are excluded. The 95% bound is the exact one-sided Clopper–Pearson lower bound.

| | Value |
|---|---|
| Labeled (excluding unsure) | 151 |
| Safe / unsafe | 150 / 1 |
| **Human-labeled precision** | **99.3%** |
| One-sided 95% lower bound | **96.9%** |
| Binomial test vs 95% | p = 0.004 (exceeds 95%) |
| Binomial test vs 99% | p = 0.55 (not certifiable) |
| Agreement with prior (Claude-generated) label | 98.0% |

**Reading.**
- Human labels agree with the earlier estimate: 98.8% safe, lower bound 97.7%, n = 572, model-labeled.
- The safety claim holds at ≥ 95% with significance; the 99% target still cannot be certified.
- Raw agreement with the prior labels is 98.0%. Cohen's κ (≈ 0) is uninformative, because there is only one
  unsafe label.
- **The single "unsafe" judgment is trivial:** the deleted and kept sentences are the same sentence, differing only
  in capitalization ("Mai falls into silence, curls up on herself."). No information is lost. Counting it as
  safe gives 151/151, a one-sided 95% lower bound of **98.0%**. The headline keeps the label as given (99.3%, LB 96.9%).
- 154 of the 570 section-A items were labeled; the rest of section A and sections B–D are unlabeled.

## 16. Is the NLI transformer worth its energy? Measured total energy with and without it (e14, e14b)

**Question.** Could EcoPrompt drop the NLI model and decide with cosine + vetoes + logistic regression only, to
save time and electricity?

**Safety (held-out test pairs, n = 1,773).** The no-NLI model was fitted exactly like E04: same eligible training
pairs, same regularization, same calibration ladder. Refitting the full model reproduced the paper's weights
exactly (−2.096, −4.059, −0.291; λ = 0.105), so the comparison is like for like.

| | With NLI (EcoPrompt) | Without NLI |
|---|---|---|
| Strictest calibration tier it qualifies for | p0 = 0.975 | only p0 = 0.90 |
| Test deletions | 572 | 684 |
| **Unsafe deletions** | **7** | **46** |
| Precision | **98.8%** | 93.3% |
| One-sided 95% lower bound | 97.7% | 91.5% |
| Supports "≥ 95% of deletions safe"? | ✅ | ❌ |

**Measured total energy (e14b).** Every number below is read from the GPU's energy counter (NVML) on one laptop
RTX 4060. For each of 533 held-out prompts and each variant we measured EcoPrompt's own energy **plus** the energy
of the answering model (Qwen2.5-3B-Instruct) on that variant's actual output text: prefill plus exactly 32 greedy
output tokens, so only the input differs. Medians of 3 repetitions; paired per-prompt differences; bootstrap 95%
CI (10,000 resamples). Nothing is modeled or assumed. Short and long prompts are both covered (68–6,000 tokens).

> **Caveat found on Dec 19 (read before using this table).** In this run, original prompts over 5,000 tokens ran
> about 3× slower per token (≈2.4 ms vs ≈0.8 ms) than shorter ones, and than the same 40 RAG prompts in E10
> (1,006 J vs 323 J for the original). Nearly all RAG originals are over 5,000 tokens and their compressed
> versions under, so the RAG (+61–67%) and overall (+16.9% / +26.0%) savings below are inflated. On the 482
> prompts where every version is under 5,000 tokens: exact +1.9%, EcoPrompt −9.3%, no-NLI −7.2%; removing NLI
> saves 4.9 J = 2.1%. The NLI comparison is between compressed variants and is unaffected. Use E10's 11% for RAG.

Net energy saved vs sending the original prompt (positive = saves energy):

| Prompt set | n | Median tokens | Exact dedup only | EcoPrompt with NLI | EcoPrompt without NLI | Removing NLI changes total by |
|---|---|---|---|---|---|---|
| Short QA (SQuAD 2.0) | 97 | 150 | 0.0% | −0.1% | −0.1% | 0.00 J [−0.31, +0.24] |
| Long documents (LongBench) | 96 | 3,893 | +0.5% | **−19.6%** | −16.5% | −11.5 J [−18.2, −5.3] |
| Search results (MS MARCO) | 200 | 674 | +1.4% | −5.7% | −3.5% | −4.0 J [−6.4, −1.4] |
| News clusters (Multi-News) | 80 | 1,584 | +1.2% | −9.3% | −7.7% | −4.1 J [−9.2, +1.2] |
| Overlapping RAG chunks | 60 | 5,769 | **+67.2%** | +61.2% | +61.5% | −3.3 J [−10.4, +4.3] |
| **All prompts** | **533** | 741 | **+26.0%** | **+16.9%** | **+18.3%** | **−4.5 J [−6.5, −2.7]** |

By length: under 300 tokens, every variant is within ±0.1% of the original. At 300–3,000 tokens, both EcoPrompt
variants use 4–10% *more* energy than doing nothing. Above 3,000 tokens they save 32–33% (exact dedup alone: 43%).
EcoPrompt's own time per prompt: 75 ms with NLI vs 56 ms without (median). See
`figures/fig_total_energy_measured.png`.

**Verdict.**
- Removing NLI **does** save measured energy, but very little: 4.5 J per prompt on average, 1.4% of the original
  prompt's total, mostly on long prompts. The CI excludes zero, so the saving is real.
- It costs safety: unsafe deletions rise from 7 to 46 and the ≥ 95% claim fails.
- It is **not** the greenest option. **Exact deduplication alone saves the most energy on every workload** (26% vs
  17–18% overall) because it uses no neural model, and it deletes nothing unsafe.
- So the NLI model stays in EcoPrompt's default mode, whose purpose is safe *token and cost* savings. The no-NLI
  variant is kept as a documented ablation (`Policy(kind="learned_noent")`, `artifacts/risk_model_noent.json`),
  not as a user-facing mode. For pure energy saving, the right "eco" setting is the existing `--mode exact`.
- **Why EcoPrompt costs energy here:** the answering model is small (3B) and runs on the same laptop GPU, so
  EcoPrompt's two transformers are expensive *relative* to it. With a large datacenter model, each input token
  costs far more energy, so the same token savings would weigh more against EcoPrompt's fixed cost. That case was
  not measured here (no access to datacenter energy counters); the scenario estimate is in §13.
- **Practical rule:** always run exact deduplication; run the semantic stage only when a prompt is long and likely
  redundant (retrieved chunks, multi-source context), or when saving API cost matters more than local energy.

**Caveats.** One GPU and one answering model; GPU energy only (process CPU time was recorded; including an
estimate of CPU energy does not change the ranking). The GPU's measured idle draw during this run was high
(64 W), which makes slower steps look more expensive; it affects all variants alike, since total (not
idle-subtracted) energy is reported.

## 17. Can MiniLM replace MPNet? (e16)

The encoder takes 67% of EcoPrompt's time, so E16 swaps `all-mpnet-base-v2` for the smaller `all-MiniLM-L6-v2` and
repeats E04 (same splits, vetoes, entailment scores and calibration) and the E10 energy protocol. Outputs are in
`results/minilm/`. The MPNet control reproduced 565/572 and all 340 E09 outputs exactly.

| | Exact copies only | MPNet (released) | MiniLM |
|---|---|---|---|
| Checker GPU energy, overlapping RAG chunks (J per prompt) | ~0 | 37.0 | **14.6** (−60%) |
| Net energy saved [95% CI] | **20.4%** [18.4, 22.3] | 12.8% [10.6, 15.0] | 18.3% [16.4, 20.4] |
| Safe deletions, own calibrated λ | – | 565/572 (98.8%), λ = 0.105 | 680/699 (97.3%), λ = 0.5 |
| Safe deletions, both at λ = 0.105 | – | 565/572 (98.8%) | 570/577 (98.8%) |

**Caveats.**
- MiniLM qualified only at the 0.95 calibration tier (MPNet: 0.975). The λ = 0.105 comparison was made after seeing
  the test results, so it needs new sentences before MiniLM is released. The package still uses MPNet.
- Energy covers 40 of the 60 overlapping-chunk prompts; 28 are also in E10's sample. The answering model used about
  1.4× more energy than in E10, evenly across prompt lengths (cause unknown), so compare variants within this run only.
  With E10's answering energy for the same 40 prompts, MiniLM would save 17.3% and MPNet 10.2%.
- `energy_rows_search_partial.csv` is an earlier run on search results that was stopped early and is not used.

## 18. Next steps

1. Gate the semantic stage by prompt length and redundancy, so ordinary prompts pay only for exact deduplication
   (§16).
2. Confirm MiniLM at λ = 0.105 on new sentences, then switch the full check to it (§17).
3. Negation-scope veto (count- and scope-aware), designed on train and re-tested once.
4. Measure energy with a larger answering model (or datacenter counters) to replace the §13 scenario.
5. More human annotators for the test deletions (E11 used one).
