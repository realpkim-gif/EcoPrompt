# EcoPrompt: project status

*Last updated Dec 19, 2026. Read this first when picking the project up on another machine.*

## What we are building

EcoPrompt shortens LLM prompts by deleting sentences that repeat something already in the prompt, and it only
deletes when it can show the deletion is safe. Pipeline:

1. **Cleanup + exact deduplication.** Remove sentences that appear twice word for word (no neural model).
2. **Sentence embeddings (MPNet) + cosine matching.** Find each sentence's closest earlier sentence. This step is
   for speed: it filters out obvious non-duplicates so the expensive check runs only ~7 times per prompt.
3. **Hard vetoes.** Block deletions that change numbers, negation, names, units or constraints.
4. **NLI entailment model.** The actual safety check: does the kept sentence already imply the candidate?
5. **Logistic regression.** Combines cosine, entailment and length into one calibrated risk; delete if p ≤ 0.105.
   It was fitted once, offline, and costs 0.16% of the time.

The goal is safe token (API cost) reduction. Energy saving is a conditional side benefit (see below).

## Main results so far (details in [RESULTS.md](RESULTS.md))

| Question | Answer |
|---|---|
| Are deletions safe? | 98.8% on 572 held-out deletions (lower bound 97.7%). Human labels: 150/151 safe; the one "unsafe" pair differs only in capitalization. 99% could not be certified; ≥ 95% is. |
| Does answer quality hold? | With Claude Opus 5.5: yes on 6 of 7 sets (retention 99.7–103%). Overlapping RAG chunks fell 6.6%, the same as exact deduplication alone. |
| How many tokens / how much money? | Tracks redundancy: ~0.5% on clean prompts, 6% on search results, 29% on overlapping RAG chunks (Claude cost −27.6%). |
| Energy? | Saved only on long, repetitive inputs: overlapping RAG chunks 11% net (E10). 300–3,000-token prompts cost 4–10% more; short prompts ±0.1%. Exact dedup alone never costs energy. E14b's overall figures (26% / 17%, RAG +61%) are inflated by a long-prompt slowdown and are not used (RESULTS §16). Modes (paper and plugin): **Eco** (default, best for the environment) removes exact duplicates from every prompt and runs the full check only on RAG context marked by the caller; **Super** (maximum token and cost savings) runs the full check on every prompt (0.6–3.3% cost saved on ordinary prompts, but total electricity rises 4–10%). |
| Is the logistic model needed? | Not for accuracy or speed. It matches a fixed threshold rule on 97.1% of decisions. Kept for its calibrated risk score. |
| Is cosine needed? | Yes, for speed: without it NLI would need ~13,000 calls per prompt instead of ~7. |

## Latest work (Dec 25): AskWatt paper, side panel and MiniLM

- **Challenge entry:** `paper/askwatt/` merges EcoPrompt with our mentor's AskWatt draft (title page + 10 pages).
- **Side panel:** `askwatt-extension/` is the product, a browser extension beside a real Claude chat, separate for each
  chat. It removes exact copies, suggests reworded repeats (MiniLM + rules, 92% safe on the E04 test pairs, user decides)
  and suggests the lowest effort level that passed shared tests. One button switches Claude's level and another switches it
  back. The user presses Send. Version 0.5.0 deletes at the user's click, has Undo and Done, lists deletions at the bottom
  and always shows Claude's level. Version 0.5.1 always recommends a level: from the shared tests, or else from a simple rule
  (short and easy-looking: medium, otherwise stay). Since 0.5.2 it lowers only from High, Extra or Max, because low and
  medium wrote almost the same number of tokens in the pilot. On 200 new questions written by Claude the rule lowered 49 of
  50 easy and 0 of 50 hard ones. 0.5.3 reads the level on Max (Claude's label has extra words there, so 0.4.0 to 0.5.2 did
  not), asks about the level again at Put in chat, and has a "Start each message at max" switch, off by default. Tested in Chrome and Edge on a stand-in page. On claude.ai, lowering the effort and the steps
  that fill the message box worked (Dec 25).
- **Download:** `askwatt-panel.zip` on the GitHub releases page, made by `askwatt-extension/build.py`.
- **Website:** dropped as a product (Dec 25). `askwatt-web/` stays because the panel is built from its files.
- **Full check:** deleting reworded repeats without asking stays in the research code: `/ecoprompt` and `/ecoprompt-review`.
- **MiniLM (E16):** 60% less checker energy than MPNet. Equally safe at the same λ, but that needs new sentences to
  confirm (RESULTS §17), so MPNet is still the released encoder.

## Earlier work (Dec 18–19): can we drop the NLI transformer?

- **Safety (E14):** without NLI, unsafe held-out deletions rise from 7 to 46 (precision 98.8% → 93.3%).
  The ≥ 95% claim fails.
- **Energy (E14b, fully measured):** removing NLI saves 4.5 J per prompt (95% CI 2.7–6.5), about 2% of total (1.4% against the inflated long-prompt baselines).
- **E14b caveat (found Dec 19):** original prompts over 5,000 tokens ran ~3× slower per token than the same prompts in E10, inflating savings on long prompts. On the 482 prompts where every version is under 5,000 tokens: exact +1.9%, EcoPrompt −9.3%, no-NLI −7.2%. The NLI comparison (compressed vs compressed) is unaffected. Paper now reports E10's 11% for RAG chunks.
- **Verdict:** NLI stays. Exact deduplication alone (what Eco runs on non-RAG prompts) saves the most energy and
  deletes nothing unsafe. The no-NLI variant is kept only as an ablation (`Policy(kind="learned_noent")`).
- **Runtime breakdown (E15):** embeddings 66.5%, NLI 25.4%, cosine 6.8%, cleanup 1.1%, logistic regression 0.16%.
- Paper updated: Figure I (measured energy), Figure R / Table R (runtime), NLI ablation, citation [22]
  (Matryoshka embeddings: shorter embeddings lose meaning).

## Where things are

| Item | Location |
|---|---|
| Method code | `ecoprompt/` |
| Experiments (run in order) | `experiments/e00`–`e16` |
| Results + caveats | `RESULTS.md`, `results/*.json`, `figures/` |
| Day-by-day log | `docs/LAB_NOTEBOOK.md` |
| Claims vs evidence | `paper/claims_revised.md` |
| Final paper (LaTeX + PDF) | `paper/final/EcoPrompt_Final.tex`, `.pdf` |
| Challenge entry, AskWatt (LaTeX + PDF) | `paper/askwatt/AskWatt.tex`, `.pdf` |
| Claude Code plugin | `ecoprompt-plugin/` |

## Setting up on a new laptop

```powershell
git clone https://github.com/realpkim-gif/EcoPrompt.git
cd EcoPrompt
git switch -c <your-new-branch>
conda create -n EcoPrompt python=3.12 -y
conda activate EcoPrompt
pip install -r requirements.txt
pip install -e .
python -m pytest -q
```

**Not in git (on purpose); copy these from the old laptop if you need them:**

| Folder | Size | Needed for | Without it |
|---|---|---|---|
| `data_cache/` | ~340 MB | rerunning experiments, scored pairs, Claude results | Rebuild with e00–e03 (hours of GPU time; e02 needs Qwen2.5-3B). Rerunning E12 costs ~$19. |
| `data/private/` | small | human labels (`labels_PK.json`), private Claude Code prompts | Label scoring (E11) cannot be redone |
| API credential | — | E12 only | `ant auth login` or set `ANTHROPIC_API_KEY` yourself. Never commit a key. |

Using the plugin or `ecoprompt compress FILE` needs none of the above: the frozen models ship in
`ecoprompt/assets/` and `artifacts/`.

Building the paper PDF needs a LaTeX engine (we used `tectonic`): run it from `paper/final/`.

## Next steps

1. A green method for ordinary prompts (smaller encoder, batched server-side processing), re-tested for safety and net energy. Detect RAG context automatically so Eco mode does not rely on the caller's `is_rag` flag.
2. Confirm MiniLM at λ = 0.105 on new sentences, then switch the full check to it (RESULTS §17).
3. Scope-aware negation veto.
4. Measure energy with larger answering models (Qwen2.5-7B locally, then a 70B model on a data-center GPU) to test whether the break-even falls as model size grows, as per-token energy predicts.
5. More human annotators.
6. AskWatt title page: team leader and video link.
