---
name: ecoprompt
description: Compress long natural-language context (documents, retrieved search/RAG passages, multi-source news, logs, transcripts, meeting notes) with EcoPrompt before reading or forwarding it, deleting only sentences that are verified to be redundant. Use when a text input is long (roughly 300+ tokens) and likely repetitive - several sources on the same topic, overlapping chunks, repeated boilerplate - or when the user says "ecoprompt", "compress this", "save tokens" or "reduce energy". Do not use on code, configs, legal/medical text where every word matters, or short prompts.
---

# EcoPrompt

EcoPrompt removes a sentence only when **all four checks pass** against a sentence that is kept:
cosine near-duplicate → hard vetoes (numbers, negation, named entities, units, must/should constraints) →
directional entailment (kept ⇒ deleted) → calibrated risk p ≤ λ. Code blocks, inline code, URLs, paths,
quotations and the question/instruction are never touched. Nothing is rewritten: every kept sentence is the
original text, in the original order.

Measured on held-out data: ≥95% of deletions are safe (one-sided 95% bound 97.7%), answer quality is
retained. Savings depend entirely on how repetitive the input is: near 0% on clean single documents,
much more on retrieved passages and multi-source material. Tiny inputs are skipped automatically because
running the checks costs more energy than it saves.

## When to use

- A file or pasted text over ~300 tokens that you are about to read, quote, or send to another model,
  **and** it plausibly repeats itself: search results, RAG chunks with overlap, several articles about one
  event, chat/meeting transcripts, logs with repeated messages, generated reports.
- The user asks to save tokens, cost or energy.

Measured token reduction: ~0.5% on clean documents, ~6% on web search results, ~30% on overlapping RAG
chunks. Pick the mode:

- `mode="eco"` (default, best for the environment): removes exact duplicates from any input and runs the full
  check only on RAG context. Pass `is_rag=true` for retrieved chunks or passages (overlapping chunks saved 11%
  net energy).
- `mode="super"` (maximum token and cost savings): runs the full check on every input. Use only when the user asks for super mode or to minimize tokens or
  API cost. On non-RAG inputs it uses more total electricity than it saves (4-10% more, measured); tell the
  user that (the tool returns an `energy_note`).

Eco cannot detect RAG context by itself: you decide whether to pass `is_rag=true`.

## When NOT to use

- Source code, JSON/YAML/config, diffs, data tables: precision matters and EcoPrompt protects most of it anyway.
- Contracts, medical, legal or safety instructions where a repeated sentence may be deliberate emphasis.
- Anything short, or text the user asked you to reproduce verbatim.

## How

1. Call the `compress_file` tool (writes `<name>.eco.<ext>` next to the input, never overwrites) or
   `compress_text` for pasted text.
2. Work from the compressed text.
3. Tell the user in one line: tokens before → after, % saved, and how many sentences were removed.
   If they ask, list the deleted sentences next to the kept sentence that covers each one (the tool returns them).
4. `savings_report` shows cumulative tokens, dollars and estimated energy saved on this machine.

If a deletion looks wrong to you, say so and use the original text: the deletions are reported so they can
be checked.
