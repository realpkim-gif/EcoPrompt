---
description: Compress a file or pasted text with EcoPrompt (verified redundant-sentence removal) and show what was removed
argument-hint: <file path or text> [green|rag|cost-saver]
allowed-tools: mcp__ecoprompt__compress_file, mcp__ecoprompt__compress_text
---

Compress the following with EcoPrompt: $ARGUMENTS

- Mode: use the one the user named (`green`, `rag` or `cost-saver`). If none was named, use `rag` when the input
  is retrieved RAG chunks or passages that overlap, and `green` otherwise. Use `cost-saver` only when the user
  asks for it or asks to minimize cost, and repeat its `energy_note` to them.
- If it is a path to an existing file, call `compress_file` with that path (it writes `<name>.eco.<ext>`; never
  overwrite the original). Otherwise call `compress_text` with the text.
- Then report in this order, briefly:
  1. `tokens_in → tokens_out (−reduction_pct%)`, number of exact duplicates and verified deletions, time taken
     (and the energy estimate if present).
  2. A table of every deleted sentence next to the kept sentence that covers it, with cosine / entailment / risk.
  3. Where the compressed file was written, if any.
- If nothing was removed, say so plainly: the input had no verifiable redundancy (that is the expected result
  for clean single documents).
