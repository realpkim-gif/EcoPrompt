# EcoPrompt for Claude Code

**Send Claude fewer tokens without losing information.** EcoPrompt deletes a sentence from long context only
when a sentence it keeps already says the same thing, and it can show you that. No rewriting and no
paraphrasing. Code, URLs, quotes and your instruction are never touched.

```
/ecoprompt search_results.md

search_results.md: 7,214 → 6,108 tokens (−15.3%)
  3 exact duplicates, 41 verified deletions, 2.1 s
  DELETED  "The Eiffel Tower is 330 metres tall."
  KEPT     "The tower stands 330 m (1,083 ft) tall."    cos 0.91 · entail 0.97 · risk 0.03
  ...
→ written to search_results.eco.md
```

## Install

You need [uv](https://docs.astral.sh/uv/) (`pip install uv`) and Python 3.10+. Then, inside Claude Code:

```
/plugin marketplace add realpkim-gif/EcoPrompt
/plugin install ecoprompt@ecoprompt
```

The first run downloads two small local models, about 0.5 GB:
- `all-mpnet-base-v2`, a sentence encoder
- `nli-MiniLM2-L6-H768`, an entailment checker

Everything runs on your machine, and no text is sent anywhere. A GPU is used if one is present; otherwise it
runs on the CPU.

## Use

| You type / Claude does | What happens |
|---|---|
| `/ecoprompt <file>` | Compresses the file to `<file>.eco.<ext>`. It shows tokens saved and every deleted sentence next to the kept sentence that covers it. |
| `/ecoprompt <pasted text>` | Same, for pasted text. |
| `/ecoprompt-gain` | Shows tokens, dollars and estimated energy saved on this machine. |
| automatic (skill) | Claude compresses long, repetitive context (search results, RAG chunks, several articles, logs) before using it. It skips code and short inputs. |

The same engine works without Claude Code:

```bash
pip install "ecoprompt @ git+https://github.com/realpkim-gif/EcoPrompt"
ecoprompt compress notes.txt -o notes.eco.txt --show
```

```python
from ecoprompt.api import compress_text
r = compress_text(long_text)
r["text"], r["tokens_saved"], r["semantic_deletions"]
```

## How it decides

A sentence is deleted only if all four checks pass against a sentence that is kept:

1. **Cosine screen.** The MPNet embeddings are near-duplicates (cos ≥ τ = 0.51, calibrated).
2. **Hard vetoes.** The deleted sentence must add no number, unit, named entity, negation or must/should
   constraint that the kept sentence lacks.
3. **Entailment.** An NLI model checks that the kept sentence implies the deleted one, in that direction.
4. **Calibrated risk.** A logistic model of (cosine, entailment, length) gives an unsafe probability, and the
   sentence is deleted only if p ≤ λ = 0.105. λ is chosen with an exact binomial test on held-out calibration
   data.

On held-out test data, 98.8% of deletions were safe, with a one-sided 95% lower bound of 97.7%. Answer quality
was retained (see [RESULTS.md](../RESULTS.md)).

## What to expect: an honest note on savings

EcoPrompt only removes *real* redundancy, so savings depend on the input:

| Input | Typical token reduction |
|---|---|
| A single clean document (a paper, an article) | about 0–1% |
| Web search results, retrieved passages, several sources on one story | see RESULTS.md, E09 |
| Overlapping RAG chunks | see RESULTS.md, E09 |

Running the checks costs compute and energy. Inputs under 300 tokens are skipped because the checks would cost
more than they save. Change the threshold with the `ECOPROMPT_MIN_TOKENS` environment variable.

## Privacy

`~/.ecoprompt/ledger.jsonl` stores token counts and timings only, never your text.

## License

MIT
