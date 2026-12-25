# EcoPrompt for Claude Code

**Send Claude fewer tokens without losing information.** EcoPrompt deletes a sentence from long context only
when a sentence it keeps already says the same thing, and it can show you that. No rewriting and no
paraphrasing. Code, URLs, quotes and your instruction are never touched.

Real output on a held-out MS MARCO search result
([input](../docs/showcase/sample_search_results.txt)):

```
$ ecoprompt compress sample_search_results.txt -o sample_search_results.eco.txt --mode super --show
[ecoprompt] 1158 -> 851 tokens (-26.51%), 8 exact + 5 verified deletions
  - DELETED: The GDP per capita in The United States is $52,800 while in Canada it is $43,100.
    KEPT:    The GDP per capita in Canada is $43,100 while in The United States it is $52,800.
    cos=0.982 entail=0.891 risk=0.0943
  ...
```

![before/after](../docs/showcase/img/example_msmarco.png)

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
| `/ecoprompt <file> [eco\|super]` | Compresses the file to `<file>.eco.<ext>`. It shows tokens saved and every deleted sentence next to the kept sentence that covers it. |
| `/ecoprompt <pasted text>` | Same, for pasted text. |
| `/ecoprompt-review <file> [eco\|super]` | Lists the repeats and asks which ones to delete. Only the ones you pick are removed. |
| `/ecoprompt-gain` | Shows tokens, dollars and estimated energy saved on this machine. |
| automatic (skill) | Claude compresses long, repetitive context (search results, RAG chunks, several articles, logs) before using it. It skips code and short inputs. |

The same engine works without Claude Code:

```bash
pip install "ecoprompt @ git+https://github.com/realpkim-gif/EcoPrompt"
ecoprompt compress retrieved_chunks.txt -o retrieved_chunks.eco.txt --rag --show
ecoprompt review retrieved_chunks.txt --rag     # opens a page: tick what to delete, or switch to Automatic
```

```python
from ecoprompt.api import compress_text
r = compress_text(retrieved_chunks, is_rag=True)          # eco mode (default)
r["text"], r["tokens_saved"], r["semantic_deletions"]
```

## Modes

| Mode | Best for | What it runs | Energy |
|---|---|---|---|
| `eco` (default) | The environment: saving energy and cost where it counts | Exact duplicates removed from every prompt; the full check (MPNet + NLI + risk) only on RAG context (`--rag` / `is_rag=True`) | Never more energy than no compression; 11% net saved on overlapping RAG chunks (measured) |
| `super` | Maximum token and API cost savings | The full check on every prompt | On ordinary prompts it saves 0.6–3.3% of cost and the data center processes fewer tokens, but EcoPrompt's own models used 4–10% more total electricity |

Eco does not detect RAG context by itself yet: you (or Claude) mark it. `safe` and `cost-saver` still work as
earlier names for `super`.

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

Measured on held-out data:

| Input | Token reduction |
|---|---|
| Single clean documents and benchmark prompts | 0.45% |
| Several news articles on one event | 0.9% |
| Web search results (10 passages) | 6.3% (median 4%, up to 50%) |
| Overlapping RAG chunks | 29.5% |

**Energy.** Removing exact duplicates is essentially free. The verified semantic checks run two small neural models.
On a laptop GPU they cost about 14 J per prompt, so they pay for themselves in energy only when a lot is removed,
as with RAG overlap (11% net energy saved, measured). Their main benefit is fewer billed tokens with a safety
check. That is why the default `eco` mode removes exact duplicates everywhere but runs the full check only on
RAG context; `super` runs it on every prompt when you care most about API cost. Inputs under 300 tokens
are skipped; change this with `ECOPROMPT_MIN_TOKENS`.

## Privacy

`~/.ecoprompt/ledger.jsonl` stores token counts and timings only, never your text.

## License

MIT
