# EcoPrompt showcase: how it works, with real examples

Every example below is **held-out test data**, run with the **frozen** thresholds from the paper
(τ = 0.51, λ = 0.105). Only public benchmark text is shown here; the private Claude Code prompts are never
rendered.

## 1. What a compression looks like

**Web search results (MS MARCO):** 1,165 → 858 tokens (−26.4%). There are 8 exact duplicates and 5 verified
deletions. Each red sentence was removed, and the green sentence with the same number is the kept sentence that
covers it. In two of the deletions, the same figures are restated with the countries in the other order.

![MS MARCO example](img/example_msmarco.png)

- **Several articles about one event (Multi-News):** 2 verified deletions, −2.6%. Outlets reword with new
  numbers and quotes, so most of the overlap is blocked by the vetoes. → [image](img/example_multinews.png) ·
  [html](example_multinews.html)
- **Overlapping retrieval chunks (RAG):** 11 exact duplicates removed, −26.8%. → [image](img/example_rag_overlap.png)
  · [html](example_rag_overlap.html)

## 2. The command-line tool

![CLI demo](img/cli_demo.png)

Input: [`sample_search_results.txt`](sample_search_results.txt). Output:
[`sample_search_results.eco.txt`](sample_search_results.eco.txt).

## 3. Human labelling tool (for the paper's safety claim)

Blind: the existing label is not shown. Keys: S = safe, U = unsafe. Progress autosaves. The real page, which
includes the private items, is built locally with `python tools/label_tool.py build`. This demo has 20 public
items: [`label_demo.html`](label_demo.html).

![label tool](img/label_tool.png)

## 4. Energy

The measured and projected energy figures are in [`figures/`](../../figures) (`fig_energy_*.png`) and explained in
[RESULTS.md](../../RESULTS.md) §13.

## Regenerate

```bash
python tools/make_showcase.py          # before/after pages + screenshots (headless Edge on Windows)
python tools/label_tool.py build --demo
```
