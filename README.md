# EcoPrompt

Verified semantic prompt compression: remove redundant sentences from LLM prompts only when a
frozen encoder, hard rule vetoes, a directional entailment check and a calibrated logistic risk
score all agree that the deleted sentence adds nothing. An optional PCA branch accelerates
candidate matching only where it is measured to help.

**Where the project stands and how to set it up on a new machine: [STATUS.md](STATUS.md).**

**Results and their caveats are in [RESULTS.md](RESULTS.md); full tables in
[results/tables.md](results/tables.md); figures in [figures/](figures/). Worked examples with screenshots:
[docs/showcase/](docs/showcase/). Lab notebook: [docs/LAB_NOTEBOOK.md](docs/LAB_NOTEBOOK.md).**

## The product: the AskWatt website

[askwatt-web/](askwatt-web/README.md) is a chat page for Claude with nothing to install. It highlights exact repeats in
every prompt so you can delete them, and suggests the lowest effort level that passed shared tests. Both checks run in
the browser. An optional [browser panel](askwatt-extension/README.md) opens the same tool beside a normal Claude chat. The paper is in [paper/askwatt/](paper/askwatt/AskWatt.pdf).

## Research tools: the full check in Claude Code or Python

```
/plugin marketplace add realpkim-gif/EcoPrompt
/plugin install ecoprompt@ecoprompt
```

Then `/ecoprompt <file>` or `/ecoprompt-gain`. See [ecoprompt-plugin/README.md](ecoprompt-plugin/README.md).
Without Claude Code: `pip install "ecoprompt @ git+https://github.com/realpkim-gif/EcoPrompt"`, then
`ecoprompt compress FILE --rag --show`.

Modes: `eco` (default, best for the environment) removes exact duplicates from every prompt and runs the full
check only on RAG context (`--rag`), where it saved 11% net energy on overlapping chunks; `super` (maximum token
and cost savings) runs the full check on every prompt, but uses more total electricity on non-RAG prompts.

## Layout

```
ecoprompt/            the method (importable package)
  text.py             structure-aware segmentation, protection, exact-duplicate removal
  encoder.py          frozen all-mpnet-base-v2 sentence encoder (d = 768)
  cosine.py           cosine similarity + full-dimensional greedy matching (standard branch)
  pca.py              offline PCA, reduced-space shortlist + full rescoring, crossover model
  vetoes.py           hard rule vetoes (numbers, units, negation, constraints, entities, identifiers)
  verifier.py         frozen NLI cross-encoder: directional entailment score
  risk.py             logistic deletion-risk model in PyTorch (BCE, L-BFGS)
  calibration.py      exact binomial threshold selection, Brier score, reliability
  pipeline.py         end-to-end compressor with the runtime gate
  tokens.py           token counting (tiktoken cl100k_base proxy)
  api.py / cli.py     public API and `ecoprompt` command
  mcp_server.py       MCP server used by the Claude Code plugin
  assets/             frozen risk model + measured energy constant shipped with the package
askwatt-web/          the AskWatt website: repeat removal, effort suggestions and a Claude chat (claude.ai artifact)
askwatt-extension/    optional browser panel, built from the website's files
ecoprompt-plugin/     Claude Code plugin (skill, /ecoprompt commands, MCP config)
tools/                label_tool.py (blind human labelling), make_showcase.py (examples + screenshots)
docs/                 showcase and lab notebook
experiments/          one script per experiment, run in order (logs/ and results/ are written)
tests/                unit tests for the paper's math (python -m pytest -q)
artifacts/            frozen artifacts: risk_model.json, gate.json, pca_k64.pt
dataRetrieval.py      downloads LongBench + SQuAD 2.0 (and optional local Claude Code prompts) to CSV
```

## Reproduce

```powershell
conda activate EcoPrompt
pip install -r requirements.txt
python experiments/e00_prepare_data.py      # prompts + source-disjoint train/calib/test splits
python experiments/e01_build_pairs.py       # MPNet embeddings, natural + synthetic candidate pairs
python experiments/e02_llm_variants.py     # paraphrase / compress / add-detail variants (Qwen2.5-3B)
python experiments/e03_features.py         # cosine, entailment, length, veto outcomes per pair
python experiments/e04_train_risk.py       # fit logistic risk (PyTorch), calibrate tau / lambda, test
python experiments/e05_pca_benchmark.py    # PCA variance, shortlist recall, latency, crossover, gate
python experiments/e06_end_to_end.py       # compress held-out prompts with every method + LLMLingua-2
python experiments/e07_quality.py          # downstream QA quality (local Qwen2.5-3B proxy)
python experiments/e08_report.py           # figures + results/tables.md
python experiments/e09_redundant_set.py    # high-redundancy held-out set (MS MARCO, Multi-News, RAG overlap)
python experiments/e09b_quality_local.py   # its downstream quality with the local model
python experiments/e10_energy.py           # measured GPU energy with / without EcoPrompt (NVML)
python experiments/e12_claude_quality.py run   # quality + exact token counts with the Claude API (needs credentials)
python experiments/e13_energy_projection.py    # energy figures + datacenter scenario
python experiments/e14_nli_ablation_energy.py  # no-NLI ablation: safety + EcoPrompt's own energy
python experiments/e14b_total_energy_measured.py  # measured total energy, short to long prompts
python experiments/e15_runtime_breakdown.py    # share of time per component
python tools/label_tool.py build           # human labelling page -> data/private/labeling/label.html
python tools/label_tool.py score labels_*.json   # human-label precision + agreement -> results/e11_human_labels.json
```

Natural training pairs were labeled by Claude (`label_source = claude`); the final test deletions were
human-verified (E11, RESULTS §15). Raw Claude Code prompts stay in `data/private/` (git-ignored).
