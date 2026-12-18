# EcoPrompt

Verified semantic prompt compression: remove redundant sentences from LLM prompts only when a
frozen encoder, hard rule vetoes, a directional entailment check and a calibrated logistic risk
score all agree that the deleted sentence adds nothing. An optional PCA branch accelerates
candidate matching only where it is measured to help.

**Results and their caveats are in [RESULTS.md](RESULTS.md); full tables in
[results/tables.md](results/tables.md); figures in [figures/](figures/).**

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
```

Natural candidate pairs were labeled by Claude (`label_source = claude`) and are **not yet
human-verified**; see RESULTS.md. Raw Claude Code prompts stay in `data/private/` (git-ignored).
