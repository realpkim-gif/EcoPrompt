"""Shared paths, model names and constants for every EcoPrompt experiment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_CACHE = ROOT / "data_cache"
DATA = ROOT / "data"            # derived datasets (pairs, splits, labels)
PRIVATE = DATA / "private"      # never committed (raw Claude Code history)
RESULTS = ROOT / "results"      # JSON / CSV results
FIGURES = ROOT / "figures"
LOGS = ROOT / "logs"
ARTIFACTS = ROOT / "artifacts"  # frozen model artifacts (risk weights, PCA basis, gate)

if (ROOT / "experiments").is_dir():      # research checkout only; an installed package creates nothing
    for _p in (DATA, PRIVATE, RESULTS, FIGURES, LOGS, ARTIFACTS):
        _p.mkdir(parents=True, exist_ok=True)

SEED = 42

# Paper Section 3.1 / 3.2
ENCODER_NAME = "sentence-transformers/all-mpnet-base-v2"   # d = 768, 12 layers
NLI_NAME = "cross-encoder/nli-MiniLM2-L6-H768"             # premise = retained, hypothesis = candidate
EMBED_DIM = 768

# Downstream quality model (local proxy for Claude; see RESULTS.md)
QA_LLM_NAME = "Qwen/Qwen2.5-3B-Instruct"
EXTRACTIVE_QA_NAME = "deepset/roberta-base-squad2"

# LLMLingua-2 baseline
LLMLINGUA2_NAME = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"

# Cosine screening grid G (paper: 0.50 to 0.99 step 0.01)
SCREEN_GRID = [round(0.50 + 0.01 * i, 2) for i in range(50)]
TARGET_P = 0.99   # H0: p <= 0.99
ALPHA = 0.05

# Illustrative prices (USD per million tokens) used ONLY for the cost formula in Section 3.5.
PRICE_IN = 3.0
PRICE_OUT = 15.0
