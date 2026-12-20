"""Public, stable entry point: compress a prompt with the frozen, calibrated EcoPrompt rule.

    from ecoprompt.api import compress_text
    r = compress_text(open("notes.txt").read())
    print(r["text"], r["tokens_saved"])

Only whole sentences are deleted, and only when (1) a kept sentence is a cosine near-duplicate, (2) the hard
vetoes pass (numbers, negation, entities, units, modal constraints), (3) the NLI model says the kept sentence
entails the deleted one, and (4) the calibrated risk p <= lambda. Code blocks, inline code, URLs/paths, quotes
and the question/instruction are never touched. The default thresholds are the ones calibrated in the paper
(precision >= 95% at 95% confidence on held-out data); nothing is learned from your text.
"""
import json
import os
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
LEDGER = Path(os.environ.get("ECOPROMPT_HOME", Path.home() / ".ecoprompt")) / "ledger.jsonl"
MIN_TOKENS = int(os.environ.get("ECOPROMPT_MIN_TOKENS", "300"))   # below this, overhead > expected saving

# Deployment modes (paper, Section 3.5).
#   eco    (default, best for the environment) removes exact duplicates from every prompt (no neural model,
#          never cost energy) and runs the full check (MPNet + NLI + risk) only on RAG context, marked by the
#          caller with is_rag=True: the workload where it saved net energy (11% on overlapping retrieved chunks).
#   super  (maximum token and API cost savings) runs the full check on every prompt. On ordinary prompts it saves
#          0.6-3.3% of cost and the data center processes fewer tokens, but EcoPrompt's own models used more
#          electricity than they saved (4-10% more in total, measured).
MODES = ("eco", "super")
ALIASES = {"safe": "super", "cost-saver": "super"}          # earlier names
SUPER_NOTE = ("super mode: on prompts that are not RAG context, EcoPrompt's own models use more electricity than "
              "the answering model saves (measured 4-10% more in total); estimated_energy_saved_Wh counts only "
              "the answering model.")


def resolve_mode(mode: str) -> str:
    m = ALIASES.get(mode, mode)
    if m not in MODES:
        raise ValueError(f"unknown mode {mode!r}; use 'eco' (RAG context only) or 'super' (every prompt)")
    return m


@lru_cache(maxsize=1)
def _risk():
    from .risk import RiskModel
    return RiskModel.load(ASSETS / "risk_model.json")


@lru_cache(maxsize=1)
def energy_model() -> dict:
    p = ASSETS / "energy.json"
    return json.loads(p.read_text()) if p.exists() else {}


def compress_text(text: str, question: str = "", mode: str = "eco", is_rag: bool = False,
                  min_tokens: int | None = None, log: bool = True) -> dict:
    """mode: 'eco' (default) removes exact duplicates from every prompt and runs the full check only when
    is_rag=True (retrieved RAG context) | 'super' runs the full check on every prompt (more token and cost savings,
    but more total electricity on non-RAG prompts). 'safe' and 'cost-saver' are earlier names for 'super'.
    Inputs under min_tokens get exact deduplication only. result['skipped'] says why the full check did not run."""
    mode = resolve_mode(mode)
    from .pipeline import Gate, Policy, compress
    from .tokens import count_tokens
    t0 = time.perf_counter()
    n = count_tokens(text)
    floor = MIN_TOKENS if min_tokens is None else min_tokens
    if mode == "eco" and not is_rag:
        skipped = "eco mode: not RAG context, so exact duplicates only (mode='super' runs the full check)"
    elif n < floor:
        skipped = f"under {floor} tokens: exact duplicates only, the full check is not worth the compute"
    else:
        skipped = ""
    pol = Policy(kind="exact") if skipped else Policy(kind="learned", risk=_risk())
    res = compress(text, question, pol, Gate())
    deletions = []
    for d in res.decisions:
        if d["delete"]:
            deletions.append({"deleted": res.segments[d["cand"]].core, "kept": res.segments[d["ref"]].core,
                              "cosine": round(d["cos"], 3), "entailment": None if d["ent"] is None else round(d["ent"], 3),
                              "risk": None if d["p"] is None else round(d["p"], 4)})
    exact = [s.core for s, k in zip(res.segments, res.keep) if not k and s.core not in {x["deleted"] for x in deletions}]
    out = {"text": res.text, "tokens_in": res.tokens_in, "tokens_out": res.tokens_out,
           "tokens_saved": res.tokens_in - res.tokens_out,
           "reduction_pct": round(100 * (1 - res.tokens_out / res.tokens_in), 2) if res.tokens_in else 0.0,
           "exact_duplicates_removed": exact, "semantic_deletions": deletions,
           "seconds": round(time.perf_counter() - t0, 3), "skipped": skipped, "mode": mode,
           "token_counter": "tiktoken cl100k_base (proxy for Claude's tokenizer)"}
    em = energy_model()
    if em:
        out["estimated_energy_saved_Wh"] = round(out["tokens_saved"] / 1000 * em["wh_per_1k_input_tokens"], 5)
    if mode == "super" and not skipped and not is_rag:
        out["energy_note"] = SUPER_NOTE
    if log:
        _log(out)
    return out


def _log(r: dict):
    try:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a", encoding="utf-8") as f:   # numbers only - never the text itself
            f.write(json.dumps({"t": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "in": r["tokens_in"], "out": r["tokens_out"], "sec": r["seconds"],
                                "mode": r["mode"]}) + "\n")
    except OSError:
        pass


def savings_report(price_per_mtok: float = 4.0) -> dict:
    """Totals from the local ledger (~/.ecoprompt/ledger.jsonl). Stores token counts only, never text."""
    rows = []
    if LEDGER.exists():
        rows = [json.loads(l) for l in LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()]
    tin, tout = sum(r["in"] for r in rows), sum(r["out"] for r in rows)
    em = energy_model()
    rep = {"calls": len(rows), "tokens_in": tin, "tokens_out": tout, "tokens_saved": tin - tout,
           "reduction_pct": round(100 * (1 - tout / tin), 2) if tin else 0.0,
           "usd_saved_at_price": round((tin - tout) * price_per_mtok / 1e6, 4), "price_per_mtok": price_per_mtok,
           "compute_seconds": round(sum(r["sec"] for r in rows), 1)}
    by_mode = {}
    for r in rows:
        m = r.get("mode", "unknown")
        by_mode[m] = by_mode.get(m, 0) + r["in"] - r["out"]
    rep["tokens_saved_by_mode"] = by_mode
    if em:
        rep["estimated_energy_saved_Wh"] = round((tin - tout) / 1000 * em["wh_per_1k_input_tokens"], 4)
        rep["energy_assumption"] = em["source"]
    return rep
