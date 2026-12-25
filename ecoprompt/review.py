"""Review mode: EcoPrompt suggests repeated sentences, the user decides which ones to delete.

    from ecoprompt.review import suggest, apply_choices
    s = suggest(text, is_rag=True)                  # nothing is deleted yet
    r = apply_choices(text, [x["id"] for x in s["suggestions"] if user_says_delete(x)])

The suggestions are exactly what compress_text would delete, so the review never proposes anything that failed a
check. Exact copies start selected and reworded repeats start unselected: a reworded sentence goes only if the user
picks it. Applying the choices runs no model, so changing your mind costs no extra energy.
"""
import json
from pathlib import Path

from . import api
from .text import normalize_ws, reconstruct, segment
from .tokens import count_tokens

PAGE = Path(__file__).resolve().parent / "assets" / "review.html"


def suggest(text: str, mode: str = "eco", is_rag: bool = False, min_tokens: int | None = None) -> dict:
    """Same modes as compress_text: 'eco' (default) looks only for exact copies unless is_rag=True, 'super' always runs
    the full check, and text under min_tokens is only checked for exact copies."""
    mode = api.resolve_mode(mode)
    from .pipeline import Gate, Policy, compress
    floor = api.MIN_TOKENS if min_tokens is None else min_tokens
    n = count_tokens(text)
    full = (mode == "super" or is_rag) and n >= floor
    out = {"tokens_in": n, "mode": mode, "full_check": full, "suggestions": []}
    res = compress(text, "", Policy(kind="learned", risk=api._risk()) if full else Policy(kind="exact"), Gate())
    reworded = {d["cand"]: d for d in res.decisions if d["delete"]}
    first = {}
    for i, s in enumerate(res.segments):
        if s.eligible:
            first.setdefault(normalize_ws(s.text), i)
        if res.keep[i]:
            continue
        # a copy of a sentence that is itself a reworded repeat is judged like that sentence
        d = reworded.get(i) or reworded.get(first[normalize_ws(s.text)])
        ref = d["ref"] if d else first[normalize_ws(s.text)]
        out["suggestions"].append({
            "id": i, "type": "reworded" if d else "exact", "selected": d is None, "sentence": s.core,
            "already_said_in": res.segments[ref].core, "kept_id": ref, "tokens": count_tokens(s.text),
            "risk": round(d["p"], 4) if d else None})
    return out


def apply_choices(text: str, delete_ids, log: bool = True) -> dict:
    """Delete only the sentences the user picked (ids from suggest on the same text); everything else is unchanged."""
    segs = segment(text)
    ids = set(delete_ids)
    bad = sorted(i for i in ids if not (isinstance(i, int) and 0 <= i < len(segs) and segs[i].eligible))
    if bad:
        raise ValueError(f"not deletable sentence ids: {bad}")
    new = reconstruct(segs, [i not in ids for i in range(len(segs))])
    tin, tout = count_tokens(text), count_tokens(new)
    out = {"text": new, "tokens_in": tin, "tokens_out": tout, "tokens_saved": tin - tout, "deleted": len(ids),
           "reduction_pct": round(100 * (1 - tout / tin), 2) if tin else 0.0, "seconds": 0.0,
           "mode": "review"}
    if log:
        api._log(out)
    return out


def review_page(text: str, suggestions: dict, auto: bool = False) -> str:
    """One self-contained local HTML page with a checkbox for each suggestion. It loads and sends nothing.
    auto=True starts in automatic mode: every suggestion is deleted (the same result as compress_text) and listed,
    and the user can still put any sentence back."""
    data = {"segments": [s.text for s in segment(text)], "auto": auto, **suggestions}
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return PAGE.read_text(encoding="utf-8").replace("/*DATA*/null", blob)
