"""E01 - Encode every eligible sentence and build candidate/reference pairs.

1. Natural pairs: run the standard greedy matcher with NO deletions on each prompt. Every later
   eligible sentence gets its closest previously retained sentence j* and cosine s_i*. These are
   the real decisions the pipeline faces (most are NOT redundant).
2. Synthetic pairs (ground truth by construction): pick source sentences S and create a
   candidate T that is either SAFE to delete given S (S entails T) or UNSAFE (T adds or changes
   information). Rule-based variants are made here; LLM variants (paraphrase / compress /
   add_detail) are filled in by e02_llm_variants.py.

Outputs (data_cache/derived, never committed):
   sentences.pt         embeddings + metadata for every eligible sentence (PCA fitting / benchmarks)
   natural_pairs.csv    all natural pairs with s >= 0.50
   synthetic_pairs.csv  source/candidate pairs with variant type and label
"""
import csv
import random
import re
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt.config import DATA, DATA_CACHE, PRIVATE, SEED  # noqa: E402
from ecoprompt.cosine import greedy_full, normalize_rows  # noqa: E402
from ecoprompt.encoder import encode  # noqa: E402
from ecoprompt.logging_utils import Timer, get_logger, save_json, set_seed  # noqa: E402
from ecoprompt.text import exact_dedup, segment  # noqa: E402
from ecoprompt import vetoes  # noqa: E402

log = get_logger("e01_build_pairs")
DERIVED = DATA_CACHE / "derived"
DERIVED.mkdir(parents=True, exist_ok=True)
# synthetic source sentences per prompt. CALIB/TEST are expanded (paper 3.4: "expand if needed")
# because the zero-failure exact test needs >= 299 safe deletions in a split.
K_PER_PROMPT = {"train": {"longbench": 6, "squad2": 2, "claude_code": 2},
                "calib": {"longbench": 14, "squad2": 3, "claude_code": 3},
                "test": {"longbench": 14, "squad2": 3, "claude_code": 3}}

SAFE_TYPES = {"paraphrase": 0.25, "compress": 0.10, "filler": 0.08, "surface": 0.07}
UNSAFE_TYPES = {"number": 0.10, "negation": 0.10, "entity": 0.08, "constraint": 0.07, "add_detail": 0.15}
LLM_TYPES = {"paraphrase", "compress", "add_detail"}

AUX = re.compile(r"\b(is|are|was|were|can|will|would|should|must|has|have|had|does|do|did|could|may|might)\b", re.I)
FLIP = [("must", "may"), ("always", "never"), ("at least", "at most"), ("before", "after"),
        ("more", "less"), ("increase", "decrease"), ("increased", "decreased"), ("higher", "lower"),
        ("larger", "smaller"), ("all", "some"), ("first", "last"), ("maximum", "minimum"),
        ("should", "should not"), ("only", "also")]
FILLERS = ["As noted, ", "To reiterate, ", "Again, ", "As mentioned earlier, ", "Note that ", "Recall that "]
LOWER_OK = {"the", "a", "an", "this", "that", "these", "those", "it", "in", "on", "at", "for", "when",
            "while", "if", "after", "before", "during", "there", "we", "they", "he", "she", "you", "i"}


def load_prompts() -> pd.DataFrame:
    a = pd.read_csv(DATA / "prompts_public.csv", keep_default_na=False)
    b = pd.read_csv(PRIVATE / "prompts_coding.csv", keep_default_na=False)
    return pd.concat([a, b], ignore_index=True)


# ---------------- rule-based variants ----------------
def v_number(s, rng):
    nums = list(re.finditer(r"(?<![\w.])\d+(?:\.\d+)?", s))
    if not nums:
        return None
    m = rng.choice(nums)
    x = m.group(0)
    if "." in x:
        new = f"{float(x) * rng.choice([1.5, 2, 0.5]):.{len(x.split('.')[1])}f}"
    else:
        v = int(x)
        new = str(v + rng.choice([1, 2, 3, 5, 10])) if v < 1000 or len(x) != 4 else str(v + rng.choice([1, 2, 5, 10]))
    if new == x:
        return None
    return s[:m.start()] + new + s[m.end():]


def v_negation(s, rng):
    if re.search(r"\bnot\b", s):
        return re.sub(r"\s*\bnot\b", "", s, count=1)
    m = AUX.search(s)
    if m:
        return s[:m.end()] + " not" + s[m.end():]
    first = s.split(" ", 1)
    lead = first[0].lower() if first[0].lower() in LOWER_OK else first[0]
    return "It is not the case that " + lead + (" " + first[1] if len(first) > 1 else "")


def v_entity(s, rng, pool):
    ents = [m for m in re.finditer(r"\b[A-Z][a-z]{2,}\b", s) if m.start() > 0 and m.group(0) not in vetoes.STOP_CAPS]
    others = [e for e in pool if e not in s]
    if not ents or not others:
        return None
    m = rng.choice(ents)
    return s[:m.start()] + rng.choice(others) + s[m.end():]


def v_constraint(s, rng):
    low = s.lower()
    opts = []
    for a, b in FLIP:
        for x, y in ((a, b), (b, a)):
            if re.search(rf"\b{re.escape(x)}\b", low):
                opts.append((x, y))
    if not opts:
        return None
    x, y = rng.choice(opts)
    return re.sub(rf"\b{re.escape(x)}\b", y, s, count=1, flags=re.I)


def v_filler(s, rng):
    first = s.split(" ", 1)
    lead = first[0].lower() if first[0].lower() in LOWER_OK else first[0]
    return rng.choice(FILLERS) + lead + (" " + first[1] if len(first) > 1 else "")


def v_surface(s, rng):
    t = s.rstrip(".!? ")
    t = re.sub(r"\bdo not\b", "don't", t)
    t = re.sub(r"\bis not\b", "isn't", t)
    t = re.sub(r"\s*,\s*", ", ", t)
    return t.lower() if rng.random() < 0.5 else t


def main():
    set_seed()
    rng = random.Random(SEED)
    P = load_prompts()
    log.info("prompts: %d", len(P))

    all_meta, all_text, per_prompt = [], [], {}
    for _, r in P.iterrows():
        segs = segment(r["context"])
        keep = exact_dedup(segs)
        idx = [i for i, s in enumerate(segs) if s.eligible and keep[i]]
        per_prompt[r["id"]] = (segs, idx)
        for i in idx:
            all_meta.append((r["id"], r["source"], r["split"], i))
            all_text.append(segs[i].core)
    log.info("eligible sentences after exact dedup: %d", len(all_text))
    with Timer() as t:
        X = encode(all_text, batch_size=128)
    log.info("encoded %d sentences in %.1fs (%.0f sent/s)", len(all_text), t.s, len(all_text) / t.s)
    torch.save({"X": X, "meta": all_meta, "text": all_text}, DERIVED / "sentences.pt")

    # natural pairs
    pos = 0
    nat = []
    for pid, (segs, idx) in per_prompt.items():
        n = len(idx)
        Xp = X[pos:pos + n]; pos += n
        if n < 2:
            continue
        V, nz = normalize_rows(Xp)
        mr = greedy_full(V, nonzero=nz)
        src, split = P.loc[P.id == pid, ["source", "split"]].iloc[0]
        for a in range(n):
            if mr.ref[a] >= 0 and mr.score[a] >= 0.5:
                nat.append(dict(pair_id=f"nat:{pid}:{idx[a]}", prompt_id=pid, source=src, split=split,
                                kind="natural", vtype="natural", ref_seg=idx[mr.ref[a]], cand_seg=idx[a],
                                ref=segs[idx[mr.ref[a]]].core, cand=segs[idx[a]].core,
                                cos_greedy=mr.score[a], label="", label_source=""))
    pd.DataFrame(nat).to_csv(DERIVED / "natural_pairs.csv", index=False)
    nat_df = pd.DataFrame(nat)
    log.info("natural pairs with s>=0.5: %d", len(nat_df))
    for lo, hi in [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]:
        log.info("  s in [%.1f,%.1f): %d", lo, hi, int(((nat_df.cos_greedy >= lo) & (nat_df.cos_greedy < hi)).sum()))

    # synthetic pairs
    types = {**SAFE_TYPES, **UNSAFE_TYPES}
    names, weights = list(types), list(types.values())
    syn = []
    for _, r in P.iterrows():
        segs, idx = per_prompt[r["id"]]
        cands = [i for i in idx if 6 <= len(segs[i].core.split()) <= 60]
        if not cands:
            continue
        pool = sorted({m for i in idx for m in re.findall(r"\b[A-Z][a-z]{2,}\b", segs[i].core)} - vetoes.STOP_CAPS)
        for i in rng.sample(cands, min(K_PER_PROMPT[r["split"]][r["source"]], len(cands))):
            S = segs[i].core
            vt = rng.choices(names, weights)[0]
            T = None
            for attempt in [vt, "negation"]:          # rule types fall back to negation if inapplicable
                vt = attempt
                if vt in LLM_TYPES:
                    T = ""                            # filled by e02
                elif vt == "number":
                    T = v_number(S, rng)
                elif vt == "negation":
                    T = v_negation(S, rng)
                elif vt == "entity":
                    T = v_entity(S, rng, pool)
                elif vt == "constraint":
                    T = v_constraint(S, rng)
                elif vt == "filler":
                    T = v_filler(S, rng)
                elif vt == "surface":
                    T = v_surface(S, rng)
                if T is not None:
                    break
            label = 0 if vt in SAFE_TYPES else 1      # y = 1 means deletion is UNSAFE
            syn.append(dict(pair_id=f"syn:{r['id']}:{i}", prompt_id=r["id"], source=r["source"],
                            split=r["split"], kind="synthetic", vtype=vt, ref_seg=i, cand_seg=-1,
                            ref=S, cand=T, label=label, label_source="construction"))
    syn_df = pd.DataFrame(syn)
    syn_df.to_csv(DERIVED / "synthetic_pairs.csv", index=False)
    log.info("synthetic pairs: %d (LLM pending: %d)", len(syn_df), int((syn_df.cand == "").sum()))
    log.info("by type: %s", syn_df.vtype.value_counts().to_dict())
    save_json({"n_sentences": len(all_text), "n_natural_pairs": len(nat_df),
               "natural_cos_hist": nat_df.cos_greedy.describe().to_dict(),
               "synthetic_by_type": syn_df.vtype.value_counts().to_dict(),
               "synthetic_by_split": syn_df.split.value_counts().to_dict()}, "e01_pairs_summary.json")


if __name__ == "__main__":
    main()
