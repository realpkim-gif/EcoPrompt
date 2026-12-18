"""E09 - High-redundancy held-out test set + end-to-end compression (follow-up to E06).

E06 showed natural benchmark prompts have almost no deletable redundancy (0.45% tokens). This set contains
redundancy that occurs naturally in real LLM workloads - NOTHING is injected by us:

  msmarco     : MS MARCO v2.1 validation - a web query + its 10 retrieved passages (search/RAG context; many
                passages restate the same fact from different sites). QA, gold answers.
  multinews   : Multi-News test - 2-10 news articles on the same event (multi-source context). Task: summary,
                scored with ROUGE-L vs the human reference.
  rag_overlap : LongBench TEST documents split into retrieval chunks of 6 sentences with a 2-sentence overlap
                (the default overlapping-chunker setup of common RAG stacks), concatenated. QA, gold answers.

All frozen artefacts (tau, lambda, risk weights, gate) come from E04/E05; nothing is re-tuned on this set.
Methods: none | exact | learned (EcoPrompt) | llmlingua2@matched (same per-prompt token budget as EcoPrompt)
| llmlingua2@0.7.  Every semantic deletion is written out for human labelling (tools/label_tool.py).
"""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt.config import ARTIFACTS, DATA, DATA_CACHE, LLMLINGUA2_NAME, SEED  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json, set_seed  # noqa: E402
from ecoprompt.pipeline import Gate, Policy, compress  # noqa: E402
from ecoprompt.risk import RiskModel  # noqa: E402
from ecoprompt.text import segment  # noqa: E402
from ecoprompt.tokens import count_tokens  # noqa: E402

log = get_logger("e09_redundant_set")
OUT = DATA_CACHE / "derived" / "redundant"
OUT.mkdir(parents=True, exist_ok=True)
N = {"msmarco": 200, "multinews": 80, "rag_overlap": 60}
MAX_TOKENS = 6000


def h(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def build_msmarco(rng):
    p = hf_hub_download("microsoft/ms_marco", "v2.1/validation-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(p)
    df = df[df.answers.map(lambda a: len(a) > 0 and a[0] != "No Answer Present.")]
    df = df[df.passages.map(lambda p: len(p["passage_text"]) >= 8)]
    rows = []
    for _, r in df.sample(N["msmarco"], random_state=SEED).iterrows():
        ctx = "\n\n".join(t.strip() for t in r.passages["passage_text"])
        rows.append({"id": f"msmarco:{r.query_id}", "source": "msmarco", "task": "qa", "context": ctx,
                     "question": f"Question: {r.query}", "answers": json.dumps(list(r.answers))})
    return rows


def build_multinews(rng):
    src = Path(hf_hub_download("alexfabbri/multi_news", "data/test.src.cleaned", repo_type="dataset"))
    tgt = Path(hf_hub_download("alexfabbri/multi_news", "data/test.tgt", repo_type="dataset"))
    S = src.read_text(encoding="utf-8").splitlines()
    T = tgt.read_text(encoding="utf-8").splitlines()
    idx = list(range(len(S)))
    rng.shuffle(idx)
    rows = []
    for i in idx:
        docs = [d.replace("NEWLINE_CHAR", "\n").strip() for d in S[i].split("|||||") if d.strip()]
        if len(docs) < 2:
            continue
        ctx = "\n\n".join(docs)
        if not 600 <= count_tokens(ctx) <= MAX_TOKENS:
            continue
        rows.append({"id": f"multinews:{i}", "source": "multinews", "task": "summary", "context": ctx,
                     "question": "Write a concise summary (about 150 words) of the news story above.",
                     "answers": json.dumps([T[i].lstrip("– ").strip()])})
        if len(rows) == N["multinews"]:
            break
    return rows


def build_rag_overlap(rng, size=6, stride=4):
    P = pd.read_csv(DATA / "prompts_public.csv", keep_default_na=False)
    P = P[(P.split == "test") & (P.source == "longbench")]
    rows = []
    for _, r in P.sample(frac=1, random_state=SEED).iterrows():
        segs = [s.text for s in segment(r["context"])]
        chunks = ["".join(segs[i:i + size]).strip() for i in range(0, max(len(segs) - size + stride, 1), stride)]
        ctx = "\n\n".join(c for c in chunks if c)
        if count_tokens(ctx) > MAX_TOKENS:
            continue
        rows.append({"id": f"rag_overlap:{r['id']}", "source": "rag_overlap", "task": "qa", "context": ctx,
                     "question": r["question"], "answers": r["answers"]})
        if len(rows) == N["rag_overlap"]:
            break
    return rows


def main():
    set_seed()
    rng = random.Random(SEED)
    pp = OUT / "prompts.csv"
    if pp.exists():
        Pr = pd.read_csv(pp, keep_default_na=False)
    else:
        Pr = pd.DataFrame(build_msmarco(rng) + build_multinews(rng) + build_rag_overlap(rng))
        Pr["n_tokens"] = [count_tokens(c + "\n\n" + q) for c, q in zip(Pr.context, Pr.question)]
        Pr.to_csv(pp, index=False)
    log.info("prompts per source:\n%s", Pr.groupby("source").n_tokens.describe().round(0).to_string())

    rm = RiskModel.load(ARTIFACTS / "risk_model.json")
    methods = {"none": Policy(kind="none"), "exact": Policy(kind="exact"), "learned": Policy(kind="learned", risk=rm)}
    from llmlingua import PromptCompressor
    llm2 = PromptCompressor(model_name=LLMLINGUA2_NAME, use_llmlingua2=True,
                            device_map="cuda" if torch.cuda.is_available() else "cpu")

    rows, dels, texts = [], [], {}
    for k, r in enumerate(Pr.itertuples()):
        if k % 25 == 0:
            log.info("prompt %d/%d", k, len(Pr))
        res_by = {}
        for m, pol in methods.items():
            res = compress(r.context, r.question, pol, Gate())
            res_by[m] = res
            row = {"prompt_id": r.id, "source": r.source, "task": r.task, "method": m, "tokens_in": res.tokens_in,
                   "tokens_out": res.tokens_out, "exact_removed": res.counts["exact_removed"],
                   "semantic_removed": res.counts["semantic_removed"], "n_eligible": res.counts["eligible"],
                   **{f"t_{a}": b for a, b in res.timings.items()}, "text_hash": h(res.text)}
            rows.append(row)
            texts[row["text_hash"]] = res.text
            if m == "learned":
                for d in res.decisions:
                    if d["delete"]:
                        ref, cand = res.segments[d["ref"]].core, res.segments[d["cand"]].core
                        dels.append({"prompt_id": r.id, "source": r.source, "ref": ref, "cand": cand,
                                     "cos": d["cos"], "ent": d["ent"], "p": d["p"],
                                     "key": hashlib.sha1((ref + "||" + cand).encode()).hexdigest()[:12]})
        full = r.context.rstrip() + "\n\n" + r.question
        eco_rate = res_by["learned"].tokens_out / res_by["learned"].tokens_in
        for name, rate in (("llmlingua2@matched", eco_rate), ("llmlingua2@0.7", 0.7)):
            if rate >= 0.999:          # EcoPrompt removed nothing: matched baseline = original prompt
                out, dt = full, 0.0
            else:
                ctx_rate = max(0.05, 1 - (1 - rate) * count_tokens(full) / max(count_tokens(r.context), 1))
                t0 = time.perf_counter()
                out = llm2.compress_prompt(r.context, rate=ctx_rate, force_tokens=["\n", "?", ".", "!"],
                                           drop_consecutive=True)["compressed_prompt"].rstrip() + "\n\n" + r.question
                dt = time.perf_counter() - t0
            row = {"prompt_id": r.id, "source": r.source, "task": r.task, "method": name,
                   "tokens_in": count_tokens(full), "tokens_out": count_tokens(out), "t_total": dt,
                   "text_hash": h(out)}
            rows.append(row)
            texts[row["text_hash"]] = out

    R = pd.DataFrame(rows)
    R.to_csv(OUT / "e2e_rows.csv", index=False)
    pd.DataFrame(dels).to_csv(OUT / "deletions.csv", index=False)
    (OUT / "texts.json").write_text(json.dumps(texts), encoding="utf-8")
    agg = R.groupby(["source", "method"]).agg(prompts=("prompt_id", "size"), tokens_in=("tokens_in", "sum"),
                                              tokens_out=("tokens_out", "sum"), t_mean=("t_total", "mean"),
                                              semantic=("semantic_removed", "sum"), exact=("exact_removed", "sum"))
    agg = agg.reset_index()
    agg["token_reduction_pct"] = 100 * (1 - agg.tokens_out / agg.tokens_in)
    per = R[R.method == "learned"].assign(red=lambda d: 100 * (1 - d.tokens_out / d.tokens_in))
    dist = per.groupby("source").red.describe(percentiles=[.5, .9]).round(2)
    log.info("\n%s\nper-prompt EcoPrompt reduction %%:\n%s", agg.round(3).to_string(), dist.to_string())
    save_json({"n": Pr.source.value_counts().to_dict(), "aggregate": agg.to_dict(orient="records"),
               "per_prompt_reduction": dist.reset_index().to_dict(orient="records"),
               "semantic_deletions": len(dels)}, "e09_redundant_summary.json")


if __name__ == "__main__":
    main()
