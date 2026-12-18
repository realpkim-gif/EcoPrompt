"""E12 - Downstream quality with the REAL Claude API (replaces the local Qwen proxy of E07 as the headline).

    python experiments/e12_claude_quality.py estimate   # jobs + token/cost estimate, no API calls
    python experiments/e12_claude_quality.py run        # submit Message Batches, wait, collect, score

Every unique prompt text (original and each compressed version) from
  E06  test split: SQuAD 2.0 + LongBench, natural and injected-redundancy versions, all methods
  E09  high-redundancy set: MS MARCO, Multi-News (summaries), RAG-overlap
is answered ONCE by Claude through the Message Batches API (50% price; identical settings for every method).
Reported per method: answer quality (SQuAD/LongBench/MS MARCO token F1, Multi-News ROUGE-L), retention with paired
bootstrap CI, and the EXACT Claude input-token count from `usage.input_tokens` (replacing the tiktoken proxy),
so token reduction and dollar cost are measured on Claude's own tokenizer.
Refusals / errors are counted and excluded pairwise (reported). Server-side `fallbacks` cannot be used in batches.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e07_quality import INSTR, bootstrap_ratio, score  # noqa: E402
from ecoprompt.config import DATA, DATA_CACHE  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json  # noqa: E402
from ecoprompt.tokens import count_tokens  # noqa: E402

log = get_logger("e12_claude_quality")
MODEL = "claude-opus-5-5"
EFFORT = "low"                       # short factual answers; same effort for every method
PRICE_IN, PRICE_OUT = 4.0, 20.0      # USD / 1M tokens, Claude Opus 5.5 standard (batch = 50%)
D = DATA_CACHE / "derived"
OUT = D / "claude"
OUT.mkdir(parents=True, exist_ok=True)
INSTR = {**INSTR,
         "msmarco": ("Answer the question using the passages below. Answer in one short sentence. If the passages "
                     "do not contain the answer, reply: unanswerable"),
         "rag_overlap": INSTR["longbench"],
         "multinews": "Summarize the news articles below in about 150 words, as one paragraph of plain prose."}
E06_METHODS = ["none", "exact", "cosine", "fixed", "learned", "llmlingua2@0.9", "llmlingua2@0.7"]


def load_rows():
    a = pd.read_csv(D / "e2e" / "e2e_rows.csv", keep_default_na=False)
    a = a[(a.split == "test") & a.source.isin(["squad2", "longbench"]) & a.method.isin(E06_METHODS)]
    a = a.assign(set="e06", task="qa")[["set", "prompt_id", "source", "version", "method", "task", "text_hash"]]
    ta = json.loads((D / "e2e" / "texts.json").read_text(encoding="utf-8"))
    b = pd.read_csv(D / "redundant" / "e2e_rows.csv", keep_default_na=False)
    b = b.assign(set="e09", version="natural")[["set", "prompt_id", "source", "version", "method", "task", "text_hash"]]
    tb = json.loads((D / "redundant" / "texts.json").read_text(encoding="utf-8"))
    R = pd.concat([a, b], ignore_index=True)
    texts = {**ta, **tb}
    gold = pd.concat([pd.read_csv(DATA / "prompts_public.csv", keep_default_na=False)[["id", "answers"]],
                      pd.read_csv(D / "redundant" / "prompts.csv", keep_default_na=False)[["id", "answers"]]])
    return R, texts, dict(zip(gold.id, gold.answers))


def jobs_from(R, texts):
    J = R[["source", "text_hash"]].drop_duplicates()
    out = []
    for src, th in J.itertuples(index=False):
        out.append({"custom_id": f"{src}-{th}", "source": src, "text_hash": th,
                    "prompt": f"{INSTR[src]}\n\n{texts[th]}\n\nAnswer:" if src != "multinews"
                    else f"{INSTR[src]}\n\n{texts[th]}"})
    return out


def estimate(jobs):
    tin = sum(count_tokens(j["prompt"]) for j in jobs)
    tout = sum(400 if j["source"] == "multinews" else 120 for j in jobs)   # answer + low-effort thinking, rough
    cost = 0.5 * (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
    log.info("jobs %d | ~%.2fM input tokens (tiktoken proxy) | est. batch cost ~$%.2f (model %s)",
             len(jobs), tin / 1e6, cost, MODEL)
    return cost


def run_batches(jobs):
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = anthropic.Anthropic()
    cache_p = OUT / "answers.json"
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    ids_p = OUT / "batch_ids.json"
    batch_ids = json.loads(ids_p.read_text()) if ids_p.exists() else []
    todo = [j for j in jobs if j["custom_id"] not in cache]
    if todo and not batch_ids:
        for s in range(0, len(todo), 5000):
            reqs = [Request(custom_id=j["custom_id"], params=MessageCreateParamsNonStreaming(
                model=MODEL, max_tokens=8000 if j["source"] == "multinews" else 4000,
                output_config={"effort": EFFORT},
                messages=[{"role": "user", "content": j["prompt"]}])) for j in todo[s:s + 5000]]
            b = client.messages.batches.create(requests=reqs)
            batch_ids.append(b.id)
            log.info("submitted batch %s (%d requests)", b.id, len(reqs))
        ids_p.write_text(json.dumps(batch_ids))
    for bid in batch_ids:
        while True:
            b = client.messages.batches.retrieve(bid)
            if b.processing_status == "ended":
                break
            log.info("batch %s: %s (processing %d, succeeded %d)", bid, b.processing_status,
                     b.request_counts.processing, b.request_counts.succeeded)
            time.sleep(60)
        for r in client.messages.batches.results(bid):
            if r.result.type == "succeeded":
                m = r.result.message
                txt = "".join(blk.text for blk in m.content if blk.type == "text").strip()
                cache[r.custom_id] = {"answer": txt, "stop_reason": m.stop_reason,
                                      "input_tokens": m.usage.input_tokens, "output_tokens": m.usage.output_tokens}
            else:
                cache[r.custom_id] = {"answer": None, "stop_reason": r.result.type, "input_tokens": None,
                                      "output_tokens": None}
        cache_p.write_text(json.dumps(cache), encoding="utf-8")
    return cache


def rougeL(pred, golds):
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return max(sc.score(g, pred)["rougeL"].fmeasure for g in golds)


def evaluate(R, cache, gold):
    R = R.copy()
    cid = R.source + "-" + R.text_hash
    R["answer"] = cid.map(lambda c: cache.get(c, {}).get("answer"))
    R["stop_reason"] = cid.map(lambda c: cache.get(c, {}).get("stop_reason"))
    R["claude_in"] = cid.map(lambda c: cache.get(c, {}).get("input_tokens"))
    R["claude_out"] = cid.map(lambda c: cache.get(c, {}).get("output_tokens"))
    q = []
    for r in R.itertuples():
        if r.answer is None or r.stop_reason not in ("end_turn", "max_tokens"):
            q.append(np.nan)
            continue
        golds = json.loads(gold[r.prompt_id])
        if r.source == "multinews":
            q.append(rougeL(r.answer, golds))
        else:
            src = "squad2" if r.source == "squad2" else "longbench"
            q.append(score(src, r.answer, golds)[1])
    R["quality"] = q
    R.to_csv(OUT / "quality_rows.csv", index=False)
    rows = []
    for (st, src, ver), g in R.groupby(["set", "source", "version"]):
        base = g[g.method == "none"].set_index("prompt_id")
        for m, gm in g.groupby("method"):
            gm = gm.set_index("prompt_id")
            idx = base.index.intersection(gm.index)
            ok = idx[base.loc[idx, "quality"].notna().values & gm.loc[idx, "quality"].notna().values]
            a, b = base.loc[ok, "quality"].values.astype(float), gm.loc[ok, "quality"].values.astype(float)
            q0, q1 = float(a.mean()), float(b.mean())
            lo, hi = bootstrap_ratio(a, b) if q0 > 0 else (np.nan, np.nan)
            cin0, cin1 = base.loc[ok, "claude_in"].sum(), gm.loc[ok, "claude_in"].sum()
            cost = lambda x: float((x.claude_in.sum() * PRICE_IN + x.claude_out.sum() * PRICE_OUT) / 1e6)  # noqa: E731
            rows.append({"set": st, "source": src, "version": ver, "method": m, "n": int(len(ok)),
                         "excluded": int(len(idx) - len(ok)),
                         "metric": "rougeL" if src == "multinews" else "F1", "q_original": q0, "q_compressed": q1,
                         "retention_pct": 100 * q1 / q0 if q0 > 0 else np.nan, "retention_ci95": [lo, hi],
                         "claude_input_reduction_pct": 100 * (1 - cin1 / cin0) if cin0 else np.nan,
                         "cost_original_usd": cost(base.loc[ok]), "cost_compressed_usd": cost(gm.loc[ok])})
            log.info("%s %-11s %-9s %-18s n=%3d %s %.3f -> %.3f ret %.1f%% [%.1f,%.1f] claude-tokens -%.2f%%",
                     st, src, ver, m, len(ok), rows[-1]["metric"], q0, q1, rows[-1]["retention_pct"], lo, hi,
                     rows[-1]["claude_input_reduction_pct"])
    refusals = int((R.drop_duplicates("text_hash").stop_reason == "refusal").sum())
    save_json({"model": MODEL, "effort": EFFORT, "api": "Message Batches", "refusals": refusals, "rows": rows},
              "e12_claude_quality.json")


def main():
    R, texts, gold = load_rows()
    jobs = jobs_from(R, texts)
    estimate(jobs)
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        cache = run_batches(jobs)
        evaluate(R, cache, gold)


if __name__ == "__main__":
    main()
