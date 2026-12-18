"""E07 - Downstream task quality on original vs compressed TEST prompts (paper 3.4).

Model: Qwen2.5-3B-Instruct, local, pure greedy decoding with chunked prefill, identical settings and output budget for all
methods (a documented proxy for Claude; no API key is used). Identical prompt texts are answered
once (cached by hash), so methods that delete nothing get exactly the baseline answer.
Metrics: SQuAD 2.0 exact match + token F1 (unanswerable handled), LongBench QA token F1.
Relative retention = 100 * Q_compressed / Q_original with a paired bootstrap 95% CI.
"""
import collections
import json
import re
import string
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt.config import DATA, DATA_CACHE, QA_LLM_NAME, SEED  # noqa: E402
from ecoprompt.logging_utils import Timer, get_logger, save_json, set_seed  # noqa: E402

log = get_logger("e07_quality")
DERIVED = DATA_CACHE / "derived"
E2E = DERIVED / "e2e"

INSTR = {
    "squad2": ("Answer the question using only the context. Reply with a short span copied from the context. "
               "If the context does not contain the answer, reply exactly: unanswerable"),
    "longbench": ("Answer the question based on the text below. Answer as concisely as possible, using a single "
                  "phrase or short sentence. If the question cannot be answered from the text, reply: unanswerable. "
                  "Do not explain."),
}


def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    pr, rc = same / len(p), same / len(g)
    return 2 * pr * rc / (pr + rc)


def score(source, pred, golds):
    pred = pred.strip()
    unans = normalize(pred) in ("unanswerable", "")
    if source == "squad2" and not golds:
        v = float(unans)
        return v, v
    if not golds:
        return float("nan"), float("nan")
    em = max(float(normalize(pred) == normalize(g)) for g in golds)
    return em, max(f1(pred, g) for g in golds)


def bootstrap_ratio(a, b, n=2000, seed=SEED):
    """Paired bootstrap CI of 100 * mean(b) / mean(a)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    ma, mb = a[idx].mean(1), b[idx].mean(1)
    ok = ma > 0
    r = 100 * mb[ok] / ma[ok]
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


@torch.inference_mode()
def greedy_answer(model, ids, eos, tok, max_new=40, chunk=1024):
    """Pure greedy decoding with CHUNKED prefill (1024-token chunks into a KV cache).

    Full-length prefill of a 4k-token prompt peaks at ~8.7 GB on Qwen2.5-3B and spills out of an 8 GB GPU;
    chunking keeps the peak low. No sampling, no repetition penalty: identical decoding for every method.
    """
    from transformers import DynamicCache
    cache = DynamicCache()
    for s in range(0, ids.shape[1], chunk):
        out = model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    gen = []
    for _ in range(max_new):
        if int(nxt) in eos:
            break
        gen.append(int(nxt))
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    return tok.decode(gen, skip_special_tokens=True).strip().split("\n")[0]


def main():
    set_seed()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    R = pd.read_csv(E2E / "e2e_rows.csv", keep_default_na=False)
    R = R[(R.split == "test") & R.source.isin(["squad2", "longbench"])]
    texts = json.loads((E2E / "texts.json").read_text(encoding="utf-8"))
    P = pd.read_csv(DATA / "prompts_public.csv", keep_default_na=False).set_index("id")
    tok = AutoTokenizer.from_pretrained(QA_LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(QA_LLM_NAME, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()

    jobs = R[["source", "text_hash"]].drop_duplicates()
    log.info("rows %d, unique prompt texts to answer: %d", len(R), len(jobs))
    chats = []
    for src, th in jobs.itertuples(index=False):
        msg = [{"role": "user", "content": f"{INSTR[src]}\n\n{texts[th]}\n\nAnswer:"}]
        chats.append((th, tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)))
    chats.sort(key=lambda x: len(x[1]))
    cache_path = E2E / "qa_answers_cache.json"          # resumable: answers keyed by prompt-text hash
    answers = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    chats = [c for c in chats if c[0] not in answers]
    log.info("cached answers: %d, to generate: %d", len(answers), len(chats))
    eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id]) | {tok.eos_token_id}
    with Timer() as t:
        for n_done, (th, chat) in enumerate(chats, 1):
            ids = tok(chat, return_tensors="pt").input_ids.to("cuda")
            answers[th] = greedy_answer(model, ids, eos, tok)
            if n_done % 50 == 0:
                log.info("  answered %d/%d (%.0fs)", n_done, len(chats), time.perf_counter() - t.t0)
                cache_path.write_text(json.dumps(answers), encoding="utf-8")
        cache_path.write_text(json.dumps(answers), encoding="utf-8")
    log.info("generation done in %.1fs", t.s)

    R = R.copy()
    R["answer"] = R.text_hash.map(answers)
    ems, f1s = [], []
    for row in R.itertuples():
        golds = json.loads(P.loc[row.prompt_id, "answers"])
        em, ff = score(row.source, row.answer, golds)
        ems.append(em); f1s.append(ff)
    R["em"], R["f1"] = ems, f1s
    R.to_csv(E2E / "quality_rows.csv", index=False)

    out = []
    for (src, ver), g in R.groupby(["source", "version"]):
        base = g[g.method == "none"].set_index("prompt_id")
        for m, gm in g.groupby("method"):
            gm = gm.set_index("prompt_id")
            gm = gm.loc[base.index.intersection(gm.index)]   # pair each compressed answer with its own baseline
            a, b = base.loc[gm.index, "f1"].values, gm["f1"].values
            q0, q1 = float(np.nanmean(a)), float(np.nanmean(b))
            lo, hi = bootstrap_ratio(a, b) if q0 > 0 else (float("nan"), float("nan"))
            red = 100 * (1 - gm.tokens_out.sum() / gm.tokens_in.sum())
            out.append({"source": src, "version": ver, "method": m, "n": int(len(gm)), "f1_original": q0,
                        "f1_compressed": q1, "em_compressed": float(np.nanmean(gm["em"])),
                        "em_original": float(np.nanmean(base.loc[gm.index, "em"])),
                        "retention_pct": 100 * q1 / q0 if q0 > 0 else float("nan"), "retention_ci95": [lo, hi],
                        "token_reduction_pct": red,
                        "answers_changed": int((base.loc[gm.index, "answer"].values != gm["answer"].values).sum())})
            log.info("%-9s %-9s %-20s n=%3d F1 %.3f -> %.3f retention %.1f%% [%.1f, %.1f] tokens -%.1f%%",
                     src, ver, m, len(gm), q0, q1, out[-1]["retention_pct"], lo, hi, red)
    save_json({"model": QA_LLM_NAME, "rows": out}, "e07_quality.json")


if __name__ == "__main__":
    main()
