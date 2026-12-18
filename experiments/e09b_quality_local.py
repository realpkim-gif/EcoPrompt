"""E09b - Local-model answer quality on the high-redundancy set (E09), same protocol as E07.

Qwen2.5-3B-Instruct, pure greedy, chunked prefill. QA (MS MARCO, RAG-overlap): token F1, first line, <= 40 tokens.
Multi-News: summary <= 220 tokens, ROUGE-L vs the reference. Retention = 100 * Q_method / Q_original, paired
bootstrap 95% CI. The Claude API version of this table is E12.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e07_quality import bootstrap_ratio, score  # noqa: E402
from e12_claude_quality import INSTR, rougeL  # noqa: E402
from ecoprompt.config import DATA_CACHE, QA_LLM_NAME  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json, set_seed  # noqa: E402

log = get_logger("e09b_quality_local")
D = DATA_CACHE / "derived" / "redundant"


@torch.inference_mode()
def generate(model, ids, eos, tok, max_new, chunk=1024):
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
    return tok.decode(gen, skip_special_tokens=True).strip()


def main():
    set_seed()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    R = pd.read_csv(D / "e2e_rows.csv", keep_default_na=False)
    texts = json.loads((D / "texts.json").read_text(encoding="utf-8"))
    gold = pd.read_csv(D / "prompts.csv", keep_default_na=False).set_index("id").answers
    tok = AutoTokenizer.from_pretrained(QA_LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(QA_LLM_NAME, dtype=torch.bfloat16, device_map="cuda",
                                                 use_kernels=False).eval()
    eos = {tok.eos_token_id} | set(model.generation_config.eos_token_id if isinstance(
        model.generation_config.eos_token_id, list) else [model.generation_config.eos_token_id])
    cache_p = D / "qwen_answers.json"
    ans = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    jobs = R[["source", "text_hash"]].drop_duplicates()
    log.info("unique texts %d, cached %d", len(jobs), sum(f"{s}-{t}" in ans for s, t in jobs.itertuples(index=False)))
    for k, (src, th) in enumerate(jobs.itertuples(index=False)):
        key = f"{src}-{th}"
        if key in ans:
            continue
        body = f"{INSTR[src]}\n\n{texts[th]}" + ("" if src == "multinews" else "\n\nAnswer:")
        ids = tok(tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                          add_generation_prompt=True), return_tensors="pt").input_ids.cuda()
        out = generate(model, ids, eos, tok, 220 if src == "multinews" else 40)
        ans[key] = out if src == "multinews" else out.split("\n")[0]
        if k % 50 == 0:
            log.info("  %d/%d", k, len(jobs))
            cache_p.write_text(json.dumps(ans), encoding="utf-8")
    cache_p.write_text(json.dumps(ans), encoding="utf-8")
    R["answer"] = [ans[f"{s}-{t}"] for s, t in zip(R.source, R.text_hash)]
    R["quality"] = [rougeL(a, json.loads(gold[p])) if s == "multinews" else score("longbench", a, json.loads(gold[p]))[1]
                    for a, s, p in zip(R.answer, R.source, R.prompt_id)]
    rows = []
    for src, g in R.groupby("source"):
        base = g[g.method == "none"].set_index("prompt_id")
        for m, gm in g.groupby("method"):
            gm = gm.set_index("prompt_id").loc[base.index]
            a, b = base.quality.values, gm.quality.values
            lo, hi = bootstrap_ratio(a, b)
            rows.append({"source": src, "method": m, "n": len(gm), "metric": "rougeL" if src == "multinews" else "F1",
                         "q_original": float(a.mean()), "q_compressed": float(b.mean()),
                         "retention_pct": float(100 * b.mean() / a.mean()), "retention_ci95": [lo, hi],
                         "token_reduction_pct": float(100 * (1 - gm.tokens_out.sum() / gm.tokens_in.sum()))})
            log.info("%-11s %-18s n=%3d %.3f -> %.3f ret %.1f%% [%.1f, %.1f] tokens -%.1f%%", src, m, len(gm),
                     a.mean(), b.mean(), rows[-1]["retention_pct"], lo, hi, rows[-1]["token_reduction_pct"])
    save_json({"model": QA_LLM_NAME, "rows": rows}, "e09b_quality_local.json")


if __name__ == "__main__":
    main()
