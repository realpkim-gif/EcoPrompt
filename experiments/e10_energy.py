"""E10 - Measured GPU energy with vs without EcoPrompt (and EcoPrompt's own energy overhead).

Hardware counter: NVML total-energy (mJ) of the local GPU, read before/after each operation.
For each sampled prompt of the high-redundancy set (E09) we measure, on the SAME GPU:
  E_llm(original)    Qwen2.5-3B-Instruct prefill + exactly DECODE_TOKENS greedy tokens (EOS ignored, so the output
                     length is identical and only the INPUT length differs between the two runs)
  E_llm(compressed)  same, on the EcoPrompt output
  E_eco              EcoPrompt compress() of the original prompt (MPNet + NLI on GPU; CPU energy is NOT included -
                     NVML sees the GPU only; wall time and process CPU time are recorded instead)
Each value is the median of REPS repetitions; idle GPU power is measured and reported so both total and
idle-subtracted ("dynamic") energy are available. Net saving = E_llm(orig) - E_llm(comp) - E_eco.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pynvml
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt.config import ARTIFACTS, DATA_CACHE, QA_LLM_NAME, SEED  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json, set_seed  # noqa: E402
from ecoprompt.pipeline import Gate, Policy, compress  # noqa: E402
from ecoprompt.risk import RiskModel  # noqa: E402

log = get_logger("e10_energy")
D = DATA_CACHE / "derived" / "redundant"
PER_SOURCE = 40
REPS = 3
DECODE_TOKENS = 32


class Meter:
    def __init__(self):
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.name = pynvml.nvmlDeviceGetName(self.h)

    def measure(self, fn):
        torch.cuda.synchronize()
        c0, e0, t0 = psutil.Process().cpu_times(), pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h), time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        t1, e1, c1 = time.perf_counter(), pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h), psutil.Process().cpu_times()
        return out, (e1 - e0) / 1000.0, t1 - t0, (c1.user + c1.system) - (c0.user + c0.system)

    def idle_watts(self, secs=10):
        torch.cuda.synchronize()
        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
        time.sleep(secs)
        return (pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h) - e0) / 1000.0 / secs


@torch.inference_mode()
def run_llm(model, ids, chunk=1024):
    from transformers import DynamicCache
    cache = DynamicCache()
    for s in range(0, ids.shape[1], chunk):
        out = model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    for _ in range(DECODE_TOKENS):     # fixed output length: isolate the effect of input length
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)


def main():
    set_seed()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    P = pd.read_csv(D / "prompts.csv", keep_default_na=False)
    R = pd.read_csv(D / "e2e_rows.csv", keep_default_na=False)
    texts = json.loads((D / "texts.json").read_text(encoding="utf-8"))
    eco = R[R.method == "learned"].set_index("prompt_id")
    # stratified sample, then make sure every prompt with a deletion is included (they carry the savings)
    S = P.groupby("source").sample(n=PER_SOURCE, random_state=SEED).assign(random_sample=True)
    changed = set(eco.index[eco.tokens_out < eco.tokens_in])
    S = pd.concat([S, P[P.id.isin(changed) & ~P.id.isin(S.id)].assign(random_sample=False)])
    log.info("prompts: %d (%d with deletions)", len(S), S.id.isin(changed).sum())

    rm = RiskModel.load(ARTIFACTS / "risk_model.json")
    pol = Policy(kind="learned", risk=rm)
    meter = Meter()
    tok = AutoTokenizer.from_pretrained(QA_LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(QA_LLM_NAME, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    compress(S.iloc[0].context, S.iloc[0].question, pol, Gate())                  # warm up encoder + NLI
    run_llm(model, tok("warm up " * 200, return_tensors="pt").input_ids.cuda())
    idle = meter.idle_watts()
    log.info("GPU %s idle %.2f W", meter.name, idle)

    def llm_energy(text, src):
        from e07_quality import INSTR
        instr = INSTR.get(src, INSTR["longbench"])
        msg = [{"role": "user", "content": f"{instr}\n\n{text}\n\nAnswer:"}]
        ids = tok(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True),
                  return_tensors="pt").input_ids.cuda()
        ms = [meter.measure(lambda: run_llm(model, ids))[1:] for _ in range(REPS)]
        e, t, _ = np.median(np.array(ms), 0)
        return ids.shape[1], e, t

    rows = []
    for k, r in enumerate(S.itertuples()):
        if k % 20 == 0:
            log.info("prompt %d/%d", k, len(S))
        orig = r.context.rstrip() + "\n\n" + r.question
        comp = texts[eco.loc[r.id, "text_hash"]]
        ms = [meter.measure(lambda: compress(r.context, r.question, pol, Gate()))[1:] for _ in range(REPS)]
        e_eco, t_eco, cpu_eco = np.median(np.array(ms), 0)
        n0, e0, t0 = llm_energy(orig, r.source)
        n1, e1, t1 = (n0, e0, t0) if comp == orig else llm_energy(comp, r.source)
        rows.append({"prompt_id": r.id, "source": r.source, "random_sample": r.random_sample, "qwen_tokens_orig": n0, "qwen_tokens_comp": n1,
                     "E_llm_orig_J": e0, "E_llm_comp_J": e1, "t_llm_orig_s": t0, "t_llm_comp_s": t1,
                     "E_eco_J": e_eco, "t_eco_s": t_eco, "cpu_eco_s": cpu_eco,
                     "E_llm_orig_dyn_J": e0 - idle * t0, "E_llm_comp_dyn_J": e1 - idle * t1,
                     "E_eco_dyn_J": e_eco - idle * t_eco})
    E = pd.DataFrame(rows)
    E.to_csv(Path("results") / "e10_energy_rows.csv", index=False)
    summarize(E, meter.name, idle)


def summarize(E, gpu, idle):
    """Fits + per-source totals. 'random' = stratified random sample (representative of the workload);
    'with_deletions' = every prompt where EcoPrompt removed something."""
    E = E.copy()
    E["saved_J"] = E.E_llm_orig_J - E.E_llm_comp_J
    E["net_J"] = E.saved_J - E.E_eco_J
    E["reduction_pct"] = 100 * (1 - E.qwen_tokens_comp / E.qwen_tokens_orig)
    E.to_csv(Path("results") / "e10_energy_rows.csv", index=False)
    # energy model of the LLM on this GPU: E = a + b*n + c*n^2 (fit on all original-prompt measurements)
    n, e = E.qwen_tokens_orig.values.astype(float), E.E_llm_orig_J.values
    c2, c1, c0 = np.polyfit(n, e, 2)
    b1, b0 = np.polyfit(n, e, 1)
    eco_per_tok, eco0 = (float(v) for v in np.polyfit(n, E.E_eco_J.values, 1))
    summ = {"gpu": gpu, "idle_W": idle, "decode_tokens": DECODE_TOKENS, "reps": REPS, "n_prompts": len(E),
            "llm_fit_quadratic": [c0, c1, c2], "llm_fit_linear_J_per_token": b1, "llm_fit_linear_intercept": b0,
            "eco_J_per_token": eco_per_tok, "eco_intercept_J": eco0,
            "overhead_ratio_eco_vs_llm_per_token": eco_per_tok / b1,
            "breakeven_reduction_pct": 100 * eco_per_tok / b1,
            "by_source": {}}
    for subset, EE in (("random", E[E.random_sample]), ("with_deletions", E[E.qwen_tokens_comp < E.qwen_tokens_orig])):
        for src, g in EE.groupby("source"):
            summ["by_source"][f"{src}|{subset}"] = {
                "n": len(g), "token_reduction_pct": float(100 * (1 - g.qwen_tokens_comp.sum() / g.qwen_tokens_orig.sum())),
                "E_llm_orig_J": float(g.E_llm_orig_J.sum()), "E_llm_comp_J": float(g.E_llm_comp_J.sum()),
                "E_eco_J": float(g.E_eco_J.sum()),
                "llm_energy_saved_pct": float(100 * g.saved_J.sum() / g.E_llm_orig_J.sum()),
                "net_saved_pct": float(100 * g.net_J.sum() / g.E_llm_orig_J.sum())}
    log.info("%s", json.dumps(summ, indent=1))
    save_json(summ, "e10_energy.json")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if len(sys.argv) > 1 and sys.argv[1] == "--summarize":     # recompute summary from saved rows
        prev = json.loads((Path("results") / "e10_energy.json").read_text())
        summarize(pd.read_csv(Path("results") / "e10_energy_rows.csv"), prev["gpu"], prev["idle_W"])
    else:
        main()
