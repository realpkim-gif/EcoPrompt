"""E16 - Can the smaller MiniLM encoder replace MPNet? Safety, token savings and energy, side by side.

Everything goes to results/minilm/ (summaries) and data_cache/derived/minilm/ (texts); no earlier file is changed.
  safety : recompute ONLY the cosine feature with each encoder, then run E04 unchanged (same splits, same vetoes and
           entailment scores, same tau / lambda selection on calibration). MPNet is rerun as a control and must
           reproduce the published numbers.
  tokens : compress the 340 E09 prompts with each encoder and its own frozen risk model, plus exact copies only.
  energy : E10 protocol (NVML counter, Qwen2.5-3B, 32 output tokens, median of 3) on 40 of the 60 overlapping-passage
           prompts (28 are also in E10's sample), all variants in the same session.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecoprompt import config  # noqa: E402
config.LOGS = config.RESULTS / "minilm" / "logs"     # importing E04/E10 must not overwrite their own logs
config.LOGS.mkdir(parents=True, exist_ok=True)
import e04_train_risk as e04  # noqa: E402
from ecoprompt import encoder  # noqa: E402
from ecoprompt.config import DATA_CACHE, QA_LLM_NAME, RESULTS, SEED  # noqa: E402
from ecoprompt.cosine import cosine  # noqa: E402
from ecoprompt.logging_utils import _default, get_logger, set_seed  # noqa: E402
from ecoprompt.pipeline import Gate, Policy, compress  # noqa: E402
from ecoprompt.risk import RiskModel  # noqa: E402

log = get_logger("e16_minilm")
OUT = RESULTS / "minilm"
CACHE = DATA_CACHE / "derived" / "minilm"
NAMES = {"mpnet": "sentence-transformers/all-mpnet-base-v2", "minilm": "sentence-transformers/all-MiniLM-L6-v2"}
MODELS = {}
LOAD = encoder.load_encoder            # the original cached loader


def dump(obj, path):
    path.write_text(json.dumps(obj, indent=2, default=_default), encoding="utf-8")


def use(enc):
    """Point the pipeline at one encoder (both stay loaded on the GPU)."""
    if enc not in MODELS:
        encoder.ENCODER_NAME = NAMES[enc]
        LOAD.cache_clear()
        MODELS[enc] = LOAD()
    encoder.load_encoder = lambda dev=None: MODELS[enc]


def safety():
    base = pd.read_csv(DATA_CACHE / "derived" / "pairs_features.csv", keep_default_na=False)
    published = json.loads((RESULTS / "e04_risk_results.json").read_text())["test_rules"][0]
    out = {}
    for enc in NAMES:
        use(enc)
        d, r = CACHE / enc, OUT / enc
        d.mkdir(parents=True, exist_ok=True)
        r.mkdir(parents=True, exist_ok=True)
        df = base.copy()
        df["cos"] = cosine(encoder.encode(df.ref.tolist(), 128), encoder.encode(df.cand.tolist(), 128)).numpy()
        df.to_csv(d / "pairs_features.csv", index=False)
        e04.DERIVED, e04.ARTIFACTS = d, r
        e04.save_json = lambda obj, name, r=r: dump(obj, r / name)
        e04.main()
        res = json.loads((r / "e04_risk_results.json").read_text())
        out[enc] = {"learned": res["test_rules"][0], "similarity_only_0.90": res["test_rules"][3],
                    "screen": res["screen"]["tau"], "lambda": res["lambda"]["lambda"],
                    "lambda_p0": res["lambda"]["p0"], "auc": res["probability"]["auc"],
                    "by_kind": res["test_by_kind"]}
    c = out["mpnet"]["learned"]
    out["control_reproduces_published"] = (c["a"], c["m"]) == (published["a"], published["m"])
    log.info("control reproduces published: %s", out["control_reproduces_published"])
    # paired view: what each encoder deletes on the same test pairs
    s = {}
    for enc in NAMES:
        t = pd.read_csv(CACHE / enc / "test_pairs_scored.csv", keep_default_na=False)
        t["del"] = (t.H.astype(str) == "True") & (t.p <= (out[enc]["lambda"] or -1))
        s[enc] = t.set_index("pair_id")
    a, b = s["mpnet"], s["minilm"].loc[s["mpnet"].index]
    for lab, nm in ((0, "safe"), (1, "unsafe")):
        m = (a.label == lab).values
        x, y = a["del"].values[m], b["del"].values[m]
        out[f"paired_{nm}"] = {"both": int((x & y).sum()), "only_mpnet": int((x & ~y).sum()),
                               "only_minilm": int((~x & y).sum())}
    return out


def tokens(P):
    rows, texts = [], {}
    pols = {e: Policy(kind="learned", risk=RiskModel.load(OUT / e / "risk_model.json")) for e in NAMES}
    old = json.loads((DATA_CACHE / "derived" / "redundant" / "texts.json").read_text(encoding="utf-8"))
    R = pd.read_csv(DATA_CACHE / "derived" / "redundant" / "e2e_rows.csv", keep_default_na=False)
    ref = R[R.method == "learned"].set_index("prompt_id").text_hash
    same = 0
    for r in P.itertuples():
        for v in ("exact", "mpnet", "minilm"):
            if v != "exact":
                use(v)
            res = compress(r.context, r.question, pols.get(v, Policy(kind="exact")), Gate())
            texts[f"{r.id}|{v}"] = res.text
            rows.append({"prompt_id": r.id, "source": r.source, "variant": v, "tokens_in": res.tokens_in,
                         "tokens_out": res.tokens_out, "semantic_removed": res.counts["semantic_removed"]})
        same += texts[f"{r.id}|mpnet"] == old[ref[r.id]]
    dump(texts, CACHE / "texts.json")
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "token_rows.csv", index=False)
    g = T.groupby(["source", "variant"])[["tokens_in", "tokens_out", "semantic_removed"]].sum().reset_index()
    g["reduction_pct"] = 100 * (1 - g.tokens_out / g.tokens_in)
    log.info("mpnet texts identical to E09: %d/%d\n%s", same, len(P), g.round(2).to_string())
    return {"mpnet_texts_identical_to_e09": same, "n": len(P), "by_source": g.to_dict(orient="records")}, texts, pols


def energy(P, texts, pols):
    """Overlapping passages only (AskWatt offers the full check only there). The checkers are measured first and
    unloaded before the answering model is loaded, so the 8 GB GPU never holds both."""
    import gc
    import torch
    import e10_energy as e10
    from ecoprompt import verifier
    from e07_quality import INSTR
    from transformers import AutoModelForCausalLM, AutoTokenizer
    S = P.groupby("source").sample(n=e10.PER_SOURCE, random_state=SEED)
    S = S[S.source == "rag_overlap"]
    meter = e10.Meter()

    def med(fn, reps=e10.REPS):
        return np.median(np.array([meter.measure(fn)[1:] for _ in range(reps)]), 0)

    for v in NAMES:                                                            # warm up
        use(v)
        for r in S.head(3).itertuples():
            compress(r.context, r.question, pols[v], Gate())
    check = {}
    for k, r in enumerate(S.itertuples()):
        order = ("exact", "mpnet", "minilm") if k % 2 else ("minilm", "mpnet", "exact")
        for v in order:
            if v != "exact":
                use(v)
            pol = pols.get(v, Policy(kind="exact"))
            check[r.id, v] = med(lambda: compress(r.context, r.question, pol, Gate()), 5)
    log.info("checker energy done")
    MODELS.clear()
    LOAD.cache_clear()
    encoder.load_encoder = LOAD
    verifier.load_nli.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
    log.info("GPU memory still allocated before loading the LLM: %.0f MB", torch.cuda.memory_allocated() / 1e6)

    tok = AutoTokenizer.from_pretrained(QA_LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(QA_LLM_NAME, dtype="bfloat16", device_map="cuda",
                                                 use_kernels=False).eval()
    e10.run_llm(model, tok("warm up " * 200, return_tensors="pt").input_ids.cuda())
    idle = meter.idle_watts()

    def llm(text, src):
        msg = [{"role": "user", "content": f"{INSTR.get(src, INSTR['longbench'])}\n\n{text}\n\nAnswer:"}]
        ids = tok(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True),
                  return_tensors="pt").input_ids.cuda()
        e, t, _ = med(lambda: e10.run_llm(model, ids))
        return ids.shape[1], e, t

    rows = []
    for k, r in enumerate(S.itertuples()):
        if k % 5 == 0:
            log.info("energy prompt %d/%d", k, len(S))
        orig = r.context.rstrip() + "\n\n" + r.question
        done = {orig: llm(orig, r.source)}
        n0, e0, t0 = done[orig]
        for v in ("exact", "mpnet", "minilm"):
            ec, tc, cpu = check[r.id, v]
            text = texts[f"{r.id}|{v}"]
            if text not in done:
                done[text] = llm(text, r.source)
            n1, e1, t1 = done[text]
            rows.append({"prompt_id": r.id, "source": r.source, "variant": v, "qwen_tokens_orig": n0,
                         "qwen_tokens_comp": n1, "E_llm_orig_J": e0, "E_llm_comp_J": e1, "t_llm_orig_s": t0,
                         "t_llm_comp_s": t1, "E_check_J": ec, "t_check_s": tc, "cpu_check_s": cpu})
        pd.DataFrame(rows).to_csv(OUT / "energy_rows.csv", index=False)
    return pd.DataFrame(rows), idle


def summarize_energy(E, idle):
    out = {"idle_W": idle, "by_source": {}}
    rng = np.random.default_rng(SEED)
    for (src, v), g in E.groupby(["source", "variant"]):
        o, c, k = (g[x].values for x in ("E_llm_orig_J", "E_llm_comp_J", "E_check_J"))
        i = rng.integers(0, len(g), (10000, len(g)))
        boot = 100 * (1 - (c[i] + k[i]).sum(1) / o[i].sum(1))
        saved = (o - c).sum()
        out["by_source"][f"{src}|{v}"] = {
            "n": len(g), "E_llm_orig_J": o.mean(), "E_llm_comp_J": c.mean(), "E_check_J": k.mean(),
            "t_check_ms": 1000 * g.t_check_s.mean(), "net_saved_pct": 100 * (1 - (c + k).sum() / o.sum()),
            "net_ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
            "tokens_removed_per_prompt": (g.qwen_tokens_orig - g.qwen_tokens_comp).mean(),
            "ms_per_original_token": 1000 * g.t_llm_orig_s.sum() / g.qwen_tokens_orig.sum(),
            # how many times more energy per token the answering model must use before the check pays for itself
            "break_even_multiplier": k.sum() / saved if saved > 0 else None}
    log.info("%s", json.dumps(out, indent=1, default=_default))
    return out


if __name__ == "__main__":
    set_seed()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    prompts = pd.read_csv(DATA_CACHE / "derived" / "redundant" / "prompts.csv", keep_default_na=False)
    if "--energy-only" in sys.argv:                       # reuse the saved safety and token results
        result = json.loads((OUT / "summary.json").read_text())
        T_ = json.loads((CACHE / "texts.json").read_text(encoding="utf-8"))
        P_ = {e: Policy(kind="learned", risk=RiskModel.load(OUT / e / "risk_model.json")) for e in NAMES}
    else:
        result = {"encoders": NAMES, "safety": safety()}
        result["tokens"], T_, P_ = tokens(prompts)
    dump(result, OUT / "summary.json")
    result["energy"] = summarize_energy(*energy(prompts, T_, P_))
    dump(result, OUT / "summary.json")
    log.info("done")
