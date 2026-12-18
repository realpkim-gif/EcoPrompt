"""E06 - End-to-end compression of held-out prompts (paper 3.4 / 3.5).

Prompt sets (source-disjoint TEST split; CALIB is also replayed to check calibration holds when the
greedy pipeline - not isolated pairs - makes the decisions):
  natural   : prompts exactly as collected (includes prompts with no removable redundancy)
  redundant : the same prompts with the prompt's synthetic variants injected as new lines after a
              random later sentence; injected lines carry ground-truth labels (safe / unsafe)
Methods (identical protected content, same frozen models):
  none | exact | cosine (tau=0.90 + vetoes) | fixed (calib-tuned cos & ent + vetoes)
  learned (EcoPrompt, full matching) | adaptive (EcoPrompt + frozen PCA gate)
  llmlingua2@0.9 | llmlingua2@0.7 (token-level baseline; context only, question kept)
Records tokens, latency per stage, peak memory and every deletion decision.
"""
import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt.config import ARTIFACTS, DATA, DATA_CACHE, LLMLINGUA2_NAME, PRIVATE, SEED  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json, set_seed  # noqa: E402
from ecoprompt.pca import PCABasis  # noqa: E402
from ecoprompt.pipeline import Gate, Policy, compress  # noqa: E402
from ecoprompt.risk import RiskModel  # noqa: E402
from ecoprompt.text import segment  # noqa: E402
from ecoprompt.tokens import count_tokens  # noqa: E402

log = get_logger("e06_end_to_end")
DERIVED = DATA_CACHE / "derived"
OUT = DERIVED / "e2e"
OUT.mkdir(exist_ok=True)


def h(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def inject(context: str, variants: list[tuple[str, str, int, str]], rng) -> tuple[str, list[dict]]:
    """Insert each candidate T on its own line after a random sentence at/after its source S."""
    segs = segment(context)
    starts = np.cumsum([0] + [len(s.text) for s in segs])
    inserts = []
    for S, T, label, vtype in variants:
        pos = context.find(S)
        if pos < 0:
            continue
        si = int(np.searchsorted(starts, pos + len(S), side="left")) - 1
        si = max(si, 0)
        j = rng.randint(si, min(si + 8, len(segs) - 1))
        inserts.append((int(starts[j + 1]), T.strip(), label, vtype, S))
    inserts.sort(key=lambda x: x[0])
    out, last, info = [], 0, []
    for p, T, label, vtype, S in inserts:
        out.append(context[last:p])
        if out[-1] and not out[-1].endswith("\n"):
            out.append("\n")
        out.append(T + "\n")
        info.append({"text": T, "label": label, "vtype": vtype, "source_sentence": S})
        last = p
    out.append(context[last:])
    return "".join(out), info


def main():
    set_seed()
    rng = random.Random(SEED)
    P = pd.concat([pd.read_csv(DATA / "prompts_public.csv", keep_default_na=False),
                   pd.read_csv(PRIVATE / "prompts_coding.csv", keep_default_na=False)], ignore_index=True)
    pairs = pd.read_csv(DERIVED / "pairs_features.csv", keep_default_na=False)
    syn = pairs[pairs.kind == "synthetic"]
    rm = RiskModel.load(ARTIFACTS / "risk_model.json")
    gate_cfg = json.loads((ARTIFACTS / "gate.json").read_text())
    r4 = json.loads((Path("results") / "e04_risk_results.json").read_text())
    fixed = [r for r in r4["test_rules"] if "calib-tuned" in r["name"]]
    if fixed:
        import re
        tc, ee = map(float, re.findall(r">=([0-9.]+)", fixed[0]["name"])[:2])
    else:
        tc, ee = 0.85, 0.90
    log.info("risk model: w=%s b=%.3f screen=%.2f lambda=%s | fixed baseline cos>=%.2f ent>=%.2f | gate=%s",
             np.round(rm.w, 3), rm.b, rm.screen, rm.lam, tc, ee, gate_cfg)
    basis = PCABasis.load(ARTIFACTS / f"pca_k{gate_cfg['k']}.pt")
    gate_on = Gate(n_min=gate_cfg["n_min"] if gate_cfg["enabled"] else None, basis=basis, h=gate_cfg["h"])
    # 'forced' PCA run measures the PCA branch on every prompt, regardless of the gate
    gate_forced = Gate(n_min=0, basis=basis, h=gate_cfg["h"])

    methods = {
        "none": (Policy(kind="none"), Gate()),
        "exact": (Policy(kind="exact"), Gate()),
        "cosine": (Policy(kind="cosine", tau=0.90), Gate()),
        "fixed": (Policy(kind="fixed", tau=tc, eps=ee), Gate()),
        "learned": (Policy(kind="learned", risk=rm), Gate()),
        "adaptive": (Policy(kind="learned", risk=rm), gate_on),
        "learned_pca_forced": (Policy(kind="learned", risk=rm), gate_forced),
    }

    llm2 = None
    try:
        from llmlingua import PromptCompressor
        llm2 = PromptCompressor(model_name=LLMLINGUA2_NAME, use_llmlingua2=True,
                                device_map="cuda" if torch.cuda.is_available() else "cpu")
        log.info("LLMLingua-2 loaded")
    except Exception as e:  # report, do not hide
        log.error("LLMLingua-2 unavailable: %s", e)
        log.error(traceback.format_exc())

    proc = psutil.Process()
    rows, decisions, injected_all, texts = [], [], [], {}
    for split in ("test", "calib"):
        Ps = P[P.split == split]
        for pi, (_, r) in enumerate(Ps.iterrows()):
            if pi % 25 == 0:
                log.info("%s: prompt %d/%d", split, pi, len(Ps))
            v = syn[syn.prompt_id == r["id"]]
            ctx_red, inj = inject(r["context"], [(a.ref, a.cand, int(a.label), a.vtype) for a in v.itertuples()], rng)
            versions = {"natural": (r["context"], [])}
            if inj:
                versions["redundant"] = (ctx_red, inj)
            for ver, (ctx, inj_info) in versions.items():
                inst = f"{r['id']}|{ver}"
                for it in inj_info:
                    injected_all.append({"instance": inst, **it})
                for mname, (pol, gate) in methods.items():
                    if split == "calib" and mname not in ("none", "learned"):
                        continue
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    rss0 = proc.memory_info().rss
                    res = compress(ctx, r["question"], pol, gate)
                    peak_gpu = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
                    # an injected item may span several segments: map every eligible segment core to its item.
                    # SAFE item counts as removed only if ALL its cores were removed (conservative benefit);
                    # UNSAFE item counts as removed if ANY core was removed (conservative harm).
                    inj_texts, item_cores = {}, []
                    for idx, it in enumerate(inj_info):
                        cores = [sg.core for sg in segment(it["text"]) if sg.eligible and sg.core] or [it["text"]]
                        item_cores.append((it, set(cores)))
                        for c in cores:
                            inj_texts[c] = it
                    removed = [res.segments[i].core for i, k in enumerate(res.keep) if not k]
                    rset = set(removed)
                    row = {"instance": inst, "prompt_id": r["id"], "source": r["source"], "subset": r["subset"],
                           "split": split, "version": ver, "method": mname, "tokens_in": res.tokens_in,
                           "tokens_out": res.tokens_out, "n_segments": res.counts["segments"],
                           "n_eligible": res.counts["eligible"], "exact_removed": res.counts["exact_removed"],
                           "semantic_removed": res.counts["semantic_removed"], "M": res.counts["M"],
                           "Mk": res.counts["Mk"], "J": res.counts["J"], "D": res.counts["D"], "A": res.counts["A"],
                           "pca_used": res.counts["pca"], "peak_gpu_mb": peak_gpu,
                           "rss_delta_mb": (proc.memory_info().rss - rss0) / 2**20,
                           "injected": len(inj_info),
                           "injected_safe_removed": sum(1 for it, cs in item_cores if it["label"] == 0 and cs <= rset),
                           "injected_unsafe_removed": sum(1 for it, cs in item_cores if it["label"] == 1 and cs & rset),
                           "injected_safe_total": sum(1 for it in inj_info if it["label"] == 0),
                           "natural_removed": sum(1 for t in removed if t not in inj_texts),
                           **{f"t_{k}": v for k, v in res.timings.items()}, "text_hash": h(res.text)}
                    rows.append(row)
                    texts[row["text_hash"]] = res.text
                    for d in res.decisions:
                        if d["delete"]:
                            cand = res.segments[d["cand"]].core
                            decisions.append({"instance": inst, "method": mname, "split": split, "source": r["source"],
                                              "ref": res.segments[d["ref"]].core, "cand": cand, "cos": d["cos"],
                                              "ent": d["ent"], "p": d["p"], "injected": cand in inj_texts,
                                              "label": inj_texts[cand]["label"] if cand in inj_texts else None})
                if llm2 is not None and split == "test":
                    for rate in (0.9, 0.7):
                        t0 = time.perf_counter()
                        try:
                            out = llm2.compress_prompt(ctx, rate=rate, force_tokens=["\n", "?", ".", "!"],
                                                       drop_consecutive=True)["compressed_prompt"]
                        except Exception as e:
                            log.error("llmlingua2 failed on %s: %s", inst, e)
                            continue
                        dt = time.perf_counter() - t0
                        full = out.rstrip() + ("\n\n" + r["question"] if r["question"] else "")
                        orig = ctx.rstrip() + ("\n\n" + r["question"] if r["question"] else "")
                        row = {"instance": inst, "prompt_id": r["id"], "source": r["source"], "subset": r["subset"],
                               "split": split, "version": ver, "method": f"llmlingua2@{rate}",
                               "tokens_in": count_tokens(orig), "tokens_out": count_tokens(full),
                               "injected": len(inj_info), "t_total": dt, "text_hash": h(full)}
                        rows.append(row)
                        texts[row["text_hash"]] = full
        log.info("split %s done: %d rows so far", split, len(rows))

    R = pd.DataFrame(rows)
    R.to_csv(OUT / "e2e_rows.csv", index=False)
    pd.DataFrame(decisions).to_csv(OUT / "deletions.csv", index=False)
    pd.DataFrame(injected_all).to_csv(OUT / "injected.csv", index=False)
    (OUT / "texts.json").write_text(json.dumps(texts), encoding="utf-8")

    agg = R.groupby(["split", "version", "method"]).agg(
        prompts=("instance", "size"), tokens_in=("tokens_in", "sum"), tokens_out=("tokens_out", "sum"),
        t_total_mean=("t_total", "mean"), t_total_median=("t_total", "median")).reset_index()
    agg["token_reduction_pct"] = 100 * (1 - agg.tokens_out / agg.tokens_in)
    log.info("\n%s", agg.round(4).to_string())
    save_json({"aggregate": agg.to_dict(orient="records"), "fixed_baseline": {"cos": tc, "ent": ee},
               "gate": gate_cfg, "llmlingua2_available": llm2 is not None}, "e06_e2e_summary.json")


if __name__ == "__main__":
    main()
