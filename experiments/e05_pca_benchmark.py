"""E05 - Adaptive PCA: explained variance, shortlist recall, measured latency, crossover, gate.

(1) Fit mu and W_k OFFLINE on TRAIN-split sentence embeddings (unit-normalized), k in K_LIST.
(2) Shortlist recall on CALIB prompts: does the PCA branch (k, h) return the same nearest retained
    reference as full matching? Also |s_pca - s_full|.
(3) Latency on identical inputs and hardware (paper Figure D, measured): n in N_LIST eligible
    sentences drawn from TEST-split embeddings; full greedy vs PCA greedy (projection + reduced
    ranking + full rescoring) vs one-shot Gram matrix; CPU (1 thread and all threads) and GPU.
    Repeated trials; medians and IQR. Also MPNet encoding time for the same n (shared cost C).
(4) Fit quadratic T_j(n) = a n^2 + b n + c on trials 1..R/2, check held-out prediction error on the
    remaining trials, solve T0(n) = T1(n) inside the measured range.
(5) Freeze the gate: PCA enabled only for n >= n_min where it is faster by >= MARGIN and shortlist
    recall >= 0.99 at the chosen (k, h); otherwise PCA is disabled.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt.config import ARTIFACTS, DATA_CACHE, EMBED_DIM, SEED  # noqa: E402
from ecoprompt.cosine import greedy_full, greedy_full_gram, normalize_rows  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json, set_seed  # noqa: E402
from ecoprompt.pca import fit_pca, greedy_pca, modeled_work, theoretical_crossover  # noqa: E402

log = get_logger("e05_pca_benchmark")
DERIVED = DATA_CACHE / "derived"
K_LIST = [16, 32, 64, 128, 256]
H_LIST = [1, 2, 4, 8, 16]
N_LIST = [10, 25, 50, 100, 200, 500, 1000, 2000, 3500, 5000]
REPS = 8
MARGIN = 0.10


def timed(fn, sync=False):
    if sync:
        torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn()
    if sync:
        torch.cuda.synchronize()
    return time.perf_counter() - t, r


def fit_quadratic(ns, ts):
    A = np.stack([np.asarray(ns, float) ** 2, ns, np.ones(len(ns))], 1)
    coef, *_ = np.linalg.lstsq(A, np.asarray(ts, float), rcond=None)
    return coef


def quad(c, n):
    return c[0] * n ** 2 + c[1] * n + c[2]


def crossover(c0, c1, lo, hi):
    d = np.array(c1) - np.array(c0)          # T1 - T0
    roots = np.roots(d) if abs(d[0]) > 1e-18 else ([-d[2] / d[1]] if d[1] else [])
    return sorted(float(r.real) for r in np.atleast_1d(roots) if abs(r.imag) < 1e-9 and lo <= r.real <= hi)


def main():
    set_seed()
    D = torch.load(DERIVED / "sentences.pt")
    X, meta = D["X"], D["meta"]
    V, _ = normalize_rows(X)
    splits = np.array([m[2] for m in meta])
    pids = np.array([m[0] for m in meta])
    out = {"theory": {}}

    # ---------- (1) offline PCA on train embeddings ----------
    Vtr = V[torch.from_numpy(splits == "train")]
    full = fit_pca(Vtr, EMBED_DIM)
    cum = torch.cumsum(full.explained, 0)
    out["explained_variance_cumulative"] = {int(k): float(cum[k - 1]) for k in [8, 16, 32, 64, 128, 256, 384, 512, 768]}
    log.info("train embeddings %d; cumulative explained variance: %s", len(Vtr), out["explained_variance_cumulative"])
    bases = {k: fit_pca(Vtr, k) for k in K_LIST}
    for k in K_LIST:
        out["theory"][k] = {"crossover_n": theoretical_crossover(EMBED_DIM, k)}
    log.info("theoretical crossover (d=768): %s", {k: round(v["crossover_n"], 2) for k, v in out["theory"].items()})

    # ---------- (2) shortlist recall on calib prompts ----------
    cal_pids = sorted(set(pids[splits == "calib"]))
    rec_rows = []
    for k in K_LIST:
        for h in H_LIST:
            same = tot = 0
            hi = {0.7: [0, 0], 0.8: [0, 0], 0.9: [0, 0]}
            gaps = []
            for pid in cal_pids:
                idx = np.where(pids == pid)[0]
                if len(idx) < 3:
                    continue
                Vp = V[torch.from_numpy(idx)]
                f = greedy_full(Vp)
                p = greedy_pca(Vp, bases[k], h)
                for a in range(len(idx)):
                    if f.ref[a] >= 0:
                        tot += 1
                        same += int(f.ref[a] == p.ref[a])
                        gaps.append(f.score[a] - p.score[a])
                        for th in hi:
                            if f.score[a] >= th:
                                hi[th][0] += int(f.ref[a] == p.ref[a] or p.score[a] >= f.score[a] - 1e-6)
                                hi[th][1] += 1
            rec_rows.append({"k": k, "h": h, "recall": same / tot, "n": tot,
                             **{f"recall_s>={th}": (v[0] / v[1] if v[1] else float("nan")) for th, v in hi.items()},
                             **{f"n_s>={th}": v[1] for th, v in hi.items()},
                             "mean_cos_gap": float(np.mean(gaps)), "max_cos_gap": float(np.max(gaps))})
            log.info("shortlist k=%3d h=%2d recall=%.4f (n=%d) recall|s>=0.8=%.4f (n=%d) recall|s>=0.9=%.4f mean gap=%.5f",
                     k, h, same / tot, tot, rec_rows[-1]["recall_s>=0.8"], rec_rows[-1]["n_s>=0.8"],
                     rec_rows[-1]["recall_s>=0.9"], np.mean(gaps))
    out["shortlist_recall"] = rec_rows

    # ---------- (3) latency ----------
    pool = V[torch.from_numpy(splits == "test")]
    rng = np.random.default_rng(SEED)
    k_bench, h_bench = 64, 4
    basis = bases[k_bench]
    rows = []
    devices = [("cpu_1thread", "cpu", 1), ("cpu_all", "cpu", torch.get_num_threads())]
    if torch.cuda.is_available():
        devices.append(("gpu", "cuda", torch.get_num_threads()))
    default_threads = torch.get_num_threads()
    for dname, dev, threads in devices:
        torch.set_num_threads(threads)
        B = type(basis)(basis.mean.to(dev), basis.W.to(dev), basis.explained, basis.total_explained)
        sync = dev == "cuda"
        for n in N_LIST:
            for rep in range(REPS + 1):                     # rep 0 = warm-up, discarded
                sel = torch.from_numpy(rng.choice(len(pool), n, replace=False))
                Vn = pool[sel].to(dev)
                t_full, rf = timed(lambda: greedy_full(Vn), sync)
                t_proj, (U, _) = timed(lambda: B.project(Vn), sync)
                t_pmatch, rp = timed(lambda: greedy_pca(Vn, B, h_bench, U=U), sync)
                t_gram, _ = timed(lambda: greedy_full_gram(Vn), sync)
                if rep == 0:
                    continue
                agree = float(np.mean([a == b for a, b in zip(rf.ref, rp.ref)]))
                rows.append({"device": dname, "n": n, "rep": rep, "t_full": t_full, "t_pca": t_proj + t_pmatch,
                             "t_proj": t_proj, "t_gram": t_gram, "M_full": rf.comparisons,
                             "Mk_pca": rp.reduced_comparisons, "J_pca": rp.rescored, "ref_agreement": agree})
            g = [r for r in rows if r["device"] == dname and r["n"] == n]
            log.info("%-11s n=%4d full=%.4fs pca=%.4fs gram=%.4fs agree=%.3f", dname, n,
                     np.median([r["t_full"] for r in g]), np.median([r["t_pca"] for r in g]),
                     np.median([r["t_gram"] for r in g]), np.mean([r["ref_agreement"] for r in g]))
    torch.set_num_threads(default_threads)
    lat = pd.DataFrame(rows)
    lat.to_csv(DERIVED / "pca_latency_raw.csv", index=False)

    # encoding cost for the same n (shared work C), GPU and CPU
    from ecoprompt.encoder import load_encoder
    texts = D["text"]
    enc_rows = []
    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        m = load_encoder(dev)
        for n in [10, 50, 100, 200, 500, 1000, 2000]:
            if dev == "cpu" and n > 500:
                continue
            batch = [texts[i] for i in rng.choice(len(texts), n, replace=False)]
            m.encode(batch[:8], show_progress_bar=False)
            ts = []
            for _ in range(3):
                t, _ = timed(lambda: m.encode(batch, batch_size=64, show_progress_bar=False), dev == "cuda")
                ts.append(t)
            enc_rows.append({"device": dev, "n": n, "t_encode": float(np.median(ts))})
            log.info("encode %s n=%d %.3fs", dev, n, np.median(ts))
    out["encode_latency"] = enc_rows

    # ---------- (4) quadratic fits, held-out error, crossover ----------
    fits = {}
    for dname in lat.device.unique():
        L = lat[lat.device == dname]
        fit_part, hold = L[L.rep <= REPS // 2], L[L.rep > REPS // 2]
        res = {}
        for col in ("t_full", "t_pca", "t_gram"):
            c = fit_quadratic(fit_part.n.values, fit_part[col].values)
            pred = quad(c, hold.n.values)
            rel_err = np.abs(pred - hold[col].values) / hold[col].values
            res[col] = {"coef": c.tolist(), "heldout_median_rel_err": float(np.median(rel_err)),
                        "heldout_max_rel_err": float(np.max(rel_err))}
        xs = crossover(res["t_full"]["coef"], res["t_pca"]["coef"], min(N_LIST), max(N_LIST))
        med = L.groupby("n")[["t_full", "t_pca", "t_gram"]].median()
        wins = [int(n) for n in med.index if med.loc[n, "t_pca"] < (1 - MARGIN) * med.loc[n, "t_full"]]
        res.update(crossover_fit=xs, pca_wins_at_n=wins, medians=med.reset_index().to_dict(orient="records"))
        fits[dname] = res
        log.info("%s: fitted crossover %s; PCA faster by >=%d%% at n=%s", dname, xs, int(MARGIN * 100), wins)
    out["fits"] = fits

    # arithmetic model (paper Figure D)
    out["modeled_work"] = [{"n": n, "full": modeled_work(n, EMBED_DIM, k_bench)[0],
                            "pca": modeled_work(n, EMBED_DIM, k_bench)[1]} for n in range(2, 401)]

    # ---------- (5) freeze gate (CPU single-thread is the deployment target: local plugin) ----------
    target = "cpu_1thread"
    rec_row = [r for r in rec_rows if r["k"] == k_bench and r["h"] == h_bench][0]
    rec_ok = rec_row["recall_s>=0.8"] >= 0.99   # neighbours that can actually become deletions
    wins = fits[target]["pca_wins_at_n"]
    med = pd.DataFrame(fits[target]["medians"]).set_index("n")
    n_min = None
    for n in sorted(med.index):
        if all(med.loc[m, "t_pca"] < (1 - MARGIN) * med.loc[m, "t_full"] for m in med.index if m >= n):
            n_min = int(n)
            break
    gate = {"target_device": target, "k": k_bench, "h": h_bench, "margin": MARGIN,
            "shortlist_recall_ok": bool(rec_ok), "n_min": n_min if (n_min is not None and rec_ok) else None,
            "enabled": bool(n_min is not None and rec_ok)}
    if not gate["enabled"]:
        gate["reason"] = ("no validated speedup" if n_min is None else "shortlist recall < 0.99")
    log.info("FROZEN GATE: %s", gate)
    (ARTIFACTS / "gate.json").write_text(json.dumps(gate, indent=2))
    bases[k_bench].save(ARTIFACTS / f"pca_k{k_bench}.pt")
    out["gate"] = gate
    out["bench_config"] = {"k": k_bench, "h": h_bench, "N_LIST": N_LIST, "REPS": REPS}
    save_json(out, "e05_pca_results.json")


if __name__ == "__main__":
    main()
