"""E04 - Fit the logistic deletion-risk model (PyTorch), calibrate tau and lambda, evaluate on test.

Protocol (paper 3.2), all splits source-disjoint:
  train : fit 3 weights + bias by BCE on rule-eligible pairs (cos >= 0.50 and all vetoes pass)
  calib : (a) cosine screening tau = largest grid value with b(B_tau, P) <= 0.05
          (b) risk threshold lambda = largest value with b(a, m) <= 0.05 among H=1 pairs
  test  : frozen model -> deletion precision / recall / F1 / coverage, exact binomial test,
          Brier score + reliability, comparison with fixed cosine / entailment thresholds that use
          the SAME hard vetoes and frozen models, and feature ablations.
Labels: y = 1 means deleting the candidate is UNSAFE. 'Safe deletion' = predicted delete & y = 0.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt import calibration as cal  # noqa: E402
from ecoprompt.config import ALPHA, ARTIFACTS, DATA_CACHE, SCREEN_GRID  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json, set_seed  # noqa: E402
from ecoprompt.risk import RiskModel, fit_logistic  # noqa: E402

log = get_logger("e04_train_risk")
DERIVED = DATA_CACHE / "derived"
PRELIM_SCREEN = 0.50
P0_LADDER = [0.99, 0.975, 0.95, 0.90]   # primary target first; fallbacks are pre-declared
LAMBDA_GRID = np.round(np.concatenate([np.linspace(0.001, 0.05, 50), np.linspace(0.055, 0.5, 90)]), 4)


def eval_rule(name, pred_delete, df):
    safe = df.label.values == 0
    r = cal.prf(pred_delete, safe)
    m, a = r["tp"] + r["fp"], r["tp"]
    r.update(name=name, m=m, a=a, b_value=cal.b(a, m), lower95=cal.one_sided_lower(a, m),
             passes_99=bool(m > 0 and cal.b(a, m) <= ALPHA),
             passes_95=bool(m > 0 and cal.b(a, m, 0.95) <= ALPHA))
    return r


def one_per_prompt(df, rng):
    """Confirmatory design: at most one eligible decision per independently sampled prompt."""
    return df.groupby("prompt_id", group_keys=False).apply(lambda g: g.sample(1, random_state=rng))


def main():
    set_seed()
    df = pd.read_csv(DERIVED / "pairs_features.csv", keep_default_na=False)
    df["veto_pass"] = df.veto_pass.astype(str) == "True"
    df["veto_pass_v1"] = df.veto_pass_v1.astype(str) == "True"
    df["label"] = df.label.astype(int)
    tr, ca, te = (df[df.split == s].copy() for s in ("train", "calib", "test"))
    log.info("pairs: train %d / calib %d / test %d", len(tr), len(ca), len(te))
    out = {"counts": {s: {"n": int(len(d)), "safe": int((d.label == 0).sum()), "unsafe": int(d.label.sum())}
                      for s, d in (("train", tr), ("calib", ca), ("test", te))}}

    # ---------------- 1. fit on rule-eligible TRAIN pairs ----------------
    elig = tr[(tr.cos >= PRELIM_SCREEN) & tr.veto_pass]
    log.info("rule-eligible train pairs: %d (unsafe %d)", len(elig), int(elig.label.sum()))
    rm, hist = fit_logistic(elig.cos.values, elig.ent.values, elig.length.values, elig.label.values)
    log.info("PyTorch fit: w=%s b=%.4f train BCE=%.4f iters=%d", np.round(rm.w, 4), rm.b,
             hist["train_bce"], len(hist["loss_history"]))
    Xs = rm.features(elig.cos.values, elig.ent.values, elig.length.values).numpy()
    sk = LogisticRegression(C=1 / (2 * 1e-3 * len(elig)), max_iter=5000).fit(Xs, elig.label.values)
    log.info("sklearn cross-check: w=%s b=%.4f", np.round(sk.coef_[0], 4), sk.intercept_[0])
    out["fit"] = {"w": rm.w, "b": rm.b, "len_mean": rm.len_mean, "len_std": rm.len_std,
                  "train_bce": hist["train_bce"], "loss_history": hist["loss_history"],
                  "n_train_eligible": int(len(elig)), "n_train_unsafe": int(elig.label.sum()),
                  "sklearn_w": sk.coef_[0].tolist(), "sklearn_b": float(sk.intercept_[0])}

    # ---------------- 2a. screening threshold tau on CALIB ----------------
    # PRIMARY (paper): largest tau with b(B_tau, P) <= 0.05 against p0 = 0.99, B counting pairs that
    # pass screening AND vetoes. PRE-DECLARED FALLBACK LADDER if it abstains: cosine-only screening
    # recall (vetoes are a separate layer whose false rejections tau cannot fix) at p0 = 0.99, 0.975,
    # 0.95, 0.90 - first that qualifies. Every tier is recorded.
    safe_ca = ca[ca.label == 0]
    veto_fp = 1 - safe_ca.veto_pass.mean()
    log.info("calib safe pairs P=%d; vetoes reject %.1f%% of SAFE pairs", len(safe_ca), 100 * veto_fp)
    tiers_screen = []
    for mode in ("strict", "cosine_only"):
        vp = ca.veto_pass.values if mode == "strict" else np.ones(len(ca), bool)
        for p0 in P0_LADDER:
            ch, rows = cal.select_screen_threshold(ca.cos.values, ca.label.values == 0, vp, SCREEN_GRID, p0=p0)
            tiers_screen.append({"mode": mode, "p0": p0, "choice": ch, "grid": rows})
            log.info("screen %-11s p0=%.3f -> %s", mode, p0, ch["tau"] if ch else "abstain")
    primary = tiers_screen[0]
    pick = primary if primary["choice"] else next((t for t in tiers_screen[len(P0_LADDER):] if t["choice"]), None)
    tau = pick["choice"]["tau"] if pick else PRELIM_SCREEN
    tau_rule = (f"{pick['mode']} p0={pick['p0']}" if pick else "all tiers abstained -> preliminary 0.50")
    log.info("screening tau = %.2f via %s", tau, tau_rule)
    out["screen"] = {"tau": tau, "rule": tau_rule, "primary_abstained": primary["choice"] is None,
                     "tiers": [{k: v for k, v in t.items() if k != "grid"} for t in tiers_screen],
                     "grid_strict": tiers_screen[0]["grid"], "grid_cosine_only": tiers_screen[len(P0_LADDER)]["grid"],
                     "veto_false_reject_rate_safe": veto_fp,
                     "veto_reasons_on_safe": safe_ca[~safe_ca.veto_pass].veto_reasons.value_counts().to_dict()}

    # ---------------- 2b. risk threshold lambda on CALIB ----------------
    for d in (ca, te, tr):
        d["H"] = (d.cos >= tau) & d.veto_pass
        d["p"] = rm.prob(d.cos.values, d.ent.values, d.length.values).numpy()
    Hc = ca[ca.H]
    tiers_lam = []
    for p0 in P0_LADDER:
        ch, rows = cal.select_risk_threshold(Hc.p.values, Hc.label.values == 0, LAMBDA_GRID, p0=p0)
        tiers_lam.append({"p0": p0, "choice": ch, "grid": rows})
        log.info("lambda p0=%.3f -> %s", p0, ch)
    pick_l = next((t for t in tiers_lam if t["choice"]), None)
    lam = pick_l["choice"]["lambda"] if pick_l else None
    lam_p0 = pick_l["p0"] if pick_l else None
    log.info("calib H=1 pairs: %d (safe %d); lambda = %s at p0=%s (primary p0=0.99 %s)", len(Hc),
             int((Hc.label == 0).sum()), lam, lam_p0, "qualified" if tiers_lam[0]["choice"] else "ABSTAINED")
    out["lambda"] = {"lambda": lam, "p0": lam_p0, "choice": pick_l["choice"] if pick_l else None,
                     "primary_abstained": tiers_lam[0]["choice"] is None,
                     "tiers": [{k: v for k, v in t.items() if k != "grid"} for t in tiers_lam],
                     "grid": (pick_l or tiers_lam[0])["grid"], "n_H_calib": int(len(Hc)),
                     "n_H_calib_safe": int((Hc.label == 0).sum())}
    rm.lam, rm.screen = (lam if lam is not None else 0.0), tau
    rm.meta.update(tau_rule=tau_rule, lambda_p0=lam_p0, abstained=lam is None)
    rm.save(ARTIFACTS / "risk_model.json")

    # ---------------- 3. TEST evaluation ----------------
    lam_eff = lam if lam is not None else -1.0
    res = []
    res.append(eval_rule("learned (EcoPrompt)", (te.H & (te.p <= lam_eff)).values, te))
    res.append(eval_rule("cosine-only tau=0.90 + vetoes", ((te.cos >= 0.90) & te.veto_pass).values, te))
    res.append(eval_rule("cosine-only tau=0.95 + vetoes", ((te.cos >= 0.95) & te.veto_pass).values, te))
    res.append(eval_rule("cosine-only tau=0.90, NO vetoes", (te.cos >= 0.90).values, te))
    res.append(eval_rule("fixed cos>=0.85 & ent>=0.90 + vetoes", ((te.cos >= 0.85) & (te.ent >= 0.90) & te.veto_pass).values, te))
    res.append(eval_rule("fixed cos>=0.80 & ent>=0.50 + vetoes", ((te.cos >= 0.80) & (te.ent >= 0.50) & te.veto_pass).values, te))
    res.append(eval_rule("learned, vetoes v1 (ablation)", ((te.cos >= tau) & te.veto_pass_v1 & (te.p <= lam_eff)).values, te))
    res.append(eval_rule("learned, NO vetoes (ablation)", ((te.cos >= tau) & (te.p <= lam_eff)).values, te))
    res.append(eval_rule("entailment-only ent>=0.90 + vetoes", ((te.ent >= 0.90) & te.veto_pass).values, te))
    # fixed thresholds tuned on CALIB with the same binomial rule (fair baseline)
    best = None
    for tc in np.arange(0.70, 0.99, 0.01):
        for ee in np.arange(0.3, 0.99, 0.02):
            dele = (ca.cos >= tc) & (ca.ent >= ee) & ca.veto_pass
            m, a = int(dele.sum()), int((dele & (ca.label == 0)).sum())
            if m and cal.b(a, m, lam_p0 or 0.99) <= ALPHA and (best is None or a > best[2]):
                best = (round(float(tc), 2), round(float(ee), 2), a)
    if best:
        tc, ee, _ = best
        res.append(eval_rule(f"fixed cos>={tc} & ent>={ee} + vetoes (calib-tuned)",
                             ((te.cos >= tc) & (te.ent >= ee) & te.veto_pass).values, te))
    out["test_rules"] = res
    for r in res:
        log.info("%-55s P=%.3f R=%.3f F1=%.3f m=%d a=%d b=%.3g pass99=%s", r["name"], r["precision"],
                 r["recall"], r["f1"], r["m"], r["a"], r["b_value"], r["passes_99"])

    # per kind (natural vs synthetic reported separately) and per variant type
    pred = te.H & (te.p <= lam_eff)
    out["test_by_kind"] = {k: eval_rule(k, pred[te.kind == k].values, te[te.kind == k]) for k in te.kind.unique()}
    out["test_by_vtype"] = {}
    for vt, g in te.groupby("vtype"):
        pg = pred[g.index]
        out["test_by_vtype"][vt] = {"n": int(len(g)), "label": int(g.label.iloc[0]) if g.label.nunique() == 1 else "mixed",
                                    "deleted": int(pg.sum()), "delete_rate": float(pg.mean()),
                                    "veto_pass_rate": float(g.veto_pass.mean()), "mean_cos": float(g.cos.mean()),
                                    "mean_ent": float(g.ent.mean())}

    # confirmatory: one decision per prompt among eligible (H=1) test pairs
    He = te[te.H]
    conf = []
    for seed in range(20):
        s = one_per_prompt(He, seed)
        dele = s.p <= lam_eff
        m, a = int(dele.sum()), int((dele & (s.label == 0)).sum())
        conf.append({"seed": seed, "prompts": int(len(s)), "m": m, "a": a, "b": cal.b(a, m)})
    out["test_confirmatory_one_per_prompt"] = conf

    # probability quality on held-out eligible candidates
    bs = cal.brier(He.p.values, He.label.values)
    rel, ece = cal.reliability(He.p.values, He.label.values)
    auc = roc_auc_score(He.label.values, He.p.values) if He.label.nunique() == 2 else float("nan")
    out["probability"] = {"brier": bs, "ece": ece, "auc": auc, "reliability": rel, "n": int(len(He)),
                          "base_rate_brier": cal.brier(np.full(len(He), He.label.mean()), He.label.values)}
    log.info("test eligible n=%d Brier=%.4f (base-rate %.4f) ECE=%.4f AUC=%.4f", len(He), bs,
             out["probability"]["base_rate_brier"], ece, auc)

    # ---------------- 4. feature ablations (same protocol) ----------------
    abl = {}
    for name, cols in {"cos": [0], "ent": [1], "cos+ent": [0, 1], "cos+ent+len": [0, 1, 2]}.items():
        Xtr = rm.features(elig.cos.values, elig.ent.values, elig.length.values)[:, cols].double()
        ytr = torch.tensor(elig.label.values, dtype=torch.float64)
        lin = torch.nn.Linear(len(cols), 1).double()
        opt = torch.optim.LBFGS(lin.parameters(), max_iter=500, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            l = torch.nn.functional.binary_cross_entropy_with_logits(lin(Xtr).squeeze(-1), ytr) + 1e-3 * lin.weight.pow(2).sum()
            l.backward()
            return l
        opt.step(closure)

        def pr(d):
            X = rm.features(d.cos.values, d.ent.values, d.length.values)[:, cols].double()
            return torch.sigmoid(lin(X).squeeze(-1)).detach().numpy()
        pc, pt = pr(Hc), pr(He)
        ch, _ = cal.select_risk_threshold(pc, Hc.label.values == 0, LAMBDA_GRID, p0=lam_p0 or 0.99)
        l2 = ch["lambda"] if ch else -1
        predt = np.zeros(len(te), bool)
        predt[np.where(te.H.values)[0]] = pt <= l2
        r = eval_rule(name, predt, te)
        r.update(lambda_=l2, brier=cal.brier(pt, He.label.values),
                 auc=roc_auc_score(He.label.values, pt) if He.label.nunique() == 2 else float("nan"))
        abl[name] = r
        log.info("ablation %-12s lambda=%s P=%.3f R=%.3f F1=%.3f Brier=%.4f AUC=%.4f", name, l2, r["precision"],
                 r["recall"], r["f1"], r["brier"], r["auc"])
    out["ablations"] = abl
    te[["pair_id", "kind", "vtype", "label", "cos", "ent", "length", "veto_pass", "H", "p"]].to_csv(
        DERIVED / "test_pairs_scored.csv", index=False)
    save_json(out, "e04_risk_results.json")


if __name__ == "__main__":
    main()
