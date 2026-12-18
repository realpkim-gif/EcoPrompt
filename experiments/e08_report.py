"""E08 - Figures and summary tables from the saved results (no new computation on models).

Reads results/*.json and data_cache/derived/* ; writes figures/*.png and results/tables.md.
Natural deletions made by the pipelines are scored with Claude's labels in
data_cache/derived/claude_labels_e2e.txt (when present).
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt import calibration as cal  # noqa: E402
from ecoprompt.config import DATA_CACHE, FIGURES, PRICE_IN, PRICE_OUT, RESULTS  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json  # noqa: E402

log = get_logger("e08_report")
DERIVED = DATA_CACHE / "derived"
E2E = DERIVED / "e2e"
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C0, C1, C2, C3, C4 = "#2a6f97", "#e07a5f", "#81b29a", "#6d597a", "#f2cc8f"


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def fig_screen(r4, T):
    g = pd.DataFrame(r4["screen"]["grid_strict"]); gc = pd.DataFrame(r4["screen"]["grid_cosine_only"])
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(gc.tau, gc.recall, color=C0, label="cosine screening only")
    ax[0].plot(g.tau, g.recall, color=C1, label="cosine + hard vetoes")
    ax[0].axhline(0.99, ls=":", color="gray"); ax[0].axvline(r4["screen"]["tau"], ls="--", color="k", lw=0.8)
    ax[0].set(xlabel="screening threshold τ", ylabel="recall of safe pairs (calib)", title="Screening recall")
    ax[0].legend(frameon=False)
    ax[1].plot(g.tau, g.verif_fraction, color=C3)
    ax[1].set(xlabel="τ", ylabel="fraction needing NLI  c(τ)", title="Verification workload (calib pairs)")
    fig.tight_layout(); fig.savefig(FIGURES / "fig_screen_threshold.png"); plt.close(fig)
    T.append("## Screening threshold (calibration)\n")
    T.append(f"- Selected τ = **{r4['screen']['tau']}** via *{r4['screen']['rule']}* "
             f"(primary strict rule {'ABSTAINED' if r4['screen']['primary_abstained'] else 'qualified'}).")
    T.append("- Threshold ladder (largest τ with b(B,P) ≤ 0.05 at target p0): " + "; ".join(
        f"{t['mode']} p0={t['p0']}: {t['choice']['tau'] if t['choice'] else 'abstain'}" for t in r4["screen"]["tiers"]))
    lam = r4["lambda"]
    T.append(f"- Risk threshold: λ = **{lam['lambda']}** at p0 = {lam['p0']} (primary p0 = 0.99 "
             f"{'ABSTAINED' if lam['primary_abstained'] else 'qualified'}); calibration H=1 pairs {lam['n_H_calib']} "
             f"(safe {lam['n_H_calib_safe']}). Ladder: " + "; ".join(
        f"p0={t['p0']}: " + (f"λ={t['choice']['lambda']} (m={t['choice']['m']}, a={t['choice']['a']}, b={t['choice']['p_value']:.3g})"
                             if t['choice'] else "abstain") for t in lam["tiers"]))
    T.append(f"- Hard vetoes reject {100 * r4['screen']['veto_false_reject_rate_safe']:.1f}% of SAFE calibration pairs "
             f"(reasons: {r4['screen']['veto_reasons_on_safe']}).\n")


def fig_lambda(r4, T):
    g = pd.DataFrame(r4["lambda"]["grid"])
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(g["lambda"], g.precision, color=C0, label="precision")
    ax[0].plot(g["lambda"], g.lower95, color=C1, label="one-sided 95% lower bound")
    ax[0].axhline(0.99, ls=":", color="gray")
    if r4["lambda"]["lambda"] is not None:
        ax[0].axvline(r4["lambda"]["lambda"], ls="--", color="k", lw=0.8)
    ax[0].set(xlabel="risk threshold λ", ylabel="deletion precision (calib)", title="Risk threshold selection")
    ax[0].legend(frameon=False)
    ax[1].plot(g["lambda"], g.m, color=C3, label="deletions m"); ax[1].plot(g["lambda"], g.a, color=C2, label="safe a")
    ax[1].axhline(299, ls=":", color="gray"); ax[1].text(0.3, 305, "m = 299 (zero-failure minimum)", fontsize=7)
    ax[1].set(xlabel="λ", ylabel="count", title="Deletions available for the exact test"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES / "fig_risk_lambda.png"); plt.close(fig)


def fig_reliability(r4, T):
    rel = pd.DataFrame(r4["probability"]["reliability"])
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], ls=":", color="gray")
    ax.scatter(rel.mean_pred, rel.frac_pos, s=np.clip(rel.n, 10, 300), color=C0, alpha=0.8)
    ax.plot(rel.mean_pred, rel.frac_pos, color=C0, lw=0.8)
    pr = r4["probability"]
    ax.set(xlabel="predicted deletion risk p", ylabel="observed unsafe fraction",
           title=f"Reliability (test, n={pr['n']})\nBrier {pr['brier']:.3f}  ECE {pr['ece']:.3f}  AUC {pr['auc']:.3f}")
    fig.tight_layout(); fig.savefig(FIGURES / "fig_reliability.png"); plt.close(fig)


def fig_features(T):
    df = pd.read_csv(DERIVED / "pairs_features.csv", keep_default_na=False)
    df["veto_pass"] = df.veto_pass.astype(str) == "True"
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.3))
    for lab, col, name in ((0, C2, "safe (y=0)"), (1, C1, "unsafe (y=1)")):
        d = df[(df.label.astype(int) == lab) & df.veto_pass]
        ax[0].scatter(d.cos, d.ent, s=4, alpha=0.35, color=col, label=name)
    ax[0].set(xlabel="cosine s", ylabel="entailment e", title="Pairs that pass all hard vetoes"); ax[0].legend(frameon=False, markerscale=3)
    vt = df.groupby("vtype").agg(veto=("veto_pass", "mean"), lab=("label", lambda x: x.astype(int).mean())).sort_values("lab")
    ax[1].barh(vt.index, vt.veto, color=[C2 if l < 0.5 else C1 for l in vt.lab])
    ax[1].set(xlabel="fraction passing hard vetoes", title="Veto pass rate by variant type\n(green = safe types, red = unsafe)")
    fig.tight_layout(); fig.savefig(FIGURES / "fig_features.png"); plt.close(fig)


def table_rules(r4, T):
    T.append("## Held-out pair-level deletion decisions (test split)\n")
    c = r4["counts"]
    T.append(f"Pairs: train {c['train']['n']} (safe {c['train']['safe']}), calib {c['calib']['n']} (safe {c['calib']['safe']}), "
             f"test {c['test']['n']} (safe {c['test']['safe']}).\n")
    T.append("| Rule | Precision | Recall | F1 | Coverage | Deletions m | Safe a | b(a,m) | ≥99% claim? | ≥95% claim? |")
    T.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in r4["test_rules"]:
        T.append(f"| {r['name']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['coverage']:.3f} | "
                 f"{r['m']} | {r['a']} | {r['b_value']:.3g} | {'yes' if r['passes_99'] else 'no'} | {'yes' if r.get('passes_95') else 'no'} |")
    T.append("\nBy kind (learned rule):\n")
    T.append("| Kind | Precision | Recall | F1 | m | a |")
    T.append("|---|---|---|---|---|---|")
    for k, r in r4["test_by_kind"].items():
        T.append(f"| {k} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['m']} | {r['a']} |")
    T.append("\nFeature ablations (same protocol):\n")
    T.append("| Features | λ | Precision | Recall | F1 | Brier | AUC |")
    T.append("|---|---|---|---|---|---|---|")
    for k, r in r4["ablations"].items():
        T.append(f"| {k} | {r['lambda_']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['brier']:.4f} | {r['auc']:.3f} |")
    f = r4["fit"]
    T.append(f"\nFitted (PyTorch L-BFGS, BCE): w = {np.round(f['w'], 4).tolist()}, b = {f['b']:.4f}; "
             f"sklearn check w = {np.round(f['sklearn_w'], 4).tolist()}, b = {f['sklearn_b']:.4f}; "
             f"n = {f['n_train_eligible']} rule-eligible training pairs ({f['n_train_unsafe']} unsafe).")
    pr = r4["probability"]
    T.append(f"Probability quality on held-out eligible candidates: Brier {pr['brier']:.4f} "
             f"(base-rate {pr['base_rate_brier']:.4f}), ECE {pr['ece']:.4f}, AUC {pr['auc']:.3f}, n = {pr['n']}.")
    conf = pd.DataFrame(r4["test_confirmatory_one_per_prompt"])
    T.append(f"Confirmatory one-decision-per-prompt draws (20 seeds): median m = {conf.m.median():.0f}, "
             f"median safe a = {conf.a.median():.0f}, all b(a,m) ≤ 0.05 in {(conf.b <= 0.05).sum()}/20 draws.\n")


def fig_pca(r5, T):
    ev = r5["explained_variance_cumulative"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    ks = [int(k) for k in ev]; ax[0].plot(ks, list(ev.values()), "o-", color=C0)
    ax[0].set(xscale="log", xlabel="components k", ylabel="cumulative explained variance", title="PCA on MPNet embeddings (train)")
    rr = pd.DataFrame(r5["shortlist_recall"])
    for k, g in rr.groupby("k"):
        ax[1].plot(g.h, g["recall_s>=0.8"], "o-", label=f"k={k}")
    ax[1].axhline(0.99, ls=":", color="gray")
    ax[1].set(xscale="log", xlabel="shortlist size h", ylabel="neighbour recall (s ≥ 0.8)", title="Shortlist recall (calib)")
    ax[1].legend(frameon=False, fontsize=7)
    mw = pd.DataFrame(r5["modeled_work"])
    ax[2].plot(mw.n, mw.full / 1e6, color=C0, label="full-dimensional matching")
    ax[2].plot(mw.n, mw.pca / 1e6, color=C1, label="PCA + rescoring")
    ax[2].axvline(143, ls="--", color="k", lw=0.8); ax[2].text(150, mw.full.max() / 1e6 * 0.8, "crossover 143", fontsize=7)
    ax[2].set(xlabel="eligible sentences n", ylabel="multiply-adds (millions)", title="Paper Figure D (unit-cost model)")
    ax[2].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / "fig_pca_variance_recall_model.png"); plt.close(fig)

    lat = pd.read_csv(DERIVED / "pca_latency_raw.csv")
    devs = list(lat.device.unique())
    fig, ax = plt.subplots(1, len(devs), figsize=(4 * len(devs), 3.3))
    for a, d in zip(np.atleast_1d(ax), devs):
        L = lat[lat.device == d]
        for col, c, name in (("t_full", C0, "full matching"), ("t_pca", C1, "PCA (k=64,h=4)"), ("t_gram", C3, "Gram matrix")):
            med = L.groupby("n")[col].median(); q1 = L.groupby("n")[col].quantile(.25); q3 = L.groupby("n")[col].quantile(.75)
            a.plot(med.index, med * 1e3, "o-", ms=3, color=c, label=name)
            a.fill_between(med.index, q1 * 1e3, q3 * 1e3, color=c, alpha=0.15)
            coef = r5["fits"][d][col]["coef"]; nn = np.linspace(10, L.n.max(), 200)
            a.plot(nn, (coef[0] * nn ** 2 + coef[1] * nn + coef[2]) * 1e3, ls=":", color=c, lw=0.8)
        a.axvline(143, ls="--", color="gray", lw=0.8)
        xs = r5["fits"][d]["crossover_fit"]
        a.set(xscale="log", yscale="log", xlabel="eligible sentences n", ylabel="matching latency (ms)",
              title=f"{d}: fitted crossover {', '.join(f'{x:.0f}' for x in xs) or 'none'}")
        a.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / "fig_pca_latency_measured.png"); plt.close(fig)

    T.append("## Adaptive PCA\n")
    T.append(f"- Theoretical crossover (d=768, k=64): n > {r5['theory']['64']['crossover_n']:.2f} → 143 (verified in tests).")
    for d, f in r5["fits"].items():
        T.append(f"- {d}: fitted quadratic crossover {['%.0f' % x for x in f['crossover_fit']] or 'none in range'}; "
                 f"PCA ≥10% faster at measured n = {f['pca_wins_at_n']}; held-out fit error (median rel.) "
                 f"full {f['t_full']['heldout_median_rel_err']:.2f}, PCA {f['t_pca']['heldout_median_rel_err']:.2f}.")
    T.append(f"- Frozen gate: `{r5['gate']}`\n")
    T.append("| k | h | recall (all) | recall s≥0.8 | recall s≥0.9 | mean cos gap |")
    T.append("|---|---|---|---|---|---|")
    for r in r5["shortlist_recall"]:
        T.append(f"| {r['k']} | {r['h']} | {r['recall']:.4f} | {r['recall_s>=0.8']:.4f} | {r['recall_s>=0.9']:.4f} | {r['mean_cos_gap']:.5f} |")
    T.append("")


def natural_labels():
    p = DERIVED / "claude_labels_e2e.txt"
    if not p.exists():
        return {}
    return {k: int(v) for k, v in re.findall(r"([0-9a-f]{12}):([01])", p.read_text())}


def e2e_tables(r7, T):
    R = pd.read_csv(E2E / "e2e_rows.csv", keep_default_na=False)
    D = pd.read_csv(E2E / "deletions.csv", keep_default_na=False) if (E2E / "deletions.csv").stat().st_size > 5 else pd.DataFrame()
    labs = natural_labels()
    T.append("## End-to-end compression (held-out TEST prompts)\n")
    T.append("Token counts use tiktoken cl100k_base as a proxy for Claude's tokenizer.\n")
    for col in ("t_total", "t_encode", "t_match", "t_verify"):
        if col in R:
            R[col] = pd.to_numeric(R[col], errors="coerce")
    te = R[R.split == "test"]
    T.append("| Version | Source | Method | Prompts | Token reduction % | Median latency (s) | Exact removed | Semantic removed | Injected safe removed / total | Injected UNSAFE removed |")
    T.append("|---|---|---|---|---|---|---|---|---|---|")
    num = lambda s: pd.to_numeric(s, errors="coerce").fillna(0)
    rows = []
    for (ver, src, m), g in te.groupby(["version", "source", "method"]):
        red = 100 * (1 - g.tokens_out.sum() / g.tokens_in.sum())
        rows.append({"version": ver, "source": src, "method": m, "red": red})
        T.append(f"| {ver} | {src} | {m} | {len(g)} | {red:.2f} | {g.t_total.median():.3f} | {num(g.exact_removed).sum():.0f} | "
                 f"{num(g.semantic_removed).sum():.0f} | {num(g.injected_safe_removed).sum():.0f}/{num(g.injected_safe_total).sum():.0f} | "
                 f"{num(g.injected_unsafe_removed).sum():.0f} |")
    T.append("")
    # aggregate token reduction over all natural test prompts (paper's 30% target)
    T.append("Aggregate input-token reduction over ALL natural held-out prompts (all sources pooled):\n")
    for m, g in te[te.version == "natural"].groupby("method"):
        T.append(f"- {m}: {100 * (1 - g.tokens_out.sum() / g.tokens_in.sum()):.2f}% ({g.tokens_in.sum()} → {g.tokens_out.sum()} tokens)")
    T.append("")
    # deletion safety
    if len(D):
        D["key"] = [__import__("hashlib").sha1((a + "||" + b).encode()).hexdigest()[:12] for a, b in zip(D.ref, D.cand)]
        D["inj"] = D.injected.astype(str) == "True"
        D["y"] = [int(float(l)) if inj and l != "" else labs.get(k) for inj, l, k in zip(D.inj, D.label, D.key)]
        T.append("Deletion safety of semantic deletions (injected = ground truth by construction; natural = Claude labels):\n")
        T.append("| Split | Method | Deletions | Injected (safe/unsafe) | Natural (safe/unsafe/unlabeled) | Precision | One-sided 95% lower bound | b(a,m) at p0=0.99 |")
        T.append("|---|---|---|---|---|---|---|---|")
        for (sp, m), g in D.groupby(["split", "method"]):
            yi, yn = g[g.inj].y, g[~g.inj].y
            known = g.y.dropna()
            a, mm = int((known == 0).sum()), int(len(known))
            T.append(f"| {sp} | {m} | {len(g)} | {int((yi == 0).sum())}/{int((yi == 1).sum())} | "
                     f"{int((yn == 0).sum())}/{int((yn == 1).sum())}/{int(yn.isna().sum())} | "
                     f"{(a / mm if mm else float('nan')):.3f} | {cal.one_sided_lower(a, mm) if mm else float('nan'):.3f} | {cal.b(a, mm):.3g} |")
        T.append("")
    # cost example
    nat = te[(te.version == "natural") & (te.method == "learned")]
    if len(nat):
        tin, tout = nat.tokens_in.sum(), nat.tokens_out.sum()
        T.append(f"Illustrative uncached input cost at ${PRICE_IN}/M tokens: {tin} → {tout} tokens = "
                 f"${PRICE_IN * tin / 1e6:.4f} → ${PRICE_IN * tout / 1e6:.4f} for {len(nat)} prompts "
                 f"(output tokens held fixed; not a Claude price quote).\n")
    # figure: token reduction
    rr = pd.DataFrame(rows)
    order = ["exact", "cosine", "fixed", "learned", "adaptive", "learned_pca_forced", "llmlingua2@0.9", "llmlingua2@0.7"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for a, ver in zip(ax, ("natural", "redundant")):
        sub = rr[rr.version == ver]
        srcs = sorted(sub.source.unique()); w = 0.8 / len(srcs)
        for i, s in enumerate(srcs):
            vals = [sub[(sub.source == s) & (sub.method == m)].red.mean() for m in order]
            a.bar(np.arange(len(order)) + i * w, vals, w, label=s, color=[C0, C1, C2][i % 3])
        a.set_xticks(np.arange(len(order)) + 0.4 - w / 2, order, rotation=40, ha="right", fontsize=7)
        a.set(title=f"{ver} prompts", ylabel="input-token reduction %"); a.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / "fig_token_reduction.png"); plt.close(fig)
    # latency breakdown for learned
    L = te[(te.method == "learned")].copy()
    if "t_encode" in L:
        L = L.sort_values("n_eligible")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for col, c in (("t_cleanup", C4), ("t_encode", C0), ("t_match", C1), ("t_verify", C3)):
            ax.scatter(pd.to_numeric(L.n_eligible), pd.to_numeric(L[col], errors="coerce") * 1e3, s=5, color=c, label=col[2:])
        ax.set(xscale="log", yscale="log", xlabel="eligible sentences", ylabel="ms", title="Per-stage preprocessing latency (EcoPrompt, GPU encoder)")
        ax.legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(FIGURES / "fig_stage_latency.png"); plt.close(fig)
        tot = {c: float(pd.to_numeric(L[c], errors="coerce").sum()) for c in ("t_cleanup", "t_encode", "t_match", "t_verify", "t_reconstruct", "t_total")}
        T.append("Stage share of total EcoPrompt preprocessing time (test prompts): " +
                 ", ".join(f"{k[2:]} {100 * v / tot['t_total']:.1f}%" for k, v in tot.items() if k != "t_total") + "\n")
    if r7:
        T.append("## Downstream quality (local Qwen2.5-3B-Instruct proxy)\n")
        T.append("| Source | Version | Method | n | F1 orig | F1 comp | Retention % [95% CI] | Token red. % | Answers changed |")
        T.append("|---|---|---|---|---|---|---|---|---|")
        for r in r7["rows"]:
            lo, hi = r["retention_ci95"]
            T.append(f"| {r['source']} | {r['version']} | {r['method']} | {r['n']} | {r['f1_original']:.3f} | {r['f1_compressed']:.3f} | "
                     f"{r['retention_pct']:.1f} [{lo:.1f}, {hi:.1f}] | {r['token_reduction_pct']:.2f} | {r['answers_changed']} |")
        q = pd.DataFrame(r7["rows"])
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for (src, ver), g in q[q.method != "none"].groupby(["source", "version"]):
            ax.scatter(g.token_reduction_pct, g.retention_pct, label=f"{src}/{ver}", s=18)
            for _, r in g.iterrows():
                ax.annotate(r.method.replace("llmlingua2", "LL2"), (r.token_reduction_pct, r.retention_pct), fontsize=5)
        ax.axhline(95, ls=":", color="gray"); ax.set(xlabel="input-token reduction %", ylabel="relative F1 retention %",
                                                     title="Quality vs compression"); ax.legend(frameon=False, fontsize=6)
        fig.tight_layout(); fig.savefig(FIGURES / "fig_quality_vs_tokens.png"); plt.close(fig)
        T.append("")


def fig_energy(T, R=None):
    q = np.linspace(1, 2, 100)
    a, h = 0.5, 0.05
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(q, 100 * (a * (1 - 1 / q) - h), color=C0, label="S_E(q), a=0.5, h=0.05")
    ax.plot(q, 100 * (1 - 1 / q), color=C1, ls="--", label="input-token savings")
    ax.set(xlabel="compression ratio q = T/T'", ylabel="%", title="Paper Figure C (illustrative model)")
    ax.legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(FIGURES / "fig_energy_model.png"); plt.close(fig)


def main():
    T = ["# EcoPrompt experiment tables (auto-generated by experiments/e08_report.py)\n"]
    d0 = load("e00_data_summary.json")
    if d0:
        T.append("## Data\n")
        T.append("| Source / split | Prompts | Eligible sentences | Tokens |")
        T.append("|---|---|---|---|")
        for k, v in sorted(d0["summary"].items()):
            T.append(f"| {k} | {v['prompts']} | {v['eligible_sentences']} | {v['tokens']} |")
        T.append(f"\nClaude Code history screening: {d0['coding_screening']}\n")
    r4, r5, r7 = load("e04_risk_results.json"), load("e05_pca_results.json"), load("e07_quality.json")
    au = load("e03b_label_audit.json")
    if au:
        T.append("## Label audit of LLM-generated synthetic pairs\n")
        T.append("Random public-text sample re-read by Claude; is the construction label actually correct?\n")
        T.append("| Variant | Construction label | n | Correct | Agreement [95% CI] |")
        T.append("|---|---|---|---|---|")
        for k, v in au.items():
            T.append(f"| {k} | {'unsafe' if k == 'add_detail' else 'safe'} | {v['n']} | {v['label_correct']} | "
                     f"{v['agreement']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] |")
        T.append("")
    if r4:
        fig_screen(r4, T); fig_lambda(r4, T); fig_reliability(r4, T); fig_features(T); table_rules(r4, T)
    if r5:
        fig_pca(r5, T)
    if (E2E / "e2e_rows.csv").exists():
        e2e_tables(r7, T)
    fig_energy(T)
    (RESULTS / "tables.md").write_text("\n".join(T), encoding="utf-8")
    log.info("wrote results/tables.md and %d figures", len(list(FIGURES.glob("*.png"))))


if __name__ == "__main__":
    main()
