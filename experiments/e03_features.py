"""E03 - Compute the three risk features and hard-veto outcomes for every labeled pair.

Pairs = synthetic (label by construction) + natural pairs labeled by Claude (label_source=claude).
Features (paper 3.2): s = cosine(MPNet(ref), MPNet(cand)), e = P(entail | premise=ref, hypothesis=cand)
from the frozen NLI cross-encoder, length = candidate tokens (standardized later with TRAIN stats).
Output: data_cache/derived/pairs_features.csv
"""
import re
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt import vetoes  # noqa: E402
from ecoprompt.config import DATA_CACHE  # noqa: E402
from ecoprompt.cosine import cosine  # noqa: E402
from ecoprompt.encoder import encode  # noqa: E402
from ecoprompt.logging_utils import Timer, get_logger, save_json, set_seed  # noqa: E402
from ecoprompt.tokens import count_tokens  # noqa: E402
from ecoprompt.verifier import entailment  # noqa: E402

log = get_logger("e03_features")
DERIVED = DATA_CACHE / "derived"


def load_claude_labels() -> dict:
    txt = (DERIVED / "claude_labels.txt").read_text()
    return {int(a): int(b) for a, b in re.findall(r"(\d+):([01])", txt)}


def main():
    set_seed()
    syn = pd.read_csv(DERIVED / "synthetic_pairs.csv", keep_default_na=False)
    syn = syn[(syn.cand != "") & (syn.cand != "__DROP__")]
    nat = pd.read_csv(DERIVED / "natural_to_label.csv", keep_default_na=False)
    labels = load_claude_labels()
    nat = nat[nat.lid.isin(labels)].copy()
    nat["label"] = nat.lid.map(labels)
    nat["label_source"] = "claude"
    log.info("synthetic pairs: %d, Claude-labeled natural pairs: %d (safe=%d)", len(syn), len(nat),
             int((nat.label == 0).sum()))
    cols = ["pair_id", "prompt_id", "source", "split", "kind", "vtype", "ref", "cand", "label", "label_source"]
    df = pd.concat([syn[cols], nat[cols]], ignore_index=True)
    df["label"] = df.label.astype(int)

    with Timer() as t:
        R = encode(df.ref.tolist(), batch_size=128)
        C = encode(df.cand.tolist(), batch_size=128)
        df["cos"] = cosine(R, C).numpy()
    log.info("cosine features in %.1fs", t.s)
    with Timer() as t:
        df["ent"] = entailment(df.ref.tolist(), df.cand.tolist(), batch_size=64).numpy()
    log.info("entailment features in %.1fs (%.1f ms/pair)", t.s, 1000 * t.s / len(df))
    df["length"] = [count_tokens(c) for c in df.cand]
    chk = [vetoes.check(r, c) for r, c in zip(df.ref, df.cand)]
    df["veto_pass"] = [ok for ok, _ in chk]
    df["veto_reasons"] = ["|".join(w) for _, w in chk]
    df["veto_pass_v1"] = [vetoes.check_v1(r, c)[0] for r, c in zip(df.ref, df.cand)]   # ablation
    df.to_csv(DERIVED / "pairs_features.csv", index=False)

    summ = df.groupby(["kind", "vtype"]).agg(n=("label", "size"), unsafe_rate=("label", "mean"),
                                             cos=("cos", "mean"), ent=("ent", "mean"),
                                             veto_pass=("veto_pass", "mean")).round(3)
    log.info("\n%s", summ.to_string())
    split = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    log.info("by split (label 0=safe, 1=unsafe):\n%s", split.to_string())
    save_json({"by_type": summ.reset_index().to_dict(orient="records"),
               "by_split": split.reset_index().to_dict(orient="records"), "n_pairs": len(df)},
              "e03_features_summary.json")


if __name__ == "__main__":
    main()
