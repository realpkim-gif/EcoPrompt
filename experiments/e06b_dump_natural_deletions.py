"""E06b - List the NATURAL (non-injected) sentences that each semantic method deleted on TEST, for labeling.

Each unique (reference, deleted) pair is keyed by sha1(ref || cand)[:12]. Claude read every pair and wrote
`<key>:<0|1>` lines to data_cache/derived/claude_labels_e2e.txt (0 = reference already carries all of the
deleted sentence's content; 1 = information lost). Pairs from Claude Code prompts are listed only locally.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt.config import DATA_CACHE  # noqa: E402

D = DATA_CACHE / "derived"


def key(ref: str, cand: str) -> str:
    return hashlib.sha1(f"{ref}||{cand}".encode("utf-8")).hexdigest()[:12]


if __name__ == "__main__":
    d = pd.read_csv(D / "e2e" / "deletions.csv", keep_default_na=False)
    d = d[(d.split == "test") & (d.injected.astype(str) == "False")]
    d["key"] = [key(r, c) for r, c in zip(d.ref, d.cand)]
    u = d.drop_duplicates("key")
    print(f"{len(d)} natural deletions, {len(u)} unique pairs; by method: {d.method.value_counts().to_dict()}")
    with open(D / "e2e_to_label.txt", "w", encoding="utf-8") as f:
        for _, r in u.sort_values("cos", ascending=False).iterrows():
            f.write(f"## {r.key} [{r.source}] cos={float(r.cos):.3f} ent={r.ent}\nR: {r.ref}\nC: {r.cand}\n")
