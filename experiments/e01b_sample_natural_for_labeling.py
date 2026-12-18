"""E01b - Stratified sample of NATURAL pairs for labeling by Claude (record of the step that was run).

Strata (cosine bin x hard-veto outcome) over natural_pairs.csv produced by the FIRST e01 run:
  veto-pass: [0.9,1] 110, [0.8,0.9) 90, [0.7,0.8) 70, [0.5,0.7) 40
  veto-fail: [0.9,1] 35,  [0.8,0.9) 30, [0.7,0.8) 25, [0.5,0.7) 30
Each pair was then read and labeled y=0 (reference already contains everything in the candidate)
or y=1 (deleting the candidate loses information or changes intent; narrative repeats of events,
list entries and dialogue lines count as distinct). Labels: data_cache/derived/claude_labels.txt.
The labeled file is frozen: this script refuses to overwrite it (later e01 runs use a revised
sentence splitter, so re-sampling would produce different pairs).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt import vetoes  # noqa: E402
from ecoprompt.config import DATA_CACHE  # noqa: E402

D = DATA_CACHE / "derived"
OUT = D / "natural_to_label.csv"
PLAN = {("90+", True): 110, ("80-90", True): 90, ("70-80", True): 70, ("90+", False): 35,
        ("80-90", False): 30, ("70-80", False): 25, ("50-70", True): 40, ("50-70", False): 30}

if __name__ == "__main__":
    if OUT.exists():
        sys.exit(f"{OUT} exists and is labeled; not overwriting.")
    d = pd.read_csv(D / "natural_pairs.csv", keep_default_na=False)
    d["veto_pass"] = [vetoes.check_v1(r, c)[0] for r, c in zip(d.ref, d.cand)]   # v1 rules were current then
    d["bin"] = pd.cut(d.cos_greedy, [0.5, 0.7, 0.8, 0.9, 1.01], right=False, labels=["50-70", "70-80", "80-90", "90+"])
    parts = [d[(d.bin == b) & (d.veto_pass == v)].sample(n, random_state=7) for (b, v), n in PLAN.items()]
    s = pd.concat(parts).sample(frac=1, random_state=3).reset_index(drop=True)
    s["lid"] = range(len(s))
    s.to_csv(OUT, index=False)
