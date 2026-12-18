"""E03b - Audit of construction labels for LLM-generated synthetic pairs.

A random sample of paraphrase / compress (labeled SAFE) and add_detail (labeled UNSAFE) pairs is
re-read by Claude, who records whether the construction label is actually correct. Rule-based
variants (number / negation / entity / constraint / filler / surface) are exact string edits and
are not audited. The agreement rate estimates label noise; labels are NOT changed.

  python experiments/e03b_label_audit.py sample   -> writes data_cache/derived/audit_sample.csv
  python experiments/e03b_label_audit.py score    -> reads audit_verdicts.txt, writes results JSON
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt.calibration import clopper_pearson  # noqa: E402
from ecoprompt.config import DATA_CACHE  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json  # noqa: E402

D = DATA_CACHE / "derived"
PLAN = {"paraphrase": 60, "compress": 40, "add_detail": 50}

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "sample"
    if mode == "sample":
        df = pd.read_csv(D / "synthetic_pairs.csv", keep_default_na=False)
        df = df[df.source != "claude_code"]          # audit sample is public text only
        s = pd.concat([df[df.vtype == t].sample(n, random_state=11) for t, n in PLAN.items()])
        s = s.sample(frac=1, random_state=5).reset_index(drop=True)
        s["aid"] = range(len(s))
        s[["aid", "pair_id", "vtype", "label", "ref", "cand"]].to_csv(D / "audit_sample.csv", index=False)
        print(len(s))
    else:
        log = get_logger("e03b_label_audit")
        s = pd.read_csv(D / "audit_sample.csv", keep_default_na=False)
        v = {int(a): int(b) for a, b in re.findall(r"(\d+):([01])", (D / "audit_verdicts.txt").read_text())}
        s["correct"] = s.aid.map(v)
        out = {}
        for t, g in s.groupby("vtype"):
            k, n = int(g.correct.sum()), int(g.correct.notna().sum())
            lo, hi = clopper_pearson(k, n)
            out[t] = {"n": n, "label_correct": k, "agreement": k / n, "ci95": [lo, hi]}
            log.info("%-11s construction label correct %d/%d = %.3f  CI95 [%.3f, %.3f]", t, k, n, k / n, lo, hi)
        save_json(out, "e03b_label_audit.json")
