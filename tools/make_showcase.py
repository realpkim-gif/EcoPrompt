"""Render before/after examples (public benchmark text only) to docs/showcase/*.html and *.png.

Each example shows the original prompt with
  exact duplicates      grey strike-through
  verified deletions    red strike-through, numbered; the kept sentence that covers it is green with the same number
and a footer with token counts and the four check values for every deletion.
Screenshots are taken with headless Microsoft Edge (Windows) if available.
"""
import html
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ecoprompt.pipeline import Gate, Policy, compress  # noqa: E402
from ecoprompt.risk import RiskModel  # noqa: E402

OUT = ROOT / "docs" / "showcase"
IMG = OUT / "img"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
CSS = """body{font:15px/1.55 system-ui,sans-serif;max-width:980px;margin:20px auto;padding:0 18px;color:#1d1d1f;background:#fff}
h1{font-size:20px;margin:0} .sub{color:#666;font-size:13px;margin-bottom:12px}
.doc{border:1px solid #ddd;border-radius:10px;padding:14px 18px;white-space:pre-wrap}
.ex{color:#999;text-decoration:line-through} .del{color:#b3261e;text-decoration:line-through;background:#fdecea}
.ref{background:#e3f4ea;border-bottom:2px solid #2a7} sup{font-weight:700;font-size:11px}
table{border-collapse:collapse;width:100%;margin-top:12px;font-size:13px} td,th{border-top:1px solid #eee;padding:6px;text-align:left;vertical-align:top}
.stats{display:flex;gap:28px;margin:10px 0} .stats b{font-size:22px;display:block}
.legend span{margin-right:16px;font-size:13px}"""


def render(title, sub, context, question, res):
    tag = {}
    n = 0
    for d in res.decisions:
        if d["delete"]:
            n += 1
            tag.setdefault(d["cand"], []).append(("del", n, d))
            tag.setdefault(d["ref"], []).append(("ref", n, d))
    parts = []
    for i, s in enumerate(res.segments):
        t = html.escape(s.text)
        marks = tag.get(i, [])
        if any(m[0] == "del" for m in marks):
            k = [m[1] for m in marks if m[0] == "del"][0]
            parts.append(f'<span class="del">{t}</span><sup style="color:#b3261e">{k}</sup>')
        elif not res.keep[i]:
            parts.append(f'<span class="ex">{t}</span>')
        elif marks:
            ks = ",".join(str(m[1]) for m in marks)
            parts.append(f'<span class="ref">{t}</span><sup style="color:#175">{ks}</sup>')
        else:
            parts.append(t)
    rows = "".join(f"<tr><td>{k}</td><td>{html.escape(res.segments[d['cand']].core)}</td>"
                   f"<td>{html.escape(res.segments[d['ref']].core)}</td><td>{d['cos']:.2f}</td><td>{d['ent']:.2f}</td>"
                   f"<td>{d['p']:.3f}</td></tr>"
                   for k, d in enumerate([d for d in res.decisions if d["delete"]], 1))
    red = 100 * (1 - res.tokens_out / res.tokens_in)
    ex = res.counts["exact_removed"]
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>{CSS}</style></head><body>
<h1>{html.escape(title)}</h1><div class="sub">{html.escape(sub)}</div>
<div class="stats"><div><b>{res.tokens_in:,}</b>tokens before</div><div><b>{res.tokens_out:,}</b>tokens after</div>
<div><b>&minus;{red:.1f}%</b>reduction</div><div><b>{ex}</b>exact duplicates</div><div><b>{res.counts['semantic_removed']}</b>verified deletions</div></div>
<div class="legend"><span class="ex">exact duplicate removed</span><span class="del">verified deletion</span><span class="ref">kept sentence that covers it</span></div>
<div class="doc">{''.join(parts)}

<b>{html.escape(question)}</b></div>
<table><tr><th>#</th><th>Deleted</th><th>Kept (covers it)</th><th>cos</th><th>entail</th><th>risk p</th></tr>{rows}</table>
<div class="sub">Deleted only if cos &ge; 0.51, all hard vetoes pass, and risk p &le; &lambda; = 0.105. Token counts: tiktoken cl100k_base.</div>
</body></html>"""


def shot(html_path, png, h=1400):
    if EDGE.exists():
        subprocess.run([str(EDGE), "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size=1020,{h}",
                        f"--screenshot={png}", html_path.resolve().as_uri()], capture_output=True, timeout=60)


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    rm = RiskModel.load(ROOT / "artifacts" / "risk_model.json")
    pol = Policy(kind="learned", risk=rm)
    D = ROOT / "data_cache" / "derived" / "redundant"
    P = pd.read_csv(D / "prompts.csv", keep_default_na=False).set_index("id")
    dels = pd.read_csv(D / "deletions.csv", keep_default_na=False)
    picks = []
    for src, title in (("msmarco", "Web search results (MS MARCO)"), ("multinews", "Several news articles on one event (Multi-News)")):
        cnt = dels[dels.source == src].groupby("prompt_id").size().sort_values(ascending=False)
        short = [i for i in cnt.index if P.loc[i, "n_tokens"] < 1400] or list(cnt.index)
        picks.append((src, short[0], title))
    rag = P[P.source == "rag_overlap"].sort_values("n_tokens").index[0]
    picks.append(("rag_overlap", rag, "Overlapping RAG chunks (LongBench document)"))
    index = []
    for src, pid, title in picks:
        r = P.loc[pid]
        res = compress(r.context, r.question, pol, Gate())
        name = f"example_{src}"
        hp = OUT / f"{name}.html"
        hp.write_text(render(title, f"{pid} - held-out test data, frozen thresholds", r.context, r.question, res),
                      encoding="utf-8")
        shot(hp, IMG / f"{name}.png", 1600 if src != "rag_overlap" else 2400)
        index.append({"example": name, "prompt_id": pid, "tokens_in": res.tokens_in, "tokens_out": res.tokens_out,
                      "exact": res.counts["exact_removed"], "semantic": res.counts["semantic_removed"]})
        print(index[-1])
    (OUT / "examples.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
