"""Blind human labelling of EcoPrompt deletion decisions.

    python tools/label_tool.py build              -> data/private/labeling/label.html (open in any browser)
    python tools/label_tool.py score FILE.json    -> results/e11_human_labels.json (aggregates only)

The page shows a kept REFERENCE sentence and a CANDIDATE sentence that EcoPrompt deleted (or would delete) and asks
one question: "If the candidate is deleted and only the reference is kept, is any information lost?"
  Safe   (key S / 1) - the reference already says everything the candidate says
  Unsafe (key U / 2) - deleting the candidate loses or changes information (a fact, number, negation, constraint...)
  Unsure (key 3)     - excluded from the statistics, reported separately
The existing label (synthetic construction or Claude) is NOT shown, so the human label is independent.
Progress autosaves in the browser (localStorage); "Export" downloads labels_<annotator>.json.
Items can contain private Claude Code prompt text, so everything is written under data/private/ (git-ignored).

Sections, in priority order:
  A  test-split pairs that EcoPrompt deletes  -> the headline precision (paper's safety claim)
  B  calibration-split pairs that EcoPrompt deletes -> checks the lambda calibration
  C  deletions EcoPrompt made inside real prompts (E06 natural + E09 high-redundancy set)
  D  random sample of test pairs EcoPrompt keeps -> recall check
"""
import hashlib
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data_cache" / "derived"
OUTDIR = ROOT / "data" / "private" / "labeling"
SEED = 42


def key(ref, cand):
    return hashlib.sha1((ref + "||" + cand).encode()).hexdigest()[:12]


def load_items():
    sys.path.insert(0, str(ROOT))
    from ecoprompt.risk import RiskModel
    rm = RiskModel.load(ROOT / "artifacts" / "risk_model.json")
    feats = pd.read_csv(D / "pairs_features.csv", keep_default_na=False)
    feats["H"] = feats["veto_pass"].astype(str).str.lower().isin(["true", "1"]) & (feats.cos >= rm.screen)
    feats["p"] = rm.prob(feats.cos.values, feats.ent.values, feats.length.values).numpy()
    feats["deleted"] = feats.H & (feats.p <= rm.lam)
    items, seen = [], set()

    def add(sec, ref, cand, prior, meta):
        k = key(ref, cand)
        if k in seen or not ref.strip() or not cand.strip():
            return
        seen.add(k)
        items.append({"key": k, "section": sec, "ref": ref, "cand": cand, "prior": prior, **meta})

    for sec, split in (("A", "test"), ("B", "calib")):
        s = feats[(feats.split == split) & feats.deleted].sample(frac=1, random_state=SEED)
        for r in s.itertuples():
            add(sec, r.ref, r.cand, int(r.label), {"split": split, "kind": r.kind, "vtype": r.vtype, "source": r.source})
    e2e_lab = {}
    p = D / "claude_labels_e2e.txt"
    if p.exists():
        e2e_lab = dict(l.split(":") for l in p.read_text().split() if ":" in l)
    for f_, src in ((D / "e2e" / "deletions.csv", "e06"), (D / "redundant" / "deletions.csv", "e09")):
        if f_.exists():
            dd = pd.read_csv(f_, keep_default_na=False)
            if src == "e06":
                dd = dd[(dd.method == "learned") & (dd.split == "test") & (~dd.injected.astype(str).str.lower().eq("true"))]
            for r in dd.itertuples():
                k = key(r.ref, r.cand)
                add("C", r.ref, r.cand, int(e2e_lab[k]) if k in e2e_lab else None,
                    {"split": "test", "kind": src, "vtype": r.source, "source": r.source})
    kept = feats[(feats.split == "test") & ~feats.deleted].sample(150, random_state=SEED)
    for r in kept.itertuples():
        add("D", r.ref, r.cand, int(r.label), {"split": "test", "kind": r.kind, "vtype": r.vtype, "source": r.source})
    return items


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>EcoPrompt human labelling</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#1d1d1f;background:#fafafa}
h1{font-size:20px;margin:0 0 4px} .muted{color:#666;font-size:13px}
.card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:18px 20px;margin:14px 0}
.lab{font-size:12px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;color:#666;margin-bottom:4px}
.ref{border-left:4px solid #2a7;padding-left:12px} .cand{border-left:4px solid #d63;padding-left:12px}
.txt{white-space:pre-wrap;font-size:17px}
button{font:inherit;padding:10px 18px;border-radius:8px;border:1px solid #bbb;background:#fff;cursor:pointer;margin-right:8px}
button.safe{border-color:#2a7;color:#175} button.unsafe{border-color:#d63;color:#a32}
button.sel{outline:3px solid #333} .bar{height:6px;background:#e5e5e5;border-radius:3px;overflow:hidden}
.bar>div{height:100%;background:#2a7} .row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
kbd{border:1px solid #bbb;border-radius:4px;padding:0 5px;font-size:12px;background:#f3f3f3}
select,input{font:inherit;padding:6px}
</style></head><body>
<h1>EcoPrompt human labelling</h1>
<div class="muted">If the <b>candidate</b> is deleted and only the <b>reference</b> is kept, is any information lost?
Keys: <kbd>S</kbd>/<kbd>1</kbd> safe, <kbd>U</kbd>/<kbd>2</kbd> unsafe, <kbd>3</kbd> unsure, <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> move.
Progress saves automatically in this browser.</div>
<div class="card row">
 <label>Annotator <input id="ann" size="10" placeholder="your initials"></label>
 <label>Section <select id="sec"></select></label>
 <span id="prog" class="muted"></span>
 <button id="exp">Export labels</button>
 <label class="muted">Resume from file <input type="file" id="imp" accept=".json"></label>
</div>
<div class="bar"><div id="pbar" style="width:0"></div></div>
<div class="card"><div class="muted" id="meta"></div>
 <div class="ref"><div class="lab">Reference (kept)</div><div class="txt" id="ref"></div></div><br>
 <div class="cand"><div class="lab">Candidate (deleted)</div><div class="txt" id="cand"></div></div></div>
<div class="row"><button class="safe" data-v="0">Safe &mdash; nothing lost</button>
<button class="unsafe" data-v="1">Unsafe &mdash; information lost</button><button data-v="-1">Unsure</button>
<button id="prev">&larr; Back</button><button id="next">Skip &rarr;</button></div>
<div class="card"><div class="lab">Note (optional)</div><input id="note" style="width:100%" placeholder="e.g. drops the number 30"></div>
<script>
const ITEMS = __ITEMS__;
const SECNAMES = {A:"A. Test deletions (headline)",B:"B. Calibration deletions",C:"C. Deletions inside real prompts",D:"D. Kept test pairs (recall)"};
const S = JSON.parse(localStorage.getItem("eco_labels")||"{}");
let ann = localStorage.getItem("eco_ann")||""; document.getElementById("ann").value = ann;
const secSel = document.getElementById("sec");
[...new Set(ITEMS.map(i=>i.section))].forEach(s=>{const o=document.createElement("option");o.value=s;o.textContent=SECNAMES[s];secSel.appendChild(o)});
let list=[], pos=0;
function save(){localStorage.setItem("eco_labels",JSON.stringify(S))}
function pick(){list=ITEMS.filter(i=>i.section===secSel.value); pos=list.findIndex(i=>!(i.key in S)); if(pos<0)pos=0; show()}
function show(){const it=list[pos]; if(!it)return;
 document.getElementById("ref").textContent=it.ref; document.getElementById("cand").textContent=it.cand;
 document.getElementById("meta").textContent=`#${pos+1} of ${list.length} · ${it.kind} · ${it.vtype}`;
 document.getElementById("note").value=(S[it.key]||{}).note||"";
 document.querySelectorAll("button[data-v]").forEach(b=>b.classList.toggle("sel",!!S[it.key]&&String(S[it.key].v)===b.dataset.v));
 const done=list.filter(i=>i.key in S).length, all=ITEMS.filter(i=>i.key in S).length;
 document.getElementById("prog").textContent=`section ${done}/${list.length} · total ${all}/${ITEMS.length}`;
 document.getElementById("pbar").style.width=(100*done/list.length)+"%"}
function label(v){const it=list[pos]; S[it.key]={v:v,note:document.getElementById("note").value,t:Date.now()}; save();
 if(pos<list.length-1)pos++; show()}
document.querySelectorAll("button[data-v]").forEach(b=>b.onclick=()=>label(+b.dataset.v));
document.getElementById("prev").onclick=()=>{if(pos>0)pos--;show()};
document.getElementById("next").onclick=()=>{if(pos<list.length-1)pos++;show()};
secSel.onchange=pick;
document.getElementById("ann").oninput=e=>{ann=e.target.value.trim();localStorage.setItem("eco_ann",ann)};
document.getElementById("note").oninput=e=>{const it=list[pos];if(S[it.key]){S[it.key].note=e.target.value;save()}};
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;
 const k=e.key.toLowerCase(); if(k==="s"||k==="1")label(0); else if(k==="u"||k==="2")label(1); else if(k==="3")label(-1);
 else if(k==="arrowleft")document.getElementById("prev").click(); else if(k==="arrowright")document.getElementById("next").click()});
document.getElementById("exp").onclick=()=>{const a=document.createElement("a");
 a.href=URL.createObjectURL(new Blob([JSON.stringify({annotator:ann,labels:S},null,1)],{type:"application/json"}));
 a.download=`labels_${ann||"anon"}.json`; a.click()};
document.getElementById("imp").onchange=e=>{const r=new FileReader();r.onload=()=>{Object.assign(S,JSON.parse(r.result).labels);save();pick()};r.readAsText(e.target.files[0])};
pick();
</script></body></html>"""


def build(demo=False):
    items = load_items()
    if demo:   # public benchmark pairs only, for screenshots / docs (never Claude Code prompts)
        items = [i for i in items if i["source"] in ("longbench", "squad2", "msmarco", "multinews", "rag_overlap")]
        items = [i for s in "ABCD" for i in [x for x in items if x["section"] == s][:5]]
        out = ROOT / "docs" / "showcase" / "label_demo.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        public = [{k: v for k, v in it.items() if k != "prior"} for it in items]
        out.write_text(PAGE.replace("__ITEMS__", json.dumps(public, ensure_ascii=False).replace("</", "<\\/")),
                       encoding="utf-8")
        print(f"demo page with {len(items)} public items -> {out}")
        return
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "items.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    public = [{k: v for k, v in it.items() if k != "prior"} for it in items]   # blind: no prior label in the page
    page = PAGE.replace("__ITEMS__", json.dumps(public, ensure_ascii=False).replace("</", "<\\/"))
    (OUTDIR / "label.html").write_text(page, encoding="utf-8")
    counts = pd.Series([i["section"] for i in items]).value_counts().sort_index().to_dict()
    print(f"{len(items)} items {counts} -> {OUTDIR / 'label.html'}")


def cp_lower(k, n, conf=0.95):
    """One-sided Clopper-Pearson lower bound on a proportion."""
    return float(stats.beta.ppf(1 - conf, k, n - k + 1)) if k > 0 else 0.0


def score(files):
    items = {i["key"]: i for i in json.loads((OUTDIR / "items.json").read_text(encoding="utf-8"))}
    anns = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    out = {"annotators": len(anns), "sections": {}}
    lab = {}
    for a in anns:
        for k, v in a["labels"].items():
            if v["v"] in (0, 1):
                lab.setdefault(k, []).append(v["v"])
    # consensus: unsafe if ANY annotator says unsafe (conservative for a safety claim)
    cons = {k: int(max(v)) for k, v in lab.items()}
    for sec in "ABCD":
        ks = [k for k in cons if items.get(k, {}).get("section") == sec]
        if not ks:
            continue
        n, unsafe = len(ks), sum(cons[k] for k in ks)
        safe = n - unsafe
        r = {"n_labelled": n, "unsafe": unsafe, "safe": safe}
        if sec in "ABC":
            r.update(precision=safe / n, precision_lower95=cp_lower(safe, n),
                     p_value_vs_0_95=float(stats.binomtest(safe, n, 0.95, alternative="greater").pvalue),
                     p_value_vs_0_99=float(stats.binomtest(safe, n, 0.99, alternative="greater").pvalue))
        else:
            r.update(missed_safe_fraction=safe / n)
        pri = [(cons[k], items[k]["prior"]) for k in ks if items[k].get("prior") is not None]
        if pri:
            h, p_ = np.array(pri).T
            po = float((h == p_).mean())
            pe = float(h.mean() * p_.mean() + (1 - h.mean()) * (1 - p_.mean()))
            r.update(agreement_with_prior_label=po, kappa_with_prior=(po - pe) / (1 - pe) if pe < 1 else float("nan"))
        out["sections"][sec] = r
    if len(anns) >= 2:
        both = [v for v in lab.values() if len(v) >= 2]
        if both:
            a_, b_ = np.array([v[:2] for v in both]).T
            po = float((a_ == b_).mean()); pe = float(a_.mean() * b_.mean() + (1 - a_.mean()) * (1 - b_.mean()))
            out["inter_annotator"] = {"n": len(both), "agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None}
    (ROOT / "results" / "e11_human_labels.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("build", "score"):
        sys.exit(__doc__)
    build("--demo" in sys.argv) if sys.argv[1] == "build" else score(sys.argv[2:])
