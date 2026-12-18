"""dataRetrieval.py - collect every EcoPrompt experiment prompt into one CSV.

Sources (from the paper, Section 3.4):
  * LongBench [12]  long-context QA subset   (downloaded)
  * SQuAD 2.0 [11]  secondary context QA     (downloaded)
  * Authentic coding prompts                  (opt-in: your local Claude Code history)

Standard library only. Downloads are cached in ./data_cache.

Examples:
  python dataRetrieval.py                         # LongBench + SQuAD 2.0 -> prompts.csv
  python dataRetrieval.py --limit 50              # at most 50 prompts per subset (quick test)
  python dataRetrieval.py --claude-code-history   # also add your own coding prompts
"""
import argparse
import csv
import hashlib
import json
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

CACHE = Path("data_cache")
LONGBENCH_URL = "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip"
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/{}-v2.0.json"
# LongBench long-context QA subsets (English)
LONGBENCH_SUBSETS = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", "narrativeqa"]

COLUMNS = ["id", "source", "subset", "context", "question", "prompt", "answers",
           "n_chars", "n_words", "needs_review"]


def download(url, dest):
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        print(f"downloading {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "ecoprompt-data/1.0"})
        with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    return dest


def row(source, subset, uid, context, question, answers, needs_review=False):
    context, question = (context or "").strip(), (question or "").strip()
    prompt = f"{context}\n\n{question}".strip()
    return {
        "id": f"{source}:{subset}:{uid}", "source": source, "subset": subset,
        "context": context, "question": question, "prompt": prompt,
        "answers": json.dumps(answers, ensure_ascii=False),
        "n_chars": len(prompt), "n_words": len(prompt.split()),
        "needs_review": needs_review,
    }


def sample(items, limit, seed):
    items = list(items)
    if limit and len(items) > limit:
        items = random.Random(seed).sample(items, limit)
    return items


def longbench(limit, seed):
    zpath = download(LONGBENCH_URL, CACHE / "longbench.zip")
    out = []
    with zipfile.ZipFile(zpath) as z:
        for name in LONGBENCH_SUBSETS:
            member = next((m for m in z.namelist() if m.endswith(f"{name}.jsonl")), None)
            if member is None:
                print(f"  warning: {name} not in LongBench zip", file=sys.stderr)
                continue
            with z.open(member) as f:
                recs = [json.loads(line) for line in f if line.strip()]
            for r in sample(recs, limit, seed):
                out.append(row("longbench", name, r["_id"], r["context"], r["input"], r["answers"]))
    return out


def squad(limit, seed, split):
    path = download(SQUAD_URL.format(split), CACHE / f"squad_v2_{split}.json")
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    qas = [(p["context"], qa) for art in data for p in art["paragraphs"] for qa in p["qas"]]
    return [row("squad2", split, qa["id"], ctx, qa["question"],
                [a["text"] for a in qa["answers"]])  # empty list = unanswerable
            for ctx, qa in sample(qas, limit, seed)]


def claude_code_history(limit, seed):
    """Your own Claude Code user messages. May contain private data -> needs_review=True."""
    files = sorted((Path.home() / ".claude" / "projects").glob("*/*.jsonl"))
    seen, out = set(), []
    for fp in files:
        for line in fp.open(encoding="utf-8", errors="ignore"):
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            if m.get("type") != "user" or m.get("isSidechain"):
                continue
            c = m.get("message", {}).get("content")
            if isinstance(c, list):  # skip tool results; keep only typed text
                c = "\n".join(b.get("text", "") for b in c if b.get("type") == "text")
            if not isinstance(c, str) or len(c.split()) < 15 or c.lstrip().startswith("<"):
                continue
            h = hashlib.sha1(c.encode()).hexdigest()[:12]
            if h not in seen:
                seen.add(h)
                out.append(row("claude_code", "history", h, "", c, [], needs_review=True))
    return sample(out, limit, seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="prompts.csv")
    ap.add_argument("--limit", type=int, default=0, help="max prompts per subset (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--squad-split", default="dev", choices=["dev", "train"])
    ap.add_argument("--skip-longbench", action="store_true")
    ap.add_argument("--skip-squad", action="store_true")
    ap.add_argument("--claude-code-history", action="store_true",
                    help="include your local Claude Code prompts (review for sensitive data first)")
    a = ap.parse_args()

    rows = []
    if not a.skip_longbench:
        rows += longbench(a.limit, a.seed)
    if not a.skip_squad:
        rows += squad(a.limit, a.seed, a.squad_split)
    if a.claude_code_history:
        rows += claude_code_history(a.limit, a.seed)

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    counts = {}
    for r in rows:
        k = f"{r['source']}/{r['subset']}"
        counts[k] = counts.get(k, 0) + 1
    print(f"wrote {len(rows)} prompts to {a.out}")
    for k, v in counts.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
