"""E00 - Build the master prompt table and source-disjoint splits.

Sources (paper 3.4): LongBench long-context QA (6 English subsets), SQuAD 2.0 (secondary),
authentic Claude Code prompts (filtered for sensitive content, kept private).

Split by ORIGINAL SOURCE before any fitting: LongBench by item id, SQuAD by Wikipedia
article title (all paragraphs of an article go to one split), coding prompts by prompt id.
train 50% / calib 25% / test 25%, assigned by a hash of the group key (reproducible).
"""
import csv
import getpass
import hashlib
import json
import random
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dataRetrieval as dr  # noqa: E402
from ecoprompt.config import DATA, DATA_CACHE, PRIVATE, SEED  # noqa: E402
from ecoprompt.logging_utils import get_logger, save_json  # noqa: E402
from ecoprompt.text import segment  # noqa: E402
from ecoprompt.tokens import count_tokens  # noqa: E402

log = get_logger("e00_prepare_data")
N_LONGBENCH_PER_SUBSET = 60
N_SQUAD = 400
MAX_CONTEXT_TOKENS = 4000      # LongBench contexts are middle-truncated (at sentence boundaries)

FIELDS = ["id", "source", "subset", "group", "split", "context", "question", "answers",
          "n_tokens", "n_segments", "n_eligible"]

# ---------- sensitive-content screening for Claude Code history ----------
# Generic patterns live here; person names, the account handle and phrases taken from the owner's own prompts
# are kept in data/private/exclude_terms.txt and redact_terms.txt (git-ignored) so they are never published.
GENERIC_EXCLUDE = [
    r"base directory for this skill", r"<pasted_content", r"<command-", r"caveat:",
    r"dear ", r"email", r"e-mail", r"@[\w.-]+\.\w+", r"https?://", r"www\.", r"docs\.google",
    r"api[_-]?key", r"token", r"password", r"passwd", r"secret", r"ghp_", r"sk-[a-z0-9]", r"bearer ",
    r"\b\d{3}[-.]\d{3}[-.]\d{4}\b", r"phone", r"address", r"ssn", r"credit card", r"hospital",
]


def _private_terms(name: str) -> list[str]:
    p = PRIVATE / name
    if not p.exists():
        return []
    return [ln.rstrip("\n") for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


EXCLUDE = re.compile("(" + "|".join(GENERIC_EXCLUDE + _private_terms("exclude_terms.txt")) + ")", re.I)


def redact(t: str) -> str:
    t = re.sub(r"C:\\\\?Users\\\\?[^\\\s]+", r"C:\\Users\\USER", t)
    t = re.sub(r"/c/Users/[^/\s]+", "/c/Users/USER", t)
    for term in _private_terms("redact_terms.txt") + [getpass.getuser()]:
        t = re.sub(re.escape(term), "USER", t, flags=re.I)
    return t


def split_of(group: str) -> str:
    h = int(hashlib.sha1(f"{SEED}:{group}".encode()).hexdigest(), 16) % 100
    return "train" if h < 50 else ("calib" if h < 75 else "test")


def truncate_middle(context: str, max_tokens: int) -> str:
    if count_tokens(context) <= max_tokens:
        return context
    segs = [s.text for s in segment(context)]
    head, tail, budget = [], [], max_tokens // 2
    used = 0
    for s in segs:
        c = count_tokens(s)
        if used + c > budget:
            break
        head.append(s); used += c
    used = 0
    for s in reversed(segs[len(head):]):
        c = count_tokens(s)
        if used + c > budget:
            break
        tail.insert(0, s); used += c
    return "".join(head).rstrip() + "\n\n" + "".join(tail).lstrip()


def main():
    rng = random.Random(SEED)
    rows = []

    # LongBench
    z = zipfile.ZipFile(dr.download(dr.LONGBENCH_URL, DATA_CACHE / "longbench.zip"))
    for name in dr.LONGBENCH_SUBSETS:
        recs = [json.loads(l) for l in z.open(f"data/{name}.jsonl") if l.strip()]
        for r in rng.sample(recs, min(N_LONGBENCH_PER_SUBSET, len(recs))):
            ctx = truncate_middle(r["context"], MAX_CONTEXT_TOKENS)
            rows.append(dict(id=f"longbench:{name}:{r['_id']}", source="longbench", subset=name,
                             group=f"lb:{r['_id']}", context=ctx, question=r["input"],
                             answers=json.dumps(r["answers"], ensure_ascii=False)))
    log.info("LongBench rows: %d", len(rows))

    # SQuAD 2.0 dev: one question per paragraph, grouped by article
    sq = json.loads(dr.download(dr.SQUAD_URL.format("dev"), DATA_CACHE / "squad_v2_dev.json")
                    .read_text(encoding="utf-8"))["data"]
    paras = [(art["title"], p) for art in sq for p in art["paragraphs"]]
    rng.shuffle(paras)
    for title, p in paras[:N_SQUAD]:
        qa = rng.choice(p["qas"])
        rows.append(dict(id=f"squad2:dev:{qa['id']}", source="squad2", subset="dev",
                         group=f"sq:{title}", context=p["context"], question=qa["question"],
                         answers=json.dumps([a["text"] for a in qa["answers"]], ensure_ascii=False)))
    log.info("+ SQuAD rows: %d", N_SQUAD)

    # Claude Code history (private)
    raw = dr.claude_code_history(0, SEED)
    kept, excluded = [], 0
    for r in raw:
        t = r["question"]
        if EXCLUDE.search(t) or len(t.split()) < 25:
            excluded += 1
            continue
        kept.append(dict(id=r["id"], source="claude_code", subset="history", group=r["id"],
                         context=redact(t), question="", answers="[]"))
    log.info("Claude Code history: %d raw, %d excluded by screening, %d kept", len(raw), excluded, len(kept))

    for r in rows + kept:
        r["split"] = split_of(r["group"])
        segs = segment(r["context"])
        r["n_segments"] = len(segs)
        r["n_eligible"] = sum(s.eligible for s in segs)
        r["n_tokens"] = count_tokens(r["context"] + ("\n\n" + r["question"] if r["question"] else ""))

    def write(path, rs):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rs)

    write(DATA / "prompts_public.csv", rows)
    write(PRIVATE / "prompts_coding.csv", kept)

    summary = {}
    for r in rows + kept:
        k = f"{r['source']}/{r['split']}"
        s = summary.setdefault(k, {"prompts": 0, "eligible_sentences": 0, "tokens": 0})
        s["prompts"] += 1; s["eligible_sentences"] += r["n_eligible"]; s["tokens"] += r["n_tokens"]
    log.info("split summary: %s", json.dumps(summary, indent=1))
    save_json({"summary": summary, "coding_screening": {"raw": len(raw), "excluded": excluded,
               "kept": len(kept)}, "max_context_tokens": MAX_CONTEXT_TOKENS}, "e00_data_summary.json")


if __name__ == "__main__":
    main()
