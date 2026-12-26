"""Command line:  ecoprompt compress FILE [-o OUT] [--mode eco|super] [--rag] [--show]
               ecoprompt report"""
import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ecoprompt", description="Verified semantic prompt compression.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compress", help="compress a text file (or - for stdin)")
    c.add_argument("file")
    c.add_argument("-o", "--out", help="write compressed text here (default: stdout)")
    c.add_argument("--mode", default="eco", choices=["eco", "super", "safe", "cost-saver"],
                   help="eco (default, best for the environment): exact duplicates removed from every prompt, "
                        "full check only on RAG context (pass --rag). super (maximum token and cost savings): full "
                        "check on every prompt, but more total electricity on non-RAG prompts. safe/cost-saver "
                        "are earlier names for super.")
    c.add_argument("--rag", action="store_true", help="the input is retrieved RAG context (eco mode runs the full check on it)")
    c.add_argument("--min-tokens", type=int, default=None)
    c.add_argument("--show", action="store_true", help="print every deletion and why to stderr")
    c.add_argument("--json", action="store_true", help="print the full JSON result")
    sub.add_parser("report", help="show cumulative savings from the local ledger")
    a = ap.parse_args(argv)

    from .api import compress_text, savings_report
    if a.cmd == "report":
        print(json.dumps(savings_report(), indent=2))
        return
    text = sys.stdin.read() if a.file == "-" else open(a.file, encoding="utf-8").read()
    r = compress_text(text, mode=a.mode, is_rag=a.rag, min_tokens=a.min_tokens)
    if a.json:
        print(json.dumps(r, indent=2, ensure_ascii=False))
        return
    if a.out:
        open(a.out, "w", encoding="utf-8").write(r["text"])
    else:
        sys.stdout.write(r["text"])
    err = sys.stderr
    print(f"\n[ecoprompt] {r['tokens_in']} -> {r['tokens_out']} tokens (-{r['reduction_pct']}%), "
          f"{len(r['exact_duplicates_removed'])} exact + {len(r['semantic_deletions'])} verified deletions, "
          f"{r['seconds']}s, mode {r['mode']}{'; ' + r['skipped'] if r['skipped'] else ''}", file=err)
    if r.get("energy_note"):
        print(f"[ecoprompt] note: {r['energy_note']}", file=err)
    if a.show:
        for d in r["semantic_deletions"]:
            print(f"  - DELETED: {d['deleted']}\n    KEPT:    {d['kept']}\n    cos={d['cosine']} "
                  f"entail={d['entailment']} risk={d['risk']}", file=err)


if __name__ == "__main__":
    main()
