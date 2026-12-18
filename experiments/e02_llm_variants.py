"""E02 - Fill LLM-generated synthetic variants with a local instruct model (Qwen2.5-3B-Instruct).

paraphrase (SAFE):  same meaning, every fact/number/name/constraint kept
compress   (SAFE):  shorter, keeps only part of the information, adds nothing  -> entailed by S
add_detail (UNSAFE): restates S and adds one NEW specific fact               -> deletion loses info

Greedy decoding (deterministic). Outputs that are empty, identical to S, or obviously broken are
dropped and logged. Labels remain 'by construction'; a random sample is audited in e03.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecoprompt.config import DATA_CACHE, QA_LLM_NAME  # noqa: E402
from ecoprompt.logging_utils import Timer, get_logger, set_seed  # noqa: E402

log = get_logger("e02_llm_variants")
DERIVED = DATA_CACHE / "derived"

INSTR = {
    "paraphrase": ("Paraphrase the sentence below using different wording. Keep EVERY fact, number, "
                   "name, negation and constraint exactly; add nothing and remove nothing. "
                   "Output only the paraphrased sentence."),
    "compress": ("Rewrite the sentence below as a shorter sentence that keeps only some of its "
                 "information. Do not add any new information and do not change any fact. "
                 "Output only the shorter sentence."),
    "add_detail": ("Rewrite the sentence below so that it keeps its meaning but ALSO adds one new, "
                   "specific, plausible detail (for example a date, number, name, place or condition) "
                   "that is not in the original. Output only the rewritten sentence."),
}


def clean(out: str) -> str:
    out = out.strip().split("\n")[0].strip()
    out = re.sub(r"^(paraphrase|rewritten sentence|shorter sentence|output|sentence)\s*:\s*", "", out, flags=re.I)
    return out.strip().strip('"').strip()


def main():
    set_seed()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    df = pd.read_csv(DERIVED / "synthetic_pairs.csv", keep_default_na=False)
    todo = df.index[df.vtype.isin(list(INSTR)) & (df.cand == "")].tolist()
    log.info("variants to generate: %d", len(todo))
    tok = AutoTokenizer.from_pretrained(QA_LLM_NAME, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(QA_LLM_NAME, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    B = 32
    dropped = 0
    with Timer() as t:
        for b in range(0, len(todo), B):
            ids = todo[b:b + B]
            msgs = [[{"role": "user", "content": f"{INSTR[df.at[i, 'vtype']]}\n\nSentence: {df.at[i, 'ref']}"}]
                    for i in ids]
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=120, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
            gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, g in zip(ids, gen):
                c = clean(g)
                if not c or c == df.at[i, "ref"] or len(c.split()) < 3:
                    dropped += 1
                    c = "__DROP__"
                df.at[i, "cand"] = c
            if (b // B) % 10 == 0:
                log.info("  %d/%d (%.0fs)", b + len(ids), len(todo), t.__dict__.get("s", 0) or 0)
    df = df[df.cand != "__DROP__"].reset_index(drop=True)
    df.to_csv(DERIVED / "synthetic_pairs.csv", index=False)
    log.info("done in %.1fs; dropped %d; total synthetic pairs %d", t.s, dropped, len(df))
    for vt in INSTR:
        for _, r in df[df.vtype == vt].head(3).iterrows():
            log.info("[%s] S: %s\n      T: %s", vt, r.ref[:160], r.cand[:160])


if __name__ == "__main__":
    main()
