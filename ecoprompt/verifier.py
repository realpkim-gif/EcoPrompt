"""Frozen NLI verifier: directional entailment score e_i (premise = retained, hypothesis = candidate)."""
from functools import lru_cache

import torch

from .config import NLI_NAME
from .encoder import device


@lru_cache(maxsize=1)
def load_nli(dev: str | None = None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(NLI_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_NAME).to(dev or device()).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    return tok, model, labels["entailment"]


@torch.inference_mode()
def entailment(premises: list[str], hypotheses: list[str], batch_size: int = 32,
               dev: str | None = None) -> torch.Tensor:
    """P(entailment | premise, hypothesis) for each pair (softmax over the 3 NLI classes)."""
    if not premises:
        return torch.zeros(0)
    tok, model, ent = load_nli(dev)
    out = []
    for b in range(0, len(premises), batch_size):
        enc = tok(premises[b:b + batch_size], hypotheses[b:b + batch_size], padding=True,
                  truncation=True, max_length=512, return_tensors="pt").to(model.device)
        logits = model(**enc).logits
        out.append(torch.softmax(logits.float(), -1)[:, ent].cpu())
    return torch.cat(out)
