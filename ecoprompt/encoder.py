"""Frozen MPNet sentence encoder (all-mpnet-base-v2, d = 768)."""
from functools import lru_cache

import torch

from .config import ENCODER_NAME


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=2)
def load_encoder(dev: str | None = None):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(ENCODER_NAME, device=dev or device())
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)   # frozen
    return m


@torch.inference_mode()
def encode(sentences: list[str], batch_size: int = 64, dev: str | None = None) -> torch.Tensor:
    """Raw (un-normalized) 768-d embeddings on CPU, float32. Empty input -> (0, 768)."""
    if not sentences:
        return torch.zeros(0, 768)
    m = load_encoder(dev)
    X = m.encode(sentences, batch_size=batch_size, convert_to_tensor=True,
                 normalize_embeddings=False, show_progress_bar=False)
    return X.float().cpu()
