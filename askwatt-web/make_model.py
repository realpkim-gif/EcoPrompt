"""Pack all-MiniLM-L6-v2 into two JSON files for match.js: weights in 8 bits, word table in 4 bits.

Run from the repository root: python askwatt-web/make_model.py
"""
import base64
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

OUT = Path(__file__).parent


def pack(tensors, bits):
    """[(name, array)] -> {tensors: [[name, shape, kind, offset]], data: base64}. Matrices get one scale per row."""
    index, blob = [], bytearray()
    for name, a in tensors:
        a = np.asarray(a, dtype="<f4")
        while len(blob) % 4:
            blob.append(0)
        if a.ndim == 1:
            index.append([name, list(a.shape), "f32", len(blob)])
            blob += a.tobytes()
            continue
        top = 2 ** (bits - 1) - 1
        scale = np.maximum(np.abs(a).max(1, keepdims=True), 1e-12) / top
        q = np.clip(np.round(a / scale), -top, top).astype(np.int8)
        index.append([name, list(a.shape), f"i{bits}", len(blob)])
        blob += scale.astype("<f4").tobytes()
        blob += q.tobytes() if bits == 8 else ((q[:, ::2] + 8) | ((q[:, 1::2] + 8) << 4)).astype(np.uint8).tobytes()
    return {"tensors": index, "data": base64.b64encode(bytes(blob)).decode()}


m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
sd = {k: v.numpy() for k, v in m[0].auto_model.state_dict().items() if "pooler" not in k and "position_ids" not in k}
words = sd.pop("embeddings.word_embeddings.weight")
sd["embeddings.position_embeddings.weight"] = sd["embeddings.position_embeddings.weight"][:128]
vocab = [w for w, _ in sorted(m.tokenizer.get_vocab().items(), key=lambda x: x[1])]
(OUT / "minilm-words.json").write_text(json.dumps({"vocab": vocab, **pack([("words", words)], 4)}, ensure_ascii=False), encoding="utf8")
(OUT / "minilm-layers.json").write_text(json.dumps(pack(sorted(sd.items()), 8)), encoding="utf8")
