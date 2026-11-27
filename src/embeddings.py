"""Embedding backends: Sentence Transformers (default) or an offline hashing fallback."""
import re
import zlib

import numpy as np

from src.config import EMBEDDING_BACKEND, EMBEDDING_MODEL

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class STEmbedder:
    def __init__(self, model_name=EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts, is_query=False, batch_size=64):
        if is_query and "bge" in self.model_name.lower():
            texts = [BGE_QUERY_PREFIX + t for t in texts]
        return np.asarray(self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                            show_progress_bar=len(texts) > 200))


class HashingEmbedder:
    """Dependency-free bag-of-(uni+bi)grams hashing embedder. For offline tests only - quality is lower."""
    model_name = "hashing-1024"

    def __init__(self, dim=1024):
        self.dim = dim

    def encode(self, texts, is_query=False, batch_size=64):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = re.findall(r"[a-z0-9]+", t.lower())
            feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
            for f in feats:
                out[i, zlib.crc32(f.encode()) % self.dim] += 1.0
            out[i] = np.log1p(out[i])
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


def get_embedder(backend=None):
    backend = backend or EMBEDDING_BACKEND
    return HashingEmbedder() if backend == "hashing" else STEmbedder()
