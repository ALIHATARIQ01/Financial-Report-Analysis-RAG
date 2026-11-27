"""Hybrid retrieval: BM25 + vector search fused with Reciprocal Rank Fusion (RRF)."""
from src.bm25_retriever import BM25Retriever
from src.config import RRF_K
from src.vector_store import build_where


def reciprocal_rank_fusion(rankings, k=RRF_K):
    """rankings: list of ranked id lists (best first). RRF(d) = sum_r 1 / (k + rank_r(d)), rank starts at 1."""
    scores = {}
    for ranked in rankings:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    def __init__(self, chunks, vector_store=None, embedder=None):
        self.chunks = {c["id"]: c for c in chunks}
        self.bm25 = BM25Retriever(chunks)
        self.vs, self.embedder = vector_store, embedder

    @property
    def vector_available(self):
        return self.vs is not None and self.embedder is not None and self.vs.count() > 0

    def _vector(self, query, k, companies, years, doc_types):
        q = self.embedder.encode([query], is_query=True)[0]
        return self.vs.query(q, k=k, where=build_where(companies, years, doc_types))

    def search(self, query, method="hybrid", k=5, companies=None, years=None, doc_types=None, candidate_k=30):
        bm = vec = []
        if method in ("bm25", "hybrid"):
            bm = self.bm25.search(query, candidate_k, companies, years, doc_types)
        if method in ("vector", "hybrid") and self.vector_available:
            vec = self._vector(query, candidate_k, companies, years, doc_types)
        elif method == "vector":
            raise RuntimeError("Vector index not available. Run: python -m src.build_index")
        ranks = {"bm25": {d: i + 1 for i, (d, _) in enumerate(bm)}, "vector": {d: i + 1 for i, (d, _) in enumerate(vec)}}
        if method == "bm25":
            fused = bm
        elif method == "vector":
            fused = vec
        else:
            fused = reciprocal_rank_fusion([[d for d, _ in bm], [d for d, _ in vec]])
        out = []
        for doc_id, score in fused[:k]:
            c = self.chunks[doc_id]
            out.append({"id": doc_id, "text": c["text"], "metadata": c["metadata"], "score": score,
                        "bm25_rank": ranks["bm25"].get(doc_id), "vector_rank": ranks["vector"].get(doc_id)})
        return out
