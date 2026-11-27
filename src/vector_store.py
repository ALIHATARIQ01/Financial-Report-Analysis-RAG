"""ChromaDB vector store (cosine similarity) with metadata filtering."""
import chromadb

from src.config import CHROMA_DIR

COLLECTION = "financial_chunks"


def build_where(companies=None, years=None, doc_types=None):
    conds = []
    if companies:
        conds.append({"company": {"$in": list(companies)}})
    if years:
        conds.append({"fiscal_year": {"$in": [int(y) for y in years]}})
    if doc_types:
        conds.append({"doc_type": {"$in": list(doc_types)}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


class VectorStore:
    def __init__(self, path=CHROMA_DIR):
        self.client = chromadb.PersistentClient(path=str(path))

    def _col(self):
        return self.client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    def count(self):
        try:
            return self._col().count()
        except Exception:
            return 0

    def rebuild(self, chunks, embedder, batch=256):
        try:
            self.client.delete_collection(COLLECTION)
        except Exception:
            pass
        col = self._col()
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            embs = embedder.encode([c["embed_text"] for c in part])
            col.add(ids=[c["id"] for c in part], embeddings=embs.tolist(),
                    documents=[c["text"] for c in part], metadatas=[c["metadata"] for c in part])
        return col.count()

    def query(self, q_emb, k=10, where=None):
        col = self._col()
        n = col.count()
        if n == 0:
            return []
        kwargs = {"query_embeddings": [list(map(float, q_emb))], "n_results": min(k, n)}
        if where:
            kwargs["where"] = where
        res = col.query(**kwargs)
        return [(cid, 1.0 - d) for cid, d in zip(res["ids"][0], res["distances"][0])]


def build_vector_index():
    from src.chunking import load_chunks
    from src.embeddings import get_embedder
    chunks = load_chunks()
    n = VectorStore().rebuild(chunks, get_embedder())
    print(f"Vector index built: {n} chunks")


if __name__ == "__main__":
    build_vector_index()
