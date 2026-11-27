"""BM25 keyword retrieval over text chunks and table records."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "was", "were", "is", "are", "what", "which",
        "did", "do", "does", "how", "by", "with", "that", "this", "its", "it", "as", "at", "be", "from"}

# Financial vocabulary bridging: report wording differs from user wording (e.g. Apple says "net sales").
SYNONYMS = {
    "revenue": ["net sales", "total revenue", "sales"],
    "revenues": ["net sales", "total revenue"],
    "sales": ["revenue", "net sales"],
    "profit": ["net income", "operating income"],
    "earnings": ["net income"],
    "margin": ["gross margin", "operating income", "net income"],
    "risks": ["risk factors", "adverse"],
    "risk": ["risk factors", "adverse"],
    "segments": ["segment", "reportable segments"],
    "liabilities": ["total liabilities"],
    "assets": ["total assets"],
}


def tokenize(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def expand_query(q):
    extra = []
    for w in set(tokenize(q)):
        extra += SYNONYMS.get(w, [])
    return q + " " + " ".join(extra) if extra else q


class BM25Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in chunks])
        md = [c["metadata"] for c in chunks]
        self.company = np.array([m["company"] for m in md])
        self.year = np.array([m["fiscal_year"] for m in md])
        self.dtype = np.array([m["doc_type"] for m in md])

    def search(self, query, k=10, companies=None, years=None, doc_types=None):
        scores = np.asarray(self.bm25.get_scores(tokenize(expand_query(query))), dtype=float)
        mask = np.ones(len(scores), dtype=bool)
        if companies:
            mask &= np.isin(self.company, list(companies))
        if years:
            mask &= np.isin(self.year, [int(y) for y in years])
        if doc_types:
            mask &= np.isin(self.dtype, list(doc_types))
        scores[~mask] = -np.inf
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i]["id"], float(scores[i])) for i in order if np.isfinite(scores[i]) and scores[i] > 0]
