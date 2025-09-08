"""Hybrid search — vector + BM25."""
import numpy as np
from rank_bm25 import BM25Okapi
from src.indexing.embedder import embed
from src.indexing.faiss_index import VectorIndex

class HybridSearcher:
    def __init__(self, index_path: str, docs: list[str], alpha: float = 0.7):
        self.vector_index = VectorIndex.load(index_path)
        tokenised = [d.lower().split() for d in docs]
        self.bm25 = BM25Okapi(tokenised)
        self.docs = docs
        self.alpha = alpha  # weight for vector score

    def search(self, query: str, top_k: int = 10) -> list:
        qvec = embed([query])[0]
        vector_hits = self.vector_index.search(qvec, top_k * 2)
        bm25_scores = self.bm25.get_scores(query.lower().split())

        combined = {}
        for hit in vector_hits:
            idx = hit.get("doc_id", 0)
            combined[idx] = combined.get(idx, 0) + self.alpha * hit["score"]

        max_bm25 = max(bm25_scores) or 1
        for i, score in enumerate(bm25_scores):
            combined[i] = combined.get(i, 0) + (1 - self.alpha) * (score / max_bm25)

        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [{"doc_id": idx, "score": score, "text": self.docs[idx][:200]}
                for idx, score in ranked]
