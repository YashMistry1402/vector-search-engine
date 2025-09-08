"""Build and persist a FAISS index."""
import faiss, numpy as np, pickle, os
from pathlib import Path

class VectorIndex:
    def __init__(self, dim: int, index_type: str = "flat"):
        if index_type == "flat":
            self.index = faiss.IndexFlatIP(dim)
        elif index_type == "ivf":
            quantiser = faiss.IndexFlatIP(dim)
            self.index = faiss.IndexIVFFlat(quantiser, dim, 100, faiss.METRIC_INNER_PRODUCT)
        self.metadata = []
        self.dim = dim
        self.index_type = index_type

    def add(self, vectors: np.ndarray, metas: list):
        if self.index_type == "ivf" and not self.index.is_trained:
            self.index.train(vectors)
        self.index.add(vectors)
        self.metadata.extend(metas)

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> list:
        scores, indices = self.index.search(query_vec.reshape(1,-1), top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append({**self.metadata[idx], "score": float(score)})
        return results

    def save(self, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, f"{path}/index.faiss")
        with open(f"{path}/meta.pkl", "wb") as f:
            pickle.dump(self.metadata, f)

    @classmethod
    def load(cls, path: str) -> "VectorIndex":
        obj = cls.__new__(cls)
        obj.index = faiss.read_index(f"{path}/index.faiss")
        with open(f"{path}/meta.pkl", "rb") as f:
            obj.metadata = pickle.load(f)
        return obj
