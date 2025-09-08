"""Generate embeddings using sentence-transformers or Ollama."""
import numpy as np
import os

BACKEND = os.getenv("EMBED_BACKEND", "sentence-transformers")
MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")

_st_model = None

def _get_st_model():
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer
        _st_model = SentenceTransformer(MODEL)
    return _st_model

def embed(texts: list[str]) -> np.ndarray:
    if BACKEND == "sentence-transformers":
        model = _get_st_model()
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.array(vecs, dtype=np.float32)
    elif BACKEND == "ollama":
        import requests
        url = os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/embed"
        vecs = []
        for t in texts:
            r = requests.post(url, json={"model": MODEL, "input": t}, timeout=30)
            vecs.append(r.json()["embeddings"][0])
        return np.array(vecs, dtype=np.float32)
    else:
        raise ValueError(f"Unknown backend: {BACKEND}")
