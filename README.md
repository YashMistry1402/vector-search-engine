# Vector Search Engine

Semantic search engine built from scratch — embeddings, FAISS index, query expansion, reranking.

## Architecture
```
Documents → Embed → FAISS Index
Query → Embed → ANN Search → Rerank → Results
```

## Features
- FAISS IndexFlatIP and IVF indexes
- Local embeddings (sentence-transformers / Ollama)
- BM25 hybrid scoring
- Query expansion via LLM
- Reranking with cross-encoder
- REST API

## Performance
- 1M vectors @ 384d: ~12ms query (FAISS IVF)
- Hybrid BM25 + vector: +8% NDCG vs vector-only
