"""Semantic retrieval: question -> top-k most similar chunks with similarity scores.

Steps
-----
1. Embed the question with the same model used for the chunks (same vector space).
2. Ask the vector store for the k nearest chunks by cosine distance (HNSW index).
3. Convert distance to similarity:  similarity = 1 - distance  (= cosine similarity).
4. Evidence gate: if even the best chunk is below RETRIEVAL_MIN_SIMILARITY, the corpus very
   likely does not cover the question, and the pipeline can decline without calling the LLM.

The gate is one-directional on purpose. A low score is good evidence that nothing relevant
exists; a high score only means a passage is *about the same topic* — it does not prove that
the passage contains the specific fact asked for. That is decided later by the LLM and the
verification step, never by similarity alone.
"""

import time

from app.schemas.retrieval import RetrievalResult, RetrievedChunk
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore


class RetrievalService:
    def __init__(self, embedder: EmbeddingService, store: VectorStore, top_k: int, min_similarity: float):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.min_similarity = min_similarity

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievalResult:
        query = query.strip()
        if not query:
            raise ValueError("query must not be blank")
        k = top_k or self.top_k
        if k < 1:
            raise ValueError("top_k must be at least 1")

        started = time.perf_counter()
        hits = self.store.query(self.embedder.embed_query(query), top_k=k)
        chunks = [
            RetrievedChunk(**chunk.model_dump(), rank=rank, similarity=round(1.0 - distance, 4))
            for rank, (chunk, distance) in enumerate(hits, start=1)
        ]
        elapsed_ms = (time.perf_counter() - started) * 1000

        best = chunks[0].similarity if chunks else None
        return RetrievalResult(
            query=query,
            top_k=k,
            min_similarity=self.min_similarity,
            best_similarity=best,
            sufficient_evidence=best is not None and best >= self.min_similarity,
            chunks=chunks,
            elapsed_ms=round(elapsed_ms, 1),
        )
