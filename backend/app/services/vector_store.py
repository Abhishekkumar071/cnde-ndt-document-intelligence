"""ChromaDB storage for chunk embeddings and their citation metadata.

The collection uses cosine space, so Chroma returns ``distance = 1 - cosine_similarity``
(0 = same direction, 1 = unrelated/orthogonal, 2 = opposite). Embeddings are computed by
EmbeddingService and passed in explicitly; Chroma's own embedding function is disabled so
the model is defined in exactly one place.

Search uses an HNSW index (Hierarchical Navigable Small World graph): approximate nearest
neighbour search in roughly O(log n) instead of comparing the query with every vector.
"""

import logging
from collections import defaultdict
from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings

from app.schemas.document import Chunk, DocumentInfo

logger = logging.getLogger(__name__)

_METADATA_FIELDS = ("doc_id", "file_name", "page_number", "chunk_index", "char_start", "char_end")


def create_persistent_client(persist_dir: Path) -> ClientAPI:
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )


class VectorStore:
    def __init__(self, client: ClientAPI, collection_name: str):
        self._collection = client.get_or_create_collection(
            name=collection_name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        self._max_batch = client.get_max_batch_size()

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        for start in range(0, len(chunks), self._max_batch):
            batch = chunks[start : start + self._max_batch]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=embeddings[start : start + self._max_batch],
                documents=[c.text for c in batch],
                metadatas=[{f: getattr(c, f) for f in _METADATA_FIELDS} for c in batch],
            )

    def query(self, embedding: list[float], top_k: int) -> list[tuple[Chunk, float]]:
        """Return up to top_k (chunk, cosine distance) pairs, nearest first."""
        if self.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            (_to_chunk(chunk_id, text, meta), distance)
            for chunk_id, text, meta, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def has_document(self, doc_id: str) -> bool:
        return bool(self._collection.get(where={"doc_id": doc_id}, limit=1, include=[])["ids"])

    def delete_document(self, doc_id: str) -> int:
        ids = self._collection.get(where={"doc_id": doc_id}, include=[])["ids"]
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def list_documents(self) -> list[DocumentInfo]:
        metadatas = self._collection.get(include=["metadatas"])["metadatas"] or []
        grouped: dict[str, dict] = defaultdict(lambda: {"file_name": "", "chunks": 0, "pages": set()})
        for meta in metadatas:
            entry = grouped[meta["doc_id"]]
            entry["file_name"] = meta["file_name"]
            entry["chunks"] += 1
            entry["pages"].add(meta["page_number"])
        docs = [
            DocumentInfo(
                doc_id=doc_id,
                file_name=e["file_name"],
                chunk_count=e["chunks"],
                pages_indexed=sorted(e["pages"]),
            )
            for doc_id, e in grouped.items()
        ]
        return sorted(docs, key=lambda d: d.file_name.lower())

    def count(self) -> int:
        return self._collection.count()


def _to_chunk(chunk_id: str, text: str, meta: dict) -> Chunk:
    return Chunk(chunk_id=chunk_id, text=text, **{f: meta[f] for f in _METADATA_FIELDS})
