"""Shared test utilities: in-memory PDFs, a fake embedder, and isolated vector stores."""

import hashlib
import math
import re
import uuid

import chromadb
import pymupdf
from chromadb.config import Settings as ChromaSettings

from app.services.vector_store import VectorStore


def make_pdf(page_texts: list[str]) -> bytes:
    """Build a PDF in memory; an empty string produces a blank page."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: no model download, instant.

    Texts sharing words get similar vectors, which is enough to test ranking logic.
    The dimension is large enough that unrelated words rarely collide in the same bucket.
    """

    dimension = 1024

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def make_memory_store() -> VectorStore:
    # In-memory Chroma clients share state within a process, so isolate by collection name.
    client = chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False))
    return VectorStore(client, f"test-{uuid.uuid4().hex}")
