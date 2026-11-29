"""Phase 4 tests: the real sentence-transformer embedding model (loaded from local cache)."""

import numpy as np
import pytest

from app.core.config import Settings
from app.services.embedding_service import EmbeddingService


@pytest.fixture(scope="module")
def embedder() -> EmbeddingService:
    return EmbeddingService(Settings(_env_file=None).embedding_model)


def cos(a, b) -> float:
    return float(np.dot(a, b))  # vectors are unit length, so dot product = cosine


def test_embedding_dimension_is_384(embedder):
    assert embedder.dimension == 384
    assert len(embedder.embed_query("ultrasonic testing")) == 384


def test_embeddings_are_unit_length(embedder):
    vectors = embedder.embed_documents(["radiographic testing", "magnetic particle inspection"])
    for v in vectors:
        assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-5)


def test_semantically_similar_texts_score_higher(embedder):
    query = embedder.embed_query("How does ultrasonic testing find cracks?")
    related = embedder.embed_query("High-frequency sound waves reflect from internal flaws such as cracks.")
    unrelated = embedder.embed_query("The invoice total is due within thirty days.")
    assert cos(query, related) > cos(query, unrelated) + 0.2


def test_embedding_is_deterministic(embedder):
    assert embedder.embed_query("eddy current") == pytest.approx(embedder.embed_query("eddy current"))


def test_empty_input_returns_empty_list(embedder):
    assert embedder.embed_documents([]) == []
