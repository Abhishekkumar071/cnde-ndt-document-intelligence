"""Phase 5 tests: semantic retrieval service and /api/retrieve endpoint."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_retrieval_service
from app.core.config import Settings
from app.main import create_app
from app.schemas.document import Chunk
from app.services.embedding_service import EmbeddingService
from app.services.ingestion_service import IngestionService
from app.services.retrieval_service import RetrievalService
from tests.helpers import FakeEmbedder, make_memory_store

fake = FakeEmbedder()

TEXTS = {
    ("ut.pdf", 1): "ultrasonic pulse echo testing detects cracks and voids",
    ("ut.pdf", 2): "through transmission ultrasonic testing uses two transducers",
    ("rt.pdf", 3): "radiographic film reveals porosity in welds",
    ("mt.pdf", 1): "magnetic particle testing requires ferromagnetic material",
}


@pytest.fixture
def service() -> RetrievalService:
    store = make_memory_store()
    chunks = [
        Chunk(
            chunk_id=f"{name}:p{page}:c0", doc_id=name, file_name=name, page_number=page,
            chunk_index=0, char_start=0, char_end=len(text), text=text,
        )
        for (name, page), text in TEXTS.items()
    ]
    store.add_chunks(chunks, fake.embed_documents([c.text for c in chunks]))
    return RetrievalService(fake, store, top_k=3, min_similarity=0.30)


# --- unit tests (fake embedder) ---------------------------------------------------


def test_results_are_ranked_by_descending_similarity(service):
    result = service.retrieve("ultrasonic pulse echo cracks")
    assert [c.rank for c in result.chunks] == [1, 2, 3]
    sims = [c.similarity for c in result.chunks]
    assert sims == sorted(sims, reverse=True)
    assert result.chunks[0].file_name == "ut.pdf" and result.chunks[0].page_number == 1


def test_similarity_is_one_minus_cosine_distance(service):
    exact = service.retrieve(TEXTS[("rt.pdf", 3)]).chunks[0]
    assert exact.similarity == pytest.approx(1.0, abs=1e-4)
    assert all(-1.0 <= c.similarity <= 1.0 for c in service.retrieve("welds").chunks)


def test_default_and_overridden_top_k(service):
    assert len(service.retrieve("testing").chunks) == 3
    assert len(service.retrieve("testing", top_k=1).chunks) == 1
    assert service.retrieve("testing", top_k=1).top_k == 1


def test_metadata_and_text_are_preserved(service):
    c = service.retrieve("magnetic particle ferromagnetic").chunks[0]
    assert (c.doc_id, c.file_name, c.page_number, c.chunk_id) == ("mt.pdf", "mt.pdf", 1, "mt.pdf:p1:c0")
    assert c.text == TEXTS[("mt.pdf", 1)]


def test_gate_passes_when_best_chunk_is_above_threshold(service):
    result = service.retrieve("radiographic film porosity welds")
    assert result.best_similarity >= 0.30 and result.sufficient_evidence is True


def test_gate_fails_for_unrelated_question(service):
    result = service.retrieve("chocolate cake recipe")
    assert result.best_similarity < 0.30 and result.sufficient_evidence is False


def test_empty_index_has_no_evidence():
    result = RetrievalService(fake, make_memory_store(), 5, 0.3).retrieve("anything")
    assert result.chunks == [] and result.best_similarity is None and result.sufficient_evidence is False


def test_blank_query_is_rejected(service):
    with pytest.raises(ValueError):
        service.retrieve("   ")


# --- API --------------------------------------------------------------------------


@pytest.fixture
def client(service):
    app = create_app()
    app.dependency_overrides[get_retrieval_service] = lambda: service
    return TestClient(app)


def test_retrieve_endpoint_returns_ranked_chunks_with_citations(client):
    resp = client.post("/api/retrieve", json={"question": "  radiographic welds  ", "top_k": 2})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "radiographic welds"
    assert len(body["chunks"]) == 2
    assert {"file_name", "page_number", "text", "similarity", "rank"} <= body["chunks"][0].keys()
    assert body["chunks"][0]["file_name"] == "rt.pdf"


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "   "}, {"question": "x", "top_k": 0}, {"question": "x", "top_k": 99}])
def test_retrieve_endpoint_validates_input(client, payload):
    assert client.post("/api/retrieve", json=payload).status_code == 422


# --- integration: real model on the public sample documents -----------------------

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample_documents"
# Only the documents committed to the repository, so local runs and CI index the same corpus.
CORPUS = [
    "NASA_PT-TE-1422_Ultrasonic_Testing.pdf",
    "NASA_PT-TE-1423_Radiographic_Testing.pdf",
    "NASA_PT-TE-1425_Magnetic_Particle_Testing.pdf",
    "FAA_AC_65-31B_NDI_Personnel_Qualification.pdf",
]
corpus_present = all((SAMPLE_DIR / name).exists() for name in CORPUS)


@pytest.fixture(scope="module")
def real_service() -> RetrievalService:
    settings = Settings(_env_file=None)
    embedder = EmbeddingService(settings.embedding_model)
    store = make_memory_store()
    ingestion = IngestionService(embedder, store, settings.chunk_size, settings.chunk_overlap)
    for name in CORPUS:
        ingestion.ingest_pdf((SAMPLE_DIR / name).read_bytes(), name)
    return RetrievalService(embedder, store, settings.top_k, settings.retrieval_min_similarity)


@pytest.mark.skipif(not corpus_present, reason="sample PDFs not present")
@pytest.mark.parametrize(
    "question,expected_file",
    [
        ("What are the three methods of ultrasonic testing?", "NASA_PT-TE-1422_Ultrasonic_Testing.pdf"),
        ("Which materials can magnetic particle testing be used on?", "NASA_PT-TE-1425_Magnetic_Particle_Testing.pdf"),
        ("What defects can radiographic testing detect in welds?", "NASA_PT-TE-1423_Radiographic_Testing.pdf"),
        ("What are the certification levels for NDI personnel?", "FAA_AC_65-31B_NDI_Personnel_Qualification.pdf"),
    ],
)
def test_real_retrieval_ranks_correct_document_first(real_service, question, expected_file):
    result = real_service.retrieve(question)
    assert result.chunks[0].file_name == expected_file
    assert result.sufficient_evidence


@pytest.mark.skipif(not corpus_present, reason="sample PDFs not present")
def test_real_retrieval_finds_defining_page_within_top_k(real_service):
    # The three UT methods are listed on page 1 of PT-TE-1422; it ranks below pages 2-3,
    # which is why top_k > 1 matters.
    result = real_service.retrieve("What are the three methods of ultrasonic testing?")
    assert any(c.page_number == 1 and "pulse-echo" in c.text for c in result.chunks)


@pytest.mark.skipif(not corpus_present, reason="sample PDFs not present")
@pytest.mark.parametrize("question", ["What is the capital of France?", "How do I bake a chocolate cake?", "Who won the cricket world cup?"])
def test_real_off_topic_questions_fail_the_evidence_gate(real_service, question):
    assert real_service.retrieve(question).sufficient_evidence is False


@pytest.mark.skipif(not corpus_present, reason="sample PDFs not present")
def test_gate_alone_cannot_reject_in_domain_unanswerable_question(real_service):
    """Documents a known limitation: an NDT question the corpus does not answer still looks
    'on topic' to the embedding model. The LLM refusal and verification steps must catch it."""
    result = real_service.retrieve("What is the recommended frequency for eddy current testing of titanium?")
    assert result.sufficient_evidence is True
