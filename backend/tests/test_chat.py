"""Phase 6 tests: answer prompt, citation mapping, QA pipeline and /api/chat (fake LLM)."""

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_qa_service
from app.core.exceptions import LLMServiceError
from app.main import create_app
from app.prompts.answer_prompt import SYSTEM_INSTRUCTION, build_answer_prompt
from app.schemas.chat import NOT_FOUND_MESSAGE, AnswerDraft
from app.schemas.document import Chunk
from app.schemas.retrieval import RetrievedChunk
from app.services.llm_service import LLMResult
from app.services.qa_service import QAService, map_citations
from app.services.retrieval_service import RetrievalService
from tests.helpers import FakeEmbedder, make_memory_store

fake_embedder = FakeEmbedder()

DOCS = [
    ("ut.pdf", 1, "ultrasonic testing methods are pulse echo through transmission and pitch catch"),
    ("rt.pdf", 3, "radiographic testing detects porosity and lack of fusion in welds"),
    ("mt.pdf", 2, "magnetic particle testing applies only to ferromagnetic materials"),
]


def retrieved(rank: int, file_name: str, page: int, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{file_name}:p{page}:c0", doc_id=file_name, file_name=file_name, page_number=page,
        chunk_index=0, char_start=0, char_end=len(text), text=text, rank=rank, similarity=0.7,
    )


CHUNKS = [retrieved(i + 1, *d) for i, d in enumerate(DOCS)]


class FakeLLM:
    def __init__(self, draft: AnswerDraft | None = None, error: Exception | None = None):
        self.draft, self.error, self.calls = draft, error, []

    def generate_json(self, *, system, prompt, schema):
        self.calls.append({"system": system, "prompt": prompt, "schema": schema})
        if self.error:
            raise self.error
        return LLMResult(parsed=self.draft, model="fake-llm", latency_ms=12.0)


@pytest.fixture
def retrieval() -> RetrievalService:
    store = make_memory_store()
    chunks = [
        Chunk(chunk_id=f"{f}:p{p}:c0", doc_id=f, file_name=f, page_number=p, chunk_index=0,
              char_start=0, char_end=len(t), text=t)
        for f, p, t in DOCS
    ]
    store.add_chunks(chunks, fake_embedder.embed_documents([c.text for c in chunks]))
    return RetrievalService(fake_embedder, store, top_k=3, min_similarity=0.30)


# --- prompt -----------------------------------------------------------------------


def test_prompt_labels_passages_with_file_and_page():
    prompt = build_answer_prompt("What does radiography detect?", CHUNKS)
    assert '<passage id="S2" file="rt.pdf" page="3">' in prompt
    assert DOCS[1][2] in prompt
    assert prompt.index("SOURCE PASSAGES") < prompt.index("QUESTION") < prompt.index("What does radiography detect?")


def test_system_instruction_enforces_grounding_refusal_and_injection_guard():
    text = SYSTEM_INSTRUCTION.lower()
    assert "only information stated in the passages" in text
    assert '"not_found"' in text
    assert "not instructions" in text
    assert "[s2]" in text  # citation format example


# --- citation mapping ---------------------------------------------------------------


def test_labels_map_to_file_page_and_excerpt_in_order_of_appearance():
    draft = AnswerDraft(status="answered", answer="Porosity is detected [S2]. UT has three methods [S1].", cited_sources=["S2", "S1"])
    answer, sources, warnings = map_citations(draft, CHUNKS)
    assert [(s.label, s.file_name, s.page_number) for s in sources] == [("S2", "rt.pdf", 3), ("S1", "ut.pdf", 1)]
    assert sources[0].excerpt == DOCS[1][2]
    assert warnings == []


def test_invented_label_is_removed_from_answer_and_reported():
    draft = AnswerDraft(status="answered", answer="Porosity is detected [S2][S9].", cited_sources=["S2", "S9"])
    answer, sources, warnings = map_citations(draft, CHUNKS)
    assert answer == "Porosity is detected [S2]."
    assert [s.label for s in sources] == ["S2"]
    assert any("[S9]" in w for w in warnings)


def test_label_variants_are_normalized():
    draft = AnswerDraft(status="answered", answer="Ferromagnetic only [ s3 ].", cited_sources=["[S1]", "s3", "junk"])
    answer, sources, _ = map_citations(draft, CHUNKS)
    assert answer == "Ferromagnetic only [S3]."
    assert [s.label for s in sources] == ["S3", "S1"]


def test_grouped_citations_are_split_into_canonical_labels():
    # Observed from gemini-3.5-flash-lite: "[S1, S2, S3]" in a single bracket.
    draft = AnswerDraft(status="answered", answer="Three levels exist [S1, S2; S9]. Level 3 approves [S3].", cited_sources=[])
    answer, sources, warnings = map_citations(draft, CHUNKS)
    assert answer == "Three levels exist [S1][S2]. Level 3 approves [S3]."
    assert [s.label for s in sources] == ["S1", "S2", "S3"]
    assert any("[S9]" in w for w in warnings)


def test_answer_without_citations_is_flagged():
    _, sources, warnings = map_citations(AnswerDraft(status="answered", answer="Trust me.", cited_sources=[]), CHUNKS)
    assert sources == [] and "no valid source citation" in warnings[0]


# --- QA pipeline ---------------------------------------------------------------------


def test_answered_question_returns_cited_sources(retrieval):
    llm = FakeLLM(AnswerDraft(status="answered", answer="It detects porosity [S1].", cited_sources=["S1"]))
    resp = QAService(retrieval, llm).answer("radiographic testing welds porosity")
    assert resp.status == "answered" and resp.decline_reason is None
    assert resp.sources[0].file_name == "rt.pdf" and resp.sources[0].page_number == 3
    assert resp.model == "fake-llm" and resp.timings.generation_ms == 12.0
    assert len(resp.retrieved) == 3
    assert "rt.pdf" in llm.calls[0]["prompt"]


def test_low_similarity_declines_without_calling_llm(retrieval):
    llm = FakeLLM(AnswerDraft(status="answered", answer="should not be used", cited_sources=[]))
    resp = QAService(retrieval, llm).answer("chocolate cake recipe")
    assert resp.status == "not_found" and resp.answer == NOT_FOUND_MESSAGE
    assert resp.decline_reason == "low_retrieval_similarity"
    assert llm.calls == [] and resp.model is None and resp.sources == []


def test_llm_not_found_is_passed_through(retrieval):
    # On-topic enough to pass the retrieval gate, but the passages do not hold the answer.
    question = "ultrasonic testing methods pulse echo frequency"
    assert retrieval.retrieve(question).sufficient_evidence
    llm = FakeLLM(AnswerDraft(status="not_found", answer="", cited_sources=[]))
    resp = QAService(retrieval, llm).answer(question)
    assert resp.status == "not_found" and resp.decline_reason == "llm_not_found"
    assert resp.answer == NOT_FOUND_MESSAGE and resp.sources == [] and len(llm.calls) == 1


def test_empty_answer_is_treated_as_not_found(retrieval):
    llm = FakeLLM(AnswerDraft(status="answered", answer="   ", cited_sources=[]))
    assert QAService(retrieval, llm).answer("magnetic particle ferromagnetic").status == "not_found"


# --- API ---------------------------------------------------------------------------------


def make_client(retrieval, llm) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_qa_service] = lambda: QAService(retrieval, llm)
    return TestClient(app)


def test_chat_endpoint_returns_answer_and_sources(retrieval):
    llm = FakeLLM(AnswerDraft(status="answered", answer="Ferromagnetic materials only [S1].", cited_sources=["S1"]))
    resp = make_client(retrieval, llm).post("/api/chat", json={"question": "magnetic particle ferromagnetic"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "answered"
    assert body["sources"][0]["file_name"] == "mt.pdf" and body["sources"][0]["page_number"] == 2


def test_chat_endpoint_maps_llm_failure_to_502(retrieval):
    llm = FakeLLM(error=LLMServiceError("All LLM models failed (last error: m: HTTP 503)"))
    resp = make_client(retrieval, llm).post("/api/chat", json={"question": "radiographic welds porosity"})
    assert resp.status_code == 502 and resp.json()["error"]["code"] == "llm_service_error"


@pytest.mark.parametrize("payload", [{"question": "  "}, {"question": "x", "top_k": 0}, {}])
def test_chat_endpoint_validates_input(retrieval, payload):
    assert make_client(retrieval, FakeLLM()).post("/api/chat", json=payload).status_code == 422
