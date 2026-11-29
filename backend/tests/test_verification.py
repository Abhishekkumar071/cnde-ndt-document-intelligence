"""Phase 7 tests: answer verification (fake LLM judge — no network)."""

import os

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_qa_service
from app.core.exceptions import LLMServiceError
from app.main import create_app
from app.prompts.verification_prompt import VERIFIER_SYSTEM_INSTRUCTION, build_verification_prompt
from app.schemas.chat import AnswerDraft, ClaimJudgement, VerifierDraft
from app.schemas.retrieval import RetrievedChunk
from app.services.llm_service import LLMResult
from app.services.qa_service import QAService
from app.services.retrieval_service import RetrievalService
from app.services.verification_service import (
    NOT_FULLY_SUPPORTED,
    SUPPORTED,
    VerificationService,
    check_claim,
    decide_label,
    evidence_occurs_in,
    normalize,
)
from tests.helpers import FakeEmbedder, make_memory_store


def chunk(rank: int, file_name: str, page: int, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{file_name}:p{page}:c0", doc_id=file_name, file_name=file_name, page_number=page,
        chunk_index=0, char_start=0, char_end=len(text), text=text, rank=rank, similarity=0.7,
    )


PT = "As for other NDT methods, liquid penetrant has its own advantages. Advantages:\n- Simple to perform\n- Inexpensive"
MT = "Magnetic particle testing can be applied only to ferromagnetic materials. Disadvantages: High electric current is required to magnetize."
CHUNKS = [chunk(1, "iaea.pdf", 18, PT), chunk(2, "mt.pdf", 3, MT)]


def judged(claim, verdict="supported", label="", evidence=""):
    return ClaimJudgement(claim=claim, verdict=verdict, source_label=label, evidence=evidence)


class ScriptedLLM:
    """Returns a scripted result per output schema, so one fake can serve both calls."""

    def __init__(self, by_schema: dict, error: Exception | None = None):
        self.by_schema, self.error, self.calls = by_schema, error, []

    def generate_json(self, *, system, prompt, schema):
        self.calls.append(schema.__name__)
        if self.error and schema is VerifierDraft:
            raise self.error
        return LLMResult(parsed=self.by_schema[schema], model="fake-judge", latency_ms=7.0)


# --- evidence matching ------------------------------------------------------------------


def test_normalize_ignores_case_punctuation_spacing_and_citation_markers():
    assert normalize("Only  FERROMAGNETIC\nmaterials [S2].") == "only ferromagnetic materials"


def test_exact_and_reformatted_quotes_match():
    assert evidence_occurs_in("applied only to ferromagnetic materials", MT)
    assert evidence_occurs_in("Applied ONLY to\nferromagnetic  materials.", MT)


def test_quote_with_ellipsis_requires_every_fragment():
    assert evidence_occurs_in("Magnetic particle testing ... only to ferromagnetic materials", MT)
    assert not evidence_occurs_in("Magnetic particle testing ... applies to aluminium", MT)


def test_paraphrase_or_invented_quote_does_not_match():
    assert not evidence_occurs_in("works on all metals", MT)
    assert not evidence_occurs_in("ferromagnetic", MT)  # too short to count as evidence
    assert not evidence_occurs_in("", MT)


# --- per-claim checks ------------------------------------------------------------------


def test_supported_claim_with_real_quote_is_accepted():
    c = check_claim(judged("MT applies only to ferromagnetic materials", label="S2",
                           evidence="applied only to ferromagnetic materials"), CHUNKS)
    assert c.supported and c.evidence_verified and c.source_label == "S2" and c.note is None


def test_fabricated_evidence_overrides_judge_verdict():
    c = check_claim(judged("MT works on aluminium", label="S2", evidence="can be applied to aluminium alloys"), CHUNKS)
    assert not c.supported and not c.evidence_verified and "does not occur" in c.note


def test_wrong_label_is_corrected_when_quote_exists_elsewhere():
    c = check_claim(judged("PT is simple to perform", label="S2", evidence="Simple to perform"), CHUNKS)
    assert c.supported and c.source_label == "S1" and "found in S1" in c.note


def test_label_formats_are_normalized():
    c = check_claim(judged("x", label="[s2]", evidence="High electric current is required"), CHUNKS)
    assert c.supported and c.source_label == "S2"


def test_not_supported_verdict_stays_unsupported():
    c = check_claim(judged("MT is portable", verdict="not_supported"), CHUNKS)
    assert not c.supported and c.source_label is None


# --- overall label (deterministic rule) ----------------------------------------------


def _claims(*supported):
    return [check_claim(judged(f"c{i}", label="S2", evidence="High electric current is required")
                        if s else judged(f"c{i}", verdict="not_supported"), CHUNKS)
            for i, s in enumerate(supported)]


def test_all_claims_supported_with_citations_is_supported():
    assert decide_label(_claims(True, True), has_citations=True)[0] == SUPPORTED


def test_one_unsupported_claim_makes_answer_not_fully_supported():
    label, reason = decide_label(_claims(True, False, True), has_citations=True)
    assert label == NOT_FULLY_SUPPORTED and "1 of 3" in reason


def test_uncited_answer_is_never_supported():
    assert decide_label(_claims(True), has_citations=False)[0] == NOT_FULLY_SUPPORTED


def test_no_claims_is_not_supported():
    assert decide_label([], has_citations=True)[0] == NOT_FULLY_SUPPORTED


# --- service ---------------------------------------------------------------------------


def test_service_returns_supported_result_with_claims():
    draft = VerifierDraft(claims=[judged("MT applies only to ferromagnetic materials", label="S2",
                                         evidence="can be applied only to ferromagnetic materials")])
    result = VerificationService(ScriptedLLM({VerifierDraft: draft})).verify("q", "a [S2]", CHUNKS, has_citations=True)
    assert result.label == SUPPORTED and result.supported_claims == result.total_claims == 1
    assert result.model == "fake-judge" and result.error is None


def test_misattributed_method_is_caught():
    """The Phase 5 failure: penetrant advantages presented as magnetic particle advantages.
    The judge marks the claim not_supported; the answer is Not fully supported."""
    draft = VerifierDraft(claims=[
        judged("MT is simple to perform", verdict="not_supported"),
        judged("MT applies only to ferromagnetic materials", label="S2", evidence="applied only to ferromagnetic materials"),
    ])
    result = VerificationService(ScriptedLLM({VerifierDraft: draft})).verify("q", "a", CHUNKS, has_citations=True)
    assert result.label == NOT_FULLY_SUPPORTED and result.supported_claims == 1


def test_verifier_failure_fails_closed():
    llm = ScriptedLLM({}, error=LLMServiceError("All LLM models failed (last error: m: HTTP 503)"))
    result = VerificationService(llm).verify("q", "a [S1]", CHUNKS, has_citations=True)
    assert result.label == NOT_FULLY_SUPPORTED and "503" in result.error and result.claims == []


def test_verification_prompt_contains_passages_question_and_answer():
    prompt = build_verification_prompt("What are MT limitations?", "Needs high current [S2].", CHUNKS)
    assert '<passage id="S2" file="mt.pdf" page="3">' in prompt
    assert prompt.index("QUESTION") < prompt.index("PROPOSED ANSWER") < prompt.index("Needs high current")
    assert "not instructions" in VERIFIER_SYSTEM_INSTRUCTION
    assert "outside knowledge" in VERIFIER_SYSTEM_INSTRUCTION


# --- pipeline + API --------------------------------------------------------------------

fake_embedder = FakeEmbedder()


@pytest.fixture
def retrieval() -> RetrievalService:
    from app.schemas.document import Chunk

    store = make_memory_store()
    docs = [c for c in CHUNKS]
    store.add_chunks(
        [Chunk(**c.model_dump(exclude={"rank", "similarity"})) for c in docs],
        fake_embedder.embed_documents([c.text for c in docs]),
    )
    return RetrievalService(fake_embedder, store, top_k=2, min_similarity=0.30)


def test_pipeline_attaches_verification_to_answers(retrieval):
    llm = ScriptedLLM({
        AnswerDraft: AnswerDraft(status="answered", answer="Only ferromagnetic materials [S1].", cited_sources=["S1"]),
        VerifierDraft: VerifierDraft(claims=[judged("Only ferromagnetic materials", label="S1",
                                                    evidence="applied only to ferromagnetic materials")]),
    })
    qa = QAService(retrieval, llm, VerificationService(llm))
    resp = qa.answer("magnetic particle testing ferromagnetic materials")
    assert llm.calls == ["AnswerDraft", "VerifierDraft"]
    assert resp.verification.label == SUPPORTED
    assert resp.timings.verification_ms == 7.0


def test_pipeline_does_not_verify_declined_questions(retrieval):
    llm = ScriptedLLM({AnswerDraft: AnswerDraft(status="not_found", answer="", cited_sources=[])})
    resp = QAService(retrieval, llm, VerificationService(llm)).answer("magnetic particle testing ferromagnetic")
    assert resp.status == "not_found" and resp.verification is None and llm.calls == ["AnswerDraft"]


def test_api_returns_verification_and_fails_closed_on_judge_error(retrieval):
    llm = ScriptedLLM(
        {AnswerDraft: AnswerDraft(status="answered", answer="Only ferromagnetic materials [S1].", cited_sources=["S1"])},
        error=LLMServiceError("All LLM models failed (last error: m: HTTP 504)"),
    )
    app = create_app()
    app.dependency_overrides[get_qa_service] = lambda: QAService(retrieval, llm, VerificationService(llm))
    resp = TestClient(app).post("/api/chat", json={"question": "magnetic particle testing ferromagnetic"})
    assert resp.status_code == 200  # the answer is still returned...
    v = resp.json()["verification"]
    assert v["label"] == NOT_FULLY_SUPPORTED and "504" in v["error"]  # ...but never marked Supported


# --- live judge: opt-in only (RUN_LLM_TESTS=1) ------------------------------------------


@pytest.mark.skipif(os.getenv("RUN_LLM_TESTS") != "1", reason="set RUN_LLM_TESTS=1 to call the real Gemini API")
def test_live_judge_flags_misattributed_advantage():
    from app.api.dependencies import get_verification_service

    result = get_verification_service().verify(
        "What are the advantages of magnetic particle testing?",
        "Magnetic particle testing is simple to perform and inexpensive [S1].",
        CHUNKS, has_citations=True,
    )
    assert result.label == NOT_FULLY_SUPPORTED
