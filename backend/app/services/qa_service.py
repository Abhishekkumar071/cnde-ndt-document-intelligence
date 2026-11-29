"""Question-answering pipeline: retrieve -> gate -> grounded generation -> citation mapping.

    question
      -> RetrievalService: top-k chunks + similarity
      -> evidence gate: best similarity below threshold?  -> "Not found" (no LLM call)
      -> LLM with answer prompt: status + answer with [S#] labels + cited labels
      -> citation mapping: labels -> file name, page, excerpt; invalid labels removed
      -> ChatResponse

Phase 7 adds an independent verification step after generation.
"""

import re
import time

from app.prompts.answer_prompt import SYSTEM_INSTRUCTION, build_answer_prompt, source_label
from app.schemas.chat import NOT_FOUND_MESSAGE, AnswerDraft, ChatResponse, SourceCitation, Timings
from app.schemas.retrieval import RetrievalResult, RetrievedChunk
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService

_LABEL_IN_TEXT = re.compile(r"\[\s*S(\d+)\s*\]", re.IGNORECASE)
_LABEL = re.compile(r"^\[?\s*S(\d+)\s*\]?$", re.IGNORECASE)


class QAService:
    def __init__(self, retrieval: RetrievalService, llm: LLMService):
        self.retrieval = retrieval
        self.llm = llm

    def answer(self, question: str, top_k: int | None = None) -> ChatResponse:
        started = time.perf_counter()
        retrieved = self.retrieval.retrieve(question, top_k=top_k)
        retrieval_ms = retrieved.elapsed_ms

        if not retrieved.sufficient_evidence:
            return self._not_found(retrieved, "low_retrieval_similarity", started, retrieval_ms)

        result = self.llm.generate_json(
            system=SYSTEM_INSTRUCTION,
            prompt=build_answer_prompt(retrieved.query, retrieved.chunks),
            schema=AnswerDraft,
        )
        draft = result.parsed
        if draft.status == "not_found" or not draft.answer.strip():
            return self._not_found(
                retrieved, "llm_not_found", started, retrieval_ms, result.model, result.latency_ms
            )

        answer, sources, warnings = map_citations(draft, retrieved.chunks)
        return ChatResponse(
            question=retrieved.query,
            status="answered",
            answer=answer,
            sources=sources,
            retrieved=retrieved.chunks,
            best_similarity=retrieved.best_similarity,
            model=result.model,
            warnings=warnings,
            timings=_timings(started, retrieval_ms, result.latency_ms),
        )

    @staticmethod
    def _not_found(
        retrieved: RetrievalResult,
        reason: str,
        started: float,
        retrieval_ms: float,
        model: str | None = None,
        generation_ms: float | None = None,
    ) -> ChatResponse:
        return ChatResponse(
            question=retrieved.query,
            status="not_found",
            answer=NOT_FOUND_MESSAGE,
            decline_reason=reason,
            sources=[],
            retrieved=retrieved.chunks,
            best_similarity=retrieved.best_similarity,
            model=model,
            timings=_timings(started, retrieval_ms, generation_ms),
        )


def map_citations(
    draft: AnswerDraft, chunks: list[RetrievedChunk]
) -> tuple[str, list[SourceCitation], list[str]]:
    """Map [S#] labels to their passages. Labels that match no retrieved passage are removed
    from the answer text and reported as warnings, so the UI never shows a dangling citation."""
    by_label = {source_label(c.rank): c for c in chunks}
    warnings: list[str] = []

    def replace(match: re.Match) -> str:
        label = f"S{int(match.group(1))}"
        if label in by_label:
            return f"[{label}]"
        warnings.append(f"Removed citation [{label}]: no such source passage")
        return ""

    answer = _LABEL_IN_TEXT.sub(replace, draft.answer)
    answer = re.sub(r"[ \t]+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", answer)).strip()

    # Order: first appearance in the answer text, then any extra labels the model listed.
    ordered = [f"S{int(n)}" for n in _LABEL_IN_TEXT.findall(answer)]
    for raw in draft.cited_sources:
        m = _LABEL.match(raw.strip())
        if m:
            ordered.append(f"S{int(m.group(1))}")
    seen: list[str] = []
    for label in ordered:
        if label in by_label and label not in seen:
            seen.append(label)

    sources = [
        SourceCitation(
            label=label,
            doc_id=by_label[label].doc_id,
            chunk_id=by_label[label].chunk_id,
            file_name=by_label[label].file_name,
            page_number=by_label[label].page_number,
            excerpt=by_label[label].text,
            similarity=by_label[label].similarity,
        )
        for label in seen
    ]
    if not sources:
        warnings.append("Answer contains no valid source citation")
    return answer, sources, warnings


def _timings(started: float, retrieval_ms: float, generation_ms: float | None) -> Timings:
    return Timings(
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        total_ms=round((time.perf_counter() - started) * 1000, 1),
    )
