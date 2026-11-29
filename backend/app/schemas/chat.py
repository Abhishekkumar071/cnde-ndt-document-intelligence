"""Question-answering request/response models (the chat API contract)."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.retrieval import RetrievedChunk

NOT_FOUND_MESSAGE = "Not found in the documents."

AnswerStatus = Literal["answered", "not_found"]
DeclineReason = Literal["low_retrieval_similarity", "llm_not_found"]


class AnswerDraft(BaseModel):
    """Structured output the LLM must return (enforced through a JSON response schema)."""

    status: AnswerStatus = Field(description="'answered' if the passages contain the answer, otherwise 'not_found'")
    answer: str = Field(description="Answer with inline [S#] citations; empty when status is 'not_found'")
    cited_sources: list[str] = Field(description="Labels of the passages used, e.g. ['S1', 'S3']")


class SourceCitation(BaseModel):
    label: str = Field(description="Passage label used in the answer text, e.g. 'S2'")
    doc_id: str
    chunk_id: str
    file_name: str
    page_number: int
    excerpt: str = Field(description="The retrieved passage text the answer relied on")
    similarity: float


class Timings(BaseModel):
    retrieval_ms: float
    generation_ms: float | None = None
    total_ms: float


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be blank")
        return v


class ChatResponse(BaseModel):
    question: str
    status: AnswerStatus
    answer: str
    decline_reason: DeclineReason | None = Field(
        default=None, description="Why the system declined: retrieval gate or the LLM itself"
    )
    sources: list[SourceCitation] = Field(description="Only the passages the answer actually cites")
    retrieved: list[RetrievedChunk] = Field(description="All top-k passages given to the LLM, for transparency")
    best_similarity: float | None
    model: str | None = Field(description="LLM that produced the answer; None if no LLM call was made")
    warnings: list[str] = Field(default_factory=list)
    timings: Timings
