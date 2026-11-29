"""Semantic retrieval request/response models."""

from pydantic import BaseModel, Field, field_validator

from app.schemas.document import Chunk


class RetrievedChunk(Chunk):
    rank: int = Field(ge=1, description="1 = most similar")
    similarity: float = Field(description="Cosine similarity to the query, in [-1, 1]")


class RetrievalResult(BaseModel):
    query: str
    top_k: int
    min_similarity: float = Field(description="Threshold used for sufficient_evidence")
    best_similarity: float | None = Field(description="Similarity of the top chunk; None if index is empty")
    sufficient_evidence: bool = Field(
        description="best_similarity >= min_similarity. False means the documents very likely do "
        "not cover the question. True does NOT mean the answer is correct — only that "
        "related passages exist."
    )
    chunks: list[RetrievedChunk]
    elapsed_ms: float


class RetrievalRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20, description="Defaults to TOP_K setting")

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be blank")
        return v
