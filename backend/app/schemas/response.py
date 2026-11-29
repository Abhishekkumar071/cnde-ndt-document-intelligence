"""Generic response schemas shared across routes."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    llm_provider: str
    llm_model: str
    llm_configured: bool  # whether an API key is set — never the key itself
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
