"""Typed application settings.

Every tunable value (models, chunking, retrieval, storage paths) is read from environment
variables or ``backend/.env``. Nothing in the services should hardcode these values.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/ directory — relative paths in .env are resolved against it, so the app
# behaves the same no matter which directory uvicorn or pytest is started from.
BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CNDE NDT Document Intelligence Assistant"
    app_version: str = "0.1.0"
    log_level: str = "INFO"

    # LLM
    gemini_api_key: str = Field(default="", repr=False)  # repr=False keeps the key out of logs
    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.5-flash"
    # Tried in order when the primary model is overloaded (429/5xx) or unavailable (404).
    llm_fallback_models: str = "gemini-3.5-flash-lite,gemini-3.1-flash-lite"
    # Model for the verification (judge) call; empty = same as LLM_MODEL. A different model
    # makes the check more independent of the generator's own biases.
    llm_verifier_model: str = ""
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # Gemini 3 reasoning depth: "low" keeps answers fast for an interactive demo; "" = model default.
    llm_thinking_level: str = "low"
    # Per attempt. Normal answers take 2-8 s; an overloaded model should hand over to the
    # fallback quickly instead of blocking the user for minutes.
    llm_timeout_s: float = Field(default=20.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=1, le=10)

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Chunking (characters)
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    # Retrieval
    # 10 chosen in Phase 9: answer-in-context 62% (k=5) -> 94% (k=10); see docs/EVALUATION.md.
    top_k: int = Field(default=10, ge=1, le=20)
    retrieval_min_similarity: float = Field(default=0.30, ge=-1.0, le=1.0)

    # Storage
    chroma_dir: Path = Path("../storage/chroma")
    chroma_collection: str = "ndt_documents"
    upload_dir: Path = Path("../storage/uploads")

    # API — comma-separated list of allowed frontend origins
    cors_origins: str = "http://localhost:5173"
    max_upload_mb: int = Field(default=25, gt=0)

    @model_validator(mode="after")
    def _validate(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if not self.chroma_dir.is_absolute():
            self.chroma_dir = (BACKEND_DIR / self.chroma_dir).resolve()
        if not self.upload_dir.is_absolute():
            self.upload_dir = (BACKEND_DIR / self.upload_dir).resolve()
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def llm_fallback_model_list(self) -> list[str]:
        return [m.strip() for m in self.llm_fallback_models.split(",") if m.strip()]

    @property
    def llm_configured(self) -> bool:
        return bool(self.gemini_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance; also used as a FastAPI dependency (overridable in tests)."""
    return Settings()
