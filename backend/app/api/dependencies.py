"""Service wiring (dependency injection).

Each service is built once per process and shared. Routes receive them via ``Depends(...)``,
and tests replace them with ``app.dependency_overrides`` (e.g. an in-memory store and a fake
embedder), so no route ever constructs its own dependencies.
"""

from functools import lru_cache

from app.core.config import get_settings
from app.core.exceptions import LLMServiceError
from app.services.embedding_service import EmbeddingService
from app.services.ingestion_service import IngestionService
from app.services.llm_service import GeminiLLM, LLMService
from app.services.qa_service import QAService
from app.services.retrieval_service import RetrievalService
from app.services.verification_service import VerificationService
from app.services.vector_store import VectorStore, create_persistent_client


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService(get_settings().embedding_model)


@lru_cache
def get_vector_store() -> VectorStore:
    s = get_settings()
    return VectorStore(create_persistent_client(s.chroma_dir), s.chroma_collection)


@lru_cache
def get_ingestion_service() -> IngestionService:
    s = get_settings()
    return IngestionService(
        embedder=get_embedding_service(),
        store=get_vector_store(),
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        upload_dir=s.upload_dir,
    )


@lru_cache
def get_retrieval_service() -> RetrievalService:
    s = get_settings()
    return RetrievalService(
        embedder=get_embedding_service(),
        store=get_vector_store(),
        top_k=s.top_k,
        min_similarity=s.retrieval_min_similarity,
    )


def _build_llm(model: str) -> LLMService:
    s = get_settings()
    if s.llm_provider != "gemini":
        raise LLMServiceError(f"Unsupported LLM_PROVIDER '{s.llm_provider}' (supported: gemini)")
    return GeminiLLM(
        api_key=s.gemini_api_key,
        model=model,
        fallback_models=s.llm_fallback_model_list,
        temperature=s.llm_temperature,
        thinking_level=s.llm_thinking_level,
        timeout_s=s.llm_timeout_s,
        max_retries=s.llm_max_retries,
    )


@lru_cache
def get_llm_service() -> LLMService:
    return _build_llm(get_settings().llm_model)


@lru_cache
def get_verification_service() -> VerificationService:
    s = get_settings()
    return VerificationService(_build_llm(s.llm_verifier_model or s.llm_model))


@lru_cache
def get_qa_service() -> QAService:
    return QAService(
        retrieval=get_retrieval_service(), llm=get_llm_service(), verifier=get_verification_service()
    )
