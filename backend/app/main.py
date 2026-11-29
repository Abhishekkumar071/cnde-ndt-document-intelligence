"""FastAPI application entry point.

Run from backend/:  python -m uvicorn app.main:app --reload --port 8000
Interactive API docs: http://localhost:8000/docs
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import chat, documents, health, retrieval
from app.core.config import get_settings
from app.core.exceptions import AppError, app_error_handler
from app.core.logging import configure_logging

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logger.info(
            "Starting %s v%s | llm=%s/%s (configured=%s) | embeddings=%s",
            settings.app_name,
            settings.app_version,
            settings.llm_provider,
            settings.llm_model,
            settings.llm_configured,
            settings.embedding_model,
        )
        if not settings.llm_configured:
            logger.warning("GEMINI_API_KEY is not set - question answering will be unavailable.")
        yield

    app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_exception_handler(AppError, app_error_handler)

    app.include_router(health.router, prefix="/api")
    app.include_router(documents.router, prefix="/api")
    app.include_router(retrieval.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")
    return app


app = create_app()
