"""Domain errors and their mapping to HTTP responses.

Services raise these errors without knowing about HTTP; a single handler in ``main.py``
converts them into a consistent JSON error body: ``{"error": {"code": ..., "message": ...}}``.
"""

from fastapi import Request
from fastapi.responses import JSONResponse


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class DocumentProcessingError(AppError):
    """PDF could not be read, or contained no extractable text."""

    status_code = 422
    code = "document_processing_error"


class DocumentNotFoundError(AppError):
    status_code = 404
    code = "document_not_found"


class LLMServiceError(AppError):
    """The LLM provider is unconfigured, unreachable, or returned an unusable response."""

    status_code = 502
    code = "llm_service_error"


async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message}},
    )
