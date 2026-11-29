"""Retrieval inspection endpoint: shows exactly which chunks a question retrieves and why.

Used for debugging, for the demo ("what did the system look at?"), and by the retrieval
evaluation script. The chat endpoint (Phase 6) uses the same RetrievalService internally.
"""

from fastapi import APIRouter, Depends

from app.api.dependencies import get_retrieval_service
from app.schemas.retrieval import RetrievalRequest, RetrievalResult
from app.services.retrieval_service import RetrievalService

router = APIRouter(tags=["retrieval"])


@router.post("/retrieve", response_model=RetrievalResult)
def retrieve(
    request: RetrievalRequest, retrieval: RetrievalService = Depends(get_retrieval_service)
) -> RetrievalResult:
    return retrieval.retrieve(request.question, top_k=request.top_k)
