"""Question answering over the indexed NDT documents."""

from fastapi import APIRouter, Depends

from app.api.dependencies import get_qa_service
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.qa_service import QAService

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, qa: QAService = Depends(get_qa_service)) -> ChatResponse:
    return qa.answer(request.question, top_k=request.top_k)
