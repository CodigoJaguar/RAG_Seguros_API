from fastapi import APIRouter, Depends, HTTPException

from app.core.config import Settings, get_settings
from app.models.schemas import ChatRequest, ChatResponse
from app.services.rag_service import RagService

router = APIRouter(prefix="/api", tags=["Chat RAG"])


def get_rag_service(settings: Settings = Depends(get_settings)) -> RagService:
    return RagService(settings=settings)


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(
    payload: ChatRequest,
    rag_service: RagService = Depends(get_rag_service),
) -> ChatResponse:
    try:
        return rag_service.answer_question(payload)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error procesando la consulta RAG: {exc}") from exc
