from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile

from app.core.config import Settings, get_settings
from app.models.schemas import DocumentsResponse, IngestRequest, IngestResponse
from app.routers.chat import get_rag_service
from app.services.document_processor import SUPPORTED_EXTENSIONS, VALID_RAMOS
from app.services.rag_service import RagService

router = APIRouter(prefix="/api", tags=["Documentos e Ingesta"])


@router.get("/documents", response_model=DocumentsResponse)
def list_documents_endpoint(
    source: Literal["blob", "local"] | None = Query(default=None),
    rag_service: RagService = Depends(get_rag_service),
) -> DocumentsResponse:
    try:
        return rag_service.list_documents(source=source)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/ingest", response_model=IngestResponse)
def ingest_documents_endpoint(
    payload: IngestRequest | None = None,
    rag_service: RagService = Depends(get_rag_service),
) -> IngestResponse:
    source = payload.source if payload else None
    try:
        return rag_service.ingest_documents(source=source)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error durante la ingesta: {exc}") from exc


@router.post("/documents/upload")
async def upload_document_endpoint(
    ramo: str = Form(...),
    index_now: bool = Form(default=True),
    file: UploadFile = File(...),
    rag_service: RagService = Depends(get_rag_service),
    _: Settings = Depends(get_settings),
):
    normalized_ramo = ramo.strip().lower().replace("ñ", "n")
    if normalized_ramo not in VALID_RAMOS:
        raise HTTPException(
            status_code=400,
            detail=f"Ramo invalido '{ramo}'. Usa uno de: autos, gmm, vida, accidentes, danos (o daños).",
        )
    if not file.filename:
        raise HTTPException(status_code=400, detail="El archivo debe tener un nombre valido.")
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Solo se permiten archivos .txt y .pdf.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="El archivo esta vacio.")

    try:
        return rag_service.upload_and_index_single_document(
            ramo=normalized_ramo,
            filename=file.filename,
            raw_bytes=raw_bytes,
            index_now=index_now,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error cargando documento: {exc}") from exc
