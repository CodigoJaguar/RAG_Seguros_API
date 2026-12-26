from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.models.schemas import HealthResponse
from app.routers import chat, documents

settings = get_settings()

app = FastAPI(
    title="RAG Seguros API",
    version="1.0.0",
    description=(
        "API FastAPI para consultas conversacionales RAG sobre seguros de Autos, "
        "Gastos Medicos Mayores y Vida usando Azure AI Search, Azure OpenAI y Blob Storage."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(documents.router)


@app.get("/api/health", response_model=HealthResponse, tags=["Sistema"])
def health_check() -> HealthResponse:
    cfg = get_settings()
    return HealthResponse(
        status="ok",
        environment=cfg.app_env,
        azure_openai_configured=cfg.is_openai_configured,
        azure_search_configured=cfg.is_search_configured,
        azure_storage_configured=cfg.is_storage_configured,
        search_index_name=cfg.azure_search_index_name,
    )
