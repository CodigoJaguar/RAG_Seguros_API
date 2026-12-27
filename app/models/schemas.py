from typing import Literal

from pydantic import BaseModel, Field, field_validator

RamoType = Literal["autos", "gmm", "vida", "accidentes", "danos"]
FileType = Literal["txt", "pdf"]


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=2, max_length=2000, description="Pregunta del usuario sobre seguros.")
    ramo: RamoType | None = Field(
        default=None,
        description="Filtro opcional por ramo: autos, gmm, vida, accidentes o danos (acepta 'daños'). Si se omite, busca en todos.",
    )
    history: list[HistoryMessage] = Field(
        default_factory=list,
        description="Historial reciente de la conversacion para mantener contexto.",
    )
    top_k: int | None = Field(default=None, ge=1, le=10)
    max_words: int | None = Field(
        default=None,
        ge=20,
        le=1000,
        description="Limite maximo aproximado de palabras en la respuesta (por defecto 120).",
    )

    @field_validator("ramo", mode="before")
    @classmethod
    def normalize_ramo(cls, value: str | None) -> str | None:
        if isinstance(value, str):
            cleaned = value.strip().lower().replace("ñ", "n")
            return cleaned or None
        return value


class Citation(BaseModel):
    id: str
    source_file: str
    ramo: str
    file_type: str
    page_number: int | None = None
    excerpt: str
    score: float | None = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    used_filter: str | None = None
    model: str


class IngestRequest(BaseModel):
    source: Literal["blob", "local"] | None = Field(
        default=None,
        description="Origen de los documentos (.txt y .pdf): 'blob' (Azure Blob Storage) o 'local' (data/documentos).",
    )


class IngestResponse(BaseModel):
    source: str
    documents_processed: int
    chunks_indexed: int
    files: list[str]


class DocumentInfo(BaseModel):
    name: str
    ramo: str
    file_type: str
    size_bytes: int | None = None
    source: str


class DocumentsResponse(BaseModel):
    source: str
    total: int
    documents: list[DocumentInfo]


class HealthResponse(BaseModel):
    status: str
    environment: str
    azure_openai_configured: bool
    azure_search_configured: bool
    azure_storage_configured: bool
    search_index_name: str
