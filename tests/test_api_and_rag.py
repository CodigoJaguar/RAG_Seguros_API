from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import app
from app.routers.chat import get_rag_service
from app.services.document_processor import (
    build_chunks_from_bytes,
    infer_ramo,
    split_text_into_chunks,
)
from app.services.rag_service import RagService

DOCS_ROOT = Path(__file__).resolve().parents[2] / "data" / "documentos"


class FakeOpenAIService:
    def __init__(self) -> None:
        self.last_messages: list[dict[str, str]] = []

    def embed_texts(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        return [[0.01] * 8 for _ in texts]

    def chat_completion(self, messages: list[dict[str, str]]) -> str:
        self.last_messages = messages
        return (
            "En Gastos Medicos Mayores el periodo de espera para maternidad es de 10 meses [1]."
        )


class FakeSearchService:
    def __init__(self) -> None:
        self.uploaded: list[dict[str, Any]] = []

    def upload_documents(self, docs: list[dict[str, Any]], batch_size: int = 100) -> int:
        self.uploaded.extend(docs)
        return len(docs)

    def hybrid_search(
        self,
        query_text: str,
        query_vector: list[float],
        top_k: int = 5,
        ramo: str | None = None,
    ) -> list[dict[str, Any]]:
        return [
            {
                "id": "chunk-gmm-1",
                "content": "10 meses: Cobertura de maternidad (parto normal, cesarea) y recien nacido.",
                "ramo": ramo or "gmm",
                "sourceFile": "gmm/exclusiones_y_periodos_espera_gmm.pdf",
                "fileType": "pdf",
                "pageNumber": 1,
                "chunkIndex": 0,
                "score": 0.94,
            }
        ]


def test_infer_ramo():
    assert infer_ramo("autos/coberturas_y_paquetes_autos.txt") == "autos"
    assert infer_ramo("gmm/exclusiones_y_periodos_espera_gmm.pdf") == "gmm"
    assert infer_ramo("vida/planes_seguro_de_vida.txt") == "vida"
    assert infer_ramo("accidentes/manual_cedula_a1_accidentes.txt") == "accidentes"
    assert infer_ramo("danos/cedula_b2_incendio_danos.txt") == "danos"
    assert infer_ramo("daños/cedula_b2_incendio.txt") == "danos"


def test_split_text_into_chunks_respects_overlap():
    text = ("Parrafo uno sobre seguros de autos y deducibles. " * 15) + "\n\n" + (
        "Parrafo dos sobre asistencia vial y robo total. " * 15
    )
    chunks = split_text_into_chunks(text, chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= 3
    assert all(len(c) <= 320 for c in chunks)


def test_sample_txt_and_pdf_documents_parse_cleanly():
    files = [
        f
        for f in sorted(DOCS_ROOT.rglob("*"))
        if f.is_file() and f.suffix.lower() in {".txt", ".pdf"}
    ]
    assert len(files) >= 4

    for f in files:
        rel = f.relative_to(DOCS_ROOT).as_posix()
        chunks = build_chunks_from_bytes(rel, f.read_bytes(), chunk_size=1200, chunk_overlap=200)
        assert len(chunks) >= 1, f"Sin chunks para {rel}"
        assert chunks[0].ramo in {"autos", "gmm", "vida", "accidentes", "danos"}
        assert chunks[0].file_type == f.suffix.lstrip(".")
        if f.suffix == ".pdf":
            pages = {c.page_number for c in chunks}
            assert len(pages) >= 1, f"Se esperaba al menos 1 pagina en {rel}"


def test_api_health_chat_and_ingest_endpoints():
    fake_openai = FakeOpenAIService()
    fake_search = FakeSearchService()
    test_settings = Settings(
        local_docs_path=str(DOCS_ROOT),
        ingest_default_source="local",
        azure_openai_chat_deployment="gpt-4o-mini",
    )
    fake_rag = RagService(
        settings=test_settings,
        openai_service=fake_openai,  # type: ignore[arg-type]
        search_service=fake_search,  # type: ignore[arg-type]
    )

    app.dependency_overrides[get_rag_service] = lambda: fake_rag
    try:
        client = TestClient(app)

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        docs_res = client.get("/api/documents?source=local")
        assert docs_res.status_code == 200
        docs_payload = docs_res.json()
        assert docs_payload["total"] >= 4
        assert {d["file_type"] for d in docs_payload["documents"]}.issubset({"txt", "pdf"})

        ingest_res = client.post("/api/ingest", json={"source": "local"})
        assert ingest_res.status_code == 200
        ingest_payload = ingest_res.json()
        assert ingest_payload["documents_processed"] == docs_payload["total"]
        assert ingest_payload["chunks_indexed"] >= 9
        assert len(fake_search.uploaded) == ingest_payload["chunks_indexed"]

        chat_res = client.post(
            "/api/chat",
            json={"message": "¿Cuál es el periodo de espera para maternidad?", "ramo": "gmm"},
        )
        assert chat_res.status_code == 200
        chat_payload = chat_res.json()
        assert "10 meses" in chat_payload["answer"]
        assert chat_payload["used_filter"] == "gmm"
        assert len(chat_payload["citations"]) == 1
        assert chat_payload["citations"][0]["file_type"] == "pdf"
        assert chat_payload["citations"][0]["page_number"] == 1
        assert "120 palabras" in fake_openai.last_messages[0]["content"]

        chat_danos = client.post(
            "/api/chat",
            json={"message": "¿Qué cubre Fenómenos Hidrometeorológicos?", "ramo": "daños", "max_words": 60},
        )
        assert chat_danos.status_code == 200
        assert chat_danos.json()["used_filter"] == "danos"
        assert "60 palabras" in fake_openai.last_messages[0]["content"]
    finally:
        app.dependency_overrides.clear()
