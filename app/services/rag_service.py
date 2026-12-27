"""Servicio principal de orquestacion RAG e ingesta de documentos de seguros."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    DocumentInfo,
    DocumentsResponse,
    IngestResponse,
)
from app.services.azure_clients import (
    AzureBlobDocumentRepository,
    AzureOpenAIService,
    AzureSearchService,
    RawDocument,
    load_local_documents,
)
from app.services.document_processor import (
    DocumentChunk,
    build_chunks_from_bytes,
    infer_ramo,
)

SYSTEM_PROMPT_TEMPLATE = """Eres un asesor comercial y tecnico experto en seguros (Autos, Gastos Medicos Mayores, Seguros de Vida, Accidentes Personales y Seguros de Danos / Incendio).
Tu trabajo es responder preguntas de clientes y agentes de ventas usando UNICAMENTE los fragmentos de documentos proporcionados en el CONTEXTO.

Reglas estrictas:
1. Responde en espanol claro, amable, profesional y bien estructurado (usa vinetas cuando ayude a comparar coberturas o requisitos).
2. NO inventes precios, sumas aseguradas, deducibles, coberturas, exclusiones ni periodos de espera que no aparezcan explicitamente en el contexto.
3. Si el contexto no contiene la informacion suficiente para responder la pregunta, indicalo honestamente (por ejemplo: "No cuento con informacion sobre ese punto en la documentacion disponible de seguros") y sugiere consultar con un ejecutivo.
4. Cuando menciones datos clave, cita la referencia numerica correspondiente entre corchetes, por ejemplo [1] o [2].
5. Se conciso: responde en un maximo de {max_words} palabras, yendo directo al grano sin repetir la pregunta.
"""


class RagService:
    def __init__(
        self,
        settings: Settings,
        openai_service: AzureOpenAIService | None = None,
        search_service: AzureSearchService | None = None,
        blob_repo: AzureBlobDocumentRepository | None = None,
    ) -> None:
        self._settings = settings
        self._openai = openai_service or AzureOpenAIService(settings)
        self._search = search_service or AzureSearchService(settings)
        self._blob_repo = blob_repo or AzureBlobDocumentRepository(settings)

    def answer_question(self, request: ChatRequest) -> ChatResponse:
        top_k = request.top_k or self._settings.rag_top_k
        query_vector = self._openai.embed_texts([request.message])[0]

        hits = self._search.hybrid_search(
            query_text=request.message,
            query_vector=query_vector,
            top_k=top_k,
            ramo=request.ramo,
        )

        if not hits:
            return ChatResponse(
                answer=(
                    "No encontre informacion relevante en los documentos indexados para responder "
                    "esa pregunta. Verifica si los documentos ya fueron cargados con POST /api/ingest "
                    "o intenta reformular la consulta sin filtro de ramo."
                ),
                citations=[],
                used_filter=request.ramo,
                model=self._settings.azure_openai_chat_deployment,
            )

        context_blocks: list[str] = []
        citations: list[Citation] = []
        for idx, hit in enumerate(hits, start=1):
            source_file = hit.get("sourceFile", "documento")
            ramo = hit.get("ramo", "general")
            file_type = hit.get("fileType", "txt")
            page_num = hit.get("pageNumber")
            content = hit.get("content", "")

            page_label = f" | pagina {page_num}" if (file_type == "pdf" and page_num) else ""
            context_blocks.append(
                f"[{idx}] Fuente: {source_file} (ramo: {ramo}{page_label})\n{content}"
            )
            excerpt = content[:280].strip() + ("..." if len(content) > 280 else "")
            citations.append(
                Citation(
                    id=str(hit.get("id", idx)),
                    source_file=source_file,
                    ramo=ramo,
                    file_type=file_type,
                    page_number=page_num if file_type == "pdf" else None,
                    excerpt=excerpt,
                    score=hit.get("score"),
                )
            )

        max_words = request.max_words or self._settings.rag_max_words
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(max_words=max_words)
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

        # Incluir ultimos 6 turnos del historial para continuidad conversacional
        for turn in request.history[-6:]:
            messages.append({"role": turn.role, "content": turn.content})

        context_text = "\n\n---\n\n".join(context_blocks)
        user_prompt = (
            f"CONTEXTO DOCUMENTAL:\n{context_text}\n\n"
            f"PREGUNTA DEL USUARIO:\n{request.message}"
        )
        messages.append({"role": "user", "content": user_prompt})

        answer = self._openai.chat_completion(messages)

        return ChatResponse(
            answer=answer,
            citations=citations,
            used_filter=request.ramo,
            model=self._settings.azure_openai_chat_deployment,
        )

    def ingest_documents(self, source: str | None = None) -> IngestResponse:
        resolved_source = source or self._settings.ingest_default_source
        raw_docs: list[RawDocument]

        if resolved_source == "blob":
            raw_docs = self._blob_repo.download_all_documents()
        else:
            raw_docs = load_local_documents(self._settings.resolved_local_docs_path)

        all_chunks: list[DocumentChunk] = []
        processed_files: list[str] = []

        for doc in raw_docs:
            doc_chunks = build_chunks_from_bytes(
                relative_path=doc.relative_path,
                raw_bytes=doc.content,
                chunk_size=self._settings.rag_chunk_size,
                chunk_overlap=self._settings.rag_chunk_overlap,
            )
            if doc_chunks:
                all_chunks.extend(doc_chunks)
                processed_files.append(doc.relative_path)

        if not all_chunks:
            return IngestResponse(
                source=resolved_source,
                documents_processed=0,
                chunks_indexed=0,
                files=[],
            )

        indexed_count = self._index_chunks(all_chunks)
        return IngestResponse(
            source=resolved_source,
            documents_processed=len(processed_files),
            chunks_indexed=indexed_count,
            files=processed_files,
        )

    def upload_and_index_single_document(
        self,
        ramo: str,
        filename: str,
        raw_bytes: bytes,
        index_now: bool = True,
    ) -> dict[str, Any]:
        safe_name = Path(filename).name
        relative_path = f"{ramo}/{safe_name}"
        ext = Path(safe_name).suffix.lower()
        content_type = "application/pdf" if ext == ".pdf" else "text/plain; charset=utf-8"

        stored_in = "local"
        if self._settings.is_storage_configured:
            self._blob_repo.upload_document(relative_path, raw_bytes, content_type)
            stored_in = "blob"
        else:
            target = self._settings.resolved_local_docs_path / ramo / safe_name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw_bytes)

        chunks_indexed = 0
        if index_now:
            chunks = build_chunks_from_bytes(
                relative_path=relative_path,
                raw_bytes=raw_bytes,
                chunk_size=self._settings.rag_chunk_size,
                chunk_overlap=self._settings.rag_chunk_overlap,
                ramo_override=ramo,
            )
            if chunks:
                chunks_indexed = self._index_chunks(chunks)

        return {
            "source_file": relative_path,
            "ramo": ramo,
            "file_type": ext.lstrip("."),
            "stored_in": stored_in,
            "chunks_indexed": chunks_indexed,
        }

    def list_documents(self, source: str | None = None) -> DocumentsResponse:
        resolved_source = source or (
            "blob" if self._settings.is_storage_configured else "local"
        )
        items: list[DocumentInfo] = []

        if resolved_source == "blob":
            for blob in self._blob_repo.list_blob_metadata():
                name = blob["name"]
                items.append(
                    DocumentInfo(
                        name=name,
                        ramo=infer_ramo(name),
                        file_type=Path(name).suffix.lower().lstrip("."),
                        size_bytes=blob.get("size"),
                        source="blob",
                    )
                )
        else:
            for doc in load_local_documents(self._settings.resolved_local_docs_path):
                items.append(
                    DocumentInfo(
                        name=doc.relative_path,
                        ramo=infer_ramo(doc.relative_path),
                        file_type=Path(doc.relative_path).suffix.lower().lstrip("."),
                        size_bytes=doc.size_bytes,
                        source="local",
                    )
                )

        return DocumentsResponse(source=resolved_source, total=len(items), documents=items)

    def _index_chunks(self, chunks: list[DocumentChunk]) -> int:
        vectors = self._openai.embed_texts([chunk.content for chunk in chunks])
        payload: list[dict[str, Any]] = []
        for chunk, vec in zip(chunks, vectors):
            payload.append(
                {
                    "id": chunk.id,
                    "content": chunk.content,
                    "contentVector": vec,
                    "ramo": chunk.ramo,
                    "sourceFile": chunk.source_file,
                    "fileType": chunk.file_type,
                    "pageNumber": chunk.page_number,
                    "chunkIndex": chunk.chunk_index,
                }
            )
        return self._search.upload_documents(payload)
