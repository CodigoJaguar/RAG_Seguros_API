"""Clientes encapsulados para Azure OpenAI, Azure AI Search y Azure Blob Storage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from azure.storage.blob import BlobServiceClient, ContentSettings
from openai import AzureOpenAI

from app.core.config import Settings
from app.services.document_processor import SUPPORTED_EXTENSIONS


@dataclass(frozen=True)
class RawDocument:
    relative_path: str
    content: bytes
    size_bytes: int


class AzureOpenAIService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: AzureOpenAI | None = None

    def _get_client(self) -> AzureOpenAI:
        if not self._settings.is_openai_configured:
            raise RuntimeError(
                "Azure OpenAI no esta configurado. Ejecuta azure-scripts/05-obtener-credenciales-env.txt o configura api/.env."
            )
        if self._client is None:
            self._client = AzureOpenAI(
                azure_endpoint=self._settings.azure_openai_endpoint,
                api_key=self._settings.azure_openai_api_key,
                api_version=self._settings.azure_openai_api_version,
            )
        return self._client

    def embed_texts(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = client.embeddings.create(
                model=self._settings.azure_openai_embedding_deployment,
                input=batch,
            )
            vectors.extend([item.embedding for item in response.data])
        return vectors

    def chat_completion(self, messages: list[dict[str, str]]) -> str:
        client = self._get_client()
        deployment = self._settings.azure_openai_chat_deployment
        is_reasoning_family = deployment.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
        kwargs: dict[str, Any] = {
            "model": deployment,
            "messages": messages,
        }
        # Los modelos de la familia gpt-5 / gpt-6 / o-series usan solo la temperatura por defecto
        if not is_reasoning_family:
            kwargs["temperature"] = self._settings.rag_temperature

        # Techo tecnico de tokens de salida (si es > 0)
        if self._settings.rag_max_completion_tokens > 0:
            if is_reasoning_family:
                kwargs["max_completion_tokens"] = self._settings.rag_max_completion_tokens
            else:
                kwargs["max_tokens"] = self._settings.rag_max_completion_tokens

        response = client.chat.completions.create(**kwargs)
        return (response.choices[0].message.content or "").strip()


class AzureSearchService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: SearchClient | None = None

    def _get_client(self) -> SearchClient:
        if not self._settings.is_search_configured:
            raise RuntimeError(
                "Azure AI Search no esta configurado. Ejecuta azure-scripts/05-obtener-credenciales-env.txt o configura api/.env."
            )
        if self._client is None:
            self._client = SearchClient(
                endpoint=self._settings.azure_search_endpoint,
                index_name=self._settings.azure_search_index_name,
                credential=AzureKeyCredential(self._settings.azure_search_api_key),
            )
        return self._client

    def upload_documents(self, docs: list[dict[str, Any]], batch_size: int = 100) -> int:
        if not docs:
            return 0
        client = self._get_client()
        indexed = 0
        for i in range(0, len(docs), batch_size):
            batch = docs[i : i + batch_size]
            results = client.merge_or_upload_documents(documents=batch)
            indexed += sum(1 for r in results if r.succeeded)
        return indexed

    def hybrid_search(
        self,
        query_text: str,
        query_vector: list[float],
        top_k: int = 5,
        ramo: str | None = None,
    ) -> list[dict[str, Any]]:
        client = self._get_client()
        vector_query = VectorizedQuery(
            vector=query_vector,
            k_nearest_neighbors=top_k,
            fields="contentVector",
        )
        odata_filter = f"ramo eq '{ramo}'" if ramo else None

        results = client.search(
            search_text=query_text,
            vector_queries=[vector_query],
            filter=odata_filter,
            select=["id", "content", "ramo", "sourceFile", "fileType", "pageNumber", "chunkIndex"],
            top=top_k,
        )

        hits: list[dict[str, Any]] = []
        for item in results:
            hits.append(
                {
                    "id": item.get("id", ""),
                    "content": item.get("content", ""),
                    "ramo": item.get("ramo", "general"),
                    "sourceFile": item.get("sourceFile", ""),
                    "fileType": item.get("fileType", "txt"),
                    "pageNumber": item.get("pageNumber"),
                    "chunkIndex": item.get("chunkIndex", 0),
                    "score": item.get("@search.score"),
                }
            )
        return hits


class AzureBlobDocumentRepository:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def _get_container_client(self):
        if not self._settings.is_storage_configured:
            raise RuntimeError(
                "Azure Blob Storage no esta configurado. Ejecuta azure-scripts/05-obtener-credenciales-env.txt o usa source='local'."
            )
        service_client = BlobServiceClient.from_connection_string(
            self._settings.azure_storage_connection_string
        )
        return service_client.get_container_client(self._settings.azure_storage_container_name)

    def list_blob_metadata(self) -> list[dict[str, Any]]:
        container = self._get_container_client()
        items: list[dict[str, Any]] = []
        for blob in container.list_blobs():
            ext = Path(blob.name).suffix.lower()
            if ext in SUPPORTED_EXTENSIONS:
                items.append({"name": blob.name, "size": blob.size})
        return items

    def download_all_documents(self) -> list[RawDocument]:
        container = self._get_container_client()
        docs: list[RawDocument] = []
        for blob in container.list_blobs():
            ext = Path(blob.name).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            data = container.download_blob(blob.name).readall()
            docs.append(RawDocument(relative_path=blob.name, content=data, size_bytes=len(data)))
        return docs

    def upload_document(self, blob_name: str, data: bytes, content_type: str) -> None:
        container = self._get_container_client()
        container.upload_blob(
            name=blob_name,
            data=data,
            overwrite=True,
            content_settings=ContentSettings(content_type=content_type),
        )


def load_local_documents(root_dir: Path) -> list[RawDocument]:
    if not root_dir.exists():
        return []
    docs: list[RawDocument] = []
    for file_path in sorted(root_dir.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            rel = file_path.relative_to(root_dir).as_posix()
            raw = file_path.read_bytes()
            docs.append(RawDocument(relative_path=rel, content=raw, size_bytes=len(raw)))
    return docs
