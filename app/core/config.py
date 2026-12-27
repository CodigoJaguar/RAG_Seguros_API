from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    cors_origins: str = "http://localhost:4200"

    # Azure OpenAI
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str = "gpt-5-nano"
    azure_openai_embedding_deployment: str = "text-embedding-3-small"

    # Azure AI Search
    azure_search_endpoint: str = ""
    azure_search_api_key: str = ""
    azure_search_index_name: str = "seguros-rag-index"

    # Azure Blob Storage
    azure_storage_connection_string: str = ""
    azure_storage_container_name: str = "seguros-docs"

    # RAG & Ingesta
    ingest_default_source: Literal["blob", "local"] = "blob"
    local_docs_path: str = "../data/documentos"
    rag_top_k: int = 5
    rag_chunk_size: int = 1200
    rag_chunk_overlap: int = 200
    rag_temperature: float = 0.1
    rag_max_words: int = 120
    rag_max_completion_tokens: int = 1200

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def resolved_local_docs_path(self) -> Path:
        base = Path(__file__).resolve().parents[2]
        candidate = Path(self.local_docs_path)
        return candidate if candidate.is_absolute() else (base / candidate).resolve()

    @property
    def is_openai_configured(self) -> bool:
        return bool(
            self.azure_openai_endpoint
            and self.azure_openai_api_key
            and "your-azure-openai-key" not in self.azure_openai_api_key
        )

    @property
    def is_search_configured(self) -> bool:
        return bool(
            self.azure_search_endpoint
            and self.azure_search_api_key
            and "your-azure-search" not in self.azure_search_api_key
        )

    @property
    def is_storage_configured(self) -> bool:
        return bool(
            self.azure_storage_connection_string
            and "AccountName=..." not in self.azure_storage_connection_string
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
