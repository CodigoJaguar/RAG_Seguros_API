"""CLI auxiliar para ejecutar la ingesta de documentos (.txt y .pdf) hacia Azure AI Search."""

from __future__ import annotations

import argparse
import json

from app.core.config import get_settings
from app.services.rag_service import RagService


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Indexa los documentos .txt y .pdf de seguros en Azure AI Search."
    )
    parser.add_argument(
        "--source",
        choices=["blob", "local"],
        default=None,
        help="Origen de lectura: 'blob' (Azure Blob Storage) o 'local' (data/documentos).",
    )
    args = parser.parse_args()

    settings = get_settings()
    service = RagService(settings=settings)
    result = service.ingest_documents(source=args.source)
    print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
