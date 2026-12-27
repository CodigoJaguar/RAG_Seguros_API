"""Procesamiento y segmentacion (chunking) de documentos .txt y .pdf para RAG."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import re

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".pdf"}
VALID_RAMOS = {"autos", "gmm", "vida", "accidentes", "danos"}


@dataclass(frozen=True)
class DocumentChunk:
    id: str
    content: str
    ramo: str
    source_file: str
    file_type: str
    page_number: int
    chunk_index: int


def infer_ramo(relative_path: str) -> str:
    """Infiere el ramo (autos, gmm, vida, accidentes, danos) a partir de la carpeta o nombre del archivo."""
    normalized = relative_path.replace("\\", "/").lower().replace("ñ", "n")
    parts = [p for p in normalized.split("/") if p]
    for part in parts[:-1]:
        if part in VALID_RAMOS:
            return part
    filename = parts[-1] if parts else normalized
    if "auto" in filename or "coche" in filename or "vehic" in filename:
        return "autos"
    if "gmm" in filename or "medic" in filename or "salud" in filename or "keralty" in filename:
        return "gmm"
    if "accident" in filename:
        return "accidentes"
    if "dano" in filename or "incendio" in filename:
        return "danos"
    if "vida" in filename or "fallec" in filename:
        return "vida"
    return "general"


def decode_text_bytes(raw_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages_from_bytes(filename: str, raw_bytes: bytes) -> list[tuple[int, str]]:
    """Extrae pares (numero_pagina, texto) desde archivos .txt o .pdf."""
    ext = Path(filename).suffix.lower()
    if ext == ".txt":
        cleaned = normalize_text(decode_text_bytes(raw_bytes))
        return [(1, cleaned)] if cleaned else []

    if ext == ".pdf":
        reader = PdfReader(BytesIO(raw_bytes))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = normalize_text(raw_text)
            if cleaned:
                pages.append((idx, cleaned))
        return pages

    raise ValueError(f"Formato no soportado '{ext}' para {filename}. Usa .txt o .pdf.")


def split_text_into_chunks(text: str, chunk_size: int = 1200, chunk_overlap: int = 200) -> list[str]:
    """Divide texto en fragmentos respetando parrafos y bordes de palabras con solapamiento."""
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser mayor a 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap debe ser menor que chunk_size")

    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    def flush_long_segment(segment: str) -> None:
        start = 0
        step = chunk_size - chunk_overlap
        while start < len(segment):
            end = min(start + chunk_size, len(segment))
            if end < len(segment):
                # Intentar cortar en un espacio para no partir palabras
                space_pos = segment.rfind(" ", start + int(chunk_size * 0.6), end)
                if space_pos != -1:
                    end = space_pos
            piece = segment[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(segment):
                break
            start = max(end - chunk_overlap, start + 1)
            if step <= 0:
                break

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            flush_long_segment(para)
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            tail = current[-chunk_overlap:].strip() if (current and chunk_overlap > 0) else ""
            if tail and (len(tail) + len(para) + 2) <= chunk_size:
                current = f"{tail}\n\n{para}"
            else:
                current = para

    if current.strip():
        chunks.append(current.strip())

    return chunks


def build_chunks_from_bytes(
    relative_path: str,
    raw_bytes: bytes,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
    ramo_override: str | None = None,
) -> list[DocumentChunk]:
    """Convierte el contenido binario de un .txt o .pdf en una lista de DocumentChunk."""
    normalized_path = relative_path.replace("\\", "/")
    ext = Path(normalized_path).suffix.lower()
    file_type = ext.lstrip(".")
    ramo = ramo_override if ramo_override in VALID_RAMOS else infer_ramo(normalized_path)

    pages = extract_pages_from_bytes(normalized_path, raw_bytes)
    result: list[DocumentChunk] = []
    global_idx = 0

    for page_num, page_text in pages:
        page_chunks = split_text_into_chunks(
            page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for text_piece in page_chunks:
            raw_key = f"{normalized_path}|p{page_num}|c{global_idx}"
            chunk_id = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:32]
            result.append(
                DocumentChunk(
                    id=chunk_id,
                    content=text_piece,
                    ramo=ramo,
                    source_file=normalized_path,
                    file_type=file_type,
                    page_number=page_num,
                    chunk_index=global_idx,
                )
            )
            global_idx += 1

    return result
