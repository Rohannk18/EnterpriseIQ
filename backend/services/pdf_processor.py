"""PDF validation, text extraction, cleaning, chunking, and page rendering with PyMuPDF."""

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import get_settings


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


@dataclass(frozen=True)
class DocumentChunk:
    """Represents a single text chunk extracted from a PDF page."""

    chunk_id: str
    document_id: int
    user_id: int
    filename: str
    page_number: int
    chunk_index: int
    chunk_text: str


@dataclass(frozen=True)
class PDFExtractionResult:
    """Result of validating, extracting, and chunking a PDF."""

    total_pages: int
    chunks: list[DocumentChunk]


def clean_extracted_text(text: str) -> str:
    """Normalize whitespace and strip control characters while preserving paragraph breaks."""
    if not text:
        return ""
    # Remove null bytes and non-printable control characters except newline/tab
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    # Normalize line endings and collapse excessive spaces per line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    # Collapse 3+ consecutive blank lines into 2
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def validate_pdf_bytes(data: bytes) -> None:
    """Validate that raw uploaded bytes represent a readable PDF document."""
    if not data or len(data) < 5 or not data[:1024].lstrip().startswith(b"%PDF-"):
        raise PDFProcessingError("Invalid file format. Only valid PDF files are supported.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.page_count == 0:
                raise PDFProcessingError("The uploaded PDF contains zero pages.")
            if doc.is_encrypted and not doc.authenticate(""):
                raise PDFProcessingError("Password-protected PDFs are not supported.")
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise PDFProcessingError(f"Corrupted or unreadable PDF file: {exc}") from exc


def extract_and_chunk_pdf(
    file_path: str | Path,
    document_id: int,
    user_id: int,
    filename: str,
) -> PDFExtractionResult:
    """Extract text page-by-page with PyMuPDF and split into metadata-preserving chunks."""
    settings = get_settings()
    path = Path(file_path)
    if not path.exists():
        raise PDFProcessingError("Stored PDF file could not be found.")

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise PDFProcessingError(f"Failed to open PDF: {exc}") from exc

    try:
        if doc.page_count == 0:
            raise PDFProcessingError("The uploaded PDF contains zero pages.")
        if doc.is_encrypted and not doc.authenticate(""):
            raise PDFProcessingError("Password-protected PDFs are not supported.")

        total_pages = doc.page_count
        page_texts: list[tuple[int, str]] = []
        total_chars = 0

        for page_idx in range(total_pages):
            page = doc.load_page(page_idx)
            raw_text = page.get_text("text") or ""
            cleaned = clean_extracted_text(raw_text)
            if cleaned:
                page_texts.append((page_idx + 1, cleaned))
                total_chars += len(cleaned)

        if total_chars < 20:
            raise PDFProcessingError(
                "No extractable text found in PDF. Scanned or image-only PDFs are not supported in this version."
            )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        chunks: list[DocumentChunk] = []
        global_chunk_index = 0

        for page_number, text in page_texts:
            split_texts = splitter.split_text(text)
            for part in split_texts:
                part_clean = part.strip()
                if not part_clean:
                    continue
                chunk_id = f"doc_{document_id}_p{page_number}_c{global_chunk_index}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        user_id=user_id,
                        filename=filename,
                        page_number=page_number,
                        chunk_index=global_chunk_index,
                        chunk_text=part_clean,
                    )
                )
                global_chunk_index += 1

        if not chunks:
            raise PDFProcessingError("PDF text could not be segmented into searchable chunks.")

        return PDFExtractionResult(total_pages=total_pages, chunks=chunks)
    finally:
        doc.close()


def render_pdf_page_png(
    file_path: str | Path,
    page_number: int,
    highlight_text: str | None = None,
    dpi: int = 150,
) -> bytes:
    """Render a 1-based PDF page as PNG bytes, optionally highlighting matching excerpt phrases."""
    path = Path(file_path)
    if not path.exists():
        raise PDFProcessingError("Stored PDF file could not be found.")

    with pymupdf.open(str(path)) as doc:
        if page_number < 1 or page_number > doc.page_count:
            raise ValueError(f"Page number must be between 1 and {doc.page_count}.")
        page = doc.load_page(page_number - 1)

        if highlight_text:
            # Search using representative phrases from the excerpt so multi-line excerpts highlight cleanly
            candidates = [
                line.strip()
                for line in re.split(r"[.\n]+", highlight_text)
                if len(line.strip()) >= 12
            ][:4]
            if not candidates and len(highlight_text.strip()) >= 4:
                candidates = [highlight_text.strip()[:80]]

            for snippet in candidates:
                rects = page.search_for(snippet[:120])
                for rect in rects[:10]:
                    annot = page.add_highlight_annot(rect)
                    annot.set_colors(stroke=(1.0, 0.9, 0.25))
                    annot.update()

        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        return pixmap.tobytes("png")

