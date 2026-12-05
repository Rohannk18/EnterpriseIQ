"""Document processing and ingestion pipeline orchestration."""

import logging
from collections.abc import Callable

from sqlalchemy.orm import Session

from backend.models import Document, ProcessingStatus
from backend.services.embeddings import get_embedding_provider
from backend.services.pdf_processor import PDFProcessingError, extract_and_chunk_pdf
from backend.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)


def process_document_pipeline(document_id: int, session_factory: Callable[[], Session]) -> None:
    """Run PDF extraction, chunking, embedding generation, and ChromaDB indexing for a document."""
    db = session_factory()
    try:
        doc = db.query(Document).filter(Document.document_id == document_id).first()
        if doc is None:
            logger.warning("Document %s no longer exists; skipping processing.", document_id)
            return

        doc.processing_status = ProcessingStatus.PROCESSING.value
        doc.error_message = None
        db.commit()

        extraction = extract_and_chunk_pdf(
            file_path=doc.file_path,
            document_id=doc.document_id,
            user_id=doc.user_id,
            filename=doc.filename,
        )

        embedding_provider = get_embedding_provider()
        chunk_texts = [chunk.chunk_text for chunk in extraction.chunks]
        embeddings = embedding_provider.embed_documents(chunk_texts)

        vector_store = get_vector_store()
        # Ensure idempotent reprocessing by clearing old vectors for this document first
        vector_store.delete_document_vectors(user_id=doc.user_id, document_id=doc.document_id)
        vector_store.add_chunks(chunks=extraction.chunks, embeddings=embeddings)

        doc.total_pages = extraction.total_pages
        doc.chunk_count = len(extraction.chunks)
        doc.processing_status = ProcessingStatus.PROCESSED.value
        doc.error_message = None
        db.commit()
    except PDFProcessingError as exc:
        db.rollback()
        _mark_failed(db, document_id, str(exc))
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        logger.exception("Unexpected error processing document %s", document_id)
        _mark_failed(db, document_id, f"Document processing failed: {type(exc).__name__}")
    finally:
        db.close()


def _mark_failed(db: Session, document_id: int, message: str) -> None:
    """Mark a document as Failed and ensure no partial vectors remain."""
    doc = db.query(Document).filter(Document.document_id == document_id).first()
    if doc is None:
        return
    try:
        get_vector_store().delete_document_vectors(user_id=doc.user_id, document_id=doc.document_id)
    except Exception:  # noqa: BLE001
        logger.warning("Failed to clean up vectors for failed document %s", document_id)
    doc.processing_status = ProcessingStatus.FAILED.value
    doc.error_message = message[:1000]
    db.commit()

