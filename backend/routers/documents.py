"""Document upload, management, processing, and PDF source viewer endpoints."""

import hashlib
import uuid
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.auth import get_current_user
from backend.config import get_settings
from backend.database import SessionLocal, get_db
from backend.models import Document, ProcessingStatus, User
from backend.schemas import DocumentResponse, DocumentUploadItem, DocumentUploadResponse
from backend.services.ingestion import process_document_pipeline
from backend.services.pdf_processor import (
    PDFProcessingError,
    render_pdf_page_png,
    validate_pdf_bytes,
)
from backend.services.vector_store import get_vector_store

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def _get_authorized_document(db: Session, document_id: int, user_id: int) -> Document:
    """Fetch a document by ID and enforce owner-only access."""
    doc = db.query(Document).filter(Document.document_id == document_id).first()
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    if doc.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this document.",
        )
    return doc


@router.get("", response_model=list[DocumentResponse])
def list_documents(
    search: str | None = Query(default=None, description="Filter documents by filename"),
    status_filter: str | None = Query(
        default=None, alias="status", description="Filter by processing status"
    ),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DocumentResponse]:
    """List all documents owned by the authenticated user with optional search and status filters."""
    query = db.query(Document).filter(Document.user_id == current_user.user_id)
    if search and search.strip():
        query = query.filter(Document.filename.ilike(f"%{search.strip()}%"))
    if status_filter and status_filter.strip() and status_filter != "All":
        query = query.filter(Document.processing_status == status_filter.strip())

    docs = query.order_by(Document.upload_date.desc(), Document.document_id.desc()).all()
    return [DocumentResponse.model_validate(d) for d in docs]


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    """Upload one or more PDF documents, validate them, prevent duplicates, and trigger RAG ingestion."""
    settings = get_settings()
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one PDF file must be provided.",
        )

    uploaded_items: list[DocumentUploadItem] = []
    errors: list[dict[str, str]] = []

    for upload in files:
        original_name = Path(upload.filename or "document.pdf").name
        if not original_name.lower().endswith(".pdf"):
            errors.append(
                {
                    "filename": original_name,
                    "error": "Unsupported file type. Only PDF documents are allowed.",
                }
            )
            continue

        content = await upload.read()
        file_size = len(content)
        if file_size == 0:
            errors.append({"filename": original_name, "error": "Uploaded file is empty."})
            continue
        if file_size > settings.max_upload_size_bytes:
            errors.append(
                {
                    "filename": original_name,
                    "error": f"File exceeds the maximum limit of {settings.MAX_UPLOAD_SIZE_MB} MB.",
                }
            )
            continue

        try:
            validate_pdf_bytes(content)
        except PDFProcessingError as exc:
            errors.append({"filename": original_name, "error": str(exc)})
            continue

        file_hash = hashlib.sha256(content).hexdigest()
        existing_doc = (
            db.query(Document)
            .filter(
                Document.user_id == current_user.user_id,
                Document.file_hash == file_hash,
                Document.processing_status != ProcessingStatus.FAILED.value,
            )
            .first()
        )
        if existing_doc is not None:
            uploaded_items.append(
                DocumentUploadItem(
                    document=DocumentResponse.model_validate(existing_doc),
                    duplicate=True,
                    message=f"Duplicate upload skipped; '{existing_doc.filename}' is already in your workspace.",
                )
            )
            continue

        user_dir = settings.upload_path / str(current_user.user_id)
        user_dir.mkdir(parents=True, exist_ok=True)
        unique_disk_name = f"{uuid.uuid4().hex}_{original_name}"
        disk_path = user_dir / unique_disk_name
        disk_path.write_bytes(content)

        doc = Document(
            user_id=current_user.user_id,
            filename=original_name,
            file_path=str(disk_path),
            file_size=file_size,
            file_hash=file_hash,
            processing_status=ProcessingStatus.UPLOADED.value,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)

        background_tasks.add_task(process_document_pipeline, doc.document_id, SessionLocal)
        uploaded_items.append(
            DocumentUploadItem(
                document=DocumentResponse.model_validate(doc),
                duplicate=False,
                message="Uploaded successfully. Processing started.",
            )
        )

    if not uploaded_items and errors:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=errors[0]["error"] if len(errors) == 1 else "All uploaded files failed validation.",
        )

    return DocumentUploadResponse(uploaded=uploaded_items, errors=errors)


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Get metadata and processing status for a specific document."""
    doc = _get_authorized_document(db, document_id, current_user.user_id)
    return DocumentResponse.model_validate(doc)


@router.post("/{document_id}/process", response_model=DocumentResponse)
def trigger_document_processing(
    document_id: int,
    background_tasks: BackgroundTasks,
    force: bool = Query(default=False, description="Force reprocessing even if already processed"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Trigger or retry document text extraction and embedding indexing."""
    doc = _get_authorized_document(db, document_id, current_user.user_id)

    if doc.processing_status == ProcessingStatus.PROCESSING.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is currently being processed.",
        )
    if doc.processing_status == ProcessingStatus.PROCESSED.value and not force:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is already processed. Pass force=true to reprocess.",
        )

    doc.processing_status = ProcessingStatus.UPLOADED.value
    doc.error_message = None
    db.commit()
    db.refresh(doc)

    background_tasks.add_task(process_document_pipeline, doc.document_id, SessionLocal)
    return DocumentResponse.model_validate(doc)


@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
def delete_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """Delete a document, its stored PDF file, and all associated ChromaDB vector records."""
    doc = _get_authorized_document(db, document_id, current_user.user_id)

    # 1. Remove associated vector records
    get_vector_store().delete_document_vectors(user_id=current_user.user_id, document_id=doc.document_id)

    # 2. Remove file on disk
    disk_path = Path(doc.file_path)
    if disk_path.exists():
        disk_path.unlink(missing_ok=True)

    # 3. Remove relational record
    filename = doc.filename
    db.delete(doc)
    db.commit()
    return {"message": f"Document '{filename}' deleted successfully."}


@router.get("/{document_id}/pages/{page_num}")
def get_document_page_image(
    document_id: int,
    page_num: int,
    highlight: str | None = Query(default=None, description="Optional excerpt text to highlight"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """Render a specific PDF page as PNG for the Source Viewer with optional excerpt highlighting."""
    doc = _get_authorized_document(db, document_id, current_user.user_id)
    try:
        png_bytes = render_pdf_page_png(
            file_path=doc.file_path,
            page_number=page_num,
            highlight_text=highlight,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except PDFProcessingError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return Response(content=png_bytes, media_type="image/png")


@router.get("/{document_id}/download")
def download_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Download the original PDF file for an authorized user."""
    doc = _get_authorized_document(db, document_id, current_user.user_id)
    disk_path = Path(doc.file_path)
    if not disk_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored PDF file is missing.",
        )
    return FileResponse(
        path=str(disk_path),
        media_type="application/pdf",
        filename=doc.filename,
    )

