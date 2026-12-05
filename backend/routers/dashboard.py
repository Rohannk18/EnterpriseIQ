"""Workspace dashboard summary endpoint (FR-02)."""

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.auth import get_current_user
from backend.database import get_db
from backend.models import Conversation, Document, Message, ProcessingStatus, User
from backend.schemas import ConversationSummaryResponse, DashboardResponse, DocumentResponse

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("", response_model=DashboardResponse)
def get_dashboard(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DashboardResponse:
    """Return document statistics, recent uploads, and recent conversations for the user."""
    user_docs_query = db.query(Document).filter(Document.user_id == current_user.user_id)

    total_documents = user_docs_query.count()
    processed_documents = user_docs_query.filter(
        Document.processing_status == ProcessingStatus.PROCESSED.value
    ).count()
    processing_documents = user_docs_query.filter(
        Document.processing_status.in_(
            [ProcessingStatus.UPLOADED.value, ProcessingStatus.PROCESSING.value]
        )
    ).count()
    failed_documents = user_docs_query.filter(
        Document.processing_status == ProcessingStatus.FAILED.value
    ).count()

    recent_docs = (
        user_docs_query.order_by(Document.upload_date.desc(), Document.document_id.desc())
        .limit(5)
        .all()
    )

    user_conv_query = db.query(Conversation).filter(Conversation.user_id == current_user.user_id)
    total_conversations = user_conv_query.count()
    recent_convs = (
        user_conv_query.order_by(Conversation.updated_at.desc(), Conversation.conversation_id.desc())
        .limit(5)
        .all()
    )

    conv_ids = [c.conversation_id for c in recent_convs]
    counts_by_conv: dict[int, int] = {}
    if conv_ids:
        rows = (
            db.query(Message.conversation_id, func.count(Message.message_id))
            .filter(Message.conversation_id.in_(conv_ids))
            .group_by(Message.conversation_id)
            .all()
        )
        counts_by_conv = {cid: count for cid, count in rows}

    recent_conv_summaries = [
        ConversationSummaryResponse(
            conversation_id=conv.conversation_id,
            conversation_title=conv.conversation_title,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
            message_count=counts_by_conv.get(conv.conversation_id, 0),
        )
        for conv in recent_convs
    ]

    return DashboardResponse(
        total_documents=total_documents,
        processed_documents=processed_documents,
        processing_documents=processing_documents,
        failed_documents=failed_documents,
        total_conversations=total_conversations,
        recent_documents=[DocumentResponse.model_validate(d) for d in recent_docs],
        recent_conversations=recent_conv_summaries,
    )

