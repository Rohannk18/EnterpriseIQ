"""AI Chat, RAG question answering, and conversation history endpoints."""

import json

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.auth import get_current_user
from backend.database import get_db
from backend.models import Conversation, Document, Message, ProcessingStatus, User, utcnow
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationDetailResponse,
    ConversationSummaryResponse,
    MessageResponse,
    SourceCitation,
)
from backend.services.rag_pipeline import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    RAGGenerationError,
    answer_question,
)

router = APIRouter(prefix="/api", tags=["Chat & Conversations"])


def _get_authorized_conversation(db: Session, conversation_id: int, user_id: int) -> Conversation:
    conv = db.query(Conversation).filter(Conversation.conversation_id == conversation_id).first()
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    if conv.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this conversation.",
        )
    return conv


def _parse_sources(sources_json: str | None) -> list[SourceCitation]:
    if not sources_json:
        return []
    try:
        raw_items = json.loads(sources_json)
        return [SourceCitation.model_validate(item) for item in raw_items]
    except Exception:  # noqa: BLE001
        return []


def _build_conversation_title(question: str) -> str:
    cleaned = " ".join(question.strip().split())
    if len(cleaned) <= 60:
        return cleaned
    return cleaned[:57].rstrip() + "..."


@router.post("/chat", response_model=ChatResponse)
def submit_chat_question(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Submit a natural-language question, retrieve relevant document chunks, and generate a cited answer."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty.",
        )

    # Validate selected document filters belong to the user
    filtered_doc_ids: list[int] | None = None
    if payload.document_ids:
        unique_ids = list(dict.fromkeys(payload.document_ids))
        docs = db.query(Document).filter(Document.document_id.in_(unique_ids)).all()
        found_map = {d.document_id: d for d in docs}
        for doc_id in unique_ids:
            doc = found_map.get(doc_id)
            if doc is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Document {doc_id} not found.",
                )
            if doc.user_id != current_user.user_id:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="You do not have permission to query one or more selected documents.",
                )
        filtered_doc_ids = unique_ids

    # Resolve or create conversation
    if payload.conversation_id is not None:
        conversation = _get_authorized_conversation(db, payload.conversation_id, current_user.user_id)
        history_tuples = [(m.role, m.message_content) for m in conversation.messages]
    else:
        conversation = Conversation(
            user_id=current_user.user_id,
            conversation_title=_build_conversation_title(question),
        )
        db.add(conversation)
        db.flush()
        history_tuples = []

    # Verify user has at least one processed document matching scope
    processed_query = db.query(Document).filter(
        Document.user_id == current_user.user_id,
        Document.processing_status == ProcessingStatus.PROCESSED.value,
    )
    if filtered_doc_ids is not None:
        processed_query = processed_query.filter(Document.document_id.in_(filtered_doc_ids))

    if processed_query.count() == 0:
        answer_text = INSUFFICIENT_EVIDENCE_MESSAGE
        sources: list[SourceCitation] = []
        insufficient = True
    else:
        try:
            rag_result = answer_question(
                question=question,
                user_id=current_user.user_id,
                chat_history=history_tuples,
                document_ids=filtered_doc_ids,
            )
        except RAGGenerationError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        answer_text = rag_result.answer
        sources = rag_result.sources
        insufficient = rag_result.insufficient_evidence

    user_msg = Message(
        conversation_id=conversation.conversation_id,
        role="user",
        message_content=question,
    )
    assistant_msg = Message(
        conversation_id=conversation.conversation_id,
        role="assistant",
        message_content=answer_text,
        sources_json=json.dumps([s.model_dump() for s in sources]) if sources else None,
    )
    conversation.updated_at = utcnow()
    db.add(user_msg)
    db.add(assistant_msg)
    db.commit()
    db.refresh(conversation)
    db.refresh(user_msg)
    db.refresh(assistant_msg)

    return ChatResponse(
        conversation_id=conversation.conversation_id,
        conversation_title=conversation.conversation_title,
        user_message_id=user_msg.message_id,
        assistant_message_id=assistant_msg.message_id,
        answer=answer_text,
        sources=sources,
        insufficient_evidence=insufficient,
    )


@router.get("/conversations", response_model=list[ConversationSummaryResponse])
def list_conversations(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ConversationSummaryResponse]:
    """List all conversations belonging to the authenticated user."""
    convs = (
        db.query(Conversation)
        .filter(Conversation.user_id == current_user.user_id)
        .order_by(Conversation.updated_at.desc(), Conversation.conversation_id.desc())
        .all()
    )
    conv_ids = [c.conversation_id for c in convs]
    counts_by_conv: dict[int, int] = {}
    if conv_ids:
        rows = (
            db.query(Message.conversation_id, func.count(Message.message_id))
            .filter(Message.conversation_id.in_(conv_ids))
            .group_by(Message.conversation_id)
            .all()
        )
        counts_by_conv = {cid: count for cid, count in rows}

    return [
        ConversationSummaryResponse(
            conversation_id=c.conversation_id,
            conversation_title=c.conversation_title,
            created_at=c.created_at,
            updated_at=c.updated_at,
            message_count=counts_by_conv.get(c.conversation_id, 0),
        )
        for c in convs
    ]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation_detail(
    conversation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationDetailResponse:
    """Return full message history and citations for a specific conversation."""
    conv = _get_authorized_conversation(db, conversation_id, current_user.user_id)
    messages = [
        MessageResponse(
            message_id=m.message_id,
            conversation_id=m.conversation_id,
            role=m.role,
            message_content=m.message_content,
            sources=_parse_sources(m.sources_json),
            created_at=m.created_at,
        )
        for m in conv.messages
    ]
    return ConversationDetailResponse(
        conversation_id=conv.conversation_id,
        conversation_title=conv.conversation_title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=messages,
    )


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_200_OK)
def delete_conversation(
    conversation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """Delete a conversation and all of its messages."""
    conv = _get_authorized_conversation(db, conversation_id, current_user.user_id)
    db.delete(conv)
    db.commit()
    return {"message": "Conversation deleted successfully."}

