"""Answer quality feedback endpoints (FR-10)."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.auth import get_current_user
from backend.database import get_db
from backend.models import Conversation, Feedback, Message, User
from backend.schemas import FeedbackRequest, FeedbackResponse

router = APIRouter(prefix="/api/feedback", tags=["Feedback"])


@router.post("", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
def submit_feedback(
    payload: FeedbackRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FeedbackResponse:
    """Submit user quality feedback for an assistant message."""
    message = db.query(Message).filter(Message.message_id == payload.message_id).first()
    if message is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found.",
        )

    conv = (
        db.query(Conversation)
        .filter(Conversation.conversation_id == message.conversation_id)
        .first()
    )
    if conv is None or conv.user_id != current_user.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to rate this message.",
        )

    if message.role != "assistant":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Feedback can only be submitted on assistant responses.",
        )

    feedback = Feedback(
        user_id=current_user.user_id,
        message_id=message.message_id,
        feedback_type=payload.feedback_type.value,
        feedback_comment=payload.feedback_comment.strip() if payload.feedback_comment else None,
    )
    db.add(feedback)
    db.commit()
    db.refresh(feedback)
    return FeedbackResponse.model_validate(feedback)


@router.get("", response_model=list[FeedbackResponse])
def list_user_feedback(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[FeedbackResponse]:
    """List feedback entries submitted by the authenticated user."""
    items = (
        db.query(Feedback)
        .filter(Feedback.user_id == current_user.user_id)
        .order_by(Feedback.created_at.desc(), Feedback.feedback_id.desc())
        .all()
    )
    return [FeedbackResponse.model_validate(item) for item in items]

