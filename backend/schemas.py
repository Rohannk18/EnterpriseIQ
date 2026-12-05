"""Pydantic request and response schemas for EnterpriseIQ APIs."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from backend.models import FeedbackType


# --- Auth ---

class UserRegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    user_id: int
    name: str
    email: str
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


# --- Documents ---

class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: int
    user_id: int
    filename: str
    file_size: int
    upload_date: datetime
    processing_status: str
    total_pages: int
    chunk_count: int
    error_message: str | None = None


class DocumentUploadItem(BaseModel):
    document: DocumentResponse
    duplicate: bool = False
    message: str


class DocumentUploadResponse(BaseModel):
    uploaded: list[DocumentUploadItem]
    errors: list[dict[str, str]] = Field(default_factory=list)


# --- Chat & Citations ---

class SourceCitation(BaseModel):
    document_id: int
    filename: str
    page_number: int
    chunk_id: str
    excerpt: str
    score: float


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    conversation_id: int | None = None
    document_ids: list[int] | None = None


class ChatResponse(BaseModel):
    conversation_id: int
    conversation_title: str
    user_message_id: int
    assistant_message_id: int
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    insufficient_evidence: bool = False


class MessageResponse(BaseModel):
    message_id: int
    conversation_id: int
    role: str
    message_content: str
    sources: list[SourceCitation] = Field(default_factory=list)
    created_at: datetime


class ConversationSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    conversation_id: int
    conversation_title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ConversationDetailResponse(BaseModel):
    conversation_id: int
    conversation_title: str
    created_at: datetime
    updated_at: datetime
    messages: list[MessageResponse] = Field(default_factory=list)


# --- Feedback ---

class FeedbackRequest(BaseModel):
    message_id: int
    feedback_type: FeedbackType
    feedback_comment: str | None = Field(default=None, max_length=2000)


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    feedback_id: int
    user_id: int
    message_id: int
    feedback_type: str
    feedback_comment: str | None = None
    created_at: datetime


# --- Dashboard ---

class DashboardResponse(BaseModel):
    total_documents: int
    processed_documents: int
    processing_documents: int
    failed_documents: int
    total_conversations: int
    recent_documents: list[DocumentResponse]
    recent_conversations: list[ConversationSummaryResponse]

