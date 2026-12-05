# EnterpriseIQ — AI-Powered Enterprise Knowledge Assistant

EnterpriseIQ is a full-stack Retrieval-Augmented Generation (RAG) application that enables organizations to upload internal PDF documents, ask natural-language questions, receive context-grounded answers with verifiable page citations, and inspect source excerpts directly on the original PDF pages.

## Key Features

- **Authentication & Workspace Isolation (FR-01)**: `bcrypt` password hashing, JWT session tokens, and strict user-level authorization across all documents, conversations, and feedback.
- **Workspace Dashboard (FR-02)**: Real-time document processing metrics, recent uploads, recent conversations, quick search, and one-click actions.
- **Multi-PDF Upload & Duplicate Prevention (FR-03)**: Drag-and-drop multi-PDF upload, type/size validation (20 MB default), SHA-256 duplicate detection, and scanned/corrupted PDF error reporting.
- **Automated RAG Ingestion Pipeline (FR-04)**: Non-blocking background extraction with PyMuPDF (`fitz`), page-preserving `RecursiveCharacterTextSplitter` chunking, configurable embeddings, and ChromaDB persistent vector storage.
- **Document Management (FR-05)**: Search by filename, filter by processing status (`Uploaded`, `Processing`, `Processed`, `Failed`), reprocess failed files, and delete documents along with their vector records.
- **Grounded AI Q&A & Source Citations (FR-06, FR-07)**: LangChain-powered RAG with OpenAI-compatible LLMs (OpenAI, Ollama, Groq, LM Studio), strict anti-hallucination prompting, explicit insufficient-evidence refusal, and clickable page citations.
- **Conversational History & Document Filtering (FR-08, FR-09)**: Multi-turn conversations with follow-up query contextualization and per-query document filtering.
- **PDF Source Viewer & Quality Feedback (FR-10)**: Interactive rendered PDF page viewer with highlighted citation excerpts and user feedback capture (`Helpful`, `Not helpful`, `Incorrect answer`, `Incorrect source`, `Missing information`).

## Project Structure

```text
EnterpriseIQ/
├── backend/
│   ├── main.py                  # FastAPI app entrypoint & lifespan
│   ├── config.py                # Environment-based Pydantic settings
│   ├── database.py              # SQLAlchemy setup (PostgreSQL & SQLite)
│   ├── models.py                # ORM models (users, documents, conversations, messages, feedback)
│   ├── schemas.py               # Pydantic request/response schemas
│   ├── auth.py                  # bcrypt + JWT authentication dependencies
│   ├── routers/                 # REST API endpoints
│   └── services/                # PyMuPDF, embeddings, ChromaDB, ingestion, LangChain RAG
├── frontend/
│   ├── app.py                   # Streamlit multi-page application
│   ├── api_client.py            # Backend REST client
│   └── components/              # Auth, Dashboard, Documents, Chat, Source Viewer
├── scripts/
│   └── evaluate_rag.py          # Automated RAG & PRD test-case evaluation script
├── tests/                       # Pytest integration & security test suite
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── ARCHITECTURE.md
└── requirements.txt
```

## Quick Start (Local Development)

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and set your keys:

```powershell
Copy-Item .env.example .env
```

- **With OpenAI**: set `OPENAI_API_KEY=sk-...` and `LLM_MODEL=gpt-4o-mini`.
- **With Local Ollama**: set `OPENAI_BASE_URL=http://localhost:11434/v1`, `OPENAI_API_KEY=ollama`, `LLM_MODEL=llama3.1`.
- **Offline / No API Key Demo**: leave `OPENAI_API_KEY=` blank or set `LLM_PROVIDER=extractive` to use grounded extractive synthesis with local HuggingFace embeddings (`sentence-transformers/all-MiniLM-L6-v2`).

### 3. Start the Backend & Frontend

Terminal 1 (FastAPI Backend):

```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

Terminal 2 (Streamlit Frontend):

```powershell
.\.venv\Scripts\streamlit.exe run frontend/app.py --server.port 8501
```

Open `http://localhost:8501` in your browser.

## Running with Docker Compose (PostgreSQL + FastAPI + Streamlit)

```bash
cp .env.example .env
# Add OPENAI_API_KEY (or Ollama config) in .env
docker compose up --build
```

- Streamlit UI: `http://localhost:8501`
- FastAPI Backend & Swagger Docs: `http://localhost:8000/docs`

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/auth/register` | Register a new user |
| `POST` | `/api/auth/login` | Authenticate user and issue JWT |
| `GET` | `/api/auth/me` | Fetch current user profile |
| `GET` | `/api/dashboard` | Workspace metrics & recent items |
| `GET` | `/api/documents` | List/search/filter user documents |
| `POST` | `/api/documents/upload` | Upload one or more PDFs |
| `GET` | `/api/documents/{id}` | Get document metadata & status |
| `POST` | `/api/documents/{id}/process` | Trigger or retry PDF ingestion |
| `DELETE` | `/api/documents/{id}` | Delete document, file, and vectors |
| `GET` | `/api/documents/{id}/pages/{page_num}` | Render PDF page PNG with highlight |
| `GET` | `/api/documents/{id}/download` | Download original PDF |
| `POST` | `/api/chat` | Submit question & receive cited answer |
| `GET` | `/api/conversations` | List user conversations |
| `GET` | `/api/conversations/{id}` | Get conversation message history |
| `DELETE` | `/api/conversations/{id}` | Delete conversation |
| `POST` | `/api/feedback` | Submit answer quality feedback |

## Running Tests & Evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\evaluate_rag.py
```

