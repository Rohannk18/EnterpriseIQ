# EnterpriseIQ Architecture

## System Overview

EnterpriseIQ is a full-stack Retrieval-Augmented Generation (RAG) knowledge assistant designed to answer natural-language questions grounded in uploaded enterprise PDF documents while enforcing user-level workspace isolation and verifiable page-level citations.

```
+-----------------------+       REST / JWT        +------------------------+
|  Streamlit Frontend   | <---------------------> |    FastAPI Backend     |
|  - Login / Register   |                         |  - Auth (JWT + bcrypt) |
|  - Workspace Dashboard|                         |  - Document Ingestion  |
|  - Document Manager   |                         |  - RAG Query Pipeline  |
|  - AI Chat & History  |                         |  - PDF Page Renderer   |
|  - PDF Source Viewer  |                         |  - Feedback API        |
+-----------------------+                         +-----------+------------+
                                                              |
                          +-----------------------------------+-----------------------------------+
                          |                                   |                                   |
                          v                                   v                                   v
            +---------------------------+       +---------------------------+       +---------------------------+
            |   Relational Database     |       |     Vector Database       |       |    LLM & Embeddings       |
            |  PostgreSQL / SQLite      |       |         ChromaDB          |       |  - HuggingFace / OpenAI   |
            |  - users                  |       |  - Cosine similarity      |       |  - LangChain ChatOpenAI   |
            |  - documents              |       |  - Metadata filtering:    |       |    (OpenAI, Ollama, Groq) |
            |  - conversations          |       |    user_id, document_id,  |       |  - Grounded extractive    |
            |  - messages (+ citations) |       |    filename, page_number  |       |    fallback (offline)     |
            |  - feedback               |       +---------------------------+       +---------------------------+
            +---------------------------+
```

## Ingestion & Processing Pipeline

1. **Upload Validation (`backend/routers/documents.py`)**:
   - Enforces `.pdf` file extension, `%PDF-` header signature, non-empty readable structure via PyMuPDF, and configurable maximum file size (`MAX_UPLOAD_SIZE_MB=20`).
   - Computes a per-user SHA-256 `file_hash` to detect and skip duplicate uploads.
2. **Asynchronous Extraction & Chunking (`backend/services/pdf_processor.py`, `backend/services/ingestion.py`)**:
   - FastAPI `BackgroundTasks` runs ingestion without blocking user requests.
   - PyMuPDF (`fitz`) extracts text per page, normalizes control characters and whitespace, and detects scanned/image-only PDFs (`< 20` extractable characters -> `Failed` status with clear error message).
   - `RecursiveCharacterTextSplitter` segments text per page while preserving `document_id`, `user_id`, `filename`, `page_number`, `chunk_index`, and `chunk_id`.
3. **Vector Indexing (`backend/services/embeddings.py`, `backend/services/vector_store.py`)**:
   - Generates vector embeddings using HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`), OpenAI (`text-embedding-3-small`), or deterministic feature hashing (`hash`, for offline testing).
   - Stores chunks and metadata in ChromaDB using cosine similarity (`hnsw:space: cosine`).
   - Document deletion atomically removes relational metadata, disk file, and ChromaDB vector records.

## Question-Answering RAG Pipeline (`backend/services/rag_pipeline.py`)

1. **Conversational Contextualization**: Prior messages from the active `Conversation` are used to rewrite follow-up questions into standalone search queries without bypassing document retrieval.
2. **Scoped Semantic Retrieval**: Queries ChromaDB strictly filtered by `user_id` (and optional `document_ids` for FR-09 document filtering).
3. **Relevance & Insufficient-Evidence Gating**:
   - Chunks below `RELEVANCE_SCORE_THRESHOLD` are discarded.
   - If no relevant chunks exist—or if the LLM determines the retrieved excerpts do not answer the question—the system responds with:
     `"I couldn't find sufficient information to answer this question in your uploaded documents."`
     and returns an empty citations list (`sources = []`).
4. **Grounded Generation & Verifiable Citations**:
   - LangChain `ChatPromptTemplate` + `ChatOpenAI` generates answers strictly from retrieved passages with inline `[Filename, Page X]` references.
   - Structured `SourceCitation` objects are constructed directly from retrieved ChromaDB metadata (never fabricated by the LLM).
5. **Source Viewer (`GET /api/documents/{id}/pages/{page_num}`)**:
   - Renders the exact PDF page as PNG via PyMuPDF and highlights matching excerpt text on the page.

## Security Controls

- Passwords hashed with `bcrypt`.
- Stateless JWT bearer authentication (`HS256`) protecting all workspace, document, chat, conversation, and feedback routes.
- Strict owner authorization (`403 Forbidden`) on document metadata, downloads, page renders, document filters, conversations, and message feedback.
- API keys and secrets loaded from environment variables (`.env`), excluded from version control and logs.

