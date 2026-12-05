# EnterpriseIQ — Testing and Evaluation Report

## 1. Automated Integration & Security Test Suite (`pytest`)

Executed via:
```powershell
.\.venv\Scripts\python.exe -m pytest
```

**Observed Result:** `10 passed` (exit code `0`, `8.31s`).

| Test Case | PRD Reference | Verified Behavior | Status |
|---|---|---|---|
| `test_register_login_and_me` | FR-01 | User registration, duplicate email rejection (`409`), password verification, JWT issuance, `/api/auth/me` | Passed |
| `test_login_invalid_credentials_and_unauthenticated_access` | FR-01, NFR 7.2 | Invalid password returns `401`; unauthenticated `/api/documents` and `/api/chat` return `401` | Passed |
| `test_upload_process_list_search_and_delete` | FR-03, FR-04, FR-05, FR-07 | Multi-page PDF upload, PyMuPDF extraction, ChromaDB indexing, SHA-256 duplicate detection, filename search, PNG page rendering with highlights, vector cleanup on deletion | Passed |
| `test_corrupted_invalid_and_scanned_pdfs` | FR-03, Test Case 7 | Non-PDF and corrupted PDF bytes rejected with `400`; image-only scanned PDF transitions cleanly to `Failed` with descriptive error message | Passed |
| `test_cross_user_unauthorized_document_access` | NFR 7.2, Test Case 6 | Cross-user document read, download, page render, delete, and chat document filtering denied with `403 Forbidden` | Passed |
| `test_rag_answer_exists_and_insufficient_evidence` | FR-06, FR-07, Test Cases 1 & 2 | Answers supported questions with exact filename and page citation; refuses unsupported questions with `"I couldn't find sufficient information to answer this question in your uploaded documents."` and `sources=[]` | Passed |
| `test_multiple_documents_comparison_and_filtering` | FR-09, Test Cases 3 & 5 | Retrieves and cites both agreements for comparison; restricts retrieval strictly to selected `document_ids` when filtered | Passed |
| `test_followup_question_and_conversation_history_crud` | FR-08, Test Case 4 | Follow-up question preserves topic context while retrieving supporting document evidence; conversation listing, detail inspection, and deletion verified | Passed |
| `test_feedback_and_dashboard_stats` | FR-02, FR-10 | Feedback submission on assistant messages, ownership enforcement (`403`), role validation (`400`), and workspace dashboard counts | Passed |
| `test_langchain_llm_path_grounded_and_refusal` | FR-06, NFR 7.2, 7.3 | Verified mocked LangChain `ChatOpenAI` grounded answer + citation path, LLM refusal handling, and `502` error handling without leaking API keys | Passed |

## 2. RAG Evaluation Suite (`scripts/evaluate_rag.py`)

Executed via:
```powershell
.\.venv\Scripts\python.exe scripts\evaluate_rag.py
```

**Configuration:** `EMBEDDING_PROVIDER=hash`, `LLM_PROVIDER=extractive`, `RELEVANCE_SCORE_THRESHOLD=0.10` (offline deterministic evaluation mode without external LLM API calls).

**Observed Result:** `6/6 passed` | **Average Latency:** `29.2 ms`.

| Case | Question | Latency | Answer Match | Citation Match | Refusal Match | Status |
|---|---|---|---|---|---|---|
| HR Leave Entitlement | How many days of annual leave do eligible employees receive? | 43.8 ms | True | True | True | PASS |
| HR Carry Forward & WFH | What is the work-from-home policy? | 31.9 ms | True | True | True | PASS |
| IT Server Connection Error | What steps are mentioned for resolving a server connection error? | 25.9 ms | True | True | True | PASS |
| IT Installation Requirements | What are the installation requirements? | 25.1 ms | True | True | True | PASS |
| Contract Termination Conditions | What are the contract termination conditions? | 23.4 ms | True | True | True | PASS |
| Unsupported Topic Refusal | What is the company's employee stock ownership policy? | 25.4 ms | True | True | True | PASS |

## 3. Notes on Live LLM & Embedding Modes

- The evaluation run above verifies the end-to-end FastAPI, SQLite, PyMuPDF, ChromaDB, citation, filtering, and refusal pipeline deterministically offline.
- When deployed with `EMBEDDING_PROVIDER=huggingface` (`sentence-transformers/all-MiniLM-L6-v2`) or `openai` and `LLM_PROVIDER=openai_compatible` with a valid `OPENAI_API_KEY` (or local Ollama server), semantic paraphrasing and generative synthesis are handled by LangChain `ChatOpenAI`.

