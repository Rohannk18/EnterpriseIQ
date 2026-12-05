"""Automated RAG & System Evaluation Script for EnterpriseIQ.

Evaluates the full ingestion, retrieval, citation, document filtering, and
insufficient-evidence handling pipeline across representative enterprise documents.
"""

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main() -> int:
    with tempfile.TemporaryDirectory(
        prefix="enterpriseiq_eval_", ignore_cleanup_errors=True
    ) as tmp_dir:
        tmp_path = Path(tmp_dir)
        db_path = tmp_path / "eval.db"
        upload_dir = tmp_path / "uploads"
        chroma_dir = tmp_path / "chroma"
        upload_dir.mkdir(parents=True, exist_ok=True)
        chroma_dir.mkdir(parents=True, exist_ok=True)

        os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
        os.environ["UPLOAD_DIR"] = str(upload_dir)
        os.environ["CHROMA_PERSIST_DIR"] = str(chroma_dir)
        os.environ["EMBEDDING_PROVIDER"] = os.getenv("EVAL_EMBEDDING_PROVIDER", "hash")
        os.environ["LLM_PROVIDER"] = os.getenv("EVAL_LLM_PROVIDER", "extractive")
        os.environ["RELEVANCE_SCORE_THRESHOLD"] = "0.10"
        os.environ["SECRET_KEY"] = "eval-secret-key-at-least-32-characters-long"

        from fastapi.testclient import TestClient
        from sqlalchemy.orm import sessionmaker

        from backend.config import get_settings
        from backend.database import Base, create_db_engine, get_db
        from backend.main import app
        from backend.routers import documents as documents_router
        from backend.services.embeddings import reset_embedding_provider_cache
        from backend.services.vector_store import reset_vector_store_cache
        from tests.conftest import build_pdf_bytes

        get_settings.cache_clear()
        reset_embedding_provider_cache()
        reset_vector_store_cache()

        engine = create_db_engine(os.environ["DATABASE_URL"])
        EvalSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        import backend.models  # noqa: F401
        Base.metadata.create_all(bind=engine)

        def override_get_db():
            db = EvalSessionLocal()
            try:
                yield db
            finally:
                db.close()

        documents_router.SessionLocal = EvalSessionLocal
        app.dependency_overrides[get_db] = override_get_db

        with TestClient(app) as client:
            reg = client.post(
                "/api/auth/register",
                json={
                    "name": "Evaluator",
                    "email": "eval@enterpriseiq.com",
                    "password": "EvalPassword123!",
                },
            )
            assert reg.status_code == 201
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

            corpus = {
                "HR_Handbook.pdf": [
                    "Employee Benefits & Leave Policy.\nEligible employees receive 18 days of annual leave per calendar year.",
                    "Carry-Forward & Remote Work.\nEmployees may carry forward up to 5 unused annual leave days. Work-from-home is permitted up to 2 days per week with manager approval.",
                ],
                "IT_Troubleshooting_Guide.pdf": [
                    "Server Connection Error Resolution.\nStep 1: Verify VPN status. Step 2: Check firewall rules on port 5432. Step 3: Restart the database proxy service.",
                    "Installation Requirements.\nThe application requires Python 3.11 or higher, 4 GB RAM, and PostgreSQL 16.",
                ],
                "Operations_SOP.pdf": [
                    "Purchase Order Generation Procedure.\nRequesters create a requisition in ERP, attach vendor quotes, and submit for manager review.",
                    "Final Purchase Order Approval.\nThe Chief Financial Officer provides final approval for purchase orders exceeding 10000 dollars.",
                ],
                "Vendor_Contract_A.pdf": [
                    "Termination and Payment Terms.\nEither party may terminate with 30 days written notice. Payment terms are Net 30 days from invoice receipt.",
                ],
                "Vendor_Contract_B.pdf": [
                    "Commercial Agreement Payment Terms.\nInvoices are payable Net 60 days with a 2 percent early settlement discount.",
                ],
            }

            doc_ids: dict[str, int] = {}
            for filename, pages in corpus.items():
                pdf_bytes = build_pdf_bytes(pages)
                up = client.post(
                    "/api/documents/upload",
                    headers=headers,
                    files=[("files", (filename, pdf_bytes, "application/pdf"))],
                )
                assert up.status_code == 201
                doc_ids[filename] = up.json()["uploaded"][0]["document"]["document_id"]

            eval_cases = [
                {
                    "name": "HR Leave Entitlement",
                    "question": "How many days of annual leave do eligible employees receive?",
                    "expected_file": "HR_Handbook.pdf",
                    "expected_page": 1,
                    "expected_substring": "18 days",
                    "should_refuse": False,
                    "doc_filter": None,
                },
                {
                    "name": "HR Carry Forward & WFH",
                    "question": "What is the work-from-home policy?",
                    "expected_file": "HR_Handbook.pdf",
                    "expected_page": 2,
                    "expected_substring": "2 days per week",
                    "should_refuse": False,
                    "doc_filter": [doc_ids["HR_Handbook.pdf"]],
                },
                {
                    "name": "IT Server Connection Error",
                    "question": "What steps are mentioned for resolving a server connection error?",
                    "expected_file": "IT_Troubleshooting_Guide.pdf",
                    "expected_page": 1,
                    "expected_substring": "firewall",
                    "should_refuse": False,
                    "doc_filter": None,
                },
                {
                    "name": "IT Installation Requirements",
                    "question": "What are the installation requirements?",
                    "expected_file": "IT_Troubleshooting_Guide.pdf",
                    "expected_page": 2,
                    "expected_substring": "Python 3.11",
                    "should_refuse": False,
                    "doc_filter": None,
                },
                {
                    "name": "Contract Termination Conditions",
                    "question": "What are the contract termination conditions?",
                    "expected_file": "Vendor_Contract_A.pdf",
                    "expected_page": 1,
                    "expected_substring": "30 days written notice",
                    "should_refuse": False,
                    "doc_filter": None,
                },
                {
                    "name": "Unsupported Topic Refusal",
                    "question": "What is the company's employee stock ownership policy?",
                    "expected_file": None,
                    "expected_page": None,
                    "expected_substring": "couldn't find sufficient information",
                    "should_refuse": True,
                    "doc_filter": None,
                },
            ]

            passed = 0
            latencies_ms: list[float] = []
            print(f"Running {len(eval_cases)} evaluation cases...\n")

            for case in eval_cases:
                t0 = time.perf_counter()
                payload = {"question": case["question"]}
                if case["doc_filter"]:
                    payload["document_ids"] = case["doc_filter"]
                resp = client.post("/api/chat", headers=headers, json=payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)

                data = resp.json()
                answer_ok = case["expected_substring"].lower() in data["answer"].lower()
                refusal_ok = data["insufficient_evidence"] == case["should_refuse"]

                if case["should_refuse"]:
                    citation_ok = len(data["sources"]) == 0
                else:
                    citation_ok = any(
                        s["filename"] == case["expected_file"]
                        and s["page_number"] == case["expected_page"]
                        for s in data["sources"]
                    )

                ok = resp.status_code == 200 and answer_ok and refusal_ok and citation_ok
                if ok:
                    passed += 1
                status_label = "PASS" if ok else "FAIL"
                print(
                    f"[{status_label}] {case['name']} | {elapsed_ms:.1f} ms | "
                    f"answer_ok={answer_ok} | citation_ok={citation_ok} | refusal_ok={refusal_ok}"
                )

            avg_ms = sum(latencies_ms) / len(latencies_ms)
            print(f"\nSummary: {passed}/{len(eval_cases)} passed | Avg latency: {avg_ms:.1f} ms")
            engine.dispose()
            return 0 if passed == len(eval_cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())

