"""Tests for PDF upload, validation, scanned/corrupted PDF handling, deletion, and access control."""

from fastapi.testclient import TestClient

from backend.services.vector_store import get_vector_store
from tests.conftest import (
    build_pdf_bytes,
    build_scanned_image_pdf_bytes,
    register_and_get_headers,
)


def test_upload_process_list_search_and_delete(client: TestClient) -> None:
    headers, user = register_and_get_headers(client)
    pdf_bytes = build_pdf_bytes(
        [
            "Employee Handbook Page 1.\nEligible employees receive 18 days of annual leave per calendar year.",
            "Employee Handbook Page 2.\nUnused annual leave up to 5 days may be carried forward.",
        ]
    )

    upload_resp = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[("files", ("Employee_Handbook.pdf", pdf_bytes, "application/pdf"))],
    )
    assert upload_resp.status_code == 201, upload_resp.text
    upload_data = upload_resp.json()
    assert len(upload_data["uploaded"]) == 1
    doc = upload_data["uploaded"][0]["document"]
    assert upload_data["uploaded"][0]["duplicate"] is False

    # Confirm background processing finished and metadata updated
    detail_resp = client.get(f"/api/documents/{doc['document_id']}", headers=headers)
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["processing_status"] == "Processed"
    assert detail["total_pages"] == 2
    assert detail["chunk_count"] >= 2

    # Verify vectors exist in ChromaDB
    vs = get_vector_store()
    assert vs.count_document_vectors(user["user_id"], doc["document_id"]) >= 2

    # Duplicate upload should be detected and skipped
    dup_resp = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[("files", ("Employee_Handbook.pdf", pdf_bytes, "application/pdf"))],
    )
    assert dup_resp.status_code == 201
    assert dup_resp.json()["uploaded"][0]["duplicate"] is True

    # Search by filename
    search_resp = client.get("/api/documents?search=Handbook", headers=headers)
    assert search_resp.status_code == 200
    assert len(search_resp.json()) == 1

    # Render page PNG for Source Viewer
    page_resp = client.get(
        f"/api/documents/{doc['document_id']}/pages/1?highlight=annual%20leave",
        headers=headers,
    )
    assert page_resp.status_code == 200
    assert page_resp.headers["content-type"] == "image/png"
    assert page_resp.content.startswith(b"\x89PNG")

    # Delete document must also remove vector records
    del_resp = client.delete(f"/api/documents/{doc['document_id']}", headers=headers)
    assert del_resp.status_code == 200
    assert vs.count_document_vectors(user["user_id"], doc["document_id"]) == 0
    assert client.get(f"/api/documents/{doc['document_id']}", headers=headers).status_code == 404


def test_corrupted_invalid_and_scanned_pdfs(client: TestClient) -> None:
    headers, _ = register_and_get_headers(client)

    # Non-PDF extension rejected
    txt_resp = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[("files", ("notes.txt", b"just plain text", "text/plain"))],
    )
    assert txt_resp.status_code == 400

    # Corrupted PDF bytes rejected cleanly without crashing
    bad_pdf_resp = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[("files", ("corrupted.pdf", b"%PDF-1.4 broken binary garbage", "application/pdf"))],
    )
    assert bad_pdf_resp.status_code == 400

    # Scanned/image-only PDF uploads and transitions cleanly to Failed with helpful message
    scanned_bytes = build_scanned_image_pdf_bytes()
    scan_resp = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[("files", ("scanned_contract.pdf", scanned_bytes, "application/pdf"))],
    )
    assert scan_resp.status_code == 201
    doc_id = scan_resp.json()["uploaded"][0]["document"]["document_id"]

    status_resp = client.get(f"/api/documents/{doc_id}", headers=headers)
    assert status_resp.status_code == 200
    assert status_resp.json()["processing_status"] == "Failed"
    assert "scanned" in status_resp.json()["error_message"].lower()


def test_cross_user_unauthorized_document_access(client: TestClient) -> None:
    """PRD Test Case 6: User B cannot access, query, or delete User A's document."""
    headers_a, _ = register_and_get_headers(client, name="User A", email="usera@test.com")
    headers_b, _ = register_and_get_headers(client, name="User B", email="userb@test.com")

    pdf_bytes = build_pdf_bytes(["Confidential Salary Policy: Executive bonuses are 20%."])
    upload_resp = client.post(
        "/api/documents/upload",
        headers=headers_a,
        files=[("files", ("Confidential.pdf", pdf_bytes, "application/pdf"))],
    )
    doc_id = upload_resp.json()["uploaded"][0]["document"]["document_id"]

    assert client.get(f"/api/documents/{doc_id}", headers=headers_b).status_code == 403
    assert client.get(f"/api/documents/{doc_id}/download", headers=headers_b).status_code == 403
    assert client.get(f"/api/documents/{doc_id}/pages/1", headers=headers_b).status_code == 403
    assert client.delete(f"/api/documents/{doc_id}", headers=headers_b).status_code == 403

    # User B cannot filter chat against User A's document
    chat_resp = client.post(
        "/api/chat",
        headers=headers_b,
        json={"question": "What is the bonus?", "document_ids": [doc_id]},
    )
    assert chat_resp.status_code == 403

