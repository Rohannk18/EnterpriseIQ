"""Tests covering PRD Section 14 RAG & Conversation Test Cases 1-5 plus CRUD."""

from fastapi.testclient import TestClient

from backend.services.rag_pipeline import INSUFFICIENT_EVIDENCE_MESSAGE
from backend.services.vector_store import VectorStoreService
from tests.conftest import build_pdf_bytes, register_and_get_headers


def _upload_doc(client: TestClient, headers: dict, filename: str, pages: list[str]) -> int:
    pdf_bytes = build_pdf_bytes(pages)
    resp = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[("files", (filename, pdf_bytes, "application/pdf"))],
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["uploaded"][0]["document"]["document_id"]


def test_rag_answer_exists_and_insufficient_evidence(client: TestClient) -> None:
    """PRD Test Cases 1 & 2: Grounded answer with page citations vs unsupported refusal."""
    headers, _ = register_and_get_headers(client)
    _upload_doc(
        client,
        headers,
        "HR_Policy.pdf",
        [
            "Company Overview and Onboarding Guidelines for new employees.",
            "Annual Leave Entitlement: Eligible full-time employees receive 18 days of annual leave per calendar year.",
        ],
    )

    # Test Case 1: Answer exists on Page 2
    resp1 = client.post(
        "/api/chat",
        headers=headers,
        json={"question": "What is the annual leave entitlement?"},
    )
    assert resp1.status_code == 200, resp1.text
    data1 = resp1.json()
    assert data1["insufficient_evidence"] is False
    assert "18 days" in data1["answer"]
    assert len(data1["sources"]) >= 1
    assert data1["sources"][0]["filename"] == "HR_Policy.pdf"
    assert data1["sources"][0]["page_number"] == 2

    # Test Case 2: Answer does not exist in documents
    resp2 = client.post(
        "/api/chat",
        headers=headers,
        json={"question": "What is the company's employee stock ownership policy?"},
    )
    assert resp2.status_code == 200, resp2.text
    data2 = resp2.json()
    assert data2["insufficient_evidence"] is True
    assert data2["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
    assert data2["sources"] == []


def test_rag_uses_exact_keyword_match_when_semantic_search_misses(
    client: TestClient,
    monkeypatch,
) -> None:
    headers, _ = register_and_get_headers(client)
    _upload_doc(
        client,
        headers,
        "Offer_Letter.pdf",
        ["Compensation Summary: The cost to company (CTC) is 24 lakh per annum."],
    )

    def no_semantic_matches(self, query_embedding, user_id, top_k=5, document_ids=None):
        return []

    monkeypatch.setattr(VectorStoreService, "query_chunks", no_semantic_matches)

    response = client.post(
        "/api/chat",
        headers=headers,
        json={"question": "What is the CTC?"},
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["insufficient_evidence"] is False
    assert "24 lakh" in data["answer"]
    assert data["sources"][0]["filename"] == "Offer_Letter.pdf"
    assert data["sources"][0]["page_number"] == 1


def test_multiple_documents_comparison_and_filtering(client: TestClient) -> None:
    """PRD Test Cases 3 & 5: Multi-document retrieval and document-level filtering."""
    headers, _ = register_and_get_headers(client)

    doc_a = _upload_doc(
        client,
        headers,
        "Vendor_Agreement_Alpha.pdf",
        ["Vendor Agreement Alpha Payment Terms: Invoices are payable Net 30 days from receipt."],
    )
    doc_b = _upload_doc(
        client,
        headers,
        "Vendor_Agreement_Beta.pdf",
        ["Vendor Agreement Beta Payment Terms: Invoices are payable Net 60 days with a 2 percent early discount."],
    )
    _upload_doc(
        client,
        headers,
        "HR_Leave_Guide.pdf",
        ["Annual Leave Policy: Employees receive 20 days of annual leave."],
    )

    # Test Case 3: Compare payment terms across both uploaded agreements
    compare_resp = client.post(
        "/api/chat",
        headers=headers,
        json={
            "question": "Compare the payment terms in the two vendor agreements.",
            "document_ids": [doc_a, doc_b],
        },
    )
    assert compare_resp.status_code == 200
    compare_data = compare_resp.json()
    assert compare_data["insufficient_evidence"] is False
    cited_files = {s["filename"] for s in compare_data["sources"]}
    assert "Vendor_Agreement_Alpha.pdf" in cited_files
    assert "Vendor_Agreement_Beta.pdf" in cited_files

    # Test Case 5: Document filtering limits retrieval strictly to selected document
    filter_resp = client.post(
        "/api/chat",
        headers=headers,
        json={
            "question": "What are the payment terms?",
            "document_ids": [doc_a],
        },
    )
    assert filter_resp.status_code == 200
    filter_data = filter_resp.json()
    assert filter_data["insufficient_evidence"] is False
    assert all(s["document_id"] == doc_a for s in filter_data["sources"])


def test_followup_question_and_conversation_history_crud(client: TestClient) -> None:
    """PRD Test Case 4 & FR-08: Follow-up question retains context and history persists."""
    headers, _ = register_and_get_headers(client)
    _upload_doc(
        client,
        headers,
        "Operations_SOP.pdf",
        [
            "Purchase Order Approval Process: Department managers submit purchase order requests in ERP. "
            "The Chief Financial Officer is responsible for final approval of all purchase orders above 10000 dollars."
        ],
    )

    # First turn
    turn1 = client.post(
        "/api/chat",
        headers=headers,
        json={"question": "What is the purchase order approval process?"},
    )
    assert turn1.status_code == 200
    conv_id = turn1.json()["conversation_id"]
    assert turn1.json()["insufficient_evidence"] is False

    # Follow-up turn referencing previous topic
    turn2 = client.post(
        "/api/chat",
        headers=headers,
        json={
            "question": "Who is responsible for the final approval?",
            "conversation_id": conv_id,
        },
    )
    assert turn2.status_code == 200
    turn2_data = turn2.json()
    assert turn2_data["conversation_id"] == conv_id
    assert turn2_data["insufficient_evidence"] is False
    assert "Chief Financial Officer" in turn2_data["answer"]

    # List & inspect conversation history
    list_resp = client.get("/api/conversations", headers=headers)
    assert list_resp.status_code == 200
    convs = list_resp.json()
    assert len(convs) == 1
    assert convs[0]["message_count"] == 4

    detail_resp = client.get(f"/api/conversations/{conv_id}", headers=headers)
    assert detail_resp.status_code == 200
    assert len(detail_resp.json()["messages"]) == 4

    # Delete conversation
    del_resp = client.delete(f"/api/conversations/{conv_id}", headers=headers)
    assert del_resp.status_code == 200
    assert client.get(f"/api/conversations/{conv_id}", headers=headers).status_code == 404

