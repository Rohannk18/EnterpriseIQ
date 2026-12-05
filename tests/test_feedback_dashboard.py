"""Tests for Feedback System (FR-10) and Dashboard Statistics (FR-02)."""

from fastapi.testclient import TestClient

from tests.conftest import build_pdf_bytes, register_and_get_headers


def test_feedback_and_dashboard_stats(client: TestClient) -> None:
    headers, _ = register_and_get_headers(client)
    other_headers, _ = register_and_get_headers(client, name="Other", email="other@test.com")

    pdf_bytes = build_pdf_bytes(
        ["Work From Home Policy: Employees may work remotely up to 2 days per week."]
    )
    client.post(
        "/api/documents/upload",
        headers=headers,
        files=[("files", ("WFH_Policy.pdf", pdf_bytes, "application/pdf"))],
    )

    chat_resp = client.post(
        "/api/chat",
        headers=headers,
        json={"question": "What is the work from home policy?"},
    )
    assert chat_resp.status_code == 200
    assistant_msg_id = chat_resp.json()["assistant_message_id"]
    user_msg_id = chat_resp.json()["user_message_id"]

    # Submit valid feedback
    fb_resp = client.post(
        "/api/feedback",
        headers=headers,
        json={
            "message_id": assistant_msg_id,
            "feedback_type": "Helpful",
            "feedback_comment": "Clear citation and accurate summary.",
        },
    )
    assert fb_resp.status_code == 201
    assert fb_resp.json()["feedback_type"] == "Helpful"

    # Cannot submit feedback on user prompt message
    bad_role_fb = client.post(
        "/api/feedback",
        headers=headers,
        json={"message_id": user_msg_id, "feedback_type": "Not helpful"},
    )
    assert bad_role_fb.status_code == 400

    # Other user cannot rate first user's message
    forbidden_fb = client.post(
        "/api/feedback",
        headers=other_headers,
        json={"message_id": assistant_msg_id, "feedback_type": "Incorrect answer"},
    )
    assert forbidden_fb.status_code == 403

    # Verify Dashboard metrics
    dash_resp = client.get("/api/dashboard", headers=headers)
    assert dash_resp.status_code == 200
    dash = dash_resp.json()
    assert dash["total_documents"] == 1
    assert dash["processed_documents"] == 1
    assert dash["failed_documents"] == 0
    assert dash["total_conversations"] == 1
    assert len(dash["recent_documents"]) == 1
    assert len(dash["recent_conversations"]) == 1

