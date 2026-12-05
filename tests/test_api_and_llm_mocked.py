"""Tests for the LangChain OpenAI-compatible LLM generation path and error handling."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from backend.config import get_settings
from backend.services import rag_pipeline
from backend.services.rag_pipeline import INSUFFICIENT_EVIDENCE_MESSAGE
from tests.conftest import build_pdf_bytes, register_and_get_headers


def test_langchain_llm_path_grounded_and_refusal(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers, _ = register_and_get_headers(client)
    pdf_bytes = build_pdf_bytes(
        ["IT Security Policy: Multi-factor authentication is mandatory for all VPN logins."]
    )
    up = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[("files", ("IT_Security.pdf", pdf_bytes, "application/pdf"))],
    )
    assert up.status_code == 201

    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-do-not-leak")
    get_settings.cache_clear()

    # 1. Mock LLM returning grounded answer
    fake_llm = RunnableLambda(
        lambda _inp: SimpleNamespace(
            content="Multi-factor authentication is mandatory for all VPN logins [IT_Security.pdf, Page 1]."
        )
    )
    monkeypatch.setattr(rag_pipeline, "_build_langchain_llm", lambda: fake_llm)

    resp = client.post(
        "/api/chat",
        headers=headers,
        json={"question": "Is MFA required for VPN?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["insufficient_evidence"] is False
    assert "Multi-factor authentication" in data["answer"]
    assert len(data["sources"]) >= 1
    assert data["sources"][0]["filename"] == "IT_Security.pdf"

    # 2. Mock LLM returning refusal when context does not support the question
    refusal_llm = RunnableLambda(lambda _inp: SimpleNamespace(content=INSUFFICIENT_EVIDENCE_MESSAGE))
    monkeypatch.setattr(rag_pipeline, "_build_langchain_llm", lambda: refusal_llm)

    resp_refusal = client.post(
        "/api/chat",
        headers=headers,
        json={"question": "What is the office cafeteria menu?"},
    )
    assert resp_refusal.status_code == 200
    refusal_data = resp_refusal.json()
    assert refusal_data["insufficient_evidence"] is True
    assert refusal_data["sources"] == []

    # 3. Mock LLM raising an error (simulating API timeout) without leaking secret key
    def _failing_llm(_inp):
        raise TimeoutError("Upstream API timed out")

    monkeypatch.setattr(rag_pipeline, "_build_langchain_llm", lambda: RunnableLambda(_failing_llm))

    resp_err = client.post(
        "/api/chat",
        headers=headers,
        json={"question": "Is MFA required for VPN?"},
    )
    assert resp_err.status_code == 502
    assert "sk-test-secret-do-not-leak" not in resp_err.text

