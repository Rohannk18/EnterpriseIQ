"""HTTP client for communicating with the EnterpriseIQ FastAPI backend."""

import os
from typing import Any

import requests

DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")


class APIClientError(Exception):
    """Raised when a backend API call fails or returns an error status."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class EnterpriseIQClient:
    """Thin REST client wrapping EnterpriseIQ FastAPI endpoints."""

    def __init__(self, base_url: str = DEFAULT_BACKEND_URL, token: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _request(self, method: str, path: str, timeout: int = 30, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        headers = {**self._headers(), **kwargs.pop("headers", {})}
        try:
            resp = requests.request(method, url, headers=headers, timeout=timeout, **kwargs)
        except requests.RequestException as exc:
            raise APIClientError(f"Unable to reach backend API at {self.base_url}: {exc}") from exc

        if resp.status_code >= 400:
            detail = f"Request failed with status {resp.status_code}"
            try:
                body = resp.json()
                if isinstance(body, dict) and "detail" in body:
                    detail = str(body["detail"])
            except ValueError:
                if resp.text:
                    detail = resp.text[:300]
            raise APIClientError(detail, status_code=resp.status_code)

        if resp.headers.get("content-type", "").startswith("application/json"):
            return resp.json()
        return resp.content

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/api/health", timeout=5)

    def register(self, name: str, email: str, password: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/auth/register",
            json={"name": name, "email": email, "password": password},
        )

    def login(self, email: str, password: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/auth/login",
            json={"email": email, "password": password},
        )

    def get_dashboard(self) -> dict[str, Any]:
        return self._request("GET", "/api/dashboard")

    def list_documents(self, search: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, str] = {}
        if search:
            params["search"] = search
        if status and status != "All":
            params["status"] = status
        return self._request("GET", "/api/documents", params=params)

    def upload_documents(self, files: list[tuple[str, bytes]]) -> dict[str, Any]:
        multipart = [("files", (name, data, "application/pdf")) for name, data in files]
        return self._request("POST", "/api/documents/upload", files=multipart, timeout=120)

    def get_document(self, document_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/documents/{document_id}")

    def process_document(self, document_id: int, force: bool = False) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/documents/{document_id}/process",
            params={"force": str(force).lower()},
        )

    def delete_document(self, document_id: int) -> dict[str, Any]:
        return self._request("DELETE", f"/api/documents/{document_id}")

    def get_document_page_png(
        self, document_id: int, page_num: int, highlight: str | None = None
    ) -> bytes:
        params = {"highlight": highlight} if highlight else {}
        return self._request(
            "GET",
            f"/api/documents/{document_id}/pages/{page_num}",
            params=params,
            timeout=30,
        )

    def download_document_bytes(self, document_id: int) -> bytes:
        return self._request("GET", f"/api/documents/{document_id}/download", timeout=60)

    def chat(
        self,
        question: str,
        conversation_id: int | None = None,
        document_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"question": question}
        if conversation_id is not None:
            payload["conversation_id"] = conversation_id
        if document_ids:
            payload["document_ids"] = document_ids
        return self._request("POST", "/api/chat", json=payload, timeout=90)

    def list_conversations(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/conversations")

    def get_conversation(self, conversation_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/conversations/{conversation_id}")

    def delete_conversation(self, conversation_id: int) -> dict[str, Any]:
        return self._request("DELETE", f"/api/conversations/{conversation_id}")

    def submit_feedback(
        self,
        message_id: int,
        feedback_type: str,
        feedback_comment: str | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/feedback",
            json={
                "message_id": message_id,
                "feedback_type": feedback_type,
                "feedback_comment": feedback_comment,
            },
        )

