"""Tests for user registration, login, and protected route authorization (FR-01)."""

from fastapi.testclient import TestClient


def test_register_login_and_me(client: TestClient) -> None:
    reg_resp = client.post(
        "/api/auth/register",
        json={
            "name": "John Doe",
            "email": "john@company.com",
            "password": "Password123!",
        },
    )
    assert reg_resp.status_code == 201
    reg_data = reg_resp.json()
    assert reg_data["access_token"]
    assert reg_data["user"]["email"] == "john@company.com"

    # Duplicate email should fail with 409
    dup_resp = client.post(
        "/api/auth/register",
        json={
            "name": "John Duplicate",
            "email": "john@company.com",
            "password": "Password123!",
        },
    )
    assert dup_resp.status_code == 409

    # Login with valid credentials
    login_resp = client.post(
        "/api/auth/login",
        json={"email": "john@company.com", "password": "Password123!"},
    )
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]

    # Protected /me endpoint
    me_resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_resp.status_code == 200
    assert me_resp.json()["name"] == "John Doe"


def test_login_invalid_credentials_and_unauthenticated_access(client: TestClient) -> None:
    client.post(
        "/api/auth/register",
        json={"name": "Jane", "email": "jane@company.com", "password": "Password123!"},
    )

    bad_login = client.post(
        "/api/auth/login",
        json={"email": "jane@company.com", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    unauth_docs = client.get("/api/documents")
    assert unauth_docs.status_code == 401

    unauth_chat = client.post("/api/chat", json={"question": "Hello"})
    assert unauth_chat.status_code == 401

