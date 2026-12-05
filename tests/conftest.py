"""Pytest fixtures for isolated database, vector store, FastAPI TestClient, and sample PDFs."""

import io
import textwrap
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlalchemy.orm import sessionmaker

from backend.config import get_settings
from backend.database import Base, create_db_engine, get_db
from backend.main import app
from backend.routers import documents as documents_router
from backend.services.embeddings import reset_embedding_provider_cache
from backend.services.vector_store import reset_vector_store_cache


def build_pdf_bytes(pages: list[str]) -> bytes:
    """Create a valid multi-page text PDF in memory using ReportLab with line wrapping."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    for page_text in pages:
        text_obj = pdf.beginText(50, 750)
        text_obj.setFont("Helvetica", 11)
        for raw_line in page_text.splitlines():
            wrapped = textwrap.wrap(raw_line, width=82) or [""]
            for line in wrapped:
                text_obj.textLine(line)
        pdf.drawText(text_obj)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def build_scanned_image_pdf_bytes() -> bytes:
    """Create a valid PDF containing only an image and zero extractable text."""
    buffer = io.BytesIO()
    img = Image.new("RGB", (200, 100), color=(240, 240, 240))
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    img_buf.seek(0)

    from reportlab.lib.utils import ImageReader

    pdf = canvas.Canvas(buffer, pagesize=letter)
    pdf.drawImage(ImageReader(img_buf), 100, 600, width=200, height=100)
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


@pytest.fixture()
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Generator[Path, None, None]:
    """Configure isolated SQLite DB, upload dir, ChromaDB dir, and deterministic test providers."""
    db_path = tmp_path / "test_enterpriseiq.db"
    upload_dir = tmp_path / "uploads"
    chroma_dir = tmp_path / "chroma"
    upload_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(chroma_dir))
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("RELEVANCE_SCORE_THRESHOLD", "0.10")
    monkeypatch.setenv("SECRET_KEY", "test-secret-key-at-least-32-characters-long")

    get_settings.cache_clear()
    reset_embedding_provider_cache()
    reset_vector_store_cache()

    test_engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    import backend.main as main_module
    import backend.models  # noqa: F401
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(main_module, "init_db", lambda target_engine=None: None)
    monkeypatch.setattr(documents_router, "SessionLocal", TestSessionLocal)
    app.dependency_overrides[get_db] = override_get_db

    yield tmp_path

    app.dependency_overrides.clear()
    test_engine.dispose()
    get_settings.cache_clear()
    reset_embedding_provider_cache()
    reset_vector_store_cache()


@pytest.fixture()
def client(isolated_env: Path) -> Generator[TestClient, None, None]:
    """Return a FastAPI TestClient wired to the isolated test environment."""
    with TestClient(app) as test_client:
        yield test_client


def register_and_get_headers(
    client: TestClient,
    name: str = "Alice Employee",
    email: str = "alice@enterpriseiq.com",
    password: str = "SecurePass123!",
) -> tuple[dict[str, str], dict]:
    """Helper to register a user and return Authorization headers + user payload."""
    resp = client.post(
        "/api/auth/register",
        json={"name": name, "email": email, "password": password},
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    headers = {"Authorization": f"Bearer {data['access_token']}"}
    return headers, data["user"]

