"""EnterpriseIQ FastAPI application entrypoint."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import get_settings
from backend.database import init_db
from backend.routers import auth, chat, dashboard, documents, feedback


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize relational database tables and storage directories on startup."""
    settings = get_settings()
    _ = settings.upload_path
    _ = settings.chroma_path
    init_db()
    yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title=settings.APP_NAME,
        description="AI-Powered Enterprise Knowledge Assistant using Retrieval-Augmented Generation (RAG).",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(auth.router)
    application.include_router(dashboard.router)
    application.include_router(documents.router)
    application.include_router(chat.router)
    application.include_router(feedback.router)

    @application.get("/api/health", tags=["System"])
    def health_check() -> dict[str, str]:
        return {"status": "ok", "app": settings.APP_NAME}

    return application


app = create_app()

