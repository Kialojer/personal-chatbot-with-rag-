import json
from hmac import compare_digest
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader

from app.config import Settings
from app.graph import build_graph, invoke_chat_graph
from app.providers import OpenAIProvider, ProviderError
from app.rag import MAX_BYTES, DocumentError, RAGService
from app.schemas import ChatRequest, ChatResponse, DocumentInfo, StatusResponse
from app.telemetry import resolve_otlp_config, setup_telemetry

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_FILE = BASE_DIR / "static" / "index.html"
LATEST_EVAL_FILE = BASE_DIR / "eval" / "results" / "latest.json"


def create_app(service: RAGService | None = None) -> FastAPI:
    if service is None:
        settings = Settings()
        service = RAGService(settings, OpenAIProvider(settings))
    graph = build_graph(service)
    app = FastAPI(title="Personal PDF Chatbot", version="0.2.0")
    setup_telemetry(app, service.settings)

    def require_key(key: Annotated[str | None, Depends(api_key_header)]) -> None:
        expected = service.settings.app_api_key.get_secret_value()
        if not expected:
            raise HTTPException(503, "APP_API_KEY is not configured.")
        if not key or not compare_digest(key.encode(), expected.encode()):
            raise HTTPException(401, "Invalid API key.")

    @app.exception_handler(DocumentError)
    async def document_error(request: Request, exc: DocumentError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.exception_handler(ProviderError)
    async def provider_error(request: Request, exc: ProviderError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/", include_in_schema=False)
    def ui() -> Response:
        if INDEX_FILE.is_file():
            return FileResponse(INDEX_FILE)
        return JSONResponse({"status": "ok", "docs": "/docs"})

    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/status", response_model=StatusResponse, tags=["health"])
    def status() -> StatusResponse:
        cfg = service.settings
        otlp = resolve_otlp_config(cfg)
        return StatusResponse(
            auth_configured=bool(cfg.app_api_key.get_secret_value().strip()),
            openai_configured=bool(cfg.openai_api_key.get_secret_value().strip()),
            langsmith_configured=bool(cfg.langsmith_api_key.get_secret_value().strip()),
            langsmith_project=cfg.langsmith_project,
            otel_configured=otlp.enabled,
            otel_target=otlp.target,
            embedding_model=cfg.embedding_model,
            answer_model=cfg.answer_model,
            top_k=cfg.top_k,
            min_similarity=cfg.min_similarity,
            documents_count=len(service.documents()),
        )

    @app.get("/eval/latest", tags=["evaluation"])
    def latest_eval() -> dict[str, Any]:
        if not LATEST_EVAL_FILE.is_file():
            return {"available": False}
        try:
            payload = json.loads(LATEST_EVAL_FILE.read_text(encoding="utf-8"))
            return {"available": True, "report": payload}
        except (OSError, json.JSONDecodeError):
            return {"available": False}

    protected = [Depends(require_key)]

    @app.post(
        "/documents",
        response_model=DocumentInfo,
        status_code=201,
        dependencies=protected,
        tags=["documents"],
    )
    def upload(file: Annotated[UploadFile, File()]) -> DocumentInfo:
        try:
            return service.ingest(file.filename or "", file.file.read(MAX_BYTES + 1))
        finally:
            file.file.close()

    @app.get(
        "/documents", response_model=list[DocumentInfo], dependencies=protected, tags=["documents"]
    )
    def documents() -> list[DocumentInfo]:
        return service.documents()

    @app.delete(
        "/documents/{document_id}", status_code=204, dependencies=protected, tags=["documents"]
    )
    def delete(document_id: UUID) -> Response:
        service.delete(document_id)
        return Response(status_code=204)

    @app.post("/chat", response_model=ChatResponse, dependencies=protected, tags=["chat"])
    def chat(body: ChatRequest) -> ChatResponse:
        result, latency_ms, traced = invoke_chat_graph(
            graph, service.settings, body.document_id, body.question
        )
        return ChatResponse(
            answer=result["answer"],
            status=result["status"],
            sources=result["sources"],
            route=result.get("route", []),
            latency_ms=latency_ms,
            traced=traced,
        )

    return app


app = create_app()
