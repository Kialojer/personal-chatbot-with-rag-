import json
from collections.abc import Iterator
from hmac import compare_digest
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from opentelemetry import trace

from app.config import Settings
from app.graph import build_graph, flush_langsmith, get_langsmith_tracer, invoke_chat_graph
from app.providers import OpenAIProvider, ProviderError
from app.rag import MAX_BYTES, DocumentError, RAGService
from app.schemas import ChatRequest, ChatResponse, DocumentInfo, StatusResponse
from app.telemetry import TRACER_NAME, flush_telemetry, resolve_otlp_config, setup_telemetry

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_FILE = BASE_DIR / "static" / "index.html"
SAMPLE_PDF_FILE = BASE_DIR / "static" / "sample.pdf"
LATEST_EVAL_FILE = BASE_DIR / "eval" / "results" / "latest.json"


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(service: RAGService | None = None) -> FastAPI:
    if service is None:
        settings = Settings()
        service = RAGService(settings, OpenAIProvider(settings))
    graph = build_graph(service)
    app = FastAPI(title="Personal PDF Chatbot", version="0.4.0")
    setup_telemetry(app, service.settings)

    def require_key(key: Annotated[str | None, Depends(api_key_header)]) -> None:
        expected = service.settings.app_api_key.get_secret_value().strip()
        if not expected:
            return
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
            auth_required=bool(cfg.app_api_key.get_secret_value().strip()),
            openai_configured=bool(cfg.openai_api_key.get_secret_value().strip()),
            langsmith_configured=bool(cfg.langsmith_api_key.get_secret_value().strip()),
            langsmith_project=cfg.langsmith_project,
            otel_configured=otlp.enabled,
            otel_target=otlp.target,
            storage_backend=service.store.backend_name,
            retrieval_mode=cfg.retrieval_mode,
            chunking_mode=cfg.chunking_mode,
            rerank_enabled=cfg.rerank_enabled,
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

    @app.post(
        "/documents/sample",
        response_model=DocumentInfo,
        status_code=201,
        dependencies=protected,
        tags=["documents"],
    )
    def load_sample_document() -> DocumentInfo:
        if not SAMPLE_PDF_FILE.is_file():
            raise DocumentError("Sample PDF is not bundled.", 404)
        return service.ingest("Telecom_AI_OnePager.pdf", SAMPLE_PDF_FILE.read_bytes())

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
        tracer = trace.get_tracer(TRACER_NAME)
        with tracer.start_as_current_span("pdf-rag-chat") as span:
            span.set_attribute("langfuse.trace.name", "pdf-rag-chat")
            span.set_attribute("input.value", body.question)
            span.set_attribute("rag.document_id", str(body.document_id))
            result, latency_ms, traced = invoke_chat_graph(
                graph,
                service.settings,
                body.document_id,
                body.question,
                retrieval_mode=body.retrieval_mode,
                rerank_enabled=body.rerank,
            )
            span.set_attribute("output.value", result["answer"])
            span.set_attribute("rag.status", result["status"])
            span.set_attribute("rag.latency_ms", latency_ms)
        flush_telemetry()
        return ChatResponse(
            answer=result["answer"],
            status=result["status"],
            sources=result["sources"],
            route=result.get("route", []),
            latency_ms=latency_ms,
            traced=traced,
        )

    @app.post("/chat/stream", dependencies=protected, tags=["chat"])
    def chat_stream(body: ChatRequest) -> StreamingResponse:
        tracer = trace.get_tracer(TRACER_NAME)
        started = perf_counter()
        use_rerank = service.settings.rerank_enabled if body.rerank is None else body.rerank
        effective_mode = body.retrieval_mode or service.settings.retrieval_mode
        pool_k = (
            max(service.settings.top_k, service.settings.rerank_candidates)
            if use_rerank
            else service.settings.top_k
        )

        root_span = tracer.start_span("pdf-rag-chat-stream")
        root_span.set_attribute("langfuse.trace.name", "pdf-rag-chat-stream")
        root_span.set_attribute("input.value", body.question)
        root_span.set_attribute("rag.document_id", str(body.document_id))
        root_span.set_attribute("rag.retrieval_mode", effective_mode)
        root_span.set_attribute("rag.rerank_enabled", use_rerank)
        root_ctx = trace.set_span_in_context(root_span)
        rerank_ran = False
        try:
            with trace.use_span(root_span, end_on_exit=False):
                sources = service.retrieve(
                    body.document_id,
                    body.question,
                    mode_override=effective_mode,
                    candidate_k=pool_k,
                )
                if sources and use_rerank:
                    rerank_ran = True
                    sources = service.rerank(body.question, sources, service.settings.top_k)
        except Exception:
            root_span.end()
            flush_telemetry()
            raise
        traced = get_langsmith_tracer(service.settings) is not None

        def event_stream() -> Iterator[str]:
            try:
                if not sources:
                    fallback_text = "I could not find relevant evidence in this document."
                    fallback_route = (
                        ["retrieve", "rerank", "fallback"]
                        if rerank_ran
                        else ["retrieve", "fallback"]
                    )
                    root_span.set_attribute("output.value", fallback_text)
                    root_span.set_attribute("rag.status", "no_context")
                    yield _sse("token", {"delta": fallback_text})
                    yield _sse(
                        "done",
                        {
                            "answer": fallback_text,
                            "status": "no_context",
                            "sources": [],
                            "route": fallback_route,
                            "latency_ms": round((perf_counter() - started) * 1000, 1),
                            "traced": traced,
                        },
                    )
                    return

                chunks: list[str] = []
                gen_span = tracer.start_span("rag.llm_generation", context=root_ctx)
                gen_span.set_attribute("langfuse.observation.type", "generation")
                gen_span.set_attribute("openinference.span.kind", "LLM")
                gen_span.set_attribute("gen_ai.system", "openai")
                gen_span.set_attribute("gen_ai.request.model", service.settings.answer_model)
                gen_span.set_attribute("input.value", body.question)
                try:
                    stream_fn = getattr(service.provider, "stream_answer", None)
                    if callable(stream_fn):
                        for delta in stream_fn(body.question, sources):
                            chunks.append(delta)
                            yield _sse("token", {"delta": delta})
                    else:
                        full = service.provider.answer(body.question, sources)
                        chunks.append(full)
                        yield _sse("token", {"delta": full})
                except ProviderError as exc:
                    gen_span.set_attribute("error", True)
                    gen_span.set_attribute("error.message", str(exc))
                    yield _sse("error", {"detail": str(exc)})
                    return
                finally:
                    full_answer = "".join(chunks).strip()
                    if full_answer:
                        gen_span.set_attribute("output.value", full_answer)
                    gen_span.end()

                latency_ms = round((perf_counter() - started) * 1000, 1)
                route = (
                    ["retrieve", "rerank", "generate"] if use_rerank else ["retrieve", "generate"]
                )
                root_span.set_attribute("output.value", full_answer)
                root_span.set_attribute("rag.status", "answered")
                root_span.set_attribute("rag.latency_ms", latency_ms)
                yield _sse(
                    "done",
                    {
                        "answer": full_answer,
                        "status": "answered",
                        "sources": [source.model_dump() for source in sources],
                        "route": route,
                        "latency_ms": latency_ms,
                        "traced": traced,
                    },
                )
            finally:
                root_span.end()
                flush_telemetry()
                if traced:
                    flush_langsmith()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


app = create_app()
