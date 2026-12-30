"""OpenTelemetry + OpenInference instrumentation for FastAPI, LangGraph, and RAG."""

from __future__ import annotations

import base64
import logging
import os
from dataclasses import dataclass

from fastapi import FastAPI
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

from app.config import Settings

DEFAULT_LOCAL_OTLP_ENDPOINT = "http://localhost:6006/v1/traces"
TRACER_NAME = "document-qa-rag"
logger = logging.getLogger(__name__)

_PROVIDER: TracerProvider | None = None
_LANGCHAIN_INSTRUMENTED = False


@dataclass(frozen=True)
class OTLPConfig:
    enabled: bool
    target: str
    endpoint: str
    headers: dict[str, str]


def resolve_otlp_config(settings: Settings) -> OTLPConfig:
    """Resolve OTLP endpoint and headers (Langfuse Cloud OTLP or generic OTLP collector)."""
    explicit_endpoint = settings.otel_exporter_otlp_endpoint.strip()
    lf_pk = settings.langfuse_public_key.get_secret_value().strip()
    lf_sk = settings.langfuse_secret_key.get_secret_value().strip()

    if lf_pk and lf_sk:
        token = base64.b64encode(f"{lf_pk}:{lf_sk}".encode()).decode("ascii")
        raw_base = (
            settings.langfuse_base_url.strip()
            or os.getenv("LANGFUSE_HOST", "").strip()
            or "https://cloud.langfuse.com"
        ).rstrip("/")
        if raw_base.endswith("/api/public/otel/v1/traces"):
            default_endpoint = raw_base
        elif raw_base.endswith("/api/public/otel"):
            default_endpoint = f"{raw_base}/v1/traces"
        else:
            default_endpoint = f"{raw_base}/api/public/otel/v1/traces"
        endpoint = explicit_endpoint or default_endpoint
        return OTLPConfig(
            enabled=True,
            target="Langfuse OTLP",
            endpoint=endpoint,
            headers={"Authorization": f"Basic {token}"},
        )

    if explicit_endpoint:
        return OTLPConfig(
            enabled=True,
            target="OTLP Collector",
            endpoint=explicit_endpoint,
            headers={},
        )

    if settings.otel_enabled:
        return OTLPConfig(
            enabled=True,
            target="Local Phoenix OTLP",
            endpoint=DEFAULT_LOCAL_OTLP_ENDPOINT,
            headers={},
        )

    return OTLPConfig(enabled=False, target="off", endpoint="", headers={})


def setup_telemetry(app: FastAPI, settings: Settings | None = None) -> trace.Tracer:
    """Configure OpenTelemetry tracing for FastAPI and LangGraph/LangChain."""
    global _PROVIDER, _LANGCHAIN_INSTRUMENTED

    cfg = settings or Settings()
    otlp = resolve_otlp_config(cfg)

    if otlp.enabled and _PROVIDER is None:
        env_name = "prod" if os.getenv("VERCEL_ENV") == "production" else cfg.env
        resource = Resource.create(
            {
                "service.name": "document-qa-rag-backend",
                "deployment.environment": env_name,
            }
        )
        provider = TracerProvider(resource=resource)
        exporter = OTLPSpanExporter(
            endpoint=otlp.endpoint,
            headers=otlp.headers or None,
            timeout=10,
        )
        # Serverless (Vercel) freezes background threads right after a response ends,
        # so use SimpleSpanProcessor there to export synchronously before freeze.
        if os.getenv("VERCEL") or otlp.target == "Langfuse OTLP":
            provider.add_span_processor(SimpleSpanProcessor(exporter))
        else:
            provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        _PROVIDER = provider

        if not _LANGCHAIN_INSTRUMENTED:
            LangChainInstrumentor().instrument(tracer_provider=provider)
            _LANGCHAIN_INSTRUMENTED = True

    if otlp.enabled:
        FastAPIInstrumentor.instrument_app(
            app,
            exclude_spans=["send", "receive"],
        )
    return trace.get_tracer(TRACER_NAME)


def flush_telemetry(timeout_millis: int = 5000) -> None:
    """Flush pending OTel spans before a serverless invocation completes."""
    if _PROVIDER is None:
        return
    try:
        _PROVIDER.force_flush(timeout_millis=timeout_millis)
    except Exception:  # pragma: no cover - never fail user requests on telemetry
        logger.warning("OpenTelemetry flush failed", exc_info=True)
