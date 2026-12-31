import base64
from pathlib import Path

from conftest import FakeProvider, make_pdf
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import app.graph as graph_module
import app.rag as rag_module
from app.config import Settings
from app.graph import PII_ANONYMIZER, build_graph, get_langsmith_tracer, invoke_chat_graph
from app.rag import RAGService
from app.telemetry import DEFAULT_LOCAL_OTLP_ENDPOINT, resolve_otlp_config
from eval.run_ragas import collect_rag_samples, compute_latency_stats, load_dataset


def test_status_and_ui_endpoints(setup):
    client, _, _ = setup
    ui_response = client.get("/")
    assert ui_response.status_code == 200

    status_response = client.get("/status")
    assert status_response.status_code == 200
    body = status_response.json()
    assert body["status"] == "ok"
    assert body["auth_required"] is True
    assert body["openai_configured"] is False
    assert body["langsmith_configured"] is False
    assert body["otel_configured"] is False
    assert body["otel_target"] == "off"
    assert body["storage_backend"] == "in-memory"
    assert body["retrieval_mode"] == "hybrid"
    assert body["chunking_mode"] == "structure"
    assert body["rerank_enabled"] is True
    assert body["documents_count"] == 0


def test_chat_returns_langgraph_route_and_latency(setup):
    client, _, _ = setup
    doc = client.post(
        "/documents",
        files={"file": ("manual.pdf", make_pdf("The warranty lasts two years."))},
    ).json()

    answered = client.post(
        "/chat", json={"document_id": doc["document_id"], "question": "Warranty?"}
    ).json()
    assert answered["status"] == "answered"
    assert answered["route"] == ["retrieve", "rerank", "generate"]
    assert isinstance(answered["latency_ms"], float)
    assert answered["traced"] is False

    direct = client.post(
        "/chat",
        json={
            "document_id": doc["document_id"],
            "question": "Warranty?",
            "retrieval_mode": "vector",
            "rerank": False,
        },
    ).json()
    assert direct["status"] == "answered"
    assert direct["route"] == ["retrieve", "generate"]

    fallback = client.post(
        "/chat", json={"document_id": doc["document_id"], "question": "Weather?"}
    ).json()
    assert fallback["status"] == "no_context"
    assert fallback["route"] == ["retrieve", "fallback"]


def test_rerank_reorders_and_drops_low_score_chunks_in_graph(monkeypatch):
    settings = Settings(
        _env_file=None,
        embedding_dimensions=3,
        top_k=2,
        rerank_candidates=3,
        min_rerank_score=0.4,
        rerank_enabled=True,
    )
    provider = FakeProvider()
    monkeypatch.setattr(provider, "embed", lambda texts: [[1.0, 0.0, 0.0] for _ in texts])
    scores = {3: 0.95, 2: 0.65, 1: 0.15}
    provider.rerank = lambda question, candidates, top_k: sorted(
        [c.model_copy(update={"rerank_score": scores[c.page]}) for c in candidates],
        key=lambda x: x.rerank_score or 0.0,
        reverse=True,
    )

    service = RAGService(settings, provider)
    doc = service.ingest("manual.pdf", make_pdf("The warranty lasts two years.", pages=3))
    graph = build_graph(service)
    result, _, _ = invoke_chat_graph(graph, settings, doc.document_id, "Warranty?")

    assert result["route"] == ["retrieve", "rerank", "generate"]
    assert [s.page for s in result["sources"]] == [3, 2]
    assert result["sources"][0].rerank_score == 0.95

    provider.rerank = lambda question, candidates, top_k: [
        c.model_copy(update={"rerank_score": 0.1}) for c in candidates
    ]
    rejected, _, _ = invoke_chat_graph(graph, settings, doc.document_id, "Unrelated?")
    assert rejected["status"] == "no_context"
    assert rejected["route"] == ["retrieve", "rerank", "fallback"]


def test_langsmith_pii_anonymizer_masks_sensitive_data():
    masked = PII_ANONYMIZER("Contact ana@example.com or +55 11 98765-4321 with CPF 123.456.789-00.")
    assert "ana@example.com" not in masked
    assert "123.456.789-00" not in masked
    assert "98765-4321" not in masked
    assert "<EMAIL>" in masked
    assert "<CPF>" in masked
    assert "<PHONE>" in masked


def test_langsmith_tracer_is_disabled_without_key():
    settings = Settings(_env_file=None, langsmith_api_key="")
    assert get_langsmith_tracer(settings) is None


def test_langsmith_flushes_after_traced_graph_run(monkeypatch):
    from langchain_core.callbacks import BaseCallbackHandler

    flushed = []
    monkeypatch.setattr(graph_module, "get_langsmith_tracer", lambda s: BaseCallbackHandler())
    monkeypatch.setattr(graph_module, "flush_langsmith", lambda: flushed.append(True))

    settings = Settings(_env_file=None, embedding_dimensions=3)
    service = RAGService(settings, FakeProvider())
    doc = service.ingest("manual.pdf", make_pdf("The warranty lasts two years."))
    graph = build_graph(service)
    _, _, traced = invoke_chat_graph(graph, settings, doc.document_id, "Warranty?")
    assert traced is True
    assert flushed == [True]


def test_resolve_otlp_config_modes():
    off = resolve_otlp_config(Settings(_env_file=None))
    assert off.enabled is False
    assert off.target == "off"

    local = resolve_otlp_config(Settings(_env_file=None, otel_enabled=True))
    assert local.enabled is True
    assert local.endpoint == DEFAULT_LOCAL_OTLP_ENDPOINT

    langfuse = resolve_otlp_config(
        Settings(
            _env_file=None,
            langfuse_public_key="pk-lf-test",
            langfuse_secret_key="sk-lf-test",
            langfuse_base_url="https://cloud.langfuse.com",
        )
    )
    assert langfuse.enabled is True
    assert langfuse.target == "Langfuse OTLP"
    assert langfuse.endpoint == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    expected_token = base64.b64encode(b"pk-lf-test:sk-lf-test").decode("ascii")
    assert langfuse.headers == {"Authorization": f"Basic {expected_token}"}


def test_rag_retrieval_emits_custom_otel_span(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(rag_module, "tracer", provider.get_tracer("document-qa-rag"))

    settings = Settings(_env_file=None, embedding_dimensions=3, top_k=3, min_similarity=0.25)
    service = RAGService(settings, FakeProvider())
    doc = service.ingest("manual.pdf", make_pdf("The warranty lasts two years."))

    hits = service.retrieve(doc.document_id, "Warranty?", tenant_id="tenant-demo")
    assert len(hits) == 1
    no_hits = service.retrieve(doc.document_id, "Weather?", tenant_id="tenant-demo")
    assert no_hits == []

    spans = exporter.get_finished_spans()
    assert len(spans) == 2

    first = spans[0]
    assert first.name == "rag.vector_retrieval"
    assert first.attributes["rag.tenant_id"] == "tenant-demo"
    assert first.attributes["rag.document_id"] == str(doc.document_id)
    assert first.attributes["rag.top_k"] == 3
    assert first.attributes["rag.retrieved_chunks"] == 1
    assert first.attributes["rag.max_similarity_score"] == 1.0
    assert first.attributes["rag.low_similarity_fallback"] is False

    second = spans[1]
    assert second.attributes["rag.retrieved_chunks"] == 0
    assert second.attributes["rag.max_similarity_score"] == 0.0
    assert second.attributes["rag.low_similarity_fallback"] is True


def test_collect_rag_samples_and_latency_stats_offline(tmp_path):
    pdf_file = tmp_path / "warranty.pdf"
    pdf_file.write_bytes(make_pdf("The warranty lasts two years."))
    settings = Settings(
        _env_file=None,
        app_api_key="test-key",
        openai_api_key="",
        embedding_dimensions=3,
    )
    dataset = [
        {"question": "How long is the warranty?", "reference": "Two years."},
        {"question": "What is the weather?", "reference": "Not in document."},
    ]
    meta, samples = collect_rag_samples(pdf_file, dataset, settings, FakeProvider())
    assert meta == {"filename": "warranty.pdf", "pages": 1, "chunks": 1}
    assert len(samples) == 2
    assert samples[0]["status"] == "answered"
    assert samples[0]["route"] == ["retrieve", "rerank", "generate"]
    assert samples[0]["retrieved_contexts"] == ["The warranty lasts two years."]
    assert samples[1]["status"] == "no_context"
    assert samples[1]["route"] == ["retrieve", "fallback"]
    assert samples[1]["retrieved_contexts"] == []

    stats = compute_latency_stats([100.0, 200.0, 300.0, 400.0, 1000.0])
    assert stats["count"] == 5
    assert stats["p50_ms"] == 300.0
    assert stats["p95_ms"] >= 880.0
    assert stats["p99_ms"] >= 970.0


def test_bundled_eval_dataset_has_twelve_items():
    dataset_path = Path(__file__).resolve().parent.parent / "eval" / "sample_dataset.json"
    items = load_dataset(dataset_path)
    assert len(items) == 12


def test_chat_stream_sse_answered_and_fallback(setup):
    client, _, _ = setup
    doc = client.post(
        "/documents",
        files={"file": ("manual.pdf", make_pdf("The warranty lasts two years."))},
    ).json()

    resp = client.post(
        "/chat/stream",
        json={"document_id": doc["document_id"], "question": "Warranty?"},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert "event: token" in resp.text
    assert "event: done" in resp.text
    assert '"status": "answered"' in resp.text
    assert '"route": ["retrieve", "rerank", "generate"]' in resp.text

    no_rerank = client.post(
        "/chat/stream",
        json={"document_id": doc["document_id"], "question": "Warranty?", "rerank": False},
    )
    assert no_rerank.status_code == 200
    assert '"route": ["retrieve", "generate"]' in no_rerank.text

    fallback = client.post(
        "/chat/stream",
        json={"document_id": doc["document_id"], "question": "Weather?"},
    )
    assert fallback.status_code == 200
    assert '"status": "no_context"' in fallback.text
    assert '"route": ["retrieve", "fallback"]' in fallback.text


def test_load_sample_pdf_endpoint(setup):
    client, _, _ = setup
    resp = client.post("/documents/sample")
    assert resp.status_code == 201
    body = resp.json()
    assert body["filename"] == "Telecom_AI_OnePager.pdf"
    assert body["pages"] >= 1
    assert body["chunks"] >= 1


def test_hybrid_bm25_rrf_boosts_lexical_match(monkeypatch):
    settings = Settings(
        _env_file=None,
        embedding_dimensions=3,
        top_k=2,
        min_similarity=0.5,
        retrieval_mode="hybrid",
    )
    provider = FakeProvider()
    monkeypatch.setattr(
        provider,
        "embed",
        lambda texts: [[1.0, 0.0, 0.0] for _ in texts],
    )
    service = RAGService(settings, provider)
    pdf_bytes = make_pdf("General overview of the system.", pages=1)
    doc = service.ingest("manual.pdf", pdf_bytes)
    assert len(service.retrieve(doc.document_id, "system")) == 1
