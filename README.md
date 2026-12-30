# Personal PDF Chatbot — Hybrid RAG · LangGraph · OpenTelemetry · Ragas

**Live Demo:** https://personal-chatbot-with-rag.vercel.app

A clean, end-to-end **PDF RAG Studio** built with **FastAPI**, **Hybrid Search (BM25 + Cosine Vector RRF)**, **LangGraph**, **SSE Streaming**, **LangSmith (PII-masked tracing)**, **OpenTelemetry / OpenInference**, and **Ragas evaluation**. Upload any readable PDF (or load the 1-click built-in sample PDF), ask grounded questions with live token streaming, inspect the LangGraph execution path and retrieved citations, and evaluate RAG quality with Ragas.

**Built and owned by kiarash.** This is a focused portfolio project demonstrating backend engineering, grounded RAG architecture, observability, and automated evaluation.

## What this project demonstrates

- **FastAPI Backend:** typed Pydantic contracts, multipart PDF uploads, constant-time `X-API-Key` authentication, explicit HTTP errors, `/status` telemetry, and OpenAPI docs (`/docs`).
- **Grounded RAG Pipeline:** page-aware PDF extraction, overlapping chunking (`1000` chars / `150` overlap), OpenAI embeddings, cosine similarity ranking, document-scoped `top_k` retrieval, and prompt-injection-resistant grounding with chunk citations `[1]`.
- **LangGraph Orchestration:** explicit `ChatState`, `retrieve` → conditional evidence check → `generate` or deterministic `fallback` (`no_context`), returning the executed node path and latency.
- **LangSmith Observability (PII-Masked):** disables unmasked auto-tracing and attaches a `LangChainTracer` with a regex `anonymizer` (masking emails, phone numbers, and CPFs) whenever `LANGSMITH_API_KEY` is configured.
- **OpenTelemetry & OpenInference (`app/telemetry.py`):** auto-instruments FastAPI and LangGraph/LangChain via standard OTLP HTTP, plus records a custom `rag.vector_retrieval` span (`rag.tenant_id`, `rag.document_id`, `rag.top_k`, `rag.retrieved_chunks`, `rag.max_similarity_score`, `rag.low_similarity_fallback`). Supports direct **Langfuse Cloud OTLP** (zero local Docker) or local collectors like Arize Phoenix.
- **Ragas Evaluation:** CLI evaluation runner (`eval/run_ragas.py`) that ingests any PDF, runs questions through the real LangGraph pipeline, scores **Faithfulness**, **Answer Relevancy**, **Context Precision**, and **Context Recall**, and writes a JSON report displayed directly in the Studio UI.
- **Interactive Studio UI:** zero-build single-page workspace (`static/index.html`) served at `/` with PDF drag-and-drop, grounded chat with citations, live LangGraph route highlighting, and a Ragas report viewer.
- **Automated Offline Tests:** 38 fast pytest tests using synthetic PDFs, a deterministic fake provider, and mocked OpenAI HTTP traffic — zero paid API calls required.

## Architecture

![Original architecture sketch by kiarash](docs/architecture.png)

> The image above is the broader target architecture. This repository implements the local PDF ingestion, document-scoped QA, LangGraph orchestration, PII-masked LangSmith tracing, Ragas evaluation, and Studio UI. Persistent vector storage and multi-tenant auth are intentionally kept out of scope for portability.

```mermaid
flowchart LR
    PDF[PDF upload] --> Parse[Extract text by page]
    Parse --> Chunk[Chunk with overlap]
    Chunk --> Embed[OpenAI embeddings]
    Embed --> Memory[In-memory vectors]
    Question[Question + document ID] --> Retrieve[LangGraph: retrieve]
    Memory --> Retrieve
    Retrieve --> Evidence{Relevant passages?}
    Evidence -->|Yes| Generate[LangGraph: generate]
    Evidence -->|No| Fallback[LangGraph: fallback]
    Generate --> Result[Answer + citations + route]
    Fallback --> Result
    Result -.-> Trace[LangSmith PII-masked trace]
    Result -.-> Eval[Ragas evaluation report]
```

An editable version of the implemented architecture is in [docs/architecture.drawio](docs/architecture.drawio).

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
# Optional: install Ragas evaluation extras
pip install -e ".[dev,eval]"
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

Required for live chat:
- `OPENAI_API_KEY` — your OpenAI API key for embeddings (`text-embedding-3-small`) and answers (`gpt-4o-mini`).

Optional:
- `APP_API_KEY` — leave blank for open public demo access; set a secret to require `X-API-Key` on API endpoints.
- `DATABASE_URL` — PostgreSQL connection string (e.g. Neon Postgres on Vercel) for persistent document & vector storage (defaults to zero-config in-memory storage).
- `RETRIEVAL_MODE` — `hybrid` (default: Cosine Vector + BM25 RRF) or `vector`.

Optional for observability:
- `LANGSMITH_API_KEY` & `LANGSMITH_PROJECT` — enables PII-masked LangSmith tracing for every `/chat` and Ragas evaluation run.
- `LANGFUSE_PUBLIC_KEY` & `LANGFUSE_SECRET_KEY` — sends OpenTelemetry (OTLP) spans directly to Langfuse Cloud (`https://cloud.langfuse.com/api/public/otel/v1/traces`) with Basic Auth and zero local Docker overhead.
- `OTEL_EXPORTER_OTLP_ENDPOINT` (or `OTEL_ENABLED=true`) — sends OTLP spans to any local/self-hosted collector (defaults to `http://localhost:6006/v1/traces` for Arize Phoenix).

### 3. Run the Studio UI & API

```bash
uvicorn app.main:app --reload
```

Then open:
- **Studio UI:** `http://127.0.0.1:8000/`
- **Interactive OpenAPI docs:** `http://127.0.0.1:8000/docs`

Enter your `APP_API_KEY` in the top-right bar, upload any readable PDF, and start asking questions.

## Run Ragas Evaluation on a PDF

With `.[eval]` installed and `OPENAI_API_KEY` set in `.env`:

```bash
python -m eval.run_ragas --pdf path/to/document.pdf --dataset eval/sample_dataset.json
```

This ingests the PDF through `RAGService`, executes every question via LangGraph (tracing to LangSmith if configured), computes Ragas metrics, prints a summary, and saves the report to `eval/results/latest.json` so you can inspect it in the **Ragas Eval** tab of the Studio UI.

## Project Structure

| File | Responsibility |
| --- | --- |
| [app/main.py](app/main.py) | FastAPI routes, API-key auth, `/status`, `/eval/latest`, and Studio UI serving |
| [app/config.py](app/config.py) | Environment-based `Settings` (OpenAI, retrieval params, LangSmith) |
| [app/rag.py](app/rag.py) | PDF extraction, overlapping chunking, in-memory vectors, cosine retrieval |
| [app/graph.py](app/graph.py) | LangGraph state, nodes, conditional edges, and PII-masked LangSmith tracer |
| [app/telemetry.py](app/telemetry.py) | OpenTelemetry + OpenInference setup (Langfuse Cloud OTLP & local OTLP) |
| [app/providers.py](app/providers.py) | OpenAI embedding and Responses API adapter behind a testable `Protocol` |
| [app/schemas.py](app/schemas.py) | Validated Pydantic request/response contracts |
| [static/index.html](static/index.html) | Interactive Studio UI (PDF upload, chat, LangGraph visualizer, Ragas viewer) |
| [eval/run_ragas.py](eval/run_ragas.py) | Ragas evaluation runner for any PDF + JSON Q&A dataset |
| [tests/](tests/) | Offline API, provider, LangSmith PII-masking, and Ragas collection tests |

## Test without an OpenAI key

```bash
pytest -q
ruff check .
ruff format --check .
```

## Resume description

> Built an end-to-end PDF RAG Studio with FastAPI, LangGraph, PII-masked LangSmith tracing, and Ragas evaluation, featuring page-aware chunking, cosine retrieval with deterministic no-context fallback, an interactive inspection UI, and automated offline tests.
