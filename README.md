# Personal PDF Chatbot — Hybrid RAG · Structured Reranker · LangGraph · OTel · Ragas

**Live Demo:** https://personal-chatbot-with-rag.vercel.app

An end-to-end **PDF RAG Studio** built with **FastAPI**, **Structure-Aware Chunking**, **Hybrid Search (BM25 + Cosine Vector RRF)**, **OpenAI Structured Output Reranking**, **LangGraph**, **SSE Streaming**, **LangSmith (PII-masked tracing)**, **OpenTelemetry / OpenInference**, and **Ragas + Latency (P50/P95/P99) benchmarking**.

**Built and owned by kiarash.**

## What this project demonstrates

- **FastAPI Backend:** typed Pydantic contracts, multipart PDF uploads, constant-time `X-API-Key` authentication, explicit HTTP errors, `/status` telemetry, and OpenAPI docs (`/docs`).
- **Structure-Aware & Fixed Chunking:** paragraph- and sentence-aware chunking (`CHUNKING_MODE=structure|fixed`, `1000` chars with `150` char overlap) that preserves semantic units without splitting mid-sentence.
- **Hybrid Retrieval + Structured Output Reranker:** combines OpenAI embeddings (`text-embedding-3-small`) with Okapi BM25 via Reciprocal Rank Fusion (RRF), then re-scores the candidate pool (`RERANK_CANDIDATES=8`) down to `TOP_K=4` using OpenAI Structured Outputs (`responses.parse` + Pydantic schema). Both retrieval mode (`hybrid` / `vector`) and reranking can be toggled per request from the UI.
- **LangGraph Orchestration:** explicit `ChatState`, `retrieve` → conditional evidence gate → `rerank` → `generate` or deterministic `fallback` (`no_context`), returning the executed node route and latency.
- **Serverless-Safe Observability:**
  - **LangSmith (PII-Masked):** regex anonymizer masking `<CPF>`, `<EMAIL>`, and `<PHONE>` with synchronous `wait_for_all_tracers()` + `flush()` for Vercel Serverless.
  - **OpenTelemetry & OpenInference (`app/telemetry.py`):** custom spans for `rag.vector_retrieval`, `rag.rerank`, and `rag.llm_generation`, exporting directly to **Langfuse Cloud OTLP** or local Arize Phoenix.
- **Ragas + Latency Benchmarking (`eval/run_ragas.py`):** 12-question evaluation suite measuring **Faithfulness**, **Answer Relevancy**, **Context Precision**, **Context Recall**, and **P50 / P95 / P99 Latency**, with `--compare-modes` to benchmark `vector` vs `hybrid` vs `hybrid + rerank`.
- **Interactive Studio UI:** zero-build single-page workspace (`static/index.html`) with live pipeline toggles, animated LangGraph route visualizer, per-chunk Cosine & Rerank score pills, and a Ragas + P50/P95/P99 viewer.

## Architecture

```mermaid
flowchart LR
    PDF[PDF upload] --> Parse[Extract text by page]
    Parse --> Chunk[Structure-aware chunking]
    Chunk --> Embed[OpenAI embeddings]
    Embed --> Store[In-memory / Postgres store]
    Question[Question + document ID] --> Retrieve[LangGraph: retrieve<br/>Hybrid BM25 + Cosine RRF]
    Store --> Retrieve
    Retrieve --> Evidence{Similarity >= gate?}
    Evidence -->|Yes + Rerank ON| Rerank[LangGraph: rerank<br/>Structured Output scoring]
    Evidence -->|Yes + Rerank OFF| Generate[LangGraph: generate<br/>SSE + citations]
    Rerank --> Generate
    Evidence -->|No| Fallback[LangGraph: fallback<br/>no_context guard]
    Generate --> Result[Answer + citations + route]
    Fallback --> Result
    Result -.-> Trace[LangSmith PII-masked + OTel spans]
    Result -.-> Eval[Ragas + P50/P95/P99 report]
```

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
# Optional: Ragas evaluation extras
pip install -e ".[dev,eval]"
cp .env.example .env
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/` for the Studio UI or `http://127.0.0.1:8000/docs` for OpenAPI docs.

## Run Ragas & Latency Benchmark

```bash
python -m eval.run_ragas --pdf static/sample.pdf --dataset eval/sample_dataset.json --compare-modes
```

Saves quality metrics, `P50 / P95 / P99` latencies, and `vector` vs `hybrid` vs `hybrid_rerank` comparisons to `eval/results/latest.json` for immediate inspection in the Studio UI.

## Offline Verification

```bash
pytest -q
ruff check .
ruff format --check .
```
