from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import Settings
from app.graph import build_graph, invoke_chat_graph
from app.providers import AIProvider, OpenAIProvider
from app.rag import RAGService

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "latest.json"

PIPELINE_MODES: tuple[tuple[str, str, bool], ...] = (
    ("vector", "vector", False),
    ("hybrid", "hybrid", False),
    ("hybrid_rerank", "hybrid", True),
)


def compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    clean = sorted(float(v) for v in latencies_ms if math.isfinite(v) and v >= 0)
    if not clean:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}

    def pct(p: float) -> float:
        if len(clean) == 1:
            return round(clean[0], 1)
        idx = (len(clean) - 1) * p
        lo = math.floor(idx)
        hi = math.ceil(idx)
        val = clean[lo] + (clean[hi] - clean[lo]) * (idx - lo)
        return round(val, 1)

    return {
        "count": len(clean),
        "mean_ms": round(sum(clean) / len(clean), 1),
        "p50_ms": pct(0.50),
        "p95_ms": pct(0.95),
        "p99_ms": pct(0.99),
    }


def load_dataset(dataset_path: Path) -> list[dict[str, str]]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Dataset must be a non-empty JSON list of {question, reference} objects.")
    items: list[dict[str, str]] = []
    for index, entry in enumerate(raw, start=1):
        question = str(entry.get("question", "")).strip()
        reference = str(entry.get("reference", "")).strip()
        if not question:
            raise ValueError(f"Dataset entry #{index} is missing a 'question' field.")
        items.append({"question": question, "reference": reference})
    return items


def collect_rag_samples(
    pdf_path: Path,
    dataset: list[dict[str, str]],
    settings: Settings,
    provider: AIProvider,
    *,
    retrieval_mode: str | None = None,
    rerank_enabled: bool | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    service = RAGService(settings, provider)
    doc_info = service.ingest(pdf_path.name, pdf_path.read_bytes())
    graph = build_graph(service)

    samples: list[dict[str, Any]] = []
    for item in dataset:
        result, latency_ms, traced = invoke_chat_graph(
            graph,
            settings,
            doc_info.document_id,
            item["question"],
            retrieval_mode=retrieval_mode,
            rerank_enabled=rerank_enabled,
        )
        sources = result.get("sources", [])
        samples.append(
            {
                "user_input": item["question"],
                "response": result["answer"],
                "retrieved_contexts": [source.text for source in sources],
                "reference": item["reference"],
                "status": result["status"],
                "route": result.get("route", []),
                "latency_ms": latency_ms,
                "traced": traced,
                "pages": [source.page for source in sources],
            }
        )

    document_meta = {
        "filename": doc_info.filename,
        "pages": doc_info.pages,
        "chunks": doc_info.chunks,
    }
    return document_meta, samples


def _clean_score(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, 4)


def score_with_ragas(samples: list[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    try:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Ragas dependencies are not installed. Run: pip install -e '.[eval]'"
        ) from exc

    api_key = settings.openai_api_key.get_secret_value().strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY must be set in .env to run Ragas evaluation.")

    llm_kwargs: dict[str, Any] = {
        "model": settings.answer_model,
        "api_key": api_key,
    }
    if settings.answer_model.startswith("gpt-6"):
        llm_kwargs["reasoning_effort"] = "none"
    else:
        llm_kwargs["temperature"] = 0
    emb_kwargs: dict[str, Any] = {
        "model": settings.embedding_model,
        "api_key": api_key,
    }
    if settings.openai_base_url.strip():
        llm_kwargs["base_url"] = settings.openai_base_url.strip()
        emb_kwargs["base_url"] = settings.openai_base_url.strip()

    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(**llm_kwargs))
    evaluator_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(**emb_kwargs))

    ragas_rows = [
        {
            "user_input": row["user_input"],
            "response": row["response"],
            "retrieved_contexts": row["retrieved_contexts"],
            "reference": row["reference"],
        }
        for row in samples
    ]
    eval_dataset = EvaluationDataset.from_list(ragas_rows)

    has_references = all(bool(row["reference"]) for row in ragas_rows)
    metrics = [Faithfulness(), ResponseRelevancy()]
    if has_references:
        metrics.extend([LLMContextPrecisionWithReference(), LLMContextRecall()])

    result = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    df = result.to_pandas()
    metric_columns = [
        col
        for col in df.columns
        if col not in {"user_input", "response", "retrieved_contexts", "reference"}
    ]

    summary: dict[str, float | None] = {}
    for col in metric_columns:
        valid = [_clean_score(v) for v in df[col].tolist()]
        nums = [v for v in valid if v is not None]
        summary[col] = round(sum(nums) / len(nums), 4) if nums else None

    per_sample: list[dict[str, Any]] = []
    for idx, sample in enumerate(samples):
        scores = {col: _clean_score(df.iloc[idx][col]) for col in metric_columns}
        per_sample.append(
            {
                "question": sample["user_input"],
                "answer": sample["response"],
                "reference": sample["reference"],
                "status": sample["status"],
                "route": sample["route"],
                "latency_ms": sample["latency_ms"],
                "pages": sample["pages"],
                "contexts_count": len(sample["retrieved_contexts"]),
                "scores": scores,
            }
        )

    return {"summary": summary, "samples": per_sample}


def run_evaluation(
    pdf_path: Path,
    dataset_path: Path,
    output_path: Path = DEFAULT_OUTPUT,
    settings: Settings | None = None,
    *,
    compare_modes: bool = False,
) -> dict[str, Any]:
    cfg = settings or Settings()
    dataset = load_dataset(dataset_path)
    provider = OpenAIProvider(cfg)

    document_meta, samples = collect_rag_samples(pdf_path, dataset, cfg, provider)
    scored = score_with_ragas(samples, cfg)
    latency = compute_latency_stats([s["latency_ms"] for s in samples])

    mode_comparison: dict[str, Any] = {}
    if compare_modes:
        for label, mode_name, use_rerank in PIPELINE_MODES:
            _, mode_samples = collect_rag_samples(
                pdf_path,
                dataset,
                cfg,
                provider,
                retrieval_mode=mode_name,
                rerank_enabled=use_rerank,
            )
            mode_scored = score_with_ragas(mode_samples, cfg)
            mode_comparison[label] = {
                "retrieval_mode": mode_name,
                "rerank_enabled": use_rerank,
                "summary": mode_scored["summary"],
                "latency": compute_latency_stats([s["latency_ms"] for s in mode_samples]),
            }

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "document": document_meta,
        "config": {
            "embedding_model": cfg.embedding_model,
            "answer_model": cfg.answer_model,
            "retrieval_mode": cfg.retrieval_mode,
            "chunking_mode": cfg.chunking_mode,
            "rerank_enabled": cfg.rerank_enabled,
            "top_k": cfg.top_k,
            "min_similarity": cfg.min_similarity,
            "langsmith_traced": bool(cfg.langsmith_api_key.get_secret_value().strip()),
        },
        "latency": latency,
        "summary": scored["summary"],
        "samples": scored["samples"],
    }
    if mode_comparison:
        report["mode_comparison"] = mode_comparison

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PDF RAG quality and latency with Ragas.")
    parser.add_argument("--pdf", type=Path, required=True, help="Path to the PDF document.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent / "sample_dataset.json",
        help="Path to JSON file with [{question, reference}] items.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Where to write the JSON evaluation report.",
    )
    parser.add_argument(
        "--compare-modes",
        action="store_true",
        help="Benchmark vector vs hybrid vs hybrid + structured rerank.",
    )
    args = parser.parse_args()

    report = run_evaluation(
        args.pdf,
        args.dataset,
        args.output,
        compare_modes=args.compare_modes,
    )
    lat = report["latency"]
    print("\n=== Ragas & Latency Summary ===")
    print(
        f"Document: {report['document']['filename']} "
        f"({report['document']['pages']} pages, {report['document']['chunks']} chunks)"
    )
    print(
        f"Latency: P50={lat['p50_ms']}ms · P95={lat['p95_ms']}ms · "
        f"P99={lat['p99_ms']}ms · Mean={lat['mean_ms']}ms"
    )
    for metric, value in report["summary"].items():
        display = f"{value:.3f}" if isinstance(value, float) else "n/a"
        print(f"  - {metric}: {display}")
    print(f"Saved report to: {args.output}")


if __name__ == "__main__":
    main()
