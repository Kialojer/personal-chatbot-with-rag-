import os
from time import perf_counter
from typing import Any, Literal, TypedDict
from uuid import UUID

from langchain_core.tracers import LangChainTracer
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import Client
from langsmith.anonymizer import create_anonymizer

from app.config import Settings
from app.rag import RAGService
from app.schemas import Source

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

PII_ANONYMIZER = create_anonymizer(
    [
        {"pattern": r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b", "replace": "<CPF>"},
        {"pattern": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "replace": "<EMAIL>"},
        {
            "pattern": r"(?:\+?\d{1,3}\s?)?(?:\(?\d{2,3}\)?\s?)?\d{4,5}-?\d{4}\b",
            "replace": "<PHONE>",
        },
    ]
)

_LS_CACHE: dict[tuple[str, str], Client] = {}


def get_langsmith_tracer(settings: Settings) -> LangChainTracer | None:
    api_key = settings.langsmith_api_key.get_secret_value().strip()
    if not api_key:
        return None
    endpoint = settings.langsmith_endpoint.strip() or "https://api.smith.langchain.com"
    cache_key = (api_key, endpoint)
    client = _LS_CACHE.get(cache_key)
    if client is None:
        client = Client(api_key=api_key, api_url=endpoint, anonymizer=PII_ANONYMIZER)
        _LS_CACHE[cache_key] = client
    project = settings.langsmith_project.strip() or "personal-chatbot-rag"
    return LangChainTracer(project_name=project, client=client)


def flush_langsmith() -> None:
    if not _LS_CACHE:
        return
    try:
        wait_for_all_tracers()
        for client in _LS_CACHE.values():
            client.flush()
    except Exception:
        pass


class ChatState(TypedDict, total=False):
    document_id: UUID
    question: str
    retrieval_mode: str | None
    rerank_enabled: bool
    sources: list[Source]
    answer: str
    status: Literal["answered", "no_context"]
    route: list[str]


def build_graph(service: RAGService) -> CompiledStateGraph:
    def retrieve(state: ChatState) -> dict[str, Any]:
        use_rerank = state.get("rerank_enabled", service.settings.rerank_enabled)
        pool_k = (
            max(service.settings.top_k, service.settings.rerank_candidates)
            if use_rerank
            else service.settings.top_k
        )
        sources = service.retrieve(
            state["document_id"],
            state["question"],
            mode_override=state.get("retrieval_mode"),
            candidate_k=pool_k,
        )
        return {"sources": sources, "route": ["retrieve"]}

    def route_after_retrieve(state: ChatState) -> Literal["rerank", "generate", "fallback"]:
        if not state.get("sources"):
            return "fallback"
        if state.get("rerank_enabled", service.settings.rerank_enabled):
            return "rerank"
        return "generate"

    def rerank(state: ChatState) -> dict[str, Any]:
        ranked = service.rerank(state["question"], state["sources"], service.settings.top_k)
        return {"sources": ranked, "route": [*state.get("route", []), "rerank"]}

    def route_after_rerank(state: ChatState) -> Literal["generate", "fallback"]:
        return "generate" if state.get("sources") else "fallback"

    def generate(state: ChatState) -> dict[str, Any]:
        answer = service.provider.answer(state["question"], state["sources"])
        return {
            "answer": answer,
            "status": "answered",
            "route": [*state.get("route", []), "generate"],
        }

    def fallback(state: ChatState) -> dict[str, Any]:
        return {
            "answer": "I could not find relevant evidence in this document.",
            "status": "no_context",
            "route": [*state.get("route", []), "fallback"],
        }

    graph = StateGraph(ChatState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rerank", rerank)
    graph.add_node("generate", generate)
    graph.add_node("fallback", fallback)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", route_after_retrieve)
    graph.add_conditional_edges("rerank", route_after_rerank)
    graph.add_edge("generate", END)
    graph.add_edge("fallback", END)
    return graph.compile()


def invoke_chat_graph(
    graph: CompiledStateGraph,
    settings: Settings,
    document_id: UUID,
    question: str,
    *,
    retrieval_mode: str | None = None,
    rerank_enabled: bool | None = None,
) -> tuple[dict[str, Any], float, bool]:
    use_rerank = settings.rerank_enabled if rerank_enabled is None else rerank_enabled
    effective_mode = retrieval_mode or settings.retrieval_mode
    tracer = get_langsmith_tracer(settings)
    config: dict[str, Any] = {
        "run_name": "pdf-rag-chat",
        "tags": ["rag", "langgraph", "pdf-qa"],
        "metadata": {
            "document_id": str(document_id),
            "embedding_model": settings.embedding_model,
            "answer_model": settings.answer_model,
            "retrieval_mode": effective_mode,
            "rerank_enabled": use_rerank,
            "top_k": settings.top_k,
            "min_similarity": settings.min_similarity,
        },
    }
    traced = False
    if tracer is not None:
        config["callbacks"] = [tracer]
        traced = True

    started = perf_counter()
    try:
        result = graph.invoke(
            {
                "document_id": document_id,
                "question": question,
                "retrieval_mode": effective_mode,
                "rerank_enabled": use_rerank,
            },
            config=config,
        )
    finally:
        if traced:
            flush_langsmith()
    latency_ms = round((perf_counter() - started) * 1000, 1)
    return result, latency_ms, traced
