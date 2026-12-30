import os
from time import perf_counter
from typing import Any, Literal, TypedDict
from uuid import UUID

from langchain_core.tracers import LangChainTracer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import Client
from langsmith.anonymizer import create_anonymizer

from app.config import Settings
from app.rag import RAGService
from app.schemas import Source

# Keep automatic unmasked tracing disabled so only the PII-masked tracer runs.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

# PII masking rules applied before traces leave the process.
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
    """Return a PII-masked LangChainTracer when LANGSMITH_API_KEY is configured."""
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


class ChatState(TypedDict, total=False):
    document_id: UUID
    question: str
    sources: list[Source]
    answer: str
    status: Literal["answered", "no_context"]
    route: list[str]


def build_graph(service: RAGService) -> CompiledStateGraph:
    def retrieve(state: ChatState) -> dict[str, Any]:
        sources = service.retrieve(state["document_id"], state["question"])
        return {"sources": sources, "route": ["retrieve"]}

    def route(state: ChatState) -> Literal["generate", "fallback"]:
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
    graph.add_node("generate", generate)
    graph.add_node("fallback", fallback)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", route)
    graph.add_edge("generate", END)
    graph.add_edge("fallback", END)
    return graph.compile()


def invoke_chat_graph(
    graph: CompiledStateGraph,
    settings: Settings,
    document_id: UUID,
    question: str,
) -> tuple[dict[str, Any], float, bool]:
    """Run the RAG LangGraph with optional PII-masked LangSmith tracing."""
    tracer = get_langsmith_tracer(settings)
    config: dict[str, Any] = {
        "run_name": "pdf-rag-chat",
        "tags": ["rag", "langgraph", "pdf-qa"],
        "metadata": {
            "document_id": str(document_id),
            "embedding_model": settings.embedding_model,
            "answer_model": settings.answer_model,
            "top_k": settings.top_k,
            "min_similarity": settings.min_similarity,
        },
    }
    traced = False
    if tracer is not None:
        config["callbacks"] = [tracer]
        traced = True

    started = perf_counter()
    result = graph.invoke(
        {"document_id": document_id, "question": question},
        config=config,
    )
    latency_ms = round((perf_counter() - started) * 1000, 1)
    return result, latency_ms, traced
