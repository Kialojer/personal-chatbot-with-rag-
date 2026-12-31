from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DocumentInfo(BaseModel):
    document_id: UUID
    filename: str
    pages: int
    chunks: int


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_id: UUID
    question: str = Field(min_length=1, max_length=2000)
    retrieval_mode: Literal["hybrid", "vector"] | None = None
    rerank: bool | None = None


class Source(BaseModel):
    chunk_id: int
    page: int
    text: str
    similarity: float
    rerank_score: float | None = None


class ChatResponse(BaseModel):
    answer: str
    status: Literal["answered", "no_context"]
    sources: list[Source]
    route: list[str] = Field(default_factory=list)
    latency_ms: float | None = None
    traced: bool = False


class StatusResponse(BaseModel):
    status: Literal["ok"] = "ok"
    auth_required: bool
    openai_configured: bool
    langsmith_configured: bool
    langsmith_project: str
    otel_configured: bool = False
    otel_target: str = "off"
    storage_backend: str = "in-memory"
    retrieval_mode: str = "hybrid"
    chunking_mode: str = "structure"
    rerank_enabled: bool = True
    embedding_model: str
    answer_model: str
    top_k: int
    min_similarity: float
    documents_count: int
