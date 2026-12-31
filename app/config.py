from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    env: str = "dev"
    # Optional API key; leave blank for open public demo mode.
    app_api_key: SecretStr = SecretStr("")
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=256, ge=1, le=3072)
    answer_model: str = "gpt-4o-mini"
    top_k: int = Field(default=2, ge=1, le=10)
    min_similarity: float = Field(default=0.25, ge=-1, le=1)
    retrieval_mode: str = "hybrid"
    chunking_mode: str = "structure"
    rerank_enabled: bool = True
    rerank_candidates: int = Field(default=3, ge=1, le=20)
    min_rerank_score: float = Field(default=0.4, ge=0.0, le=1.0)

    # Optional persistent PostgreSQL storage (e.g. Neon Postgres on Vercel)
    database_url: SecretStr = SecretStr("")

    # LangSmith observability (PII-masked tracer attaches when api_key is set)
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_project: str = "personal-chatbot-rag"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # OpenTelemetry / OpenInference (Phoenix local or Langfuse Cloud OTLP)
    otel_enabled: bool = False
    otel_exporter_otlp_endpoint: str = ""
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = "https://cloud.langfuse.com"
