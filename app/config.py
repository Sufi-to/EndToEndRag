"""Application settings, loaded from environment variables or a local .env file."""

from functools import lru_cache

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        populate_by_name=True,
    )

    # LLM. Without a key the app still starts and /search works; /chat returns 503.
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )
    primary_model: str = "gemini-2.5-flash-lite"
    fallback_model: str = "gemini-3.5-flash-lite"
    llm_timeout_seconds: float = 30
    # Hard stop on spend for a public demo. Counted per process, reset at 00:00 UTC.
    daily_llm_call_limit: int = 500

    # Retrieval
    database_url: SecretStr = SecretStr("postgresql://postgres:postgres@localhost:5432/ragdb")
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache_dir: str | None = None
    candidates: int = 20
    top_k: int = 8
    # Reranker logit below which we refuse without calling the LLM. Deliberately low: in the
    # benchmark no threshold separates answerable from unanswerable questions, so this only
    # stops the clearly off-topic ones. The model and the citation check handle the rest.
    min_relevance: float = -10.0

    # LangSmith reads LANGSMITH_* from the environment itself. Tracing is opt-in.
    langsmith_tracing: bool = False

    # App
    app_env: str = "development"
    log_level: str = "INFO"
    rate_limit: str = "20/minute"
    cache_ttl_seconds: int = 300
    cache_max_entries: int = 1000


@lru_cache
def get_settings() -> Settings:
    """Settings are loaded once per process."""
    return Settings()
