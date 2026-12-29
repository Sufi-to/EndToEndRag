"""API request and response models."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    # A UUID, because anyone who knows a thread id can continue that conversation.
    thread_id: UUID = Field(
        default_factory=uuid4,
        description="Omit to start a conversation; send back the returned value to continue it.",
    )


class Source(BaseModel):
    number: int = Field(description="Matches the [n] marker in the answer.")
    citation: str = Field(examples=["AI Act, Article 5(1)"])
    title: str
    url: str
    excerpt: str


class ChatResponse(BaseModel):
    response: str
    sources: list[Source]
    refused: bool = Field(description="True when the documents do not support an answer.")
    thread_id: UUID
    model_used: str = Field(description="primary, fallback, cache or none")
    cached: bool
    security_notes: list[str] = []
    processing_time_ms: float
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SearchHit(BaseModel):
    citation: str
    title: str
    url: str
    score: float
    excerpt: str


class HealthResponse(BaseModel):
    status: str
    environment: str
    corpus_version: str | None
    checks: dict[str, bool]


class MetricsResponse(BaseModel):
    total_requests: int
    total_errors: int
    total_blocked: int
    total_refusals: int
    error_rate: float
    cache_hit_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int


class ErrorResponse(BaseModel):
    detail: str
