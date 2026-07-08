"""
API Request and Response Models
Pydantic models for input validation and response Structure
"""

from pydantic import BaseModel, Field
from datetime import datetime, timezone

class ChatRequest(BaseModel):
    """Incoming chat request"""

    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The user's message to the agent."
        
    )
    thread_id: str = Field(
        default="default",
        description="The ID of the conversation thread."
    )


class ChatResponse(BaseModel):
    """Outgoing chat response"""

    response: str
    thread_id: str
    model_used: str
    cached: bool = False
    processing_time_ms: float
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    


class HealthResponse(BaseModel):
    """Health check response model"""

    status: str = "healthy"
    environment: str
    version: str = "1.0.0"
    checks: dict[str, str] = Field(default_factory=dict)
    

class MetricResponse(BaseModel):
    """Metrics endpoint model"""

    total_requests: int
    total_errors: int
    error_rate: str
    avg_latency_ms: float
    cache_hit_rate: str
    total_input_tokens: int
    total_output_tokens: int
    

class ErrorResponse(BaseModel):
    """Error response model"""

    error: str
    detail: str | None = None
    request_id: str | None = None