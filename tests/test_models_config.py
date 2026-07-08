from datetime import datetime

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.models import ChatRequest, ChatResponse, HealthResponse


def test_chat_request_rejects_empty_message() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="")


def test_chat_response_generates_datetime_timestamp() -> None:
    response = ChatResponse(
        response="ok",
        thread_id="thread-1",
        model_used="test-model",
        processing_time_ms=12.5,
    )

    assert isinstance(response.timestamp, datetime)


def test_health_response_uses_environment_field_and_accepts_legacy_typo() -> None:
    current = HealthResponse(environment="development")
    legacy = HealthResponse(enviroment="development")

    assert current.environment == "development"
    assert legacy.environment == "development"
    assert "environment" in current.model_dump()
    assert "enviroment" not in current.model_dump()


def test_settings_is_production_property() -> None:
    settings = Settings(
        gemini_api_key="gemini-key",
        langsmith_api_key="langsmith-key",
        langsmith_endpoint="https://api.smith.langchain.com",
        langsmith_project="endtoendrag",
        app_env="production",
    )

    assert settings.is_production is True


def test_settings_requires_missing_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "GEMINI_API_KEY",
        "gemini_api_key",
        "GOOGLE_API_KEY",
        "google_api_key",
        "LANGSMITH_API_KEY",
        "langsmith_api_key",
        "LANGSMITH_ENDPOINT",
        "langsmith_endpoint",
        "LANGSMITH_PROJECT",
        "langsmith_project",
    ):
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_accepts_google_api_key_alias() -> None:
    settings = Settings(
        google_api_key="google-key",
        langsmith_api_key="langsmith-key",
        langsmith_endpoint="https://api.smith.langchain.com",
        langsmith_project="endtoendrag",
    )

    assert settings.gemini_api_key == "google-key"