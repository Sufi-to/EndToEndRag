import pytest
from pydantic import ValidationError

from app.config import Settings
from app.models import ChatRequest


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)


def test_starts_without_any_secrets():
    settings = Settings(_env_file=None)
    assert settings.gemini_api_key is None
    assert settings.langsmith_tracing is False


@pytest.mark.parametrize("name", ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
def test_either_key_name_works_and_is_not_printed(monkeypatch, name):
    monkeypatch.setenv(name, "s3cret")
    settings = Settings(_env_file=None)
    assert settings.gemini_api_key.get_secret_value() == "s3cret"
    assert "s3cret" not in repr(settings)


def test_fallback_is_a_different_model():
    settings = Settings(_env_file=None)
    assert settings.primary_model != settings.fallback_model


def test_each_request_gets_its_own_thread_by_default():
    assert ChatRequest(message="a").thread_id != ChatRequest(message="a").thread_id


@pytest.mark.parametrize("body", [{"message": ""}, {"message": "hi", "thread_id": "demo-1"}])
def test_invalid_requests(body):
    with pytest.raises(ValidationError):
        ChatRequest(**body)
