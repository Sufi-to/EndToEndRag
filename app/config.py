"""
This module contains the configuration settings for the application.
It uses Pydantic's BaseSettings to load settings from environment variables."""


from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    #LLM settings.

    # gemini_api_key: str = Field(
    #     validation_alias=AliasChoices(
    #         "GEMINI_API_KEY",
    #         "gemini_api_key",
    #         "GOOGLE_API_KEY",
    #         "google_api_key",
    #     )
    # )
    gemini_api_key: str 
    primary_model: str = "gemini-2.5-flash-lite"
    fallback_model: str = "gemini-2.5-flash-lite"
    
    # LangSmith settings.
    langsmith_api_key: str
    langsmith_endpoint: str
    langsmith_project: str 
    langsmith_tracing: str   
    
    #app Environment settings. 
    app_env: str = "development"
    log_level: str = "INFO"
    rate_limit: str = "20/minute"
    cache_ttl_seconds: int = 300
    max_retries: int = 3
    
    model_config = {
        "env_file": ".env",
        "env_ignore_empty": True,
        "extra": "ignore",
    }

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

@lru_cache
def get_settings() -> Settings:
    """settings are loaded once and cached for the lifetime of the application."""
    return Settings() 