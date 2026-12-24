from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded strictly from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="postgresql+psycopg://truthgraph:truthgraph@localhost:5432/truthgraph",
        repr=False,
    )
    llm_provider: str = "gemini"
    gemini_api_key: str | None = Field(default=None, repr=False)
    openai_api_key: str | None = Field(default=None, repr=False)
    ollama_base_url: str = "http://localhost:11434"
    github_token: str | None = Field(default=None, repr=False)

    nli_model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"

    t_support: float = 0.75
    t_contradict: float = 0.70
    t_uncertain: float = 0.45
    t_claim_match: float = 0.75


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
