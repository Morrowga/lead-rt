"""Typed application settings, loaded from environment / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """All app config in one place. Read once at startup, then reused."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Database ─────────────────────────────────────────────────────
    database_url: str = Field(..., description="Async URL used by FastAPI/SQLAlchemy")
    database_url_sync: str = Field(..., description="Sync URL used by Alembic")

    # ── Auth ─────────────────────────────────────────────────────────
    jwt_secret: str = Field(..., min_length=32)
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7  # 7 days

    # ── Anthropic ────────────────────────────────────────────────────
    anthropic_api_key: str = Field(..., min_length=10)
    claude_model_haiku: str = "claude-haiku-4-5-20251001"
    claude_model_sonnet: str = "claude-sonnet-4-6"

    # ── Embeddings ───────────────────────────────────────────────────
    embedding_provider: Literal["local", "voyage"] = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    voyage_api_key: str = ""

    # ── Collector credentials (optional until Phase 1+) ──────────────
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "intent-dashboard/0.1"
    github_token: str = ""
    youtube_api_key: str = ""
    google_cse_api_key: str = ""
    google_cse_id: str = ""

    # ── App ──────────────────────────────────────────────────────────
    app_env: Literal["development", "staging", "production"] = "development"
    cors_origins: str = "http://localhost:3000"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # ── Computed / validated ─────────────────────────────────────────
    @field_validator("cors_origins")
    @classmethod
    def _split_origins_ok(cls, v: str) -> str:
        # Stored as comma-separated string; parsed by the consumer when needed.
        return v.strip()

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @field_validator("voyage_api_key")
    @classmethod
    def _voyage_key_required_when_selected(cls, v: str, info) -> str:
        provider = info.data.get("embedding_provider")
        if provider == "voyage" and not v:
            raise ValueError("VOYAGE_API_KEY is required when EMBEDDING_PROVIDER=voyage")
        return v

    @property
    def is_dev(self) -> bool:
        return self.app_env == "development"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor — settings are loaded exactly once per process."""
    return Settings()  # type: ignore[call-arg]