"""Application configuration via environment variables."""

from datetime import date
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_embed_model: str = "text-embedding-004"

    csv_path: Path = Path("suppliers.csv")
    storage_dir: Path = Path("storage")

    similarity_top_k: int = 8
    min_similarity_score: float = 0.35

    reference_date: Optional[date] = None


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
