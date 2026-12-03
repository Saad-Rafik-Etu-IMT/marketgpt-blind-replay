"""Configuration for the textual-context module."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

MODULE_DIR = Path(__file__).resolve().parent


class TextualContextSettings(BaseSettings):
    """Settings loaded from textual_context/.env and environment variables."""

    model_config = SettingsConfigDict(
        env_file=MODULE_DIR / ".env",
        env_prefix="MRTL_",
        extra="ignore",
    )

    finnhub_api_key: SecretStr
    finnhub_base_url: str = "https://finnhub.io/api/v1"


@lru_cache(maxsize=1)
def get_settings() -> TextualContextSettings:
    """Return cached textual-context settings."""
    return TextualContextSettings()