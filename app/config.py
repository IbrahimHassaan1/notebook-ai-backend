from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    htr_model_dir: str = "./models"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"

    beam_width: int = 5
    lex_margin: float = 3.0
    lex_max_edit: int = 2
    lex_min_len: int = 3

    cors_origins: list[str] = ["*"]  # tighten before shipping


@lru_cache
def get_settings() -> Settings:
    return Settings()
