"""
Configuration management using pydantic-settings.
All settings are loaded from environment variables (or .env file in development).
"""
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # DeepSeek API
    deepseek_api_key: str
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_chat_model: str = "deepseek-chat"       # V3
    deepseek_reasoner_model: str = "deepseek-reasoner"  # R1

    # Context window management
    max_context_messages: int = 40  # sliding window (system prompt not counted)
    max_response_tokens: int = 4096

    # File handling
    max_file_size_mb: int = 15
    max_files_per_session: int = 5

    # Rate limiting (per IP, per minute)
    rate_limit_per_minute: int = 20

    # Session TTL
    session_ttl_hours: int = 24

    # Server
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
