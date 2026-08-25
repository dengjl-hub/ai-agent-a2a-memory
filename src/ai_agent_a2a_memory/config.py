"""Configuration for A2A + Memory project."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # A2A Server
    a2a_server_host: str = "0.0.0.0"
    a2a_server_port: int = 8003
    a2a_base_url: str = "http://localhost:8003"

    # LLM (optional)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"

    # Memory
    memory_db_path: str = "./data/memory.db"
    memory_vector_dim: int = 384
    memory_max_events: int = 10000
    memory_compression_threshold: int = 50
    memory_summary_interval: int = 20

    # Embedding
    embedding_provider: str = "simple"
    embedding_api_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "bge-small-zh-v1.5"


settings = Settings()
