"""Configuration management module for CodeTraceX."""

from typing import Optional, Literal
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global configuration settings for CodeTraceX."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="CODETRACEX_",
        extra="ignore",
        populate_by_name=True,
    )

    # Local Ollama Settings
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL for local Ollama server"
    )
    default_model: str = Field(
        default="qwen2.5-coder:3b",
        description="Default fast LLM for AST parsing, routing, and quick generation"
    )
    reasoning_model: str = Field(
        default="qwen2.5-coder:7b",
        description="Reasoning LLM for deep codebase analysis and impact tracing"
    )

    # Embedding Settings
    embedding_provider: Literal["ollama", "sentence_transformers", "openai"] = Field(
        default="ollama",
        description="Provider for generating vector embeddings"
    )
    embedding_model: str = Field(
        default="nomic-embed-text",
        description="Embedding model name (Ollama or HuggingFace identifier)"
    )
    embedding_dimension: int = Field(
        default=768,
        description="Embedding vector dimensions"
    )

    # Cloud Provider API Keys (Optional fallbacks)
    groq_api_key: Optional[str] = Field(default=None, alias="GROQ_API_KEY")
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    deepseek_api_key: Optional[str] = Field(default=None, alias="DEEPSEEK_API_KEY")

    # Cloud Base URLs (OpenAI-compatible endpoints)
    groq_base_url: str = "https://api.groq.com/openai/v1"
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"

    # Inference Parameters
    temperature: float = 0.1
    max_tokens: int = 2048
    context_window: int = 8192
    timeout_seconds: float = 60.0
    max_retries: int = 3

    # Storage & Cache Paths
    cache_dir: Path = Path.home() / ".codetracex" / "cache"
    data_dir: Path = Path.home() / ".codetracex" / "data"

    # Hardware settings
    device: Literal["auto", "cuda", "cpu"] = "auto"


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Retrieve singleton configuration instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.cache_dir.mkdir(parents=True, exist_ok=True)
        _settings.data_dir.mkdir(parents=True, exist_ok=True)
    return _settings


def reset_settings() -> None:
    """Reset configuration instance (useful for unit tests)."""
    global _settings
    _settings = None
