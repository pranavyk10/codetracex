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

    # Retrieval & Reranker Settings (Phase 4)
    reranker_model: str = Field(
        default="BAAI/bge-reranker-small",
        description="Cross-encoder reranker model identifier"
    )
    retrieval_top_k: int = Field(
        default=10,
        description="Number of top candidates to retrieve and return"
    )
    rrf_k: int = Field(
        default=60,
        description="Reciprocal Rank Fusion smoothing constant k"
    )
    graph_expansion_hops: int = Field(
        default=1,
        description="Default number of graph neighbor expansion hops (1 or 2)"
    )
    graph_expansion_decay: float = Field(
        default=0.75,
        description="Score decay factor per graph expansion hop"
    )
    context_max_tokens: int = Field(
        default=4096,
        description="Maximum token budget for packed prompt context window"
    )

    # Storage & Cache Paths
    cache_dir: Path = Path.home() / ".codetracex" / "cache"
    data_dir: Path = Path.home() / ".codetracex" / "data"

    @property
    def lancedb_dir(self) -> Path:
        p = self.data_dir / "lancedb"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def kuzu_dir(self) -> Path:
        p = self.data_dir / "kuzu"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "codetracex_bm25.db"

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
        _ = _settings.lancedb_dir
        _ = _settings.kuzu_dir
    return _settings


def reset_settings() -> None:
    """Reset configuration instance (useful for unit tests)."""
    global _settings
    _settings = None
