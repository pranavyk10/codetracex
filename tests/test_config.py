"""Unit tests for configuration management."""

import os
import pytest
from codetracex.config.settings import Settings, get_settings, reset_settings


def test_default_settings():
    reset_settings()
    settings = get_settings()
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.default_model == "qwen2.5-coder:3b"
    assert settings.reasoning_model == "qwen2.5-coder:7b"
    assert settings.embedding_model == "nomic-embed-text"
    assert settings.embedding_dimension == 768
    assert settings.temperature == 0.1
    assert settings.cache_dir.exists()


def test_env_override(monkeypatch):
    reset_settings()
    monkeypatch.setenv("CODETRACEX_DEFAULT_MODEL", "custom-model:latest")
    monkeypatch.setenv("CODETRACEX_TEMPERATURE", "0.7")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_12345")
    
    settings = Settings()
    assert settings.default_model == "custom-model:latest"
    assert settings.temperature == 0.7
    assert settings.groq_api_key == "gsk_test_12345"
    reset_settings()
