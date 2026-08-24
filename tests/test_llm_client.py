"""Unit tests for LLM providers, unified orchestration, and routing."""

import pytest
from unittest.mock import MagicMock, patch
from codetracex.config.settings import Settings
from codetracex.models.base import ChatMessage, TokenUsage, LLMResponse
from codetracex.models.llm_client import LLMClient, OllamaProvider, OpenAICompatibleProvider
from codetracex.core.exceptions import ModelNotFoundError, OllamaConnectionError


def test_chat_message_schema():
    msg = ChatMessage(role="user", content="Hello CodeTraceX")
    assert msg.role == "user"
    assert msg.content == "Hello CodeTraceX"
    assert msg.to_dict() == {"role": "user", "content": "Hello CodeTraceX"}


def test_token_usage_and_llm_response():
    usage = TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    resp = LLMResponse(
        content="def hello(): pass",
        model="qwen2.5-coder:3b",
        provider="ollama",
        usage=usage,
        latency_seconds=0.5,
        tokens_per_second=40.0,
    )
    assert resp.content == "def hello(): pass"
    assert resp.tokens_per_second == 40.0
    assert resp.usage.total_tokens == 30


def test_llm_client_routing():
    settings = Settings(
        groq_api_key="gsk_mock_key",
        openai_api_key="sk_mock_key",
    )
    client = LLMClient(settings=settings)

    # Route with explicit provider prefix
    prov, model = client._resolve_provider_and_model("groq/llama-3.3-70b-versatile")
    assert isinstance(prov, OpenAICompatibleProvider)
    assert prov.provider_name == "groq"
    assert model == "llama-3.3-70b-versatile"

    # Route with OpenAI prefix
    prov, model = client._resolve_provider_and_model("openai/gpt-4o")
    assert isinstance(prov, OpenAICompatibleProvider)
    assert prov.provider_name == "openai"
    assert model == "gpt-4o"

    # Route standard local model name
    prov, model = client._resolve_provider_and_model("qwen2.5-coder:3b")
    assert isinstance(prov, OllamaProvider)
    assert model == "qwen2.5-coder:3b"


def test_ollama_provider_mock_chat():
    provider = OllamaProvider(base_url="http://localhost:11434")
    
    mock_resp_data = {
        "message": {"role": "assistant", "content": "def add(a, b): return a + b"},
        "prompt_eval_count": 15,
        "eval_count": 25,
        "eval_duration": 500_000_000, # 0.5s -> 50 t/s
        "done_reason": "stop"
    }

    with patch("httpx.Client.post") as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = mock_resp_data
        mock_post.return_value = mock_response

        res = provider.chat([ChatMessage(role="user", content="add function")])
        assert res.content == "def add(a, b): return a + b"
        assert res.usage.prompt_tokens == 15
        assert res.usage.completion_tokens == 25
        assert res.tokens_per_second == 50.0
        assert res.provider == "ollama"
