"""Unit tests for embedding providers and batch processing."""

import pytest
from unittest.mock import MagicMock, patch
from codetracex.config.settings import Settings
from codetracex.models.base import EmbeddingResponse
from codetracex.models.embedding_client import EmbeddingClient, OllamaEmbeddingProvider


def test_embedding_response_schema():
    resp = EmbeddingResponse(
        embeddings=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        model="nomic-embed-text",
        provider="ollama",
        dimension=3,
        latency_seconds=0.015,
        num_items=2,
    )
    assert len(resp.embeddings) == 2
    assert resp.dimension == 3
    assert resp.num_items == 2


def test_ollama_embedding_mock():
    provider = OllamaEmbeddingProvider(base_url="http://localhost:11434")
    
    mock_batch_data = {
        "embeddings": [
            [0.1] * 768,
            [0.2] * 768
        ]
    }

    with patch("httpx.Client.post") as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = mock_batch_data
        mock_post.return_value = mock_response

        res = provider.embed_texts(["def foo(): pass", "def bar(): pass"])
        assert len(res.embeddings) == 2
        assert res.dimension == 768
        assert res.num_items == 2


def test_embedding_client_query_embed():
    provider = OllamaEmbeddingProvider(base_url="http://localhost:11434")
    mock_data = {"embeddings": [[0.5] * 384]}
    
    with patch("httpx.Client.post") as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = mock_data
        mock_post.return_value = mock_response

        vec = provider.embed_query("query text")
        assert len(vec) == 384
