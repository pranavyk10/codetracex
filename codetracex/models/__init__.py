"""Models package exposing unified LLM and Embedding clients."""

from codetracex.models.base import (
    ChatMessage,
    TokenUsage,
    LLMResponse,
    EmbeddingResponse,
    BaseLLMClient,
    BaseEmbeddingClient,
)
from codetracex.models.llm_client import (
    LLMClient,
    OllamaProvider,
    OpenAICompatibleProvider,
)
from codetracex.models.embedding_client import (
    EmbeddingClient,
    OllamaEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)

__all__ = [
    "ChatMessage",
    "TokenUsage",
    "LLMResponse",
    "EmbeddingResponse",
    "BaseLLMClient",
    "BaseEmbeddingClient",
    "LLMClient",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "EmbeddingClient",
    "OllamaEmbeddingProvider",
    "SentenceTransformerEmbeddingProvider",
]
