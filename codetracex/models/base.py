"""Base models, abstract interfaces, and schema definitions for LLMs and Embeddings."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Iterator, AsyncIterator
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Chat message schema."""
    role: str = Field(description="Role of the author: system, user, assistant")
    content: str = Field(description="Message text content")

    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


class TokenUsage(BaseModel):
    """Token consumption and inference metrics."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    """Standardized response from any LLM provider."""
    content: str
    model: str
    provider: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_seconds: float = 0.0
    tokens_per_second: float = 0.0
    finish_reason: Optional[str] = None
    raw_response: Optional[Dict[str, Any]] = None


class EmbeddingResponse(BaseModel):
    """Standardized response from any embedding provider."""
    embeddings: List[List[float]]
    model: str
    provider: str
    dimension: int
    latency_seconds: float = 0.0
    num_items: int = 0


class BaseLLMClient(ABC):
    """Abstract interface for LLM providers."""

    @abstractmethod
    def chat(
        self,
        messages: List[ChatMessage],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Execute chat completion synchronously."""
        pass

    @abstractmethod
    def stream_chat(
        self,
        messages: List[ChatMessage],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        """Stream chat tokens synchronously."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if provider backend is reachable and ready."""
        pass


class BaseEmbeddingClient(ABC):
    """Abstract interface for embedding providers."""

    @abstractmethod
    def embed_texts(self, texts: List[str], model: Optional[str] = None) -> EmbeddingResponse:
        """Generate dense embeddings for a list of text strings."""
        pass

    @abstractmethod
    def embed_query(self, text: str, model: Optional[str] = None) -> List[float]:
        """Generate dense embedding for a single search query."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if embedding provider is reachable."""
        pass
