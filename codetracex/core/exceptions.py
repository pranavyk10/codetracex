"""Custom exceptions hierarchy for CodeTraceX."""

class CodeTraceXError(Exception):
    """Base exception for all CodeTraceX operations."""
    pass


class ConfigurationError(CodeTraceXError):
    """Raised when configuration parameters or environment variables are invalid."""
    pass


class ModelProviderError(CodeTraceXError):
    """Raised when an LLM or Embedding provider fails to respond."""
    pass


class OllamaConnectionError(ModelProviderError):
    """Raised when local Ollama daemon is unreachable."""
    pass


class ModelNotFoundError(ModelProviderError):
    """Raised when the requested model is not found in the provider."""
    pass


class EmbeddingError(CodeTraceXError):
    """Raised when embedding generation fails."""
    pass


class EmbeddingDimensionMismatchError(EmbeddingError):
    """Raised when generated embedding dimension differs from configured dimension."""
    pass


class HardwareDetectionError(CodeTraceXError):
    """Raised when hardware detection encounters an unrecoverable failure."""
    pass
