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


class StorageError(CodeTraceXError):
    """Base exception for all storage engine operations."""
    pass


class LexicalStoreError(StorageError):
    """Raised when SQLite BM25 / FTS operations fail."""
    pass


class VectorStoreError(StorageError):
    """Raised when LanceDB vector storage operations fail."""
    pass


class GraphError(StorageError):
    """Raised when KùzuDB graph operations or Cypher queries fail."""
    pass


class ResolutionError(CodeTraceXError):
    """Raised when call graph or route resolution fails."""
    pass
