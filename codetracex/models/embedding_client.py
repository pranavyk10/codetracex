"""Unified embedding generation client supporting Ollama, Sentence-Transformers, and Cloud APIs."""

import time
from typing import List, Optional, Any
import httpx

from codetracex.config.settings import Settings, get_settings
from codetracex.core.exceptions import (
    EmbeddingError,
    EmbeddingDimensionMismatchError,
    OllamaConnectionError,
)
from codetracex.core.logger import logger
from codetracex.models.base import BaseEmbeddingClient, EmbeddingResponse


class OllamaEmbeddingProvider(BaseEmbeddingClient):
    """Local Ollama Embedding Provider."""

    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def is_available(self) -> bool:
        try:
            with httpx.Client(timeout=3.0) as client:
                res = client.get(f"{self.base_url}/api/tags")
                return res.status_code == 200
        except Exception:
            return False

    def embed_texts(self, texts: List[str], model: Optional[str] = None) -> EmbeddingResponse:
        if not texts:
            return EmbeddingResponse(
                embeddings=[],
                model=model or "none",
                provider="ollama",
                dimension=0,
                latency_seconds=0.0,
                num_items=0
            )

        settings = get_settings()
        selected_model = model or settings.embedding_model
        start_time = time.perf_counter()

        embeddings: List[List[float]] = []
        try:
            with httpx.Client(timeout=self.timeout) as client:
                # Try modern /api/embed batch endpoint first
                batch_payload = {"model": selected_model, "input": texts}
                res = client.post(f"{self.base_url}/api/embed", json=batch_payload)
                if res.status_code == 200:
                    data = res.json()
                    embeddings = data.get("embeddings", [])
                else:
                    # Fallback to sequential /api/embeddings endpoint
                    for text in texts:
                        single_payload = {"model": selected_model, "prompt": text}
                        s_res = client.post(f"{self.base_url}/api/embeddings", json=single_payload)
                        s_res.raise_for_status()
                        embeddings.append(s_res.json().get("embedding", []))
        except httpx.ConnectError as e:
            raise OllamaConnectionError(f"Failed to connect to Ollama at {self.base_url}") from e
        except Exception as e:
            raise EmbeddingError(f"Ollama embedding error: {str(e)}") from e

        elapsed = time.perf_counter() - start_time
        dim = len(embeddings[0]) if embeddings else 0

        return EmbeddingResponse(
            embeddings=embeddings,
            model=selected_model,
            provider="ollama",
            dimension=dim,
            latency_seconds=round(elapsed, 4),
            num_items=len(texts),
        )

    def embed_query(self, text: str, model: Optional[str] = None) -> List[float]:
        res = self.embed_texts([text], model=model)
        if not res.embeddings:
            raise EmbeddingError("Failed to generate embedding for query")
        return res.embeddings[0]


class SentenceTransformerEmbeddingProvider(BaseEmbeddingClient):
    """Local PyTorch / HuggingFace Sentence-Transformers provider (Zero-daemon fallback)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str = "auto"):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                device = self.device
                if device == "auto":
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info(f"Loading SentenceTransformer '{self.model_name}' on device '{device}'...")
                self._model = SentenceTransformer(self.model_name, device=device)
            except Exception as e:
                raise EmbeddingError(f"Failed to load SentenceTransformer '{self.model_name}': {e}") from e

    def is_available(self) -> bool:
        try:
            import sentence_transformers  # noqa: F401
            return True
        except ImportError:
            return False

    def embed_texts(self, texts: List[str], model: Optional[str] = None) -> EmbeddingResponse:
        if not texts:
            return EmbeddingResponse(
                embeddings=[],
                model=self.model_name,
                provider="sentence_transformers",
                dimension=0,
                latency_seconds=0.0,
                num_items=0
            )

        self._load_model()
        start_time = time.perf_counter()
        try:
            vectors = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            embeddings = vectors.tolist()
        except Exception as e:
            raise EmbeddingError(f"SentenceTransformer encoding error: {str(e)}") from e

        elapsed = time.perf_counter() - start_time
        dim = len(embeddings[0]) if embeddings else 0

        return EmbeddingResponse(
            embeddings=embeddings,
            model=self.model_name,
            provider="sentence_transformers",
            dimension=dim,
            latency_seconds=round(elapsed, 4),
            num_items=len(texts),
        )

    def embed_query(self, text: str, model: Optional[str] = None) -> List[float]:
        res = self.embed_texts([text], model=model)
        return res.embeddings[0]


class EmbeddingClient(BaseEmbeddingClient):
    """Unified embedding orchestrator with provider selection and fallback."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.ollama = OllamaEmbeddingProvider(
            base_url=self.settings.ollama_base_url,
            timeout=self.settings.timeout_seconds
        )
        self.sentence_transformer = SentenceTransformerEmbeddingProvider(
            model_name="BAAI/bge-small-en-v1.5",
            device=self.settings.device
        )

    def is_available(self) -> bool:
        return self.ollama.is_available() or self.sentence_transformer.is_available()

    def _get_provider(self, provider_override: Optional[str] = None) -> BaseEmbeddingClient:
        provider_name = provider_override or self.settings.embedding_provider
        if provider_name == "ollama":
            if self.ollama.is_available():
                return self.ollama
            logger.warning("Ollama not reachable for embeddings, falling back to local SentenceTransformers.")
            return self.sentence_transformer
        elif provider_name == "sentence_transformers":
            return self.sentence_transformer
        return self.ollama

    def embed_texts(
        self,
        texts: List[str],
        model: Optional[str] = None,
        provider: Optional[str] = None
    ) -> EmbeddingResponse:
        active_provider = self._get_provider(provider)
        return active_provider.embed_texts(texts, model=model)

    def embed_query(
        self,
        text: str,
        model: Optional[str] = None,
        provider: Optional[str] = None
    ) -> List[float]:
        active_provider = self._get_provider(provider)
        return active_provider.embed_query(text, model=model)
