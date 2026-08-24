"""Unified multi-provider LLM orchestration client supporting Ollama and Cloud fallbacks."""

import time
import json
from typing import List, Dict, Any, Optional, Iterator
import httpx
from openai import OpenAI

from codetracex.config.settings import Settings, get_settings
from codetracex.core.exceptions import (
    ModelProviderError,
    OllamaConnectionError,
    ModelNotFoundError,
)
from codetracex.core.logger import logger
from codetracex.models.base import (
    BaseLLMClient,
    ChatMessage,
    LLMResponse,
    TokenUsage,
)


class OllamaProvider(BaseLLMClient):
    """Local Ollama LLM provider implementation."""

    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def is_available(self) -> bool:
        """Check if Ollama server is running."""
        try:
            with httpx.Client(timeout=3.0) as client:
                res = client.get(f"{self.base_url}/api/tags")
                return res.status_code == 200
        except Exception:
            return False

    def list_models(self) -> List[str]:
        """List all models currently installed in Ollama."""
        try:
            with httpx.Client(timeout=5.0) as client:
                res = client.get(f"{self.base_url}/api/tags")
                if res.status_code == 200:
                    data = res.json()
                    return [m["name"] for m in data.get("models", [])]
                return []
        except Exception as e:
            logger.warning(f"Failed to list Ollama models: {e}")
            return []

    def chat(
        self,
        messages: List[ChatMessage],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        settings = get_settings()
        selected_model = model or settings.default_model
        temp = temperature if temperature is not None else settings.temperature

        payload = {
            "model": selected_model,
            "messages": [m.to_dict() for m in messages],
            "stream": False,
            "options": {
                "temperature": temp,
            }
        }
        if max_tokens:
            payload["options"]["num_predict"] = max_tokens

        start_time = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(f"{self.base_url}/api/chat", json=payload)
                if response.status_code == 404:
                    raise ModelNotFoundError(f"Model '{selected_model}' not found in Ollama. Pull it with `ollama pull {selected_model}`.")
                response.raise_for_status()
                data = response.json()
        except httpx.ConnectError as e:
            raise OllamaConnectionError(f"Could not connect to Ollama at {self.base_url}. Ensure Ollama is running.") from e
        except Exception as e:
            if not isinstance(e, ModelProviderError):
                raise ModelProviderError(f"Ollama inference error: {str(e)}") from e
            raise

        elapsed = time.perf_counter() - start_time
        msg_content = data.get("message", {}).get("content", "")
        
        # Ollama returns token count metrics directly
        prompt_tokens = data.get("prompt_eval_count", 0)
        completion_tokens = data.get("eval_count", 0)
        eval_duration_ns = data.get("eval_duration", 0)
        
        if eval_duration_ns > 0:
            tokens_per_sec = round(completion_tokens / (eval_duration_ns / 1e9), 2)
        elif elapsed > 0 and completion_tokens > 0:
            tokens_per_sec = round(completion_tokens / elapsed, 2)
        else:
            tokens_per_sec = 0.0

        return LLMResponse(
            content=msg_content,
            model=selected_model,
            provider="ollama",
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            latency_seconds=round(elapsed, 3),
            tokens_per_second=tokens_per_sec,
            finish_reason=data.get("done_reason", "stop"),
            raw_response=data,
        )

    def stream_chat(
        self,
        messages: List[ChatMessage],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        settings = get_settings()
        selected_model = model or settings.default_model
        temp = temperature if temperature is not None else settings.temperature

        payload = {
            "model": selected_model,
            "messages": [m.to_dict() for m in messages],
            "stream": True,
            "options": {"temperature": temp}
        }
        if max_tokens:
            payload["options"]["num_predict"] = max_tokens

        try:
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                    if response.status_code == 404:
                        raise ModelNotFoundError(f"Model '{selected_model}' not found in Ollama.")
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if line:
                            chunk = json.loads(line)
                            delta = chunk.get("message", {}).get("content", "")
                            if delta:
                                yield delta
        except httpx.ConnectError as e:
            raise OllamaConnectionError(f"Could not connect to Ollama at {self.base_url}.") from e


class OpenAICompatibleProvider(BaseLLMClient):
    """Generic OpenAI-compatible provider (Groq, DeepSeek, Gemini, OpenAI)."""

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        provider_name: str = "openai",
        timeout: float = 60.0
    ):
        self.provider_name = provider_name
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def is_available(self) -> bool:
        return bool(self.api_key and len(self.api_key.strip()) > 0)

    def chat(
        self,
        messages: List[ChatMessage],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        settings = get_settings()
        selected_model = model or "gpt-4o-mini"
        temp = temperature if temperature is not None else settings.temperature

        formatted_messages = [m.to_dict() for m in messages]
        start_time = time.perf_counter()
        try:
            res = self.client.chat.completions.create(
                model=selected_model,
                messages=formatted_messages,
                temperature=temp,
                max_tokens=max_tokens or settings.max_tokens,
                **kwargs
            )
        except Exception as e:
            raise ModelProviderError(f"{self.provider_name.upper()} API error: {str(e)}") from e

        elapsed = time.perf_counter() - start_time
        content = res.choices[0].message.content or ""
        usage = res.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else (prompt_tokens + completion_tokens)
        tps = round(completion_tokens / elapsed, 2) if elapsed > 0 else 0.0

        return LLMResponse(
            content=content,
            model=selected_model,
            provider=self.provider_name,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
            latency_seconds=round(elapsed, 3),
            tokens_per_second=tps,
            finish_reason=res.choices[0].finish_reason,
            raw_response=res.model_dump(),
        )

    def stream_chat(
        self,
        messages: List[ChatMessage],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        settings = get_settings()
        selected_model = model or "gpt-4o-mini"
        temp = temperature if temperature is not None else settings.temperature
        formatted_messages = [m.to_dict() for m in messages]

        try:
            stream = self.client.chat.completions.create(
                model=selected_model,
                messages=formatted_messages,
                temperature=temp,
                max_tokens=max_tokens or settings.max_tokens,
                stream=True,
                **kwargs
            )
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise ModelProviderError(f"{self.provider_name.upper()} streaming error: {str(e)}") from e


class LLMClient(BaseLLMClient):
    """Unified Orchestrator for all LLM interactions with multi-provider routing & fallback."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.ollama = OllamaProvider(
            base_url=self.settings.ollama_base_url,
            timeout=self.settings.timeout_seconds
        )
        self.providers: Dict[str, BaseLLMClient] = {
            "ollama": self.ollama
        }

        # Initialize cloud providers if API keys exist
        if self.settings.groq_api_key:
            self.providers["groq"] = OpenAICompatibleProvider(
                api_key=self.settings.groq_api_key,
                base_url=self.settings.groq_base_url,
                provider_name="groq",
                timeout=self.settings.timeout_seconds
            )
        if self.settings.openai_api_key:
            self.providers["openai"] = OpenAICompatibleProvider(
                api_key=self.settings.openai_api_key,
                provider_name="openai",
                timeout=self.settings.timeout_seconds
            )
        if self.settings.deepseek_api_key:
            self.providers["deepseek"] = OpenAICompatibleProvider(
                api_key=self.settings.deepseek_api_key,
                base_url=self.settings.deepseek_base_url,
                provider_name="deepseek",
                timeout=self.settings.timeout_seconds
            )
        if self.settings.gemini_api_key:
            self.providers["gemini"] = OpenAICompatibleProvider(
                api_key=self.settings.gemini_api_key,
                base_url=self.settings.gemini_base_url,
                provider_name="gemini",
                timeout=self.settings.timeout_seconds
            )

    def is_available(self) -> bool:
        """Check if any backend provider is available."""
        return any(provider.is_available() for provider in self.providers.values())

    def _resolve_provider_and_model(self, model_identifier: Optional[str]) -> tuple[BaseLLMClient, str]:
        """Parse 'provider/model_name' or choose default provider."""
        if not model_identifier:
            # Default to Ollama
            if self.ollama.is_available():
                return self.ollama, self.settings.default_model
            # Fallback to available cloud provider
            for name, prov in self.providers.items():
                if name != "ollama" and prov.is_available():
                    logger.info(f"Ollama unavailable, falling back to {name}")
                    return prov, "gpt-4o-mini"
            return self.ollama, self.settings.default_model

        if "/" in model_identifier:
            provider_prefix, model_name = model_identifier.split("/", 1)
            provider_prefix = provider_prefix.lower()
            if provider_prefix in self.providers:
                return self.providers[provider_prefix], model_name
            raise ModelProviderError(f"Unknown provider '{provider_prefix}'. Available: {list(self.providers.keys())}")

        # If model starts with gpt-, claude-, or groq patterns
        if model_identifier.startswith("gpt-") and "openai" in self.providers:
            return self.providers["openai"], model_identifier
        if ("llama" in model_identifier or "mixtral" in model_identifier) and "groq" in self.providers:
            return self.providers["groq"], model_identifier

        # Default to Ollama for local model names like qwen2.5-coder:3b
        return self.ollama, model_identifier

    def chat(
        self,
        messages: List[ChatMessage],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        provider, model_name = self._resolve_provider_and_model(model)
        return provider.chat(
            messages=messages,
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

    def stream_chat(
        self,
        messages: List[ChatMessage],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        provider, model_name = self._resolve_provider_and_model(model)
        return provider.stream_chat(
            messages=messages,
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Helper for single-prompt text generation."""
        messages = []
        if system_prompt:
            messages.append(ChatMessage(role="system", content=system_prompt))
        messages.append(ChatMessage(role="user", content=prompt))
        return self.chat(messages=messages, model=model, **kwargs)
