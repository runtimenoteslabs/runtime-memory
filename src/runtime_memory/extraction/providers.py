"""LLM providers for memory extraction.

Anthropic remains one option. OpenAI-compatible endpoints (OpenAI, OpenRouter,
and any server that speaks Chat Completions) use ``httpx`` from the base
install and do not need the Anthropic SDK.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from runtime_memory.core.logging import get_logger

logger = get_logger(__name__)

EXTRACTION_PROVIDER_ENV = "RUNTIME_MEMORY_EXTRACTION_PROVIDER"
EXTRACTION_BASE_URL_ENV = "RUNTIME_MEMORY_EXTRACTION_BASE_URL"
EXTRACTION_API_KEY_ENV = "RUNTIME_MEMORY_EXTRACTION_API_KEY"

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass
class LLMResponse:
    """Text and usage from one extraction call."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"

    @property
    def truncated(self) -> bool:
        return self.stop_reason in {"max_tokens", "length"}


class ExtractionProvider(Protocol):
    """One way to turn a system+user prompt into JSON text."""

    name: str
    supports_temperature: bool

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Return the model's text reply."""
        ...


def default_extraction_provider_name(model: str | None = None) -> str:
    """``anthropic`` or ``openai``.

    Unset ``RUNTIME_MEMORY_EXTRACTION_PROVIDER`` is OpenAI-compatible (httpx).
    ``auto`` uses Anthropic only when the model id looks like Claude.
    """
    raw = os.environ.get(EXTRACTION_PROVIDER_ENV, "").strip().lower() or "openai"
    if raw in {"anthropic", "openai"}:
        return raw
    model_id = (model or os.environ.get("RUNTIME_MEMORY_EXTRACTION_MODEL", "")).strip().lower()
    if model_id.startswith("claude"):
        return "anthropic"
    return "openai"


def openai_base_url() -> str:
    """Chat Completions base URL, without a trailing slash."""
    configured = os.environ.get(EXTRACTION_BASE_URL_ENV, "").strip()
    if configured:
        return configured.rstrip("/")
    if os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        return OPENROUTER_BASE_URL
    return DEFAULT_OPENAI_BASE_URL


def openai_api_key() -> str | None:
    """Key for an OpenAI-compatible endpoint, or None."""
    for name in (EXTRACTION_API_KEY_ENV, "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def extraction_unavailable_reason(model: str | None = None) -> str | None:
    """Why extraction cannot run, or None when a provider is usable."""
    backend = default_extraction_provider_name(model)
    if backend == "openai":
        if openai_api_key():
            return None
        return (
            "no OpenAI-compatible credentials are configured (set "
            "OPENAI_API_KEY, OPENROUTER_API_KEY, or RUNTIME_MEMORY_EXTRACTION_API_KEY)"
        )
    return _anthropic_unavailable_reason()


def _anthropic_unavailable_reason() -> str | None:
    """Mirror the previous Hermes check: package plus a documented credential."""
    try:
        import anthropic  # noqa: PLC0415
    except ImportError:
        return "the anthropic package is not installed (pip install 'runtime-memory[extraction]')"

    try:
        client = anthropic.AsyncAnthropic()
        if getattr(client, "api_key", None) or getattr(client, "auth_token", None):
            return None
    except Exception:  # noqa: BLE001 - an unconstructable client is also a refusal
        pass

    if os.environ.get("ANTHROPIC_FEDERATION_RULE_ID"):
        return None
    if (Path.home() / ".config" / "anthropic").exists():
        return None
    return (
        "no Anthropic credentials are configured (set ANTHROPIC_API_KEY, or sign "
        "in with `ant auth login`)"
    )


def build_provider(
    *,
    name: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> ExtractionProvider:
    """Construct the provider named by config or the environment."""
    backend = name or default_extraction_provider_name(model)
    if backend == "openai":
        key = api_key or openai_api_key()
        if not key:
            raise RuntimeError(
                "OpenAI-compatible extraction needs OPENAI_API_KEY, "
                "OPENROUTER_API_KEY, or RUNTIME_MEMORY_EXTRACTION_API_KEY"
            )
        return OpenAICompatibleProvider(api_key=key, base_url=base_url or openai_base_url())
    return AnthropicProvider(api_key=api_key)


class AnthropicProvider:
    """Anthropic Messages API."""

    name = "anthropic"
    supports_temperature = False

    def __init__(self, api_key: str | None = None, client: Any = None) -> None:
        self._api_key = api_key
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise ImportError(
                    "anthropic package required for Anthropic extraction. "
                    "Install with: pip install 'runtime-memory[extraction]'"
                ) from exc
            self._client = anthropic.AsyncAnthropic(api_key=self._api_key)
        return self._client

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float | None = None,
    ) -> LLMResponse:
        # temperature is ignored: Claude 4.6+ rejects the parameter.
        del temperature
        response = await self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        usage = getattr(response, "usage", None)
        text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        return LLMResponse(
            text=text,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            stop_reason=getattr(response, "stop_reason", None),
        )


class OpenAICompatibleProvider:
    """Chat Completions API over httpx (OpenAI, OpenRouter, local servers)."""

    name = "openai"
    supports_temperature = True

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        timeout: float = 60.0,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float | None = None,
    ) -> LLMResponse:
        import httpx

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._base_url}/chat/completions"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        finish = choice.get("finish_reason")
        stop = "max_tokens" if finish == "length" else finish
        return LLMResponse(
            text=str(message.get("content") or ""),
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            stop_reason=stop,
        )
