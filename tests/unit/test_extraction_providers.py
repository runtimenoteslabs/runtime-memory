"""Tests for provider-agnostic extraction."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from runtime_memory.extraction.cost import PRICE_SOURCE, estimate_usd, usage_with_cost
from runtime_memory.extraction.providers import (
    LLMResponse,
    OpenAICompatibleProvider,
    default_extraction_provider_name,
    extraction_unavailable_reason,
)


class TestProviderSelection:
    def test_unset_provider_is_openai(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("RUNTIME_MEMORY_EXTRACTION_PROVIDER", raising=False)
        assert default_extraction_provider_name("gpt-4o-mini") == "openai"
        assert default_extraction_provider_name("claude-sonnet-5") == "openai"

    def test_auto_with_claude_model_selects_anthropic(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("RUNTIME_MEMORY_EXTRACTION_PROVIDER", "auto")
        assert default_extraction_provider_name("claude-sonnet-5") == "anthropic"

    def test_auto_with_other_model_selects_openai(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("RUNTIME_MEMORY_EXTRACTION_PROVIDER", "auto")
        assert default_extraction_provider_name("gpt-4o-mini") == "openai"

    def test_env_overrides_auto(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RUNTIME_MEMORY_EXTRACTION_PROVIDER", "openai")
        assert default_extraction_provider_name("claude-sonnet-5") == "openai"


class TestUnavailableReason:
    def test_openai_provider_needs_a_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RUNTIME_MEMORY_EXTRACTION_PROVIDER", "openai")
        for name in (
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "RUNTIME_MEMORY_EXTRACTION_API_KEY",
        ):
            monkeypatch.delenv(name, raising=False)
        reason = extraction_unavailable_reason("gpt-4o-mini")
        assert reason is not None
        assert "OpenAI-compatible" in reason

    def test_openai_provider_accepts_openrouter_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("RUNTIME_MEMORY_EXTRACTION_PROVIDER", "openai")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        assert extraction_unavailable_reason("gpt-4o-mini") is None


class TestOpenAICompatibleProvider:
    async def test_complete_parses_chat_completions(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {"content": '{"memories": []}'},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        }
        response = MagicMock()
        response.raise_for_status = MagicMock()
        response.json = MagicMock(return_value=payload)

        mock_client = MagicMock()
        mock_client.post = AsyncMock(return_value=response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)

        with patch("httpx.AsyncClient", return_value=mock_client):
            provider = OpenAICompatibleProvider(api_key="sk-test")
            result = await provider.complete(
                model="gpt-4o-mini",
                system="sys",
                user="user",
                max_tokens=100,
                temperature=0.1,
            )

        assert isinstance(result, LLMResponse)
        assert result.text == '{"memories": []}'
        assert result.input_tokens == 10
        assert result.output_tokens == 4
        posted = mock_client.post.call_args
        assert posted.args[0].endswith("/chat/completions")
        assert posted.kwargs["json"]["temperature"] == 0.1


class TestCost:
    def test_known_model(self) -> None:
        # 1M input at $2, 1M output at $10
        assert estimate_usd("claude-sonnet-5", 1_000_000, 1_000_000) == 12.0

    def test_unknown_model_is_none(self) -> None:
        assert estimate_usd("mystery-model", 100, 100) is None

    def test_usage_with_cost_keeps_source(self) -> None:
        priced = usage_with_cost(
            {"claude-haiku-5-5": {"calls": 2, "input_tokens": 1000, "output_tokens": 100}}
        )
        assert priced["claude-haiku-5-5"]["estimated_usd"] == pytest.approx(0.00015)
        assert priced["claude-haiku-5-5"]["price_source"] == PRICE_SOURCE
