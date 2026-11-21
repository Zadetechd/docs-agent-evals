"""Pick the model provider from the LLM_PROVIDER setting."""

from typing import Any

from app.providers.base import Provider, ProviderError, ProviderReply, ToolCall, ToolSpec
from app.providers.claude import ClaudeProvider
from app.providers.gemini import GeminiProvider
from app.providers.mock import MockProvider

__all__ = [
    "ClaudeProvider",
    "GeminiProvider",
    "MockProvider",
    "Provider",
    "ProviderError",
    "ProviderReply",
    "ToolCall",
    "ToolSpec",
    "get_provider",
]


def get_provider(settings: Any) -> Provider:
    name = settings.llm_provider
    if name == "mock":
        return MockProvider()
    # The key is unwrapped only here, straight into the constructor, and never logged.
    if name == "gemini":
        return GeminiProvider(
            api_key=settings.gemini_api_key.get_secret_value(), model=settings.gemini_model
        )
    if name == "claude":
        return ClaudeProvider(
            api_key=settings.anthropic_api_key.get_secret_value(), model=settings.claude_model
        )
    raise ValueError(f"Unknown LLM provider: {name!r}")
