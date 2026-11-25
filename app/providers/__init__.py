"""Pick the model provider from the LLM_PROVIDER setting."""

from typing import Any

from app.providers.base import Provider, ProviderError, ProviderReply, ToolCall, ToolSpec
from app.providers.claude import ClaudeProvider
from app.providers.gemini import MODELS_IGNORING_TEMPERATURE, GeminiProvider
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
    "temperature_report",
]


def get_provider(settings: Any) -> Provider:
    name = settings.llm_provider
    if name == "mock":
        return MockProvider()
    # The key is unwrapped only here, straight into the constructor, and never logged.
    if name == "gemini":
        return GeminiProvider(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.gemini_model,
            temperature=settings.gemini_temperature,
        )
    if name == "claude":
        return ClaudeProvider(
            api_key=settings.anthropic_api_key.get_secret_value(), model=settings.claude_model
        )
    raise ValueError(f"Unknown LLM provider: {name!r}")


def temperature_report(settings: Any) -> dict[str, Any]:
    """What really happens to the temperature setting, so a report never overstates it."""
    name = settings.llm_provider
    if name == "gemini":
        if settings.gemini_model in MODELS_IGNORING_TEMPERATURE:
            note = "Sent, but Google documents that this model ignores it."
        else:
            note = "Sent. Lower is more repeatable, not perfectly repeatable."
        return {
            "temperature_setting": settings.gemini_temperature,
            "temperature_sent": True,
            "temperature_note": note,
        }
    if name == "claude":
        # The anthropic SDK we require sends API version 2026-10-21, which answers every
        # request that carries a temperature with HTTP 400. So it is never sent.
        return {
            "temperature_setting": settings.claude_temperature,
            "temperature_sent": False,
            "temperature_note": "Not sent: the Claude API version in use rejects temperature.",
        }
    return {
        "temperature_setting": None,
        "temperature_sent": False,
        "temperature_note": "The mock provider has no temperature.",
    }
