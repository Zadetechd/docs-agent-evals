import pytest

from app import pricing
from app.pricing import PRICES, ModelPrice, estimate_cost


def _fake_prices(monkeypatch):
    fake = ModelPrice(
        input_per_million=2.0,
        output_per_million=4.0,
        source_url="https://example.invalid/fake",
        date_checked="2000-01-01",
    )
    monkeypatch.setitem(pricing.PRICES, "fake-model", fake)


def test_unknown_model_gives_none():
    assert estimate_cost("mock", 1000, 500) is None
    assert estimate_cost("no-such-model", 1000, 500) is None


def test_only_the_checked_price_is_filled_in():
    # Guards against invented numbers: only prices a human checked may be set.
    # Edit this test when you fill in another price from an official pricing page.
    assert PRICES
    for model, price in PRICES.items():
        if model == "gemini-3.5-flash-lite":
            assert price is not None
        else:
            assert price is None, model


def test_gemini_flash_lite_price_and_source():
    price = PRICES["gemini-3.5-flash-lite"]
    assert price.input_per_million == 0.30
    assert price.output_per_million == 2.50
    assert price.source_url == "https://ai.google.dev/gemini-api/docs/pricing"
    assert price.date_checked == "2026-11-22"
    # 1M input + 1M output tokens at paid-tier prices.
    assert estimate_cost("gemini-3.5-flash-lite", 1_000_000, 1_000_000) == pytest.approx(2.80)


def test_priced_model_gives_exact_arithmetic(monkeypatch):
    _fake_prices(monkeypatch)
    assert estimate_cost("fake-model", 1000, 500) == pytest.approx(0.004)


def test_zero_tokens_cost_zero(monkeypatch):
    _fake_prices(monkeypatch)
    assert estimate_cost("fake-model", 0, 0) == 0.0


def test_negative_tokens_raise(monkeypatch):
    _fake_prices(monkeypatch)
    with pytest.raises(ValueError):
        estimate_cost("fake-model", -1, 0)
    with pytest.raises(ValueError):
        estimate_cost("fake-model", 0, -1)
