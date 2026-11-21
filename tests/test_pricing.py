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


def test_shipped_prices_are_all_none():
    # This guards against invented numbers. Edit this test when the human
    # fills in real prices from the official pricing pages.
    assert PRICES
    for model, price in PRICES.items():
        assert price is None, model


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
