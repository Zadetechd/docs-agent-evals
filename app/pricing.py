"""Cost estimates for model calls.

We only report a cost when we have a real, checked price. A wrong price would
make the eval reports dishonest, so unknown prices give None, never a guess.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    """Price of one model, in US dollars per one million tokens."""

    input_per_million: float
    output_per_million: float
    # Where the price was read from, so anyone can check it.
    source_url: str
    # The day the price was checked, for example "2026-01-31".
    date_checked: str


# HUMAN TODO: fill in each entry below from the official pricing page of the
# provider. For each one, set input_per_million, output_per_million,
# source_url and date_checked. NEVER guess or copy a price from memory. Leave
# the entry as None until you have checked it: None means "price unknown", and
# the reports will then show no cost instead of a wrong one.
#
# The Gemini price below is the PAID tier (standard). Free-tier runs are not billed, so
# est_cost_usd means "estimated cost at paid-tier prices", not money actually spent.
PRICES: dict[str, ModelPrice | None] = {
    "gemini-2.5-flash": None,
    "gemini-3.5-flash-lite": ModelPrice(
        input_per_million=0.30,
        output_per_million=2.50,
        source_url="https://ai.google.dev/gemini-api/docs/pricing",
        date_checked="2026-11-22",
    ),
    "claude-haiku-5-5": None,
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Return the cost in US dollars, or None if the price is not known.

    The mock provider uses the model name "mock", which is not in PRICES, so
    it always gives None.
    """
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("token counts must not be negative")
    price = PRICES.get(model)
    if price is None:
        return None
    return (
        input_tokens / 1e6 * price.input_per_million
        + output_tokens / 1e6 * price.output_per_million
    )
