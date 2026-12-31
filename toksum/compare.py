"""Compare token counts and costs across models."""

from typing import List, Optional

from .core import count_tokens, estimate_cost
from .exceptions import TokenizationError, UnsupportedModelError


def _cost(tokens: int, model: str, is_input: bool, currency: str) -> str:
    # estimate_cost returns 0.0 when it has no price for a model
    if estimate_cost(1000, model) == 0.0:
        return "n/a"
    return f"{estimate_cost(tokens, model, is_input, currency):.6f}"


def format_comparison(text: str, models: List[str], currency: str = "USD") -> str:
    """Return a table of tokens and costs, one row per model."""
    rows = [f"{'Model':<32}{'Tokens':>8}{'Input ' + currency:>14}{'Output ' + currency:>14}"]
    for model in models:
        error: Optional[str] = None
        try:
            tokens = count_tokens(text, model)
        except UnsupportedModelError:
            error = "unsupported model"
        except TokenizationError as exc:
            error = str(exc)

        if error:
            rows.append(f"{model:<32}{error}")
        else:
            rows.append(
                f"{model:<32}{tokens:>8}"
                f"{_cost(tokens, model, True, currency):>14}"
                f"{_cost(tokens, model, False, currency):>14}"
            )
    return "\n".join(rows)