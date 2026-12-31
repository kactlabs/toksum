"""Count tokens for a chat stored in a JSON file."""

import json
import sys

from .core import TokenCounter, estimate_cost
from .exceptions import TokenizationError, UnsupportedModelError


def count_chat(path: str, model: str, show_cost: bool = False) -> None:
    """Print the token count, and optionally the input cost, of a chat file."""
    try:
        with open(path, "r", encoding="utf-8-sig") as file:
            messages = json.load(file)
        tokens = TokenCounter(model).count_messages(messages)
    except OSError as error:
        sys.exit(f"Error: cannot read '{path}': {error}")
    except ValueError as error:
        sys.exit(f"Error: '{path}' is not valid JSON: {error}")
    except UnsupportedModelError:
        sys.exit(f"Error: model '{model}' is not supported. Try --list-models")
    except TokenizationError as error:
        sys.exit(f"Error: {error}")

    print(tokens)
    if show_cost:
        cost = estimate_cost(tokens, model)
        print(f"${cost:.6f}" if cost else "Cost not available for this model")
