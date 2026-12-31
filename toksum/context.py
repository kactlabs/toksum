"""
Context window definitions and warning utilities for toksum.
"""

from __future__ import annotations

CONTEXT_WINDOWS = {
    "gpt-4": 8192,
    "gpt-4-32k": 32768,
    "gpt-4-turbo": 128000,
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "gpt-3.5-turbo": 16385,
    "claude-3-opus-20240229": 200000,
    "claude-3-sonnet-20240229": 200000,
    "claude-3-haiku-20240307": 200000,
}

# Lowercase-keyed lookup for case-insensitive access
_CONTEXT_WINDOWS_LOWER = {k.lower(): v for k, v in CONTEXT_WINDOWS.items()}


def context_warning(tokens: int, model: str) -> str | None:
    """Return a warning string if *tokens* exceeds the context window for *model*.

    Args:
        tokens: Number of tokens to check.
        model: Model name (case-insensitive).

    Returns:
        A warning string when the token count exceeds the model's context window,
        or ``None`` when the count is within the limit or the model is unknown.
    """
    limit = _CONTEXT_WINDOWS_LOWER.get(model.lower())
    if limit is None:
        return None
    if tokens > limit:
        return (
            f"Warning: {tokens:,} tokens exceeds the {model} context window "
            f"of {limit:,} tokens."
        )
    return None