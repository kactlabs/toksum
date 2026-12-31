"""Tests for toksum.context module."""

from toksum.context import context_warning


def test_over_limit_returns_warning():
    warning = context_warning(9000, "gpt-4")
    assert warning is not None
    assert "9,000" in warning
    assert "8,192" in warning
    assert "gpt-4" in warning


def test_exactly_at_limit_returns_none():
    warning = context_warning(8192, "gpt-4")
    assert warning is None


def test_unknown_model_returns_none():
    warning = context_warning(999999, "unknown-model-xyz")
    assert warning is None


def test_case_insensitive_lookup():
    warning = context_warning(9000, "GPT-4")
    assert warning is not None
    assert "8,192" in warning


def test_within_limit_returns_none():
    warning = context_warning(100, "gpt-4")
    assert warning is None
