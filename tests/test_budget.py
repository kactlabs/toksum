"""Tests for the token-budget API."""

import pytest

from toksum import (
    fits_token_limit,
    split_by_tokens,
    truncate_to_tokens,
)
from toksum.core import TokenCounter, count_tokens

TEXT = "Hello, world! This is a token budget test with Tamil தமிழ் and emoji 🚀🛸."
EXACT_MODEL = "gpt-4"
APPROX_MODEL = "claude-3-opus-20240229"
MODELS = [EXACT_MODEL, APPROX_MODEL]


@pytest.mark.parametrize("model", MODELS)
def test_fits_token_limit_boundary(model):
    """fits_token_limit uses <= on the exact token count."""
    total = count_tokens(TEXT, model)
    assert fits_token_limit(TEXT, model, total) is True
    assert fits_token_limit(TEXT, model, total + 1) is True
    assert fits_token_limit(TEXT, model, total - 1) is False


@pytest.mark.parametrize("model", MODELS)
def test_fits_token_limit_zero_budget(model):
    """Only empty text fits a zero-token limit."""
    assert fits_token_limit("", model, 0) is True
    assert fits_token_limit("a", model, 0) is False


@pytest.mark.parametrize("model", MODELS)
def test_fits_token_limit_negative_budget(model):
    """A negative token limit is invalid."""
    with pytest.raises(ValueError):
        fits_token_limit("hello", model, -1)


def test_special_token_like_text_counts_as_ordinary_text():
    """tiktoken must not reject literal special-token strings."""
    assert count_tokens("hello <|endoftext|> world", EXACT_MODEL) == 8
    assert fits_token_limit("hello <|endoftext|> world", EXACT_MODEL, 8) is True
    assert fits_token_limit("hello <|endoftext|> world", EXACT_MODEL, 7) is False


@pytest.mark.parametrize("model", MODELS)
def test_truncate_already_fitting_text_is_unchanged(model):
    """Truncation returns the original text when it already fits."""
    total = count_tokens(TEXT, model)
    assert truncate_to_tokens(TEXT, model, total) == TEXT
    assert truncate_to_tokens(TEXT, model, total + 5, strategy="middle", ellipsis="...") == TEXT


@pytest.mark.parametrize("model", MODELS)
def test_truncate_zero_budget(model):
    """A zero-token limit yields the empty string."""
    assert truncate_to_tokens(TEXT, model, 0) == ""


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("budget", [1, 3, 7, 15])
def test_truncate_end_keeps_valid_budgeted_prefix(model, budget):
    """strategy='end' returns the longest prefix of text within budget."""
    result = truncate_to_tokens(TEXT, model, budget, strategy="end")
    counter = TokenCounter(model)
    assert TEXT.startswith(result)
    assert counter.count(result) <= budget
    if result != TEXT:
        assert counter.count(TEXT[: len(result) + 1]) > budget


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("budget", [1, 3, 7, 15])
def test_truncate_start_keeps_valid_budgeted_suffix(model, budget):
    """strategy='start' returns the longest suffix of text within budget."""
    result = truncate_to_tokens(TEXT, model, budget, strategy="start")
    counter = TokenCounter(model)
    assert TEXT.endswith(result)
    assert counter.count(result) <= budget
    if result != TEXT:
        assert counter.count(TEXT[len(TEXT) - len(result) - 1 :]) > budget


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ellipsis", ["", "..."])
@pytest.mark.parametrize("budget", [3, 8, 15])
def test_truncate_middle_keeps_head_and_tail_with_ellipsis_in_budget(model, ellipsis, budget):
    """strategy='middle' keeps a valid head and tail, with ellipsis counted in the budget."""
    result = truncate_to_tokens(TEXT, model, budget, strategy="middle", ellipsis=ellipsis)
    counter = TokenCounter(model)
    assert counter.count(result) <= budget
    if ellipsis:
        head, marker, tail = result.partition(ellipsis)
        assert marker == ellipsis
        assert head or tail
    else:
        # Without a marker, head and tail are concatenated; find a valid split in TEXT.
        split = next(
            k for k in range(len(result), -1, -1)
            if TEXT.startswith(result[:k]) and TEXT.endswith(result[k:])
        )
        head, tail = result[:split], result[split:]
        assert head or tail
    assert TEXT.startswith(head)
    assert TEXT.endswith(tail)
    assert len(head) + len(tail) <= len(TEXT)


def test_truncate_ellipsis_respects_non_additive_approx_counts():
    """Regression: appending an ellipsis can increase the approximate count non-additively."""
    text = "தoe>த好ததf்bn>g,்h你xdx!🚀்exectமen,<><foxg.te<ebtc🚀e..x"
    result = truncate_to_tokens(text, APPROX_MODEL, 10, strategy="end", ellipsis="...")
    assert count_tokens(result, APPROX_MODEL) <= 10
    assert text.startswith(result[:-3] if result.endswith("...") else result)


@pytest.mark.parametrize("model", MODELS)
def test_truncate_ellipsis_larger_than_budget_raises(model):
    """An ellipsis that alone exceeds the budget is a ValueError, not a silent drop."""
    with pytest.raises(ValueError):
        truncate_to_tokens(TEXT, model, 0, ellipsis="...")


def test_truncate_validation():
    """Invalid strategies and negative budgets are rejected."""
    with pytest.raises(ValueError):
        truncate_to_tokens(TEXT, EXACT_MODEL, 5, strategy="sideways")
    with pytest.raises(ValueError):
        truncate_to_tokens(TEXT, EXACT_MODEL, -1)


def test_truncate_special_token_like_text():
    """Truncating special-token-like text works on the exact path."""
    result = truncate_to_tokens("hello <|endoftext|> world", EXACT_MODEL, 5)
    assert "hello <|endoftext|> world".startswith(result)
    assert count_tokens(result, EXACT_MODEL) <= 5


@pytest.mark.parametrize("model", MODELS)
def test_truncate_unicode_with_ellipsis(model):
    """Multi-byte characters are never cut into replacement characters."""
    text = "தமிழ் மொழி 🚀🛸👽🤖" * 4
    for strategy in ("end", "start", "middle"):
        result = truncate_to_tokens(text, model, 10, strategy=strategy, ellipsis="…")
        assert "\ufffd" not in result
        assert count_tokens(result, model) <= 10
        if strategy == "middle":
            head, marker, tail = result.partition("…")
            assert marker == "…"
            assert text.startswith(head)
            assert text.endswith(tail)
            assert len(head) + len(tail) <= len(text)
        elif strategy == "end":
            core = result[:-1] if result.endswith("…") else result
            assert text.startswith(core)
        else:
            core = result[1:] if result.startswith("…") else result
            assert text.endswith(core)


@pytest.mark.parametrize("model", MODELS)
def test_split_by_tokens_zero_overlap_covers_text(model):
    """With overlap=0, chunks are contiguous exact slices whose join equals text."""
    chunks = split_by_tokens(TEXT, model, 8)
    assert chunks
    assert "".join(chunks) == TEXT
    for chunk in chunks:
        assert count_tokens(chunk, model) <= 8


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("overlap", [1, 2])
def test_split_by_tokens_with_overlap_progresses_and_stays_within_budget(model, overlap):
    """Overlap is in tokens, each chunk is an exact slice, and splitting always progresses."""
    max_tokens = 8
    chunks = split_by_tokens(TEXT, model, max_tokens, overlap=overlap)
    assert len(chunks) > 1
    pos = 0
    prev_end = 0
    counter = TokenCounter(model)
    for i, chunk in enumerate(chunks):
        assert counter.count(chunk) <= max_tokens
        if i > 0:
            shared = overlap_chars(counter, chunks[i - 1], chunk, overlap)
            # A trailing multi-byte char can cost more than overlap tokens, so shared may be 0.
            assert shared >= 0
            if shared > 0:
                assert counter.count(chunks[i - 1][-shared:]) <= overlap
                if shared < len(chunks[i - 1]):
                    assert counter.count(chunks[i - 1][-(shared + 1):]) > overlap
            pos = prev_end - shared
        assert TEXT.startswith(chunk, pos)
        prev_end = pos + len(chunk)
    assert prev_end == len(TEXT)
    assert TEXT.endswith(chunks[-1])


def overlap_chars(counter, previous, current, overlap):
    """Return the number of characters shared by the tail of previous and head of current."""
    k = min(len(previous), len(current))
    for size in range(k, -1, -1):
        if previous.endswith(current[:size]) and counter.count(current[:size]) <= overlap:
            return size
    return 0


@pytest.mark.parametrize("model", MODELS)
def test_split_by_tokens_validation(model):
    """Empty text yields no chunks; invalid limits and overlaps raise ValueError."""
    assert split_by_tokens("", model, 5) == []
    with pytest.raises(ValueError):
        split_by_tokens(TEXT, model, 0)
    with pytest.raises(ValueError):
        split_by_tokens(TEXT, model, -1)
    with pytest.raises(ValueError):
        split_by_tokens(TEXT, model, 5, overlap=-1)
    with pytest.raises(ValueError):
        split_by_tokens(TEXT, model, 5, overlap=5)


def test_split_by_tokens_single_character_over_budget():
    """A single char costing more than max_tokens raises ValueError rather than looping."""
    with pytest.raises(ValueError):
        split_by_tokens("தமிழ்", EXACT_MODEL, 1)


def test_split_by_tokens_special_token_like_text():
    """Splitting special-token-like text works on the exact path."""
    text = "hello <|endoftext|> world" * 3
    chunks = split_by_tokens(text, EXACT_MODEL, 6)
    assert "".join(chunks) == text
    assert all(count_tokens(chunk, EXACT_MODEL) <= 6 for chunk in chunks)


@pytest.mark.parametrize("model", MODELS)
def test_approximate_tokens_is_monotonic_under_prefix_extension(model):
    """Regression: adding a character must never reduce the approximate token count."""
    counter = TokenCounter(model)
    for text in [TEXT, "தமிழ் மொழி 🚀🛸", "你好，世界！", "punct!!!   ---\n\n"]:
        for i in range(len(text)):
            assert counter._approximate_tokens(text[:i]) <= counter._approximate_tokens(text[: i + 1])
