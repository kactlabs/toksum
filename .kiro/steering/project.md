# Project Context

## Overview
toksum is a Python library and CLI for counting tokens across 300+ LLM models, with
cost estimation and a token-budget toolkit (limit checks, truncation, chunk splitting).

## Architecture
- `toksum/core.py`: `TokenCounter`, `count_tokens`, `estimate_cost`, `get_supported_models`,
  and budget helpers (`fits_token_limit`, `truncate_to_tokens`, `split_by_tokens`).
- `toksum/cli.py`: argparse CLI for text/files/stdin, JSON output, budgets, truncation.
- `toksum/exceptions.py`: `UnsupportedModelError`, `TokenizationError`.
- `toksum/__init__.py`: public exports.

## Key Dependencies
`tiktoken` for exact OpenAI tokenization; character/whitespace/punctuation approximation
for other providers. pytest for tests.

## Development Setup
`pip install -e ".[dev]"`; run `pytest` from project root.

## Testing
`pytest` (or `pytest -q`) runs `tests/`. Tests use real `tiktoken` for exact-model cases.
CLI tests call `toksum.cli.main()` with `monkeypatch` on `sys.argv` and `capsys`.

## Deployment
Published to PyPI via GitHub Actions (`.github/workflows/`).
