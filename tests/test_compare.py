from toksum.compare import format_comparison


def test_comparison_rows():
    table = format_comparison(
        "Hello world", ["claude-3-opus-20240229", "gemini-pro", "bad-model"]
    )
    lines = table.splitlines()

    assert len(lines) == 4
    assert "n/a" in lines[2]
    assert "unsupported model" in lines[3]