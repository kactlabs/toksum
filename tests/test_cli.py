"""Tests for the toksum command-line interface."""

import io
import sys

from toksum.cli import main


def run_cli(monkeypatch, capsys, argv):
    """Run the CLI with argv and return (exit_code, stdout, stderr)."""
    monkeypatch.setattr(sys, "argv", ["toksum"] + argv)
    try:
        main()
    except SystemExit as exc:
        code = exc.code
    else:
        code = 0
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_file_flag_with_model_positional_succeeds(tmp_path, monkeypatch, capsys):
    """`toksum -f input.txt model` must print the token count (not a model error)."""
    input_file = tmp_path / "input.txt"
    input_file.write_text("Hello, world!", encoding="utf-8")

    code, out, err = run_cli(monkeypatch, capsys, ["--file", str(input_file), "claude-3-opus-20240229"])

    assert code == 0
    assert out.strip() == "4"
    assert err == ""


def test_multiple_files_print_per_file_counts_and_total(tmp_path, monkeypatch, capsys):
    """Repeated --file prints one line per file plus a total line."""
    file_a = tmp_path / "a.txt"
    file_b = tmp_path / "b.txt"
    file_a.write_text("Hello, world!", encoding="utf-8")
    file_b.write_text("Hi", encoding="utf-8")

    code, out, err = run_cli(
        monkeypatch,
        capsys,
        ["-f", str(file_a), "-f", str(file_b), "claude-3-opus-20240229"],
    )

    assert code == 0
    assert out == f"{file_a}\t4\n{file_b}\t1\ntotal\t5\n"
    assert err == ""


def test_json_format_multiple_files(tmp_path, monkeypatch, capsys):
    """--format json emits structured per-file counts and total_tokens."""
    import json

    file_a = tmp_path / "a.txt"
    file_b = tmp_path / "b.txt"
    file_a.write_text("Hello, world!", encoding="utf-8")
    file_b.write_text("Hi", encoding="utf-8")

    code, out, err = run_cli(
        monkeypatch,
        capsys,
        ["--format", "json", "-f", str(file_a), "-f", str(file_b), "claude-3-opus-20240229"],
    )

    assert code == 0
    assert err == ""
    assert json.loads(out) == {
        "model": "claude-3-opus-20240229",
        "results": [
            {"name": str(file_a), "chars": 13, "tokens": 4},
            {"name": str(file_b), "chars": 2, "tokens": 1},
        ],
        "total_tokens": 5,
    }


def test_stdin_via_file_dash(monkeypatch, capsys):
    """`-f -` reads stdin and prints its token count."""
    monkeypatch.setattr(sys, "stdin", io.StringIO("Hello, world!"))

    code, out, err = run_cli(monkeypatch, capsys, ["-f", "-", "claude-3-opus-20240229"])

    assert code == 0
    assert out.strip() == "4"
    assert err == ""


def test_positional_text_and_model_still_work(monkeypatch, capsys):
    """`toksum "text" model` keeps its original output."""
    code, out, err = run_cli(monkeypatch, capsys, ["Hello, world!", "claude-3-opus-20240229"])
    assert code == 0
    assert out == "4\n"
    assert err == ""


def test_json_format_single_text(monkeypatch, capsys):
    """--format json works for a single positional text input."""
    import json

    code, out, err = run_cli(
        monkeypatch,
        capsys,
        ["--format", "json", "Hello, world!", "claude-3-opus-20240229"],
    )
    assert code == 0
    assert err == ""
    assert json.loads(out) == {
        "model": "claude-3-opus-20240229",
        "results": [{"name": "text", "chars": 13, "tokens": 4}],
        "total_tokens": 4,
    }


def test_positional_text_with_file_is_usage_error(tmp_path, monkeypatch, capsys):
    """Supplying both positional text and --file is rejected, not ignored."""
    input_file = tmp_path / "input.txt"
    input_file.write_text("Hello, world!", encoding="utf-8")

    code, out, err = run_cli(
        monkeypatch,
        capsys,
        ["Hello, world!", "-f", str(input_file), "claude-3-opus-20240229"],
    )
    assert code == 2
    assert out == ""
    assert "error:" in err.lower()


def test_stdin_dash_twice_is_usage_error(monkeypatch, capsys):
    """`-f - -f -` is rejected instead of reading stdin twice."""
    monkeypatch.setattr(sys, "stdin", io.StringIO("Hello, world!"))

    code, out, err = run_cli(
        monkeypatch, capsys, ["-f", "-", "-f", "-", "claude-3-opus-20240229"]
    )
    assert code == 2
    assert out == ""
    assert "error:" in err.lower()


def test_missing_file_aborts_whole_run(tmp_path, monkeypatch, capsys):
    """A missing file aborts the run with exit 1 and no partial output."""
    good = tmp_path / "good.txt"
    good.write_text("Hi", encoding="utf-8")
    missing = tmp_path / "missing.txt"

    code, out, err = run_cli(
        monkeypatch, capsys, ["-f", str(good), "-f", str(missing), "claude-3-opus-20240229"]
    )
    assert code == 1
    assert out == ""
    assert "Error:" in err


def test_undecodable_file_aborts_with_exit_1(tmp_path, monkeypatch, capsys):
    """An invalid UTF-8 file fails with exit 1 and a decode error message."""
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"\xff\xfe")

    code, out, err = run_cli(monkeypatch, capsys, ["-f", str(bad), "claude-3-opus-20240229"])
    assert code == 1
    assert out == ""
    assert "decode" in err.lower()


def test_list_models_still_works(monkeypatch, capsys):
    """--list-models keeps printing the supported-model catalogue."""
    code, out, err = run_cli(monkeypatch, capsys, ["--list-models"])
    assert code == 0
    assert "Supported models:" in out
    assert "OPENAI" in out
    assert err == ""


def test_cost_and_verbose_still_work(monkeypatch, capsys):
    """--cost and --verbose keep reporting counts and cost for one input."""
    code, out, err = run_cli(
        monkeypatch, capsys, ["--cost", "--verbose", "Hello, world!", "gpt-4"]
    )
    assert code == 0
    assert "Model: gpt-4" in out
    assert "Estimated input cost:" in out
    assert err == ""


def test_max_tokens_within_budget_prints_count(monkeypatch, capsys):
    """--max-tokens prints the count and exits 0 when within budget."""
    code, out, err = run_cli(
        monkeypatch, capsys, ["--max-tokens", "5", "Hello, world!", "gpt-4"]
    )
    assert code == 0
    assert out == "4\n"
    assert err == ""


def test_max_tokens_over_budget_exits_3(monkeypatch, capsys):
    """--max-tokens prints the count and exits 3 when over budget."""
    code, out, err = run_cli(
        monkeypatch, capsys, ["--max-tokens", "3", "Hello, world!", "gpt-4"]
    )
    assert code == 3
    assert out == "4\n"
    assert "over budget" in err.lower()


def test_max_tokens_with_multiple_files_applies_to_total(tmp_path, monkeypatch, capsys):
    """--max-tokens checks the combined total across repeated --file inputs."""
    file_a = tmp_path / "a.txt"
    file_b = tmp_path / "b.txt"
    file_a.write_text("Hello, world!", encoding="utf-8")
    file_b.write_text("Hi", encoding="utf-8")

    code, out, err = run_cli(
        monkeypatch,
        capsys,
        ["--max-tokens", "4", "-f", str(file_a), "-f", str(file_b), "gpt-4"],
    )
    assert code == 3
    assert f"{file_a}\t4\n" in out
    assert f"{file_b}\t1\n" in out
    assert "total\t5\n" in out

    code, out, err = run_cli(
        monkeypatch,
        capsys,
        ["--max-tokens", "5", "-f", str(file_a), "-f", str(file_b), "gpt-4"],
    )
    assert code == 0
    assert "total\t5\n" in out
    assert err == ""


def test_max_tokens_json_format_over_budget(monkeypatch, capsys):
    """--format json with --max-tokens still emits JSON and exits 3 when over budget."""
    import json

    code, out, _ = run_cli(
        monkeypatch,
        capsys,
        ["--format", "json", "--max-tokens", "2", "Hello, world!", "gpt-4"],
    )
    assert code == 3
    assert json.loads(out)["total_tokens"] == 4


def test_truncate_end_prints_truncated_text(monkeypatch, capsys):
    """--truncate end prints text within the token budget and exits 0."""
    from toksum import count_tokens

    code, out, err = run_cli(
        monkeypatch,
        capsys,
        ["--max-tokens", "2", "--truncate", "end", "Hello, world! This is long", "gpt-4"],
    )
    assert code == 0
    assert err == ""
    assert "Hello, world! This is long".startswith(out.rstrip("\n"))
    assert count_tokens(out.rstrip("\n"), "gpt-4") <= 2


def test_truncate_middle_with_ellipsis(monkeypatch, capsys):
    """--truncate middle --ellipsis keeps start and end of the text."""
    from toksum import count_tokens

    text = "Hello, world! This is a token budget test with Tamil தமிழ் and emoji 🚀🛸."
    code, out, err = run_cli(
        monkeypatch,
        capsys,
        ["--max-tokens", "8", "--truncate", "middle", "--ellipsis", "...", text, "gpt-4"],
    )
    assert code == 0
    assert err == ""
    result = out.rstrip("\n")
    assert "..." in result
    assert text.startswith(result.partition("...")[0])
    assert text.endswith(result.partition("...")[2])
    assert count_tokens(result, "gpt-4") <= 8


def test_truncate_start_prints_budgeted_suffix(monkeypatch, capsys):
    """--truncate start keeps the end of the text."""
    from toksum import count_tokens

    text = "Hello, world! This is long"
    code, out, err = run_cli(
        monkeypatch, capsys, ["--max-tokens", "3", "--truncate", "start", text, "gpt-4"]
    )
    assert code == 0
    assert err == ""
    result = out.rstrip("\n")
    assert text.endswith(result)
    assert count_tokens(result, "gpt-4") <= 3


def test_truncate_requires_max_tokens(monkeypatch, capsys):
    """--truncate without --max-tokens is a usage error."""
    code, out, err = run_cli(
        monkeypatch, capsys, ["--truncate", "end", "Hello, world!", "gpt-4"]
    )
    assert code == 2
    assert out == ""
    assert "error:" in err.lower()


def test_ellipsis_requires_truncate(monkeypatch, capsys):
    """--ellipsis without --truncate is a usage error."""
    code, out, err = run_cli(
        monkeypatch,
        capsys,
        ["--max-tokens", "5", "--ellipsis", "...", "Hello, world!", "gpt-4"],
    )
    assert code == 2
    assert out == ""
    assert "error:" in err.lower()


def test_truncate_rejects_multiple_files(tmp_path, monkeypatch, capsys):
    """--truncate with multiple files is a usage error."""
    file_a = tmp_path / "a.txt"
    file_b = tmp_path / "b.txt"
    file_a.write_text("Hello", encoding="utf-8")
    file_b.write_text("world", encoding="utf-8")

    code, out, err = run_cli(
        monkeypatch,
        capsys,
        ["--max-tokens", "5", "--truncate", "end", "-f", str(file_a), "-f", str(file_b), "gpt-4"],
    )
    assert code == 2
    assert out == ""
    assert "error:" in err.lower()


def test_truncate_rejects_json_format(monkeypatch, capsys):
    """--truncate cannot be combined with --format json."""
    code, out, err = run_cli(
        monkeypatch,
        capsys,
        ["--format", "json", "--max-tokens", "3", "--truncate", "end", "Hello, world!", "gpt-4"],
    )
    assert code == 2
    assert out == ""
    assert "error:" in err.lower()


def test_max_tokens_rejects_negative(monkeypatch, capsys):
    """--max-tokens must be non-negative."""
    code, out, err = run_cli(
        monkeypatch, capsys, ["--max-tokens", "-1", "Hello, world!", "gpt-4"]
    )
    assert code == 2
    assert out == ""
    assert "error:" in err.lower()


def test_truncate_ellipsis_larger_than_budget_is_usage_error(monkeypatch, capsys):
    """An ellipsis larger than --max-tokens is rejected as a usage error."""
    code, out, err = run_cli(
        monkeypatch,
        capsys,
        ["--max-tokens", "1", "--truncate", "middle", "--ellipsis", "a very long ellipsis", "Hello, world!", "gpt-4"],
    )
    assert code == 2
    assert out == ""
    assert "error:" in err.lower()


def test_help_documents_max_tokens_total_across_files(monkeypatch, capsys):
    """--help explains that --max-tokens applies to the combined total."""
    code, out, _ = run_cli(monkeypatch, capsys, ["--help"])
    assert code == 0
    assert "--max-tokens" in out
    assert "total" in out.lower()
