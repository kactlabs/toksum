import sys

from toksum.cli import main


def test_file_with_model(tmp_path, monkeypatch, capsys):
    path = tmp_path / "input.txt"
    path.write_text("Hello world", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["toksum", "--file", str(path), "claude-3-opus"])

    main()

    assert capsys.readouterr().out.strip().isdigit()