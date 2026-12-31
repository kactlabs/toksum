import json
import sys

import pytest

from toksum.cli import main


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["toksum", *args])
    main()


def chat(tmp_path, messages):
    path = tmp_path / "chat.json"
    path.write_text(json.dumps(messages), encoding="utf-8")
    return str(path)


def test_cost_shown(tmp_path, monkeypatch, capsys):
    path = chat(tmp_path, [{"role": "user", "content": "Hello"}])
    run(monkeypatch, "--messages", path, "claude-3-opus-20240229", "--cost")
    assert "$" in capsys.readouterr().out


def test_cost_not_available(tmp_path, monkeypatch, capsys):
    path = chat(tmp_path, [{"role": "user", "content": "Hello"}])
    run(monkeypatch, "--messages", path, "gemini-pro", "--cost")
    assert "not available" in capsys.readouterr().out


@pytest.mark.parametrize(
    "messages, model",
    [
        ([{"role": "user", "content": "Hi"}], "wrong-model"),
        ([{"role": "user"}], "claude-3-opus"),
    ],
)
def test_bad_model_or_message(tmp_path, monkeypatch, messages, model):
    with pytest.raises(SystemExit):
        run(monkeypatch, "--messages", chat(tmp_path, messages), model)


def test_missing_file(monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch, "--messages", "missing.json", "claude-3-opus")


def test_missing_model(monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch, "--messages", "chat.json")