import json

import pytest

from toksum import TokenCounter
from toksum.messages import count_chat


def test_count_chat(tmp_path, capsys):
    messages = [{"role": "user", "content": "Hello there"}]
    path = tmp_path / "chat.json"
    path.write_text(json.dumps(messages), encoding="utf-8")

    count_chat(str(path), "claude-3-opus")

    expected = TokenCounter("claude-3-opus").count_messages(messages)
    assert capsys.readouterr().out.strip() == str(expected)


def test_invalid_json(tmp_path):
    path = tmp_path / "chat.json"
    path.write_text("not json", encoding="utf-8")

    with pytest.raises(SystemExit):
        count_chat(str(path), "claude-3-opus")
