from pathlib import Path

cli = Path("toksum/cli.py")
code = cli.read_text(encoding="utf-8")

if "--messages" not in code:
    def put(anchor, new):
        global code
        if code.count(anchor) != 1:
            raise SystemExit("cli.py looks different, nothing changed: " + anchor)
        code = code.replace(anchor, new)

    imp = "from .exceptions import UnsupportedModelError, TokenizationError\n"
    put(imp, imp + "from .messages import count_chat\n")

    arg = '    parser.add_argument(\n        "--list-models", "-l",'
    put(arg, '    parser.add_argument(\n        "--messages",\n'
             '        help="Count a chat stored in a JSON file"\n    )\n\n' + arg)

    done = "            list_models()\n            return\n"
    put(done, done + '''
        if args.messages:
            if args.file or args.model or not args.text:
                parser.error("Usage: toksum --messages chat.json MODEL")
            count_chat(args.messages, args.text, args.cost)
            return
''')

Path("toksum/messages.py").write_text('''"""Count tokens for a chat stored in a JSON file."""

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
''', encoding="utf-8")

Path("tests/test_messages.py").write_text('''import json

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
''', encoding="utf-8")

cli.write_text(code, encoding="utf-8")
print("Added --messages")