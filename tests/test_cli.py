"""Offline CLI journeys with scripted keyboard input."""

from contextlib import nullcontext
from unittest.mock import AsyncMock, patch

import pytest

import main


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        (["  /HELP  "], "Available Commands"),
        (["/unknown"], "Unknown command '/unknown'"),
        (["/reset", "/last"], "No previous request analysis"),
        (["/multiline", "draft", "/cancel"], "Multiline input cancelled"),
        (["/multiline", "ab", "cd", "/end"], "Input (5 chars) exceeds"),
        (["abcd"], "Model provider is not configured"),
    ],
)
async def test_offline_cli(inputs, expected, tmp_path, monkeypatch, capsys):
    config = main.HarnessConfig
    with patch.dict("os.environ", {"MAX_PROMPT_CHARS": "4", "COLUMNS": "120"}, clear=True):
        settings = config.from_env(tmp_path / "unused.env")
        monkeypatch.setattr(config, "from_env", lambda: settings)
        monkeypatch.setattr(main, "setup_logging", lambda **kwargs: main.logging.getLogger("test"))
        keyboard = AsyncMock(side_effect=[*inputs, "/exit"])
        with patch("cli.terminal.PromptSession") as session:
            session.return_value.prompt_async = keyboard
            monkeypatch.setattr("cli.terminal.patch_stdout", nullcontext)
            await main.async_main()

    output = capsys.readouterr().out
    assert expected in output
    assert "Exiting Harness. Goodbye!" in output
