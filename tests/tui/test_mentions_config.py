from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.tui.config import TuiConfig, parse_osc11_theme, resolve_theme
from agentlab.tui.mentions import MAX_MENTION_BYTES, expand_file_mentions, parse_mentions, quote_mention
from agentlab.tui.state import ThemeMode, ThemeName


def test_quoted_mentions_and_model_only_expansion(tmp_path: Path) -> None:
    target = tmp_path / "file with space.md"
    target.write_text("hello", encoding="utf-8")
    text = 'inspect @"file with space.md"'

    expanded = expand_file_mentions(tmp_path, text)

    assert parse_mentions(text) == ["file with space.md"]
    assert expanded.display_text == text
    assert '<workspace_file path="file with space.md">' in expanded.model_text
    assert expanded.paths == ("file with space.md",)
    assert quote_mention("file with space.md") == '@"file with space.md"'


def test_mentions_guard_escape_and_truncate_80kb(tmp_path: Path) -> None:
    large = tmp_path / "large.txt"
    large.write_bytes(b"x" * (MAX_MENTION_BYTES + 10))

    expanded = expand_file_mentions(tmp_path, "inspect @large.txt @../secret")

    assert "[truncated at 80KB]" in expanded.model_text
    assert expanded.warnings == ("@../secret: outside workspace",)


def test_tui_config_roundtrip_and_theme_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "tui.toml"
    TuiConfig(theme=ThemeName.DRACULA, appearance=ThemeMode.LIGHT, editor="code --wait", syntax_highlighting=False).save(path)
    assert TuiConfig.load(path) == TuiConfig(theme=ThemeName.DRACULA, appearance=ThemeMode.LIGHT, editor="code --wait", syntax_highlighting=False)

    path.write_text('theme = "dark"\n', encoding="utf-8")
    assert TuiConfig.load(path) == TuiConfig(theme=ThemeName.CLAUDE, appearance=ThemeMode.DARK)

    path.write_text('theme = "codex"\n', encoding="utf-8")
    assert TuiConfig.load(path) == TuiConfig(theme=ThemeName.CODEX)

    assert parse_osc11_theme("\x1b]11;rgb:ffff/ffff/ffff\x07") == ThemeMode.LIGHT
    assert parse_osc11_theme("\x1b]11;rgb:0000/0000/0000\x07") == ThemeMode.DARK
    monkeypatch.setenv("COLORFGBG", "15;0")
    assert resolve_theme(ThemeMode.AUTO, query_osc=False) == ThemeMode.DARK
    monkeypatch.setenv("COLORFGBG", "0;15")
    assert resolve_theme(ThemeMode.AUTO, query_osc=False) == ThemeMode.LIGHT


def test_tui_config_loads_composer_keybindings_and_reports_invalid_values(tmp_path: Path) -> None:
    path = tmp_path / "tui.toml"
    path.write_text('[keybindings]\nstash = ["alt+s"]\nunknown = ["ctrl+q"]\nsubmit = "enter"\n', encoding="utf-8")

    config = TuiConfig.load(path)

    assert config.effective_keybindings()["stash"] == ("alt+s",)
    assert config.effective_keybindings()["submit"] == ("enter",)
    assert any("Unknown keybinding" in item for item in config.diagnostics)
    assert any("Invalid keybinding" in item for item in config.diagnostics)


def test_tui_config_reverts_overrides_that_collide_with_effective_defaults(tmp_path: Path) -> None:
    path = tmp_path / "tui.toml"
    path.write_text('[keybindings]\nsubmit = ["ctrl+s"]\n', encoding="utf-8")

    config = TuiConfig.load(path)

    assert config.effective_keybindings()["submit"] == ("enter",)
    assert any("conflicts" in item for item in config.diagnostics)
