"""Persistent TUI preferences and terminal theme detection."""

from __future__ import annotations

import json
import os
import re
import select
import sys
import termios
import time
import tomllib
import tty
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from agentlab.tui.state import ThemeMode, ThemeName


OSC_11_PATTERN = re.compile(r"\x1b\]11;(?:rgb:)?([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})(?:\x07|\x1b\\)")


THEME_ALIASES: dict[str, ThemeName] = {
    "claude": ThemeName.CLAUDE,
    "claude-code": ThemeName.CLAUDE,
    "codex": ThemeName.CODEX,
    "opencode": ThemeName.OPENCODE,
    "open-code": ThemeName.OPENCODE,
    "kimi": ThemeName.KIMI,
}


@dataclass(slots=True)
class TuiConfig:
    theme: ThemeName = ThemeName.CLAUDE
    appearance: ThemeMode = ThemeMode.AUTO
    editor: str = ""
    syntax_highlighting: bool = True
    recent_commands: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path | None = None) -> "TuiConfig":
        path = path or default_config_path()
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return cls()
        raw_theme = str(data.get("theme") or ThemeName.CLAUDE.value)
        theme = parse_theme_name(raw_theme)
        if theme is None:
            # TUI v2 stored terminal appearance in ``theme``. Keep that
            # preference while moving users to the Claude Code color scheme.
            theme = ThemeName.CLAUDE
            raw_appearance = raw_theme
        else:
            raw_appearance = str(data.get("appearance") or ThemeMode.AUTO.value)
        try:
            appearance = ThemeMode(raw_appearance)
        except ValueError:
            appearance = ThemeMode.AUTO
        recent = data.get("recent_commands") or []
        if not isinstance(recent, list):
            recent = []
        raw_syntax = data.get("syntax_highlighting", True)
        syntax_highlighting = raw_syntax if isinstance(raw_syntax, bool) else str(raw_syntax).casefold() not in {"0", "false", "off", "no"}
        return cls(
            theme=theme,
            appearance=appearance,
            editor=str(data.get("editor") or ""),
            syntax_highlighting=syntax_highlighting,
            recent_commands=[str(item) for item in recent if str(item).strip()][:8],
        )

    def save(self, path: Path | None = None) -> Path:
        path = path or default_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(
                (
                    f"theme = {json.dumps(self.theme.value)}",
                    f"appearance = {json.dumps(self.appearance.value)}",
                    f"editor = {json.dumps(self.editor)}",
                    f"syntax_highlighting = {str(self.syntax_highlighting).lower()}",
                    f"recent_commands = {json.dumps(self.recent_commands)}",
                    "",
                )
            ),
            encoding="utf-8",
        )
        return path

    def remember_command(self, name: str) -> None:
        canonical = name.strip().lower()
        if not canonical:
            return
        self.recent_commands = [item for item in self.recent_commands if item != canonical]
        self.recent_commands.insert(0, canonical)
        del self.recent_commands[8:]


def parse_theme_name(value: str) -> ThemeName | None:
    normalized = value.casefold().strip()
    try:
        return ThemeName(normalized)
    except ValueError:
        return THEME_ALIASES.get(normalized)


def default_config_path() -> Path:
    return Path.home() / ".agentlab" / "tui.toml"


def configured_editor(config: TuiConfig) -> str:
    return config.editor.strip() or os.environ.get("VISUAL", "").strip() or os.environ.get("EDITOR", "").strip()


def resolve_theme(configured: ThemeMode, *, query_osc: bool = True) -> ThemeMode:
    if configured != ThemeMode.AUTO:
        return configured
    if query_osc:
        detected = query_osc11_theme(timeout=0.25)
        if detected is not None:
            return detected
    colorfgbg = os.environ.get("COLORFGBG", "")
    if colorfgbg:
        try:
            background = int(colorfgbg.split(";")[-1])
        except ValueError:
            background = 0
        return ThemeMode.LIGHT if background >= 7 else ThemeMode.DARK
    return ThemeMode.DARK


def parse_osc11_theme(response: str) -> ThemeMode | None:
    match = OSC_11_PATTERN.search(response)
    if match is None:
        return None
    values = [int(value, 16) / (16 ** len(value) - 1) for value in match.groups()]
    luminance = 0.2126 * values[0] + 0.7152 * values[1] + 0.0722 * values[2]
    return ThemeMode.LIGHT if luminance >= 0.5 else ThemeMode.DARK


def query_osc11_theme(*, timeout: float, input_stream: TextIO | None = None, output_stream: TextIO | None = None) -> ThemeMode | None:
    input_stream = input_stream or sys.stdin
    output_stream = output_stream or sys.stdout
    if not input_stream.isatty() or not output_stream.isatty():
        return None
    try:
        descriptor = input_stream.fileno()
        previous = termios.tcgetattr(descriptor)
    except (AttributeError, OSError, termios.error):
        return None
    response = ""
    deadline = time.monotonic() + max(0.0, timeout)
    try:
        tty.setcbreak(descriptor)
        output_stream.write("\x1b]11;?\x07")
        output_stream.flush()
        while time.monotonic() < deadline:
            ready, _, _ = select.select([descriptor], [], [], max(0.0, deadline - time.monotonic()))
            if not ready:
                break
            chunk = os.read(descriptor, 256).decode("utf-8", errors="ignore")
            response += chunk
            if "\x07" in chunk or "\x1b\\" in response:
                break
    except (OSError, termios.error):
        return None
    finally:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, previous)
    return parse_osc11_theme(response)
