"""Pure composer helpers shared by the Textual widgets and app controller."""

from __future__ import annotations

import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from agentlab.subagents.profiles import load_subagent_registry
from agentlab.tui.commands import SlashCommandRegistry
from agentlab.tui.mentions import quote_mention, workspace_candidates


@dataclass(frozen=True, slots=True)
class CompletionItem:
    """A cursor-aware edit offered by the composer."""

    kind: str
    label: str
    detail: str
    value: str
    replace_start: int
    replace_end: int
    command_name: str = ""

    def to_dict(self) -> dict[str, str | int]:
        return {
            "kind": self.kind,
            "label": self.label,
            "detail": self.detail,
            "value": self.value,
            "replace_start": self.replace_start,
            "replace_end": self.replace_end,
            "command_name": self.command_name,
        }


def cursor_offset(text: str, location: object) -> int:
    """Translate Textual's ``(row, column)`` location without importing it."""

    try:
        row, column = location  # type: ignore[misc]
        rows = text.splitlines(keepends=True)
        return min(len(text), sum(len(value) for value in rows[: int(row)]) + int(column))
    except (TypeError, ValueError, IndexError):
        return len(text)


def completion_items(
    *,
    text: str,
    cursor: int,
    cwd: Path,
    commands: SlashCommandRegistry,
    recent_commands: tuple[str, ...] | list[str],
    shell_history: list[str],
    agent_definitions: Sequence[Path] = (),
) -> list[CompletionItem]:
    """Return deterministic read-only candidates for the token at ``cursor``."""

    cursor = max(0, min(len(text), cursor))
    before = text[:cursor]
    if text.startswith("/") and " " not in before:
        return [
            CompletionItem(
                "slash",
                command.label,
                command.description,
                f"/{command.name} ",
                0,
                len(before),
                command.name,
            )
            for command in commands.suggest(before, recent=recent_commands)
        ]
    if text.startswith("/agents show "):
        return []
    at = before.rfind("@")
    if at >= 0 and (at == 0 or before[at - 1].isspace()) and not any(char.isspace() for char in before[at + 1 :]):
        query = before[at + 1 :]
        profiles = load_subagent_registry(cwd, temporary=list(agent_definitions))
        agents = [
            CompletionItem("agent", f"@{profile.name}", profile.description or "subagent profile", f"@{profile.name}", at, cursor)
            for profile in profiles.list_profiles()
            if not query or query.casefold() in profile.name.casefold()
        ]
        if agents:
            return agents[:8]
        return [
            CompletionItem("mention", quote_mention(path), "workspace file", quote_mention(path), at, cursor)
            for path in workspace_candidates(cwd, query, limit=8)
        ]
    if text.startswith("!"):
        return _shell_candidates(before, cursor, cwd, shell_history)
    return []


def apply_completion(text: str, item: dict[str, Any], *, add_space: bool = False) -> tuple[str, int]:
    start = int(item.get("replace_start", 0))
    end = int(item.get("replace_end", len(text)))
    value = str(item.get("value") or "")
    suffix = " " if add_space and value and not value.endswith((" ", "/")) else ""
    updated = text[:start] + value + suffix + text[end:]
    return updated, start + len(value) + len(suffix)


def _shell_candidates(before: str, cursor: int, cwd: Path, history: list[str]) -> list[CompletionItem]:
    token_start = max(before.rfind(" ") + 1, 1)
    token = before[token_start:]
    candidates: list[CompletionItem] = []
    if "/" in token or token.startswith("."):
        raw = token.lstrip("./")
        for path in workspace_candidates(cwd, raw, limit=8):
            candidate = path + ("/" if (cwd / path).is_dir() else "")
            candidates.append(CompletionItem("shell_path", candidate, "workspace path", shlex.quote(candidate), token_start, cursor))
        return candidates
    seen: set[str] = set()
    for entry in reversed(history):
        command = entry.removeprefix("!").strip()
        if command.startswith(token) and command not in seen:
            candidates.append(CompletionItem("shell_history", command, "shell history", command, 1, cursor))
            seen.add(command)
            if len(candidates) >= 5:
                return candidates
    for root in os.environ.get("PATH", "").split(os.pathsep):
        folder = Path(root)
        try:
            names = sorted(item.name for item in folder.iterdir() if item.is_file() and os.access(item, os.X_OK))
        except OSError:
            continue
        for name in names:
            if name.startswith(token) and name not in seen:
                candidates.append(CompletionItem("shell_command", name, "PATH command", name, token_start, cursor))
                seen.add(name)
                if len(candidates) >= 8:
                    return candidates
    return candidates
