"""Workspace file mentions used to enrich model prompts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from agentlab.security.paths import resolve_workspace_path

MAX_MENTION_FILES = 5
MAX_MENTION_BYTES = 80_000
MENTION_PATTERN = re.compile(r"@(?:(?P<quote>['\"])(?P<quoted>.*?)(?P=quote)|(?P<plain>[^\s,;]+))")


@dataclass(frozen=True, slots=True)
class MentionExpansion:
    display_text: str
    model_text: str
    paths: tuple[str, ...]
    warnings: tuple[str, ...]


def parse_mentions(text: str) -> list[str]:
    values: list[str] = []
    for match in MENTION_PATTERN.finditer(text):
        value = match.group("quoted") if match.group("quote") else match.group("plain")
        if value and value not in values:
            values.append(value)
    return values


def expand_file_mentions(cwd: Path, text: str) -> MentionExpansion:
    blocks: list[str] = []
    included: list[str] = []
    warnings: list[str] = []
    for mention in parse_mentions(text)[:MAX_MENTION_FILES]:
        try:
            path = resolve_workspace_path(cwd, mention)
        except ValueError:
            warnings.append(f"@{mention}: outside workspace")
            continue
        if not path.is_file():
            warnings.append(f"@{mention}: file not found")
            continue
        try:
            raw = path.read_bytes()
        except OSError as exc:
            warnings.append(f"@{mention}: cannot read file ({exc.__class__.__name__})")
            continue
        truncated = len(raw) > MAX_MENTION_BYTES
        content = raw[:MAX_MENTION_BYTES].decode("utf-8", errors="replace")
        relative = path.relative_to(cwd.resolve()).as_posix()
        included.append(relative)
        suffix = "\n[truncated at 80KB]" if truncated else ""
        blocks.append(
            f'\n\n<workspace_file path="{_escape_attribute(relative)}">\n'
            f"{content}{suffix}\n"
            "</workspace_file>"
        )
    return MentionExpansion(text, text + "".join(blocks), tuple(included), tuple(warnings))


def workspace_candidates(cwd: Path, query: str, *, limit: int = 20) -> list[str]:
    normalized = query.lower().strip("'\"")
    candidates: list[str] = []
    ignored = {".git", ".agentlab", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache", "node_modules"}
    for path in cwd.rglob("*"):
        try:
            relative = path.relative_to(cwd)
        except ValueError:
            continue
        if any(part in ignored for part in relative.parts) or not path.is_file():
            continue
        value = relative.as_posix()
        if normalized and normalized not in value.lower():
            continue
        candidates.append(value)
        if len(candidates) >= limit:
            break
    return sorted(candidates, key=lambda value: (len(value), value.lower()))


def quote_mention(path: str) -> str:
    if any(character.isspace() for character in path):
        return '@"' + path.replace('"', '\\"') + '"'
    return "@" + path


def _escape_attribute(value: str) -> str:
    return value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
