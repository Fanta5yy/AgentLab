"""Context assembly and compaction helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentlab.config import AUTO_COMPACT_THRESHOLD, CONTEXT_WINDOW_CHARS
from agentlab.session import SessionStore

DEFAULT_PROJECT_FILES = [
    "AGENTS.md",
    "CLAUDE.md",
    ".claude/settings.json",
]


@dataclass(slots=True)
class CompactedContext:
    messages: list[dict[str, Any]]
    summary: str = ""
    estimated_chars: int = 0


@dataclass(slots=True)
class ContextManager:
    cwd: Path
    session: SessionStore
    system_prompt: str
    project_files: list[str] = field(default_factory=lambda: list(DEFAULT_PROJECT_FILES))
    context_window_chars: int = CONTEXT_WINDOW_CHARS
    auto_compact_threshold: float = AUTO_COMPACT_THRESHOLD

    def build_messages(self, *, include_project_files: bool = True) -> list[dict[str, Any]]:
        messages = [{"role": "system", "content": self.system_prompt}]
        if include_project_files:
            project_context = self._load_project_context()
            if project_context:
                messages.append({"role": "system", "content": project_context})
        summary = self.session.latest_context_summary()
        if summary:
            messages.append({"role": "system", "content": summary})
            messages.extend(self.session.messages()[-12:])
        else:
            messages.extend(self.session.messages())
        return messages

    def needs_compaction(self) -> bool:
        return self.estimate_chars(self.session.messages()) >= int(self.context_window_chars * self.auto_compact_threshold)

    def compact(self, focus: str = "") -> CompactedContext:
        messages = self.session.messages()
        summary = self._summarize(messages, focus)
        compacted = [{"role": "system", "content": self.system_prompt}]
        project_context = self._load_project_context()
        if project_context:
            compacted.append({"role": "system", "content": project_context})
        if summary:
            compacted.append({"role": "system", "content": summary})
        compacted.extend(messages[-12:])
        return CompactedContext(messages=compacted, summary=summary, estimated_chars=self.estimate_chars(compacted))

    def estimate_chars(self, messages: list[dict[str, Any]]) -> int:
        return sum(len(str(message.get("content", ""))) for message in messages)

    def _load_project_context(self) -> str:
        blocks: list[str] = []
        for rel in self.project_files:
            path = self.cwd / rel
            if path.exists() and path.is_file():
                blocks.append(f"[{rel}]\n{path.read_text(encoding='utf-8', errors='replace')}")
        return "\n\n".join(blocks)

    def _summarize(self, messages: list[dict[str, Any]], focus: str = "") -> str:
        if not messages:
            return ""
        recent = messages[-8:]
        lines = [f"Summary focus: {focus}" if focus else "Summary:"]
        for message in recent:
            role = message.get("role", "unknown")
            content = str(message.get("content", "")).strip().replace("\n", " ")
            if not content:
                continue
            lines.append(f"- {role}: {content[:160]}")
        return "\n".join(lines)
