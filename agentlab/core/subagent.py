"""Small read-only explore subagent."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from agentlab.core.context import ContextManager
from agentlab.session import SessionStore


@dataclass(slots=True)
class ExploreResult:
    summary: str
    turns: int
    tool_steps: int
    files_read: list[str] = field(default_factory=list)


class ExploreSubagent:
    def __init__(self, cwd: Path, *, max_turns: int = 3, max_tool_steps: int = 8) -> None:
        self.cwd = cwd.resolve()
        self.session = SessionStore(self.cwd, None)
        self.context = ContextManager(self.cwd, self.session, "You are a read-only exploration subagent.")
        self.max_turns = max_turns
        self.max_tool_steps = max_tool_steps

    async def run(self, task: str, focus: str = "") -> ExploreResult:
        files_read: list[str] = []
        discovered = self._discover_files()
        for path in discovered[: self.max_tool_steps]:
            files_read.append(path)
        summary = self._summarize(task, focus, files_read)
        self.session.append_context_summary(
            {
                "source": "explore",
                "task": task,
                "focus": focus,
                "files_read": files_read,
                "summary": summary,
            }
        )
        return ExploreResult(summary=summary, turns=min(self.max_turns, 1), tool_steps=len(files_read), files_read=files_read)

    def _discover_files(self) -> list[str]:
        files: list[str] = []
        for path in sorted(self.cwd.rglob("*")):
            if path.is_file() and ".agentlab" not in path.parts:
                files.append(str(path.relative_to(self.cwd)))
        return files

    def _summarize(self, task: str, focus: str, files_read: list[str]) -> str:
        lines = [f"explore task: {task}"]
        if focus:
            lines.append(f"focus: {focus}")
        if files_read:
            lines.append("files:")
            lines.extend(f"- {path}" for path in files_read[:12])
        return "\n".join(lines)
