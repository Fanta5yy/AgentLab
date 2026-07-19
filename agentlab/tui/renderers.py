"""Registry-driven tool presentation for transcript entries."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

from agentlab.tui.state import TranscriptEntry


@dataclass(frozen=True, slots=True)
class ToolPresentation:
    icon: str
    title: str
    detail: str
    body: str
    tone: str = "muted"


ToolRenderer = Callable[[TranscriptEntry], ToolPresentation]


class ToolRendererRegistry:
    def __init__(self) -> None:
        self._renderers: dict[str, ToolRenderer] = {}
        self._fallback: ToolRenderer = render_fallback

    def register(self, names: set[str], renderer: ToolRenderer) -> None:
        for name in names:
            self._renderers[name] = renderer

    def render(self, entry: TranscriptEntry) -> ToolPresentation:
        return self._renderers.get(entry.tool_name, self._fallback)(entry)


def default_tool_renderers() -> ToolRendererRegistry:
    registry = ToolRendererRegistry()
    registry.register(
        {"read_file", "read_tool_result", "read_artifact", "list_dir", "search_text", "glob_files"},
        render_read,
    )
    registry.register({"web_search", "web_fetch"}, render_web)
    registry.register({"run_shell"}, render_shell)
    registry.register({"write_file", "edit_file", "apply_patch", "sandbox_apply"}, render_write)
    registry.register({"task_create", "task_update", "task_list", "task_get"}, render_task)
    registry.register({"Agent", "SendMessage"}, render_agent)
    registry.register({"mcp_list_servers", "mcp_list_tools", "mcp_call_tool"}, render_mcp)
    return registry


def render_read(entry: TranscriptEntry) -> ToolPresentation:
    path = str(entry.arguments.get("path") or entry.arguments.get("pattern") or ".")
    body = entry.content if entry.expanded else ""
    return ToolPresentation("›", _label(entry, "Read"), path, _truncate(body), _tone(entry))


def render_web(entry: TranscriptEntry) -> ToolPresentation:
    target = str(entry.arguments.get("query") or entry.arguments.get("url") or "")
    return ToolPresentation("◇", _label(entry, "Web"), target, _truncate(entry.content if entry.expanded else ""), _tone(entry))


def render_shell(entry: TranscriptEntry) -> ToolPresentation:
    command = str(entry.arguments.get("command") or "")
    return ToolPresentation("$", _label(entry, "Shell"), command, _truncate(entry.content if entry.expanded else ""), _tone(entry))


def render_write(entry: TranscriptEntry) -> ToolPresentation:
    path = str(entry.arguments.get("path") or "")
    diff = dict(entry.metadata.get("diff_preview") or {})
    body = str(diff.get("diff") or entry.content) if entry.expanded else ""
    return ToolPresentation("±", _label(entry, "Edit"), path or _changed_files(entry), _truncate(body, 12_000), _tone(entry))


def render_task(entry: TranscriptEntry) -> ToolPresentation:
    subject = str(entry.arguments.get("subject") or entry.arguments.get("task_id") or "")
    return ToolPresentation("☐", _label(entry, "Task"), subject, _truncate(entry.content if entry.expanded else ""), _tone(entry))


def render_agent(entry: TranscriptEntry) -> ToolPresentation:
    task = str(entry.arguments.get("task") or entry.arguments.get("agent_id") or "")
    return ToolPresentation("◆", _label(entry, "Agent"), task, _truncate(entry.content if entry.expanded else ""), _tone(entry))


def render_mcp(entry: TranscriptEntry) -> ToolPresentation:
    server = str(entry.arguments.get("server") or entry.metadata.get("mcp_server") or "MCP")
    tool = str(entry.arguments.get("tool") or entry.metadata.get("mcp_tool") or entry.tool_name)
    return ToolPresentation("↗", _label(entry, "MCP"), f"{server}.{tool}", _truncate(entry.content if entry.expanded else ""), _tone(entry))


def render_fallback(entry: TranscriptEntry) -> ToolPresentation:
    arguments = json.dumps(entry.arguments, ensure_ascii=False, default=str)
    detail = arguments if len(arguments) <= 180 else arguments[:177] + "..."
    return ToolPresentation("·", entry.tool_name or "Tool", detail, _truncate(entry.content if entry.expanded else ""), _tone(entry))


def _label(entry: TranscriptEntry, fallback: str) -> str:
    return fallback


def _tone(entry: TranscriptEntry) -> str:
    if entry.status in {"error", "failed", "denied"}:
        return "error"
    if entry.status in {"awaiting_approval", "cancelled"}:
        return "warning"
    if entry.status in {"ok", "completed"}:
        return "success"
    return "running"


def _changed_files(entry: TranscriptEntry) -> str:
    files = entry.arguments.get("changed_files")
    if isinstance(files, list):
        return f"{len(files)} files"
    return ""


def _truncate(value: str, limit: int = 8_000) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + f"\n… truncated {len(value) - limit:,} chars"
