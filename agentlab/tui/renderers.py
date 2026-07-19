"""Registry-driven semantic tool presentation."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

from agentlab.tui.state import AppState, TranscriptEntry


@dataclass(frozen=True, slots=True)
class ToolPresentation:
    marker: str
    action: str
    label: str = ""
    argument: str = ""
    chip: str = ""
    preview_lines: tuple[str, ...] = ()
    tone: str = "muted"
    expandable: bool = False

    # Compatibility aliases for callers that still use the V2 names.
    @property
    def icon(self) -> str:
        return self.marker

    @property
    def title(self) -> str:
        return " ".join(part for part in (self.action, self.label) if part)

    @property
    def detail(self) -> str:
        return self.argument

    @property
    def body(self) -> str:
        return "\n".join(self.preview_lines)


ToolRenderer = Callable[[TranscriptEntry, AppState | None], ToolPresentation]


class ToolRendererRegistry:
    def __init__(self) -> None:
        self._renderers: dict[str, ToolRenderer] = {}
        self._fallback: ToolRenderer = render_fallback

    def register(self, names: set[str], renderer: ToolRenderer) -> None:
        for name in names:
            self._renderers[name] = renderer

    def render(self, entry: TranscriptEntry, state: AppState | None = None) -> ToolPresentation:
        return self._renderers.get(entry.tool_name, self._fallback)(entry, state)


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


def render_read(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    path = str(entry.arguments.get("path") or entry.arguments.get("pattern") or entry.arguments.get("query") or ".")
    lines = _line_count(entry.content)
    chip = f"{lines} {'line' if lines == 1 else 'lines'}" if lines else ""
    action = "Reading" if entry.streaming else "Read"
    return _presentation(entry, action, argument=path, chip=chip, collapsed_lines=0)


def render_web(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    target = str(entry.arguments.get("query") or entry.arguments.get("url") or "")
    action = "Fetching" if entry.streaming else "Fetched"
    return _presentation(entry, action, label="Web", argument=target, collapsed_lines=3)


def render_shell(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    command = str(entry.arguments.get("command") or "")
    duration = int(entry.metadata.get("duration_ms") or 0)
    chip = _duration(duration)
    if entry.status in {"error", "failed", "denied"}:
        action = "Command failed"
    else:
        action = "Running a command" if entry.streaming else "Ran a command"
    command_lines = tuple(f"$ {line}" if index == 0 else f"  {line}" for index, line in enumerate(command.splitlines()))
    result_lines = _preview(entry.content, 10 if not entry.expanded else None)
    preview = command_lines[:10] + result_lines
    return ToolPresentation(_marker(entry), action, chip=chip, preview_lines=preview, tone=_tone(entry), expandable=True)


def render_write(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    path = str(entry.arguments.get("path") or entry.arguments.get("file_path") or "")
    diff = dict(entry.metadata.get("diff_preview") or {})
    body = str(diff.get("diff") or entry.content)
    files = diff.get("changed_files") or entry.arguments.get("changed_files") or []
    chip = f"{len(files)} files" if isinstance(files, list) and files else ""
    label = "Edit" if entry.tool_name in {"edit_file", "apply_patch", "sandbox_apply"} else "Write"
    action = "Using" if entry.streaming else "Used"
    limit = None if entry.expanded else 10
    return ToolPresentation(
        _marker(entry), action, label, path, chip, _preview(body, limit), _tone(entry), bool(body)
    )


def render_task(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    subject = str(entry.arguments.get("subject") or entry.arguments.get("task_id") or "")
    return _presentation(entry, "Using" if entry.streaming else "Used", label="Task", argument=subject, collapsed_lines=3)


def render_agent(entry: TranscriptEntry, state: AppState | None = None) -> ToolPresentation:
    agent_id = str(entry.metadata.get("agent_id") or "")
    agent = state.workspace.agents.get(agent_id) if state is not None and agent_id else None
    task = str(entry.arguments.get("task") or entry.arguments.get("description") or entry.arguments.get("agent_id") or "")
    if agent is None:
        return _presentation(entry, "Starting" if entry.streaming else "Used", label="Agent", argument=task, collapsed_lines=2)
    phase = agent.phase
    marker = "✗" if phase in {"failed", "cancelled"} else "●" if phase in {"completed", "blocked"} else "⠋"
    action = f"{agent.name} Agent"
    status = {
        "completed": "Completed",
        "blocked": "Blocked",
        "failed": "Failed",
        "cancelled": "Cancelled",
        "paused": "Paused",
        "queued": "Queued",
    }.get(phase, "Running")
    stats = [f"{agent.tool_count} {'tool' if agent.tool_count == 1 else 'tools'}"]
    elapsed = _duration(agent.duration_ms)
    if elapsed:
        stats.append(elapsed)
    if agent.tokens:
        stats.append(f"{_tokens(agent.tokens)} tokens")
    preview = tuple(line for line in (agent.latest_activity, agent.result or agent.error) if line)[:2]
    return ToolPresentation(marker, action, status, agent.task or task, " · ".join(stats), preview, _agent_tone(phase), True)


def render_mcp(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    server = str(entry.arguments.get("server") or entry.metadata.get("mcp_server") or "MCP")
    tool = str(entry.arguments.get("tool") or entry.metadata.get("mcp_tool") or entry.tool_name)
    return _presentation(entry, "Using" if entry.streaming else "Used", label=tool, argument=f"MCP/{server}", collapsed_lines=3)


def render_fallback(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    arguments = json.dumps(entry.arguments, ensure_ascii=False, default=str)
    argument = arguments if len(arguments) <= 180 else arguments[:177] + "..."
    return _presentation(entry, "Using" if entry.streaming else "Used", label=entry.tool_name or "Tool", argument=argument, collapsed_lines=3)


def _presentation(
    entry: TranscriptEntry,
    action: str,
    *,
    label: str = "",
    argument: str = "",
    chip: str = "",
    collapsed_lines: int = 3,
) -> ToolPresentation:
    limit = None if entry.expanded else collapsed_lines
    preview = _preview(entry.content, limit) if collapsed_lines or entry.expanded else ()
    return ToolPresentation(_marker(entry), action, label, argument, chip, preview, _tone(entry), bool(entry.content))


def _preview(value: str, limit: int | None) -> tuple[str, ...]:
    lines = value.splitlines()
    if limit is None or len(lines) <= limit:
        return tuple(lines)
    return (*lines[:limit], f"... ({len(lines) - limit} more lines, ctrl+o to expand)")


def _line_count(value: str) -> int:
    return len(value.splitlines()) if value else 0


def _marker(entry: TranscriptEntry) -> str:
    if entry.status in {"error", "failed", "denied", "blocked"}:
        return "✗"
    if entry.streaming or entry.status in {"running", "requested", "preparing", "awaiting_approval"}:
        return "⠋"
    return "●"


def _tone(entry: TranscriptEntry) -> str:
    if entry.status in {"error", "failed", "denied", "blocked"}:
        return "error"
    if entry.status in {"awaiting_approval", "cancelled", "paused"}:
        return "warning"
    if entry.status in {"ok", "completed", "done"}:
        return "success"
    return "running"


def _agent_tone(phase: str) -> str:
    if phase in {"failed", "cancelled"}:
        return "error"
    if phase in {"blocked", "paused", "waiting_permission"}:
        return "warning"
    if phase == "completed":
        return "success"
    return "running"


def _duration(milliseconds: int) -> str:
    if milliseconds <= 0:
        return ""
    seconds = milliseconds // 1000
    if seconds < 60:
        return f"{seconds}s"
    return f"{seconds // 60}m{seconds % 60}s"


def _tokens(value: int) -> str:
    if value < 1024:
        return str(value)
    return f"{value / 1024:.1f}k"
