"""Registry-driven semantic tool presentation."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agentlab.tui.state import AppState, TranscriptEntry
from agentlab.workspace.diff import DiffSet

PREVIEW_LINE_CHARS = 240
COLLAPSED_ERROR_LINES = 3
DETAIL_RESULT_LINES = 8
DETAIL_RESULT_HEAD_LINES = 5
DETAIL_RESULT_TAIL_LINES = 3
FAILED_STATUSES = {"error", "failed", "denied", "blocked"}

READ_TOOLS = {"Read", "read_file", "read_tool_result", "read_artifact"}
SEARCH_TOOLS = {"Glob", "Grep", "search_text", "glob_files"}
LIST_TOOLS = {"list_dir"}
WEB_TOOLS = {"web_search", "web_fetch"}
WRITE_TOOLS = {"Write", "Edit", "NotebookEdit", "write_file", "edit_file", "apply_patch", "sandbox_apply"}
TASK_TOOLS = {"TaskCreate", "TaskUpdate", "TaskList", "TaskGet", "task_replan"}

DISPLAY_NAMES = {
    "Read": "Read",
    "read_file": "Read",
    "read_tool_result": "Read",
    "read_artifact": "Read",
    "Glob": "Search",
    "Grep": "Search",
    "search_text": "Search",
    "glob_files": "Search",
    "list_dir": "List",
    "Bash": "Bash",
    "ShellJobRead": "Shell Job",
    "ShellJobStop": "Shell Job",
    "Write": "Write",
    "write_file": "Write",
    "Edit": "Edit",
    "edit_file": "Edit",
    "NotebookEdit": "Edit Notebook",
    "apply_patch": "Apply Patch",
    "sandbox_apply": "Apply Patch",
    "web_search": "Web Search",
    "web_fetch": "Fetch",
    "TaskCreate": "Task",
    "TaskUpdate": "Task",
    "TaskList": "Task",
    "TaskGet": "Task",
    "task_replan": "Task",
    "Agent": "Agent",
    "SendMessage": "Send Message",
    "TaskStop": "Stop Agent",
    "mcp_list_servers": "MCP",
    "mcp_list_tools": "MCP",
    "mcp_call_tool": "MCP",
}


@dataclass(frozen=True, slots=True)
class ToolPresentation:
    marker: str
    display_name: str
    input_summary: str = ""
    result_summary: str = ""
    preview_lines: tuple[str, ...] = ()
    tone: str = "muted"
    expandable: bool = False

    @property
    def icon(self) -> str:
        return self.marker

    @property
    def title(self) -> str:
        return self.display_name

    @property
    def detail(self) -> str:
        return self.input_summary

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
        {"Read", "Glob", "Grep", "read_file", "read_tool_result", "read_artifact", "list_dir", "search_text", "glob_files"},
        render_read,
    )
    registry.register({"web_search", "web_fetch"}, render_web)
    registry.register({"Bash", "ShellJobRead", "ShellJobStop"}, render_shell)
    registry.register({"Write", "Edit", "NotebookEdit", "write_file", "edit_file", "apply_patch", "sandbox_apply"}, render_write)
    registry.register({"TaskCreate", "TaskUpdate", "TaskList", "TaskGet", "task_replan"}, render_task)
    registry.register({"Agent", "SendMessage", "TaskStop"}, render_agent)
    registry.register({"mcp_list_servers", "mcp_list_tools", "mcp_call_tool"}, render_mcp)
    return registry


def render_read(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    if entry.tool_name in SEARCH_TOOLS:
        input_summary = _search_input_summary(entry)
    elif entry.tool_name in LIST_TOOLS:
        input_summary = _path_input_summary(entry, "path", "directory")
    else:
        input_summary = _read_input_summary(entry)
    return _presentation(
        entry,
        _display_name(entry.tool_name),
        input_summary=input_summary,
        result_summary=_read_result_summary(entry),
    )


def render_web(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    target = _first_argument(entry, "query", "url")
    provider = str(entry.metadata.get("provider") or entry.metadata.get("backend") or "")
    source_count = int(entry.metadata.get("source_count") or 0)
    failed = entry.status in FAILED_STATUSES
    parts = [part for part in (provider, f"{source_count} sources" if source_count else "", "artifact" if entry.metadata.get("artifact_ref") else "") if part]
    if entry.metadata.get("summary_used"):
        parts.append("summary")
    if entry.metadata.get("redirect_url"):
        parts.append("redirect approval")
    if entry.metadata.get("cache_hit"):
        parts.append("cache hit")
    duration = _duration(int(entry.metadata.get("duration_ms") or entry.metadata.get("web_duration_ms") or 0))
    if duration:
        parts.append(duration)
    if failed:
        reason = _web_failure_reason(str(entry.metadata.get("error_type") or ""))
        if reason:
            parts.append(reason)
    input_summary = _named_value("query" if entry.tool_name == "web_search" else "url", target)
    return _presentation(
        entry,
        _display_name(entry.tool_name),
        input_summary=input_summary,
        result_summary=" · ".join(parts),
        include_progress=True,
    )


def render_shell(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    command = _one_line(_first_argument(entry, "command", "job_id"), 160)
    duration = int(entry.metadata.get("duration_ms") or 0)
    return _presentation(
        entry,
        _display_name(entry.tool_name),
        input_summary=_named_value("command" if entry.tool_name == "Bash" else "job", command),
        result_summary=_duration(duration),
        include_progress=True,
    )


def render_write(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    path = _first_argument(entry, "path", "file_path")
    diff = dict(entry.metadata.get("diff_preview") or {})
    review = DiffSet.from_payload(diff)
    if review is not None:
        files = review.files
        if len(files) == 1:
            file = files[0]
            path = file.path
            if file.status == "added":
                result_summary = f"{file.additions} {'line' if file.additions == 1 else 'lines'} added"
            elif file.status == "deleted":
                result_summary = f"{file.deletions} {'line' if file.deletions == 1 else 'lines'} removed"
            else:
                result_summary = f"+{file.additions} -{file.deletions} lines"
        else:
            result_summary = f"{len(files)} files · +{review.additions} -{review.deletions}"
        return _presentation(
            entry,
            _display_name(entry.tool_name),
            input_summary=_named_value("path", path),
            result_summary=result_summary,
            result="",
            include_progress=True,
        )

    files = diff.get("changed_files") or entry.arguments.get("changed_files") or []
    result_summary = f"{len(files)} files" if isinstance(files, list) and files else ""
    body = str(diff.get("diff") or entry.content)
    return _presentation(
        entry,
        _display_name(entry.tool_name),
        input_summary=_named_value("path", path),
        result_summary=result_summary,
        result=body,
        include_progress=True,
    )


def render_task(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    tasks = _task_payloads(entry)
    task = _task_payload(entry, tasks)
    count = len(tasks)
    subject = str(task.get("subject") or entry.arguments.get("subject") or entry.arguments.get("task_id") or "")
    status = str(task.get("status") or "")

    if entry.tool_name == "TaskCreate":
        requested = entry.arguments.get("tasks")
        count = count or (len(requested) if isinstance(requested, list) else 1)
        result_summary = f"{count} {'task' if count == 1 else 'tasks'}"
    elif entry.tool_name == "TaskUpdate":
        result_summary = status
    elif entry.tool_name == "task_replan":
        result_summary = status
    elif entry.tool_name == "TaskList":
        result_summary = f"{count} {'task' if count == 1 else 'tasks'}"
        subject = ""
    else:
        result_summary = status

    if entry.tool_name == "TaskList":
        statuses = _task_status_chip(tasks)
        result_summary = " · ".join(part for part in (result_summary, statuses) if part)
    return _presentation(
        entry,
        _display_name(entry.tool_name),
        input_summary=_named_value("task", subject),
        result_summary=result_summary,
        include_progress=True,
    )


def render_agent(entry: TranscriptEntry, state: AppState | None = None) -> ToolPresentation:
    agent_id = str(entry.metadata.get("agent_id") or "")
    agent = state.workspace.agents.get(agent_id) if state is not None and agent_id else None
    task = _first_argument(entry, "task", "description", "agent_id")
    if agent is None:
        return _presentation(
            entry,
            _display_name(entry.tool_name),
            input_summary=_agent_input_summary(entry, task),
            include_progress=True,
        )
    phase = agent.phase
    marker = "✗" if phase in {"failed", "cancelled"} else "●" if phase in {"completed", "blocked", "paused"} else "⠋"
    status = {
        "completed": "Completed (partial)" if agent.outcome == "partial" else "Completed",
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
    details = "\n".join(line for line in (agent.latest_activity, agent.result or agent.error) if line)
    preview = _details(entry, result=details, include_progress=True)
    return ToolPresentation(
        marker=marker,
        display_name=_display_name(entry.tool_name),
        input_summary=_agent_input_summary(entry, agent.task or task),
        result_summary=" · ".join(part for part in (status, *stats) if part),
        preview_lines=preview,
        tone=_agent_tone(phase),
        expandable=_is_expandable(entry, result=details),
    )


def render_mcp(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    server = _first_argument(entry, "server") or str(entry.metadata.get("mcp_server") or "MCP")
    tool = _first_argument(entry, "tool") or str(entry.metadata.get("mcp_tool") or entry.tool_name)
    fields = [
        _named_value("server", server if entry.tool_name != "mcp_list_servers" else ""),
        _named_value("tool", tool if entry.tool_name == "mcp_call_tool" else ""),
    ]
    return _presentation(
        entry,
        _display_name(entry.tool_name),
        input_summary=" · ".join(field for field in fields if field),
        result_summary=_result_count_summary(entry, "result"),
        include_progress=True,
    )


def render_fallback(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    return _presentation(
        entry,
        _display_name(entry.tool_name),
        input_summary=_fallback_input_summary(entry.arguments),
        include_progress=True,
    )


def tool_activity_summary(entry: TranscriptEntry, state: AppState | None = None) -> str:
    """Return the compact, present-tense description used by live activity UIs."""

    if entry.status == "awaiting_approval":
        return "Waiting for approval..."
    if entry.status == "review_ready" and entry.tool_name == "sandbox_apply":
        return "Reviewing changes..."
    if entry.status == "preparing":
        return "Preparing tool..."

    target = _activity_target(entry)
    action = {
        "Read": "Reading",
        "read_file": "Reading",
        "read_tool_result": "Reading",
        "read_artifact": "Reading",
        "Glob": "Searching",
        "Grep": "Searching",
        "search_text": "Searching",
        "glob_files": "Searching",
        "list_dir": "Listing",
        "web_search": "Searching the web",
        "web_fetch": "Fetching",
        "Bash": "Running command",
        "ShellJobRead": "Reading shell job",
        "ShellJobStop": "Stopping shell job",
        "Write": "Writing",
        "write_file": "Writing",
        "Edit": "Editing",
        "edit_file": "Editing",
        "NotebookEdit": "Editing notebook",
        "apply_patch": "Applying patch",
        "sandbox_apply": "Applying patch",
        "TaskCreate": "Creating tasks",
        "TaskUpdate": "Updating task",
        "TaskList": "Listing tasks",
        "TaskGet": "Getting task",
        "task_replan": "Replanning tasks",
        "Agent": "Starting agent",
        "SendMessage": "Sending message",
        "TaskStop": "Stopping agent",
        "mcp_list_servers": "Listing MCP servers",
        "mcp_list_tools": "Listing MCP tools",
        "mcp_call_tool": "Calling MCP tool",
    }.get(entry.tool_name, f"Running {_display_name(entry.tool_name)}")
    return " ".join(part for part in (action, target) if part).strip() + "..."


def _presentation(
    entry: TranscriptEntry,
    display_name: str,
    *,
    input_summary: str = "",
    result_summary: str = "",
    result: str | None = None,
    include_progress: bool = False,
) -> ToolPresentation:
    effective_result = entry.content if result is None else result
    return ToolPresentation(
        marker=_marker(entry),
        display_name=display_name,
        input_summary=_one_line(input_summary, 180),
        result_summary=result_summary,
        preview_lines=_details(entry, result=effective_result, include_progress=include_progress),
        tone=_tone(entry),
        expandable=_is_expandable(entry, result=effective_result),
    )


def _details(entry: TranscriptEntry, *, result: str, include_progress: bool) -> tuple[str, ...]:
    if entry.expanded:
        return _semantic_details(entry, result=result, include_progress=include_progress)
    if entry.status in FAILED_STATUSES and result:
        return _preview(_result_text(result), COLLAPSED_ERROR_LINES)
    if include_progress and entry.streaming:
        progress = _progress_text(entry)
        if progress:
            return _preview(progress, 2)
    return ()


def _semantic_details(entry: TranscriptEntry, *, result: str, include_progress: bool) -> tuple[str, ...]:
    """Render tool-specific detail without exposing a generic JSON dump."""

    lines = _semantic_argument_lines(entry)
    if entry.status in FAILED_STATUSES:
        error = _result_text(result) or str(entry.metadata.get("error_type") or "Tool failed")
        lines.append("Error:")
        lines.extend(f"  {line}" for line in _bounded_detail_lines(error))
        return tuple(lines)

    lines.extend(_semantic_result_lines(entry, result))
    if include_progress and entry.streaming:
        progress = _progress_text(entry)
        if progress:
            lines.append("Progress:")
            lines.extend(f"  {line}" for line in _bounded_detail_lines(progress))
    return tuple(lines)


def _display_name(tool_name: str) -> str:
    """Map protocol names to stable user-facing names without changing the protocol."""

    return DISPLAY_NAMES.get(tool_name, tool_name or "Tool")


def _named_value(name: str, value: object) -> str:
    text = "" if value is None or value == "" else str(value).strip()
    return f"{name}: {text}" if text else ""


def _path_input_summary(entry: TranscriptEntry, *keys: str) -> str:
    return _named_value("path", _first_argument(entry, *keys))


def _search_input_summary(entry: TranscriptEntry) -> str:
    pattern = _first_argument(entry, "pattern", "query")
    path = _first_argument(entry, "path", "directory") or "."
    return " · ".join(
        field
        for field in (
            _named_value("pattern", pattern),
            _named_value("path", path),
        )
        if field
    )


def _read_input_summary(entry: TranscriptEntry) -> str:
    path = _first_argument(entry, "file_path", "path")
    range_lines = _read_range_lines(entry.arguments)
    range_summary = range_lines[0].replace("Lines: ", "lines: ").replace("From line ", "from line ") if range_lines else ""
    return " · ".join(field for field in (_named_value("path", path), range_summary) if field)


def _agent_input_summary(entry: TranscriptEntry, task: str) -> str:
    if entry.tool_name == "TaskStop":
        return _named_value("task", _first_argument(entry, "task_id", "taskId"))
    if entry.tool_name == "SendMessage":
        return " · ".join(
            field
            for field in (
                _named_value("agent", _first_argument(entry, "agent_id", "agentId")),
                _named_value("message", _first_argument(entry, "message")),
            )
            if field
        )
    agent = _first_argument(entry, "agent")
    return " · ".join(field for field in (_named_value("agent", agent), _named_value("task", task)) if field)


def _fallback_input_summary(arguments: dict[str, Any]) -> str:
    for key in ("path", "file_path", "query", "pattern", "url", "command", "subject", "task_id", "id", "name"):
        value = arguments.get(key)
        if isinstance(value, (str, int, float, bool)) and str(value):
            return _named_value(key, value)
    for key, value in arguments.items():
        if isinstance(value, (str, int, float, bool)) and str(value):
            return _named_value(key, value)
    return ""


def _activity_target(entry: TranscriptEntry) -> str:
    if entry.tool_name in SEARCH_TOOLS:
        return _first_argument(entry, "pattern", "query")
    if entry.tool_name in READ_TOOLS | LIST_TOOLS | WRITE_TOOLS:
        return _first_argument(entry, "file_path", "path", "directory")
    if entry.tool_name in WEB_TOOLS:
        return _first_argument(entry, "query", "url")
    if entry.tool_name == "Bash":
        return _first_argument(entry, "command")
    if entry.tool_name in {"Agent", "SendMessage"}:
        return _first_argument(entry, "task", "description", "agent_id")
    if entry.tool_name == "TaskStop":
        return _first_argument(entry, "task_id", "taskId")
    if entry.tool_name.startswith("mcp_"):
        server = _first_argument(entry, "server") or str(entry.metadata.get("mcp_server") or "")
        return f"MCP/{server}" if server else ""
    return _fallback_argument(entry.arguments)


def _read_result_summary(entry: TranscriptEntry, result: str | None = None) -> str:
    output = _result_text(entry.content if result is None else result)
    if entry.tool_name in SEARCH_TOOLS:
        return _search_result_summary(entry, output)
    if entry.tool_name in LIST_TOOLS:
        return _list_result_summary(entry, output)
    count = _line_count(output)
    return f"Read {count} {'line' if count == 1 else 'lines'}" if count else ""


def _search_result_summary(entry: TranscriptEntry, output: str) -> str:
    count = _metadata_count(entry, "match_count")
    if count is None:
        if not output.strip():
            return ""
        count = _legacy_match_count(entry, output)
    if entry.tool_name in {"Glob", "glob_files"}:
        return _found_count(count, "file")
    if entry.tool_name == "Grep":
        mode = str(entry.metadata.get("output_mode") or entry.arguments.get("output_mode") or entry.arguments.get("outputMode") or "files_with_matches")
        if mode == "content":
            return _found_count(count, "line")
        if mode == "count":
            return _found_count(_grep_count_total(entry, output, count), "match")
        return _found_count(count, "file")
    return _found_count(count, "match")


def _list_result_summary(entry: TranscriptEntry, output: str) -> str:
    count = _metadata_count(entry, "entry_count")
    if count is None:
        entries = entry.metadata.get("entries")
        if isinstance(entries, list):
            count = len(entries)
    if count is None:
        if not output.strip():
            return ""
        count = _legacy_line_count(output)
    return _found_count(count, "entry")


def _result_count_summary(entry: TranscriptEntry, unit: str) -> str:
    count = _metadata_count(entry, "result_count")
    if count is None:
        count = _legacy_line_count(_result_text(entry.content))
    return _found_count(count, unit) if count else ""


def _metadata_count(entry: TranscriptEntry, key: str) -> int | None:
    value = entry.metadata.get(key)
    if value in {None, ""}:
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def _legacy_match_count(entry: TranscriptEntry, output: str) -> int:
    return _legacy_line_count(output)


def _legacy_line_count(output: str) -> int:
    return len(_result_items_from_text(output))


def _grep_count_total(entry: TranscriptEntry, output: str, fallback: int) -> int:
    values = entry.metadata.get("matches")
    lines = [str(value) for value in values] if isinstance(values, list) else _result_items_from_text(output)
    totals = [_grep_count_value(line) for line in lines]
    return sum(value for value in totals if value is not None) if totals and all(value is not None for value in totals) else fallback


def _grep_count_value(line: str) -> int | None:
    _, separator, value = line.rpartition(":")
    if not separator:
        return None
    try:
        return max(0, int(value.strip()))
    except ValueError:
        return None


def _found_count(count: int, unit: str) -> str:
    plural = {"match": "matches"}.get(unit, f"{unit}s")
    return f"Found {count} {unit if count == 1 else plural}"


def _result_items(entry: TranscriptEntry, output: str) -> list[str]:
    values = entry.metadata.get("matches")
    if entry.tool_name in LIST_TOOLS:
        values = entry.metadata.get("entries", values)
    if isinstance(values, list):
        return [_result_item_text(value) for value in values if _result_item_text(value)]
    return _result_items_from_text(output)


def _result_item_text(value: object) -> str:
    if isinstance(value, dict):
        path = str(value.get("path") or "")
        line = value.get("line") or value.get("line_number")
        column = value.get("column")
        text = str(value.get("text") or "")
        location = ":".join(str(part) for part in (path, line, column) if part not in {None, ""})
        return ":".join(part for part in (location, text) if part)
    return str(value).strip()


def _result_items_from_text(output: str) -> list[str]:
    return [line for line in output.splitlines() if line.strip() and line.strip() != "[no matches]"]


def _semantic_argument_lines(entry: TranscriptEntry) -> list[str]:
    arguments = entry.arguments
    if entry.tool_name in READ_TOOLS:
        path = _first_argument(entry, "file_path", "path")
        return ([f"Path: {path}"] if path else []) + _read_range_lines(arguments)
    if entry.tool_name in SEARCH_TOOLS:
        pattern = _first_argument(entry, "pattern", "query")
        root = _first_argument(entry, "path", "directory") or "."
        lines = [f"Pattern: {pattern}"] if pattern else []
        return [*lines, f"Path: {root}"]
    if entry.tool_name in LIST_TOOLS:
        path = str(arguments.get("path") or arguments.get("directory") or "")
        return [f"Directory: {path}"] if path else []
    if entry.tool_name == "Bash":
        command = _first_argument(entry, "command")
        lines: list[str] = [f"Command: {command}"] if command else []
        exit_status = _exit_status(entry)
        if exit_status is not None:
            lines.append(f"Exit status: {exit_status}")
        duration = _duration(int(entry.metadata.get("duration_ms") or 0))
        if duration:
            lines.append(f"Duration: {duration}")
        return lines
    if entry.tool_name in WEB_TOOLS:
        return _web_detail_lines(entry)
    if entry.tool_name in WRITE_TOOLS:
        files = _changed_files(entry)
        path = _first_argument(entry, "path", "file_path")
        lines = [f"Path: {path}"] if path else []
        if files:
            lines.append(f"Changed {len(files)} {'file' if len(files) == 1 else 'files'}")
        return lines
    if entry.tool_name in {"Agent", "SendMessage"}:
        task = _first_argument(entry, "task", "description")
        return [f"Task: {task}"] if task else []
    if entry.tool_name == "TaskStop":
        target = _first_argument(entry, "task_id", "taskId")
        return [f"Target: {target}"] if target else []
    return []


def _semantic_result_lines(entry: TranscriptEntry, result: str) -> list[str]:
    output = _result_text(result)
    if entry.tool_name in READ_TOOLS:
        count = _line_count(output)
        return [f"Read {count} {'line' if count == 1 else 'lines'}"] if count else []
    if entry.tool_name in SEARCH_TOOLS | LIST_TOOLS:
        summary = _read_result_summary(entry, result)
        if not summary:
            return []
        matches = _result_items(entry, output)
        lines = [f"{summary}:" if matches else summary]
        lines.extend(f"  {line}" for line in _bounded_detail_lines("\n".join(matches)))
        return lines
    if entry.tool_name in WEB_TOOLS:
        if not output:
            return []
        lines = ["Response:"]
        lines.extend(f"  {line}" for line in _bounded_detail_lines(output))
        return lines
    if entry.tool_name == "Bash":
        if not output:
            return []
        lines = ["Output:"]
        lines.extend(f"  {line}" for line in _bounded_detail_lines(output))
        return lines
    if entry.tool_name in WRITE_TOOLS:
        diff = str((entry.metadata.get("diff_preview") or {}).get("diff") or output)
        if not diff:
            return []
        lines = ["Changes:"]
        lines.extend(f"  {line}" for line in _bounded_detail_lines(diff))
        return lines
    if entry.tool_name in TASK_TOOLS:
        tasks = _task_payloads(entry)
        if not tasks:
            return []
        return [f"{task.get('subject') or task.get('id') or 'Task'} · {task.get('status') or 'pending'}" for task in tasks[:DETAIL_RESULT_LINES]]
    if entry.tool_name in {"Agent", "SendMessage", "TaskStop"}:
        if not output:
            return []
        lines = ["Update:"]
        lines.extend(f"  {line}" for line in _bounded_detail_lines(output))
        return lines
    if not output:
        return []
    lines = ["Output:"]
    lines.extend(f"  {line}" for line in _bounded_detail_lines(output))
    return lines


def _web_failure_reason(error_type: str) -> str:
    return {
        "blocked_by_policy": "policy blocked",
        "redirect_requires_approval": "open redirect URL",
        "timeout": "retry later",
        "dns_error": "check host",
        "tls_error": "valid HTTPS required",
        "not_found": "use current URL",
        "rate_limited": "retry later",
        "bot_challenge": "browser needed",
        "login_required": "public source needed",
        "response_too_large": "use narrower page",
        "unsupported_content_type": "use text page",
        "extraction_empty": "use another source",
    }.get(error_type, error_type.replace("_", " ") if error_type else "")


def _web_detail_lines(entry: TranscriptEntry) -> list[str]:
    metadata = entry.metadata
    lines: list[str] = []
    url = str(metadata.get("url") or _first_argument(entry, "url") or "")
    host = str(metadata.get("host") or "")
    provider = str(metadata.get("provider") or metadata.get("backend") or "")
    status = metadata.get("http_status")
    duration = _duration(int(metadata.get("duration_ms") or metadata.get("web_duration_ms") or 0))
    if url:
        lines.append(f"URL: {url}")
    if host:
        lines.append(f"Host: {host}")
    if provider:
        lines.append(f"Provider: {provider}")
    if status not in {None, ""}:
        lines.append(f"HTTP status: {status}")
    if duration:
        lines.append(f"Duration: {duration}")
    if metadata.get("cache_hit"):
        lines.append("Cache: hit")
    elif entry.tool_name == "web_fetch" and entry.status not in FAILED_STATUSES:
        lines.append("Cache: miss")
    recommendation = str(metadata.get("recommended_next_action") or _web_next_step(str(metadata.get("error_type") or "")))
    if recommendation:
        lines.append(f"Next: {recommendation}")
    return lines


def _web_next_step(error_type: str) -> str:
    return {
        "redirect_requires_approval": "Fetch the redirect URL separately for a new trust check.",
        "timeout": "Retry later or use a more direct source.",
        "dns_error": "Check the host or use another public source.",
        "tls_error": "Use a valid HTTPS source.",
        "rate_limited": "Retry later or use another source.",
        "bot_challenge": "Use an accessible public source.",
        "login_required": "Use an unauthenticated public source.",
        "not_found": "Use the current page URL.",
        "blocked_by_policy": "Use another source or ask for Web Fetch approval.",
        "response_too_large": "Use a narrower page.",
        "unsupported_content_type": "Use a text-based public source.",
        "extraction_empty": "Use another representation of the source.",
    }.get(error_type, "")


def _read_range_lines(arguments: dict[str, Any]) -> list[str]:
    offset = arguments.get("offset", arguments.get("line_start"))
    limit = arguments.get("limit", arguments.get("line_count"))
    if offset in {None, ""} and limit in {None, ""}:
        return []
    try:
        start = int(offset or 1)
        count = int(limit or 0)
    except (TypeError, ValueError):
        return []
    if count > 0:
        return [f"Lines: {start}-{start + count - 1}"]
    return [f"From line {start}"]


def _changed_files(entry: TranscriptEntry) -> list[str]:
    diff = entry.metadata.get("diff_preview") or {}
    review = DiffSet.from_payload(diff) if isinstance(diff, dict) else None
    if review is not None:
        return [item.path for item in review.files]
    files = diff.get("changed_files") if isinstance(diff, dict) else None
    if not isinstance(files, list):
        files = entry.arguments.get("changed_files") or []
    return [str(path) for path in files if path]


def _exit_status(entry: TranscriptEntry) -> str | None:
    for key in ("exit_code", "exit_status", "returncode"):
        value = entry.metadata.get(key)
        if value not in {None, ""}:
            return str(value)
    return None


def _result_text(result: str) -> str:
    """Extract readable output from common structured results without JSON UI."""

    parsed = _json_mapping(result)
    if not parsed:
        return result
    for key in ("error", "stderr", "stdout", "output", "message", "summary", "result"):
        value = parsed.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _bounded_detail_lines(value: str) -> tuple[str, ...]:
    lines = [_one_line(line, PREVIEW_LINE_CHARS) for line in value.splitlines() if line.strip()]
    if len(lines) <= DETAIL_RESULT_LINES:
        return tuple(lines)
    omitted = len(lines) - DETAIL_RESULT_HEAD_LINES - DETAIL_RESULT_TAIL_LINES
    return (
        *lines[:DETAIL_RESULT_HEAD_LINES],
        f"... {omitted} lines omitted ...",
        *lines[-DETAIL_RESULT_TAIL_LINES:],
    )


def _is_expandable(entry: TranscriptEntry, *, result: str) -> bool:
    return bool(entry.arguments or entry.arguments_text or result)


def _progress_text(entry: TranscriptEntry) -> str:
    progress = entry.metadata.get("progress")
    if isinstance(progress, dict):
        for key in ("message", "line", "status", "phase", "output", "chunk"):
            if progress.get(key):
                return str(progress[key])
        return ""
    if progress is not None and progress != "":
        return str(progress)
    return ""


def _task_payloads(entry: TranscriptEntry) -> list[dict[str, Any]]:
    raw = entry.metadata.get("tasks")
    if not isinstance(raw, list):
        raw = _json_mapping(entry.content).get("tasks")
    if not isinstance(raw, list):
        return []
    return [dict(item) for item in raw if isinstance(item, dict)]


def _task_payload(entry: TranscriptEntry, tasks: list[dict[str, Any]]) -> dict[str, Any]:
    raw = entry.metadata.get("task")
    if not isinstance(raw, dict):
        raw = _json_mapping(entry.content).get("task")
    if isinstance(raw, dict):
        return dict(raw)
    return tasks[0] if tasks else {}


def _json_mapping(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return {}
    return dict(parsed) if isinstance(parsed, dict) else {}


def _task_status_chip(tasks: list[dict[str, Any]]) -> str:
    counts = Counter(str(task.get("status") or "pending") for task in tasks)
    return " · ".join(f"{count} {status}" for status, count in counts.items())


def _fallback_argument(arguments: dict[str, Any]) -> str:
    for key in ("path", "file_path", "query", "pattern", "url", "command", "subject", "task_id", "id", "name"):
        value = arguments.get(key)
        if isinstance(value, (str, int, float, bool)) and str(value):
            return str(value)
    for key, value in arguments.items():
        if isinstance(value, (str, int, float, bool)) and str(value):
            return f"{key}={value}"
    return ""


def _first_argument(entry: TranscriptEntry, *keys: str) -> str:
    for key in keys:
        if entry.arguments.get(key) not in {None, ""}:
            return str(entry.arguments[key])
    return ""


def _preview(value: str, limit: int | None) -> tuple[str, ...]:
    return _bounded_lines(value.splitlines(), limit)


def _bounded_lines(lines: list[str], limit: int | None) -> tuple[str, ...]:
    bounded = [_one_line(line, PREVIEW_LINE_CHARS) for line in lines]
    if limit is None or len(bounded) <= limit:
        return tuple(bounded)
    return (*bounded[:limit], f"... ({len(bounded) - limit} more lines, ctrl+o to expand)")


def _one_line(value: str, limit: int) -> str:
    line = " ".join(str(value).splitlines()).strip()
    return line if len(line) <= limit else line[: max(0, limit - 3)] + "..."


def _line_count(value: str) -> int:
    return len(value.splitlines()) if value else 0


def _marker(entry: TranscriptEntry) -> str:
    if entry.status in FAILED_STATUSES:
        return "✗"
    if entry.streaming or entry.status in {"running", "requested", "preparing", "awaiting_approval"}:
        return "⠋"
    return "●"


def _tone(entry: TranscriptEntry) -> str:
    if entry.status in FAILED_STATUSES:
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
