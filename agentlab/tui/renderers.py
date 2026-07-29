"""Registry-driven semantic tool presentation."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agentlab.core.diff import DiffSet
from agentlab.tui.state import AppState, TranscriptEntry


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
        {"Read", "Glob", "Grep", "NotebookEdit", "read_file", "read_tool_result", "read_artifact", "list_dir", "search_text", "glob_files"},
        render_read,
    )
    registry.register({"web_search", "web_fetch"}, render_web)
    registry.register({"Bash", "ShellJobRead", "ShellJobStop"}, render_shell)
    registry.register({"Write", "Edit", "NotebookEdit", "write_file", "edit_file", "apply_patch", "sandbox_apply"}, render_write)
    registry.register({"TaskCreate", "TaskUpdate", "TaskList", "TaskGet"}, render_task)
    registry.register({"Agent", "SendMessage"}, render_agent)
    registry.register({"mcp_list_servers", "mcp_list_tools", "mcp_call_tool"}, render_mcp)
    return registry


def render_read(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    argument = _first_argument(entry, "file_path", "path", "pattern", "query") or "."
    action = {
        "list_dir": ("Listing", "Listed"),
        "search_text": ("Searching", "Searched"),
        "glob_files": ("Matching", "Matched"),
        "Glob": ("Matching", "Matched"),
        "Grep": ("Searching", "Searched"),
    }.get(entry.tool_name, ("Reading", "Read"))[0 if entry.streaming else 1]
    lines = _line_count(entry.content)
    chip = f"{lines} {'line' if lines == 1 else 'lines'}" if lines else ""
    return _presentation(entry, action, argument=argument, chip=chip)


def render_web(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    target = _first_argument(entry, "query", "url")
    provider = str(entry.metadata.get("provider") or entry.metadata.get("backend") or "")
    host = str(entry.metadata.get("host") or "")
    source_count = int(entry.metadata.get("source_count") or 0)
    if entry.tool_name == "web_search":
        action = "Searching" if entry.streaming else "Searched"
    else:
        action = "Fetching" if entry.streaming else "Fetched"
        target = host or target
    failed = entry.status in FAILED_STATUSES
    if failed:
        action = _web_failure_label(str(entry.metadata.get("error_type") or ""))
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
    return _presentation(entry, action, label="Web", argument=target, chip=" · ".join(parts), include_progress=True)


def render_shell(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    command = _one_line(_first_argument(entry, "command"), 160)
    duration = int(entry.metadata.get("duration_ms") or 0)
    if entry.status in FAILED_STATUSES:
        action = "Command failed"
    else:
        action = "Running a command" if entry.streaming else "Ran a command"
    return _presentation(entry, action, argument=command, chip=_duration(duration), include_progress=True)


def render_write(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    path = _first_argument(entry, "path", "file_path")
    diff = dict(entry.metadata.get("diff_preview") or {})
    review = DiffSet.from_payload(diff)
    if review is not None:
        files = review.files
        if len(files) == 1:
            file = files[0]
            path = file.path
            action = "Write" if file.status == "added" else "Update"
            if entry.streaming:
                action = "Writing" if action == "Write" else "Updating"
            if file.status == "added":
                chip = f"Wrote {file.additions} {'line' if file.additions == 1 else 'lines'}"
            elif file.status == "deleted":
                chip = f"Removed {file.deletions} {'line' if file.deletions == 1 else 'lines'}"
            else:
                chip = f"Added {file.additions} lines, removed {file.deletions} lines"
        else:
            action = "Applying patch" if entry.streaming else "Update"
            chip = f"{len(files)} files  +{review.additions} -{review.deletions}"
        return _presentation(entry, action, argument=path, chip=chip, result="", include_progress=True)

    files = diff.get("changed_files") or entry.arguments.get("changed_files") or []
    chip = f"{len(files)} files" if isinstance(files, list) and files else ""
    actions = {
        "write_file": ("Writing", "Wrote"),
        "edit_file": ("Editing", "Edited"),
        "apply_patch": ("Applying patch", "Applied patch"),
        "sandbox_apply": ("Applying patch", "Applied patch"),
    }
    body = str(diff.get("diff") or entry.content)
    return _presentation(
        entry,
        actions.get(entry.tool_name, ("Writing", "Wrote"))[0 if entry.streaming else 1],
        argument=path,
        chip=chip,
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
        action = "Creating" if entry.streaming else "Created"
        requested = entry.arguments.get("tasks")
        count = count or (len(requested) if isinstance(requested, list) else 1)
        label = f"{count} {'task' if count == 1 else 'tasks'}"
    elif entry.tool_name == "TaskUpdate":
        action = "Updating" if entry.streaming else "Updated"
        label = "Task"
    elif entry.tool_name == "task_replan":
        action = "Replanning" if entry.streaming else "Replanned"
        label = "Task"
    elif entry.tool_name == "TaskList":
        action = "Listing" if entry.streaming else "Listed"
        label = f"{count} {'task' if count == 1 else 'tasks'}"
        subject = ""
    else:
        action = "Getting" if entry.streaming else "Got"
        label = "Task"

    if entry.status in FAILED_STATUSES:
        action = "Task failed"
        label = ""

    chip = _task_status_chip(tasks) if entry.tool_name == "TaskList" else status
    return _presentation(entry, action, label=label, argument=subject, chip=chip, include_progress=True)


def render_agent(entry: TranscriptEntry, state: AppState | None = None) -> ToolPresentation:
    agent_id = str(entry.metadata.get("agent_id") or "")
    agent = state.workspace.agents.get(agent_id) if state is not None and agent_id else None
    task = _first_argument(entry, "task", "description", "agent_id")
    if agent is None:
        return _presentation(entry, "Starting" if entry.streaming else "Used", label="Agent", argument=task, include_progress=True)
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
        marker,
        f"{agent.name} Agent",
        status,
        agent.task or task,
        " · ".join(stats),
        preview,
        _agent_tone(phase),
        _is_expandable(entry, result=details),
    )


def render_mcp(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    server = _first_argument(entry, "server") or str(entry.metadata.get("mcp_server") or "MCP")
    tool = _first_argument(entry, "tool") or str(entry.metadata.get("mcp_tool") or entry.tool_name)
    actions = {
        "mcp_list_servers": ("Listing", "Listed"),
        "mcp_list_tools": ("Listing", "Listed"),
        "mcp_call_tool": ("Calling", "Called"),
    }
    action = actions.get(entry.tool_name, ("Using", "Used"))[0 if entry.streaming else 1]
    return _presentation(entry, action, label=tool, argument=f"MCP/{server}", include_progress=True)


def render_fallback(entry: TranscriptEntry, _: AppState | None = None) -> ToolPresentation:
    argument = _fallback_argument(entry.arguments)
    return _presentation(
        entry,
        "Using" if entry.streaming else "Used",
        label=entry.tool_name or "Tool",
        argument=argument,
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

    presentation = default_tool_renderers().render(entry, state)
    action = presentation.action
    label = presentation.label
    target = presentation.argument

    if entry.tool_name == "web_search":
        action, label = "Searching the web", ""
    elif entry.tool_name == "Bash":
        action, label = "Running command", ""
    elif entry.tool_name == "Agent":
        action, label = "Starting agent", ""
    elif entry.tool_name == "SendMessage":
        action, label = "Sending message", ""
    elif entry.tool_name == "mcp_list_servers":
        action, label, target = "Listing MCP servers", "", ""
    elif entry.tool_name == "mcp_list_tools":
        action, label = "Listing MCP tools", ""
    elif entry.tool_name == "mcp_call_tool":
        action, label = "Calling MCP tool", ""
    elif entry.tool_name in {"Write", "Edit", "NotebookEdit", "write_file", "edit_file", "apply_patch", "sandbox_apply"}:
        label = ""
    elif action == "Using":
        action = f"Running {label or entry.tool_name or 'tool'}"
        label = ""

    parts = [part for part in (action, label, target) if part]
    return " ".join(parts).strip() + "..."


def _presentation(
    entry: TranscriptEntry,
    action: str,
    *,
    label: str = "",
    argument: str = "",
    chip: str = "",
    result: str | None = None,
    include_progress: bool = False,
) -> ToolPresentation:
    effective_result = entry.content if result is None else result
    return ToolPresentation(
        _marker(entry),
        action,
        label,
        _one_line(argument, 180),
        chip,
        _details(entry, result=effective_result, include_progress=include_progress),
        _tone(entry),
        _is_expandable(entry, result=effective_result),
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


def _semantic_argument_lines(entry: TranscriptEntry) -> list[str]:
    arguments = entry.arguments
    if entry.tool_name in READ_TOOLS:
        return _read_range_lines(arguments)
    if entry.tool_name in SEARCH_TOOLS:
        root = str(arguments.get("path") or arguments.get("directory") or "")
        return [f"In {root}"] if root else []
    if entry.tool_name in LIST_TOOLS:
        path = str(arguments.get("path") or arguments.get("directory") or "")
        return [f"Directory: {path}"] if path else []
    if entry.tool_name == "Bash":
        lines: list[str] = []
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
        return [f"Changed {len(files)} {'file' if len(files) == 1 else 'files'}"] if files else []
    if entry.tool_name in {"Agent", "SendMessage"}:
        task = _first_argument(entry, "task", "description")
        return [f"Task: {task}"] if task else []
    return []


def _semantic_result_lines(entry: TranscriptEntry, result: str) -> list[str]:
    output = _result_text(result)
    if entry.tool_name in READ_TOOLS:
        count = _line_count(output)
        return [f"Read {count} {'line' if count == 1 else 'lines'}"] if count else []
    if entry.tool_name in SEARCH_TOOLS | LIST_TOOLS:
        count = _line_count(output)
        if not count:
            return []
        singular, plural = ("match", "matches") if entry.tool_name in SEARCH_TOOLS else ("entry", "entries")
        lines = [f"Found {count} {singular if count == 1 else plural}:"]
        lines.extend(f"  {line}" for line in _bounded_detail_lines(output))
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
    if entry.tool_name in {"Agent", "SendMessage"}:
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


def _web_failure_label(error_type: str) -> str:
    return {
        "blocked_by_policy": "Web request blocked",
        "redirect_requires_approval": "Redirect needs approval",
        "timeout": "Web request timed out",
        "dns_error": "Web hostname failed",
        "tls_error": "Web TLS check failed",
        "not_found": "Web page not found",
        "rate_limited": "Web request rate limited",
        "bot_challenge": "Web bot challenge blocked",
        "login_required": "Web login required",
        "response_too_large": "Web response too large",
        "unsupported_content_type": "Web content unsupported",
        "extraction_empty": "Web page had no readable text",
    }.get(error_type, "Web request failed")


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
