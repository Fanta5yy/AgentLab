"""Presentation helpers for the AgentLab TUI.

This module keeps display policy out of Textual widgets.  Widgets should ask
for a compact presentation model, then render it with minimal local decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from agentlab.tui.models import (
    ActivityItemViewModel,
    RunStatus,
    RunViewModel,
    SubagentRunViewModel,
    TaskItemStatus,
    TaskItemViewModel,
    ToolStepStatus,
    ToolStepViewModel,
    excerpt,
)
from agentlab.tui.theme import (
    STYLE_ERROR,
    STYLE_INFO,
    STYLE_MUTED,
    STYLE_PLAN,
    STYLE_RUNNING,
    STYLE_SUBAGENT,
    STYLE_SUCCESS,
    STYLE_TEXT,
    STYLE_WARNING,
    style_for_status,
)


class RunDisplayKind(StrEnum):
    THINKING = "thinking"
    STREAMING = "streaming"
    TOOL_RUNNING = "tool_running"
    APPROVAL = "approval"
    VERIFYING = "verifying"
    SUBAGENTS_RUNNING = "subagents_running"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    FAILED = "failed"
    DONE = "done"
    IDLE = "idle"


@dataclass(frozen=True, slots=True)
class PresentedRunStatus:
    kind: RunDisplayKind
    title: str
    detail: str = ""
    style: str = "dim"
    icon: str = "+"


@dataclass(frozen=True, slots=True)
class PresentedTool:
    title: str
    detail: str = ""
    style: str = "dim"
    icon: str = "%"
    block: bool = False
    expanded_by_default: bool = False


@dataclass(frozen=True, slots=True)
class PresentedActivity:
    title: str
    detail: str = ""
    style: str = "dim"
    icon: str = "+"
    expanded_by_default: bool = False


@dataclass(frozen=True, slots=True)
class PresentedTask:
    title: str
    detail: str = ""
    style: str = "dim"
    icon: str = "..."


@dataclass(frozen=True, slots=True)
class PresentedSubagent:
    title: str
    detail: str = ""
    style: str = "dim"
    icon: str = "o"


@dataclass(frozen=True, slots=True)
class PresentedTaskLine:
    marker: str
    title: str
    detail: str = ""
    style: str = "dim"


@dataclass(frozen=True, slots=True)
class PresentedTaskBlock:
    title: str
    lines: tuple[PresentedTaskLine, ...]
    summary: str = ""


@dataclass(frozen=True, slots=True)
class PresentedSubagentCompact:
    title: str
    detail: str = ""
    style: str = "dim"
    detail_style: str = "dim"
    agent_id: str = ""


@dataclass(frozen=True, slots=True)
class PresentedChildSessionFooter:
    left: str
    right: str
    style: str = "dim"


@dataclass(frozen=True, slots=True)
class PresentedWorkspaceSummary:
    title: str
    detail: str = ""
    style: str = "dim"


READ_ONLY_TOOLS = {
    "read_file",
    "read_tool_result",
    "read_artifact",
    "list_dir",
    "search_text",
    "glob_files",
    "web_search",
    "web_fetch",
}

ATTENTION_TOOLS = {"write_file", "edit_file", "batch_replace", "run_shell", "sandbox_apply"}


def present_run_status(run: RunViewModel) -> PresentedRunStatus:
    waiting_subagent = next(
        (item for item in run.subagent_runs.values() if item.status == "waiting_permission"),
        None,
    )
    if waiting_subagent is not None:
        detail = waiting_subagent.waiting_for or waiting_subagent.current_tool or waiting_subagent.task
        return PresentedRunStatus(
            RunDisplayKind.APPROVAL,
            "Waiting subagent approval",
            excerpt(detail, 80).replace("\n", " "),
            style=style_for_status("approval", bold=True),
            icon="!",
        )

    if run.status == RunStatus.AWAITING_APPROVAL:
        return PresentedRunStatus(RunDisplayKind.APPROVAL, "Waiting for confirmation", style=style_for_status("approval", bold=True), icon="!")
    if run.status == RunStatus.PAUSED:
        return PresentedRunStatus(RunDisplayKind.PAUSED, "Paused", run.pause_reason, style=STYLE_WARNING, icon="-")
    if run.status == RunStatus.CANCELLED:
        return PresentedRunStatus(RunDisplayKind.CANCELLED, "Cancelled", style=STYLE_WARNING, icon="-")
    if run.status == RunStatus.ERROR:
        return PresentedRunStatus(RunDisplayKind.FAILED, "Failed", run.error, style=style_for_status("error", bold=True), icon="x")
    if run.status == RunStatus.OK:
        return PresentedRunStatus(RunDisplayKind.DONE, "Done", style=STYLE_SUCCESS, icon="-")

    verifying = next(
        (
            item
            for item in reversed(run.activities)
            if item.title.startswith("Verification") and item.status in {"running", "awaiting_approval"}
        ),
        None,
    )
    if verifying is not None:
        return PresentedRunStatus(RunDisplayKind.VERIFYING, "Verifying", verifying.detail, style=STYLE_RUNNING, icon="+")

    active_subagents = [item for item in run.subagent_runs.values() if item.status in {"queued", "running", "waiting_permission"}]
    if active_subagents:
        count = len(active_subagents)
        detail = ", ".join(excerpt(item.task or item.agent, 28).replace("\n", " ") for item in active_subagents[:2])
        if count > 2:
            detail += f", +{count - 2}"
        return PresentedRunStatus(
            RunDisplayKind.SUBAGENTS_RUNNING,
            f"Running {count} agent{'s' if count != 1 else ''}",
            detail,
            style=f"bold {STYLE_SUBAGENT}",
            icon="+",
        )

    running_tool = next(
        (step for step in reversed([run.tool_steps[item] for item in run.tool_order if item in run.tool_steps]) if step.status == ToolStepStatus.RUNNING),
        None,
    )
    if running_tool is not None:
        tool = present_tool(running_tool)
        return PresentedRunStatus(RunDisplayKind.TOOL_RUNNING, f"Running {tool.title}", tool.detail, style=STYLE_RUNNING, icon="+")

    streaming = next((message for message in reversed(run.messages) if message.streaming), None)
    if streaming is not None:
        return PresentedRunStatus(RunDisplayKind.STREAMING, "Writing response", style=STYLE_RUNNING, icon="+")

    if run.agent_status:
        return PresentedRunStatus(RunDisplayKind.THINKING, "Thought", run.agent_status, style=STYLE_WARNING, icon="+")

    if run.status == RunStatus.RUNNING:
        return PresentedRunStatus(RunDisplayKind.THINKING, "Thinking", style=STYLE_WARNING, icon="+")

    return PresentedRunStatus(RunDisplayKind.IDLE, "Idle", style="dim", icon="-")


def present_tool(step: ToolStepViewModel) -> PresentedTool:
    title = tool_label(step.name)
    detail = tool_detail(step.name, step.arguments, step.metadata)
    block = step.name in ATTENTION_TOOLS or bool(step.diff_preview) or step.status in {
        ToolStepStatus.AWAITING_APPROVAL,
        ToolStepStatus.ERROR,
        ToolStepStatus.DENIED,
        ToolStepStatus.CANCELLED,
    }
    style = tool_style(step.status, attention=block)
    icon = "$" if step.name == "run_shell" else ("~" if step.name in READ_ONLY_TOOLS else "%")
    return PresentedTool(
        title=title,
        detail=detail,
        style=style,
        icon=icon,
        block=block,
        expanded_by_default=step.status in {ToolStepStatus.AWAITING_APPROVAL, ToolStepStatus.ERROR, ToolStepStatus.DENIED, ToolStepStatus.CANCELLED} or bool(step.diff_preview),
    )


def present_activity(item: ActivityItemViewModel) -> PresentedActivity:
    style = style_for_status(item.status)
    icon = "!" if item.status in {"error", "failed", "blocked", "awaiting_approval"} else "+"
    return PresentedActivity(
        title=activity_label(item.title),
        detail=item.detail,
        style=style,
        icon=icon,
        expanded_by_default=item.status in {"error", "failed", "blocked", "awaiting_approval"},
    )


def present_task(task: TaskItemViewModel) -> PresentedTask:
    icons = {
        TaskItemStatus.COMPLETED: "x",
        TaskItemStatus.IN_PROGRESS: ">",
        TaskItemStatus.READY: "*",
        TaskItemStatus.PENDING: ".",
        TaskItemStatus.BLOCKED: "!",
        TaskItemStatus.FAILED: "x!",
        TaskItemStatus.CANCELLED: "-",
    }
    styles = {
        TaskItemStatus.COMPLETED: STYLE_SUCCESS,
        TaskItemStatus.IN_PROGRESS: STYLE_INFO,
        TaskItemStatus.READY: STYLE_TEXT,
        TaskItemStatus.PENDING: STYLE_MUTED,
        TaskItemStatus.BLOCKED: STYLE_WARNING,
        TaskItemStatus.FAILED: STYLE_ERROR,
        TaskItemStatus.CANCELLED: STYLE_WARNING,
    }
    title = task.active_form if task.status == TaskItemStatus.IN_PROGRESS and task.active_form else task.subject
    detail = task.blocker_reason or (f"next {task.next_action}" if task.next_action else "")
    return PresentedTask(title=title or task.id or "untitled task", detail=detail, style=styles.get(task.status, "dim"), icon=icons.get(task.status, "?"))


def present_task_block(tasks: list[TaskItemViewModel]) -> PresentedTaskBlock:
    lines: list[PresentedTaskLine] = []
    for task in tasks:
        lines.append(present_task_line(task))
    completed = sum(1 for task in tasks if task.status == TaskItemStatus.COMPLETED)
    blocked = sum(1 for task in tasks if task.status == TaskItemStatus.BLOCKED)
    failed = sum(1 for task in tasks if task.status == TaskItemStatus.FAILED)
    summary = f"{completed}/{len(tasks)} completed"
    if blocked:
        summary += f" · {blocked} blocked"
    if failed:
        summary += f" · {failed} failed"
    return PresentedTaskBlock(title="# Todos", lines=tuple(lines), summary=summary)


def present_task_line(task: TaskItemViewModel) -> PresentedTaskLine:
    markers = {
        TaskItemStatus.COMPLETED: "[✓]",
        TaskItemStatus.IN_PROGRESS: "[•]",
        TaskItemStatus.READY: "[ ]",
        TaskItemStatus.PENDING: "[ ]",
        TaskItemStatus.BLOCKED: "[ ]",
        TaskItemStatus.FAILED: "[!]",
        TaskItemStatus.CANCELLED: "[-]",
    }
    styles = {
        TaskItemStatus.COMPLETED: STYLE_MUTED,
        TaskItemStatus.IN_PROGRESS: style_for_status("approval", bold=True),
        TaskItemStatus.READY: STYLE_MUTED,
        TaskItemStatus.PENDING: STYLE_MUTED,
        TaskItemStatus.BLOCKED: STYLE_WARNING,
        TaskItemStatus.FAILED: style_for_status("error", bold=True),
        TaskItemStatus.CANCELLED: STYLE_MUTED,
    }
    title = task.active_form if task.status == TaskItemStatus.IN_PROGRESS and task.active_form else task.subject
    detail = task.blocker_reason or (f"next {task.next_action}" if task.next_action else "")
    return PresentedTaskLine(
        marker=markers.get(task.status, "[ ]"),
        title=title or task.id or "untitled task",
        detail=detail,
        style=styles.get(task.status, "dim"),
    )


def present_subagent(subagent: SubagentRunViewModel) -> PresentedSubagent:
    style = {
        "queued": STYLE_MUTED,
        "running": STYLE_SUBAGENT,
        "waiting_permission": STYLE_WARNING,
        "completed": STYLE_SUCCESS,
        "ok": STYLE_SUCCESS,
        "blocked": STYLE_WARNING,
        "failed": STYLE_ERROR,
        "error": STYLE_ERROR,
        "cancelled": STYLE_WARNING,
        "paused": STYLE_WARNING,
        "dismissed": STYLE_MUTED,
    }.get(subagent.status or "", STYLE_MUTED)
    icon = {
        "queued": ".",
        "running": ">",
        "waiting_permission": "?",
        "completed": "x",
        "ok": "x",
        "blocked": "!",
        "failed": "x!",
        "error": "x!",
        "cancelled": "-",
        "paused": "||",
    }.get(subagent.status or "", "*")
    label = subagent.task or subagent.summary or subagent.sub_run_id
    detail_parts = [subagent.display_phase, f"{subagent.tool_count} tools"]
    if subagent.input_tokens is None and subagent.output_tokens is None and subagent.usage_unknown:
        detail_parts.append("tokens unknown")
    elif subagent.input_tokens or subagent.output_tokens:
        total_tokens = (subagent.input_tokens or 0) + (subagent.output_tokens or 0)
        detail_parts.append(f"{total_tokens} tokens")
    if subagent.handoff_ref and subagent.terminal:
        detail_parts.append("result")
    elif subagent.waiting_for_handoff:
        detail_parts.append("result pending")
    if subagent.waiting_for:
        detail_parts.append(f"needs {excerpt(subagent.waiting_for, 24)}")
    return PresentedSubagent(
        title=f"{subagent.agent or 'agent'} {excerpt(label, 50).replace(chr(10), ' ')}".strip(),
        detail=" · ".join(part for part in detail_parts if part),
        style=style,
        icon=icon,
    )


def present_subagent_compact(subagent: SubagentRunViewModel) -> PresentedSubagentCompact:
    style = {
        "queued": STYLE_MUTED,
        "running": STYLE_SUBAGENT,
        "waiting_permission": style_for_status("approval", bold=True),
        "completed": STYLE_SUCCESS,
        "ok": STYLE_SUCCESS,
        "blocked": style_for_status("blocked", bold=True),
        "failed": style_for_status("error", bold=True),
        "error": style_for_status("error", bold=True),
        "cancelled": STYLE_WARNING,
        "paused": STYLE_WARNING,
        "dismissed": STYLE_MUTED,
    }.get(subagent.status or "", STYLE_MUTED)
    task = excerpt(subagent.task or subagent.summary or subagent.sub_run_id, 72).replace("\n", " ")
    title = f"{subagent.agent or 'Agent'} Task"
    if task:
        title += f" - {task}"
    detail_parts: list[str] = []
    detail_style = STYLE_MUTED
    if subagent.status == "waiting_permission":
        waiting = subagent.waiting_for or subagent.current_tool or "permission"
        detail_parts.append(f"needs {tool_label(waiting)}")
        detail_style = STYLE_WARNING
    elif subagent.status in {"blocked"}:
        detail_parts.append(excerpt(subagent.last_event or subagent.summary or "blocked", 80).replace("\n", " "))
        detail_style = STYLE_WARNING
    elif subagent.status in {"failed", "error"}:
        detail_parts.append(excerpt(subagent.last_event or subagent.summary or "failed", 80).replace("\n", " "))
        detail_style = STYLE_ERROR
    elif subagent.current_tool and subagent.status in {"queued", "running"}:
        detail_parts.append(tool_label(subagent.current_tool))
        if subagent.tool_count:
            label = "toolcall" if subagent.tool_count == 1 else "toolcalls"
            detail_parts.append(f"{subagent.tool_count} {label}")
        if subagent.last_event:
            detail_parts.append(excerpt(subagent.last_event, 60).replace("\n", " "))
        detail_style = STYLE_SUBAGENT
    elif subagent.status in {"running", "queued"}:
        if subagent.tool_count:
            detail_parts.append(f"{subagent.tool_count} toolcalls")
        else:
            detail_parts.append(subagent.display_phase)
        if subagent.waiting_for_handoff:
            detail_parts.append("result pending")
    else:
        detail_parts.append(f"{subagent.tool_count} toolcalls")
        elapsed = subagent_elapsed_text(subagent)
        if elapsed:
            detail_parts.append(elapsed)
        if subagent.handoff_ref or subagent.artifact_state == "ready":
            detail_parts.append("result ready")
        elif subagent.summary:
            detail_parts.append(excerpt(subagent.summary, 60).replace("\n", " "))
    detail = " · ".join(part for part in detail_parts if part)
    return PresentedSubagentCompact(
        title=title,
        detail=f"↳ {detail}" if detail else "",
        style=style,
        detail_style=detail_style,
        agent_id=subagent.sub_run_id,
    )


def present_child_session_footer(subagent: SubagentRunViewModel, index: int, total: int) -> PresentedChildSessionFooter:
    label = subagent.agent or "Agent"
    position = f"{index + 1} of {max(total, 1)}"
    tokens = token_usage_text(subagent.input_tokens, subagent.output_tokens) or "ctx unknown"
    left = f"{label} ({position}) · {tokens} · cost unknown"
    return PresentedChildSessionFooter(left=left, right="Parent esc · Prev left · Next right")


def present_workspace_summary(tasks: list[TaskItemViewModel], subagents: list[SubagentRunViewModel]) -> PresentedWorkspaceSummary:
    active_tasks = [task for task in tasks if task.status in {TaskItemStatus.IN_PROGRESS, TaskItemStatus.READY, TaskItemStatus.BLOCKED, TaskItemStatus.FAILED}]
    active_subagents = [item for item in subagents if item.status in {"queued", "running", "waiting_permission", "blocked", "failed", "error", "paused"}]
    if active_subagents:
        waiting = sum(1 for item in active_subagents if item.status == "waiting_permission")
        failed = sum(1 for item in active_subagents if item.status in {"blocked", "failed", "error"})
        style = STYLE_WARNING if waiting or failed else STYLE_SUBAGENT
        detail = f"{len(active_subagents)} active"
        if waiting:
            detail += f" · {waiting} waiting"
        if failed:
            detail += f" · {failed} needs attention"
        return PresentedWorkspaceSummary("Agents", detail, style)
    if active_tasks:
        failed = sum(1 for task in active_tasks if task.status == TaskItemStatus.FAILED)
        blocked = sum(1 for task in active_tasks if task.status == TaskItemStatus.BLOCKED)
        style = STYLE_ERROR if failed else (STYLE_WARNING if blocked else STYLE_MUTED)
        return PresentedWorkspaceSummary("Tasks", f"{len(active_tasks)} open", style)
    return PresentedWorkspaceSummary("", "")


def collapse_output(output: str, *, max_lines: int = 10, max_chars: int = 1400) -> tuple[str, bool]:
    lines = output.splitlines()
    if len(lines) <= max_lines and len(output) <= max_chars:
        return output, False
    preview = "\n".join(lines[:max_lines])
    if len(preview) > max_chars:
        preview = preview[: max(0, max_chars - 1)] + "..."
    else:
        preview = preview + "\n..."
    return preview, True


def tool_label(name: str) -> str:
    labels = {
        "read_file": "Read",
        "read_tool_result": "ReadResult",
        "read_artifact": "ReadArtifact",
        "list_dir": "List",
        "search_text": "Search",
        "glob_files": "Glob",
        "web_search": "WebSearch",
        "web_fetch": "WebFetch",
        "write_file": "Write",
        "edit_file": "Edit",
        "batch_replace": "BatchEdit",
        "run_shell": "Shell",
        "sandbox_apply": "Apply",
        "Agent": "Agent",
        "SendMessage": "SendMessage",
    }
    if name.startswith("mcp__"):
        parts = name.split("__")
        if len(parts) >= 3:
            return f"MCP {parts[1]}.{parts[2]}"
    return labels.get(name, name)


def tool_detail(name: str, arguments: dict[str, Any], metadata: dict[str, Any] | None = None) -> str:
    metadata = metadata or {}
    if name in {"read_file", "write_file", "edit_file", "batch_replace"}:
        return str(arguments.get("path") or "")
    if name == "list_dir":
        return str(arguments.get("path") or ".")
    if name == "search_text":
        pattern = arguments.get("pattern", "")
        path = arguments.get("path", ".")
        return f"{pattern!r} in {path}"
    if name == "glob_files":
        pattern = arguments.get("pattern", "")
        path = arguments.get("path", ".")
        return f"{pattern or '*'} in {path}"
    if name == "web_search":
        return str(arguments.get("query") or "")
    if name == "web_fetch":
        return str(arguments.get("url") or "")
    if name == "run_shell":
        command = str(arguments.get("command") or "")
        return excerpt(command, 120).replace("\n", " ")
    if name == "sandbox_apply":
        return f"{len(arguments.get('changed_files', []) or [])} files"
    if metadata.get("sources"):
        return f"{len(metadata.get('sources') or [])} sources"
    if not arguments:
        return ""
    return excerpt(str(arguments), 120).replace("\n", " ")


def tool_style(status: ToolStepStatus, *, attention: bool) -> str:
    if status == ToolStepStatus.RUNNING:
        return STYLE_RUNNING
    if status == ToolStepStatus.AWAITING_APPROVAL:
        return style_for_status("approval", bold=True)
    if status == ToolStepStatus.ERROR:
        return style_for_status("error", bold=True)
    if status in {ToolStepStatus.DENIED, ToolStepStatus.CANCELLED}:
        return STYLE_WARNING
    if status == ToolStepStatus.OK:
        return STYLE_TEXT if attention else STYLE_MUTED
    return STYLE_MUTED


def activity_label(title: str) -> str:
    labels = {
        "Verification": "Verification",
        "Verification skipped": "Verification skipped",
        "Sandbox started": "Sandbox",
        "Sandbox diff ready": "Sandbox diff",
        "Sandbox apply requested": "Sandbox apply",
        "Sandbox applied": "Sandbox applied",
        "Sandbox discarded": "Sandbox discarded",
        "Sandbox apply failed": "Sandbox failed",
        "Sandbox verification": "Sandbox verification",
        "Undo applied": "Undo",
        "Parallel subagents": "Parallel agents",
    }
    if title.startswith("Context compacted") or title.startswith("Compaction"):
        return "Context compacted"
    return labels.get(title, title)


def subagent_elapsed_text(subagent: SubagentRunViewModel) -> str:
    elapsed = parse_elapsed_seconds(subagent.started_at, subagent.completed_at)
    if elapsed is None:
        return ""
    if elapsed < 60:
        return f"{elapsed}s"
    minutes, seconds = divmod(elapsed, 60)
    return f"{minutes}m{seconds:02d}s"


def parse_elapsed_seconds(started_at: str, completed_at: str = "") -> int | None:
    if not started_at:
        return None
    try:
        started = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    if completed_at:
        try:
            completed = datetime.fromisoformat(completed_at.replace("Z", "+00:00"))
        except ValueError:
            completed = datetime.now(timezone.utc)
    else:
        completed = datetime.now(timezone.utc)
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    if completed.tzinfo is None:
        completed = completed.replace(tzinfo=timezone.utc)
    return max(0, int((completed - started).total_seconds()))


def token_usage_text(input_tokens: int | None, output_tokens: int | None) -> str:
    total = (input_tokens or 0) + (output_tokens or 0)
    if total <= 0:
        return ""
    if total >= 1000:
        value = f"{total / 1000:.1f}k".rstrip("0").rstrip(".")
    else:
        value = str(total)
    return f"{value} tokens"
