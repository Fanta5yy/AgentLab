"""Claude Code-style fullscreen terminal UI for AgentLab."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import subprocess
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from rich.markdown import Markdown
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.events import Key, MouseScrollDown, MouseScrollUp, MouseUp
from textual.message import Message
from textual.css.query import NoMatches
from textual.widgets import Button, Footer, Input, Label, Static

from agentlab.config import DEFAULT_MODEL
from agentlab.core.agent import AgentRunResult, ApprovalCallback, CodingAgent, PlanReviewCallback, SandboxReviewCallback, UserInputCallback
from agentlab.core.models import AgentRunConfig, AgentWorkerMode, ApprovalAction, ApprovalDecision, PlanDecision, PlanReviewResult, PlanStatus, SandboxReviewDecision
from agentlab.core.sandbox import GitWorktreeSandbox
from agentlab.core.tool_executor import PlannedToolCall
from agentlab.core.subagent import SubagentRunner, effective_subagent_permission, load_subagent_registry
from agentlab.env import load_agentlab_env
from agentlab.mcp import McpManager
from agentlab.permissions import PermissionDecision, PermissionMode, classify_plan_shell_command, classify_shell_command
from agentlab.providers import DeepSeekProvider, LLMProvider, ToolCall
from agentlab.session import CheckpointRecord, SessionStore, SessionSummary
from agentlab.shell_config import ShellNetworkPolicy, ShellSandboxBackend, apply_shell_config_overrides, load_shell_config, validate_shell_config
from agentlab.tools import ToolResult, ToolStatus, create_default_registry
from agentlab.tui.clipboard import copy_to_system_clipboard
from agentlab.tui.diff_view import DiffPreviewSummary, DiffReviewView
from agentlab.tui.models import (
    ActivityItemKind,
    ActivityItemViewModel,
    ApprovalViewModel,
    MessageRole,
    PlanCardStatus,
    PlanQuestionViewModel,
    PlanReviewViewModel,
    RunStatus,
    RunViewModel,
    SandboxReviewViewModel,
    SlashCommandViewModel,
    StatusLineViewModel,
    SubagentRunViewModel,
    TaskItemStatus,
    TaskItemViewModel,
    ToolStepStatus,
    ToolStepViewModel,
    ToolStatsViewModel,
    excerpt,
)
from agentlab.tui.presentation import (
    collapse_output,
    present_activity,
    present_child_session_footer,
    present_run_status,
    present_subagent_compact,
    present_task,
    present_task_block,
    present_tool,
)
from agentlab.tui.state import TuiState, reduce_tui_event
from agentlab.tui.theme import (
    ASSISTANT_MARKDOWN_CODE_THEME,
    ASSISTANT_MARKDOWN_STYLE,
    DRACULA_BACKGROUND,
    DRACULA_CYAN,
    DRACULA_GREEN,
    DRACULA_ORANGE,
    DRACULA_PURPLE,
    DRACULA_RED,
    RICH_DRACULA_THEME,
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


RunCompletedCallback = Callable[[AgentRunResult], Awaitable[str | None]]

SCROLL_SPEED = 3
MAX_INLINE_FILE_BYTES = 80_000
ASSISTANT_DELTA_FLUSH_SECONDS = 0.05
TOOL_PROGRESS_FLUSH_SECONDS = 0.1


@dataclass(frozen=True, slots=True)
class ModeTheme:
    label: str
    accent: str
    badge_style: str
    text_style: str
    hint: str


MODE_THEMES = {
    PermissionMode.DEFAULT: ModeTheme(
        label="default",
        accent=DRACULA_CYAN,
        badge_style=f"bold {DRACULA_BACKGROUND} on {DRACULA_CYAN}",
        text_style=f"bold {DRACULA_CYAN}",
        hint="asks before writes",
    ),
    PermissionMode.ACCEPT_EDITS: ModeTheme(
        label="acceptEdits",
        accent=DRACULA_GREEN,
        badge_style=f"bold {DRACULA_BACKGROUND} on {DRACULA_GREEN}",
        text_style=f"bold {DRACULA_GREEN}",
        hint="edits allowed",
    ),
    PermissionMode.PLAN: ModeTheme(
        label="plan",
        accent=DRACULA_PURPLE,
        badge_style=f"bold {DRACULA_BACKGROUND} on {DRACULA_PURPLE}",
        text_style=f"bold {DRACULA_PURPLE}",
        hint="read-only planning",
    ),
    PermissionMode.AUTO: ModeTheme(
        label="auto",
        accent=DRACULA_ORANGE,
        badge_style=f"bold {DRACULA_BACKGROUND} on {DRACULA_ORANGE}",
        text_style=f"bold {DRACULA_ORANGE}",
        hint="guarded autonomy",
    ),
    PermissionMode.DONT_ASK: ModeTheme(
        label="dontAsk",
        accent=DRACULA_RED,
        badge_style=f"bold {DRACULA_BACKGROUND} on {DRACULA_RED}",
        text_style=f"bold {DRACULA_RED}",
        hint="no prompts",
    ),
}


def mode_theme(mode: PermissionMode | str) -> ModeTheme:
    parsed = PermissionMode.normalize(mode)
    return MODE_THEMES[parsed]


def mode_class_name(mode: PermissionMode | str) -> str:
    parsed = PermissionMode.normalize(mode)
    return {
        PermissionMode.DEFAULT: "mode-default",
        PermissionMode.ACCEPT_EDITS: "mode-accept-edits",
        PermissionMode.PLAN: "mode-plan",
        PermissionMode.AUTO: "mode-auto",
        PermissionMode.DONT_ASK: "mode-dont-ask",
    }[parsed]


class UserMessage(Static):
    """Compact user prompt line."""

    def __init__(self, content: str, **kwargs: Any) -> None:
        super().__init__(Text(content, style="bold #d4d4d8"), classes="message user-message", **kwargs)


class AssistantMessage(Static):
    """Compact assistant response rendered as Markdown."""

    def __init__(self, content: str, **kwargs: Any) -> None:
        self.raw_content = ""
        super().__init__(Text(""), classes="message assistant-message", **kwargs)
        self.set_content(content)

    def set_content(self, content: str) -> None:
        self.raw_content = content
        if not content:
            self.update(Text(""))
            return
        self.update(
            Markdown(
                content,
                code_theme=ASSISTANT_MARKDOWN_CODE_THEME,
                inline_code_theme=ASSISTANT_MARKDOWN_CODE_THEME,
                style=ASSISTANT_MARKDOWN_STYLE,
            )
        )


class SystemMessage(Static):
    """Dim local/system event line."""

    def __init__(self, content: str, **kwargs: Any) -> None:
        super().__init__(Text(content, style="dim"), classes="message system-message", **kwargs)


class ApprovalPrompt(Static):
    """Inline confirmation controls for one pending tool call."""

    class Resolved(Message):
        def __init__(self, approval: ApprovalViewModel, action: ApprovalAction) -> None:
            super().__init__()
            self.approval = approval
            self.action = action

    def __init__(self, approval: ApprovalViewModel, **kwargs: Any) -> None:
        self.approval = approval
        super().__init__("", classes="approval", **kwargs)

    def compose(self) -> ComposeResult:
        args = compact_arguments(self.approval.tool_name, self.approval.arguments)
        metadata = self.approval.metadata
        title = Text()
        title.append("Permission required", style=f"bold {DRACULA_ORANGE}")
        title.append(f"  {self.approval.tool_name}", style=f"bold {DRACULA_PURPLE}")
        if args:
            title.append(f" {args}", style=DRACULA_ORANGE)
        title.append(f"  {self.approval.risk}", style=STYLE_MUTED)
        yield Label(title, classes="approval-text")
        if self.approval.tool_name == "run_shell":
            purpose = str(self.approval.arguments.get("purpose") or "")
            expected = str(self.approval.arguments.get("expected_effect") or "")
            if purpose:
                yield Label(f"Purpose: {purpose}", classes="approval-hint")
            if expected:
                yield Label(f"Expected effect: {expected}", classes="approval-hint")
        if metadata.get("permission_risk") or metadata.get("permission_reason"):
            risk = str(metadata.get("permission_risk") or "unknown")
            reason = str(metadata.get("permission_reason") or "")
            yield Label(f"Risk: {risk}", classes="approval-hint")
            if reason:
                yield Label(f"Policy reason: {reason}", classes="approval-hint")
        with Horizontal(classes="approval-actions"):
            yield Button("Approve", id=f"approve-{self.approval.tool_call_id}", variant="success", classes="approval-button")
            yield Button("Reject", id=f"deny-{self.approval.tool_call_id}", variant="error", classes="approval-button")
            yield Button("Tell Agent...", id=f"guidance-{self.approval.tool_call_id}", variant="primary", classes="approval-button")
        yield Label("y/Enter approves, n/Esc rejects, or type guidance in the prompt", classes="approval-hint")

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        button_id = event.button.id or ""
        if button_id.startswith("approve-"):
            action = ApprovalAction.APPROVE
        elif button_id.startswith("guidance-"):
            action = ApprovalAction.GUIDANCE
        else:
            action = ApprovalAction.DENY
        self.post_message(self.Resolved(self.approval, action))


class PlanQuestionPrompt(Static):
    """Inline plan-mode clarifying question."""

    class Resolved(Message):
        def __init__(self, question: PlanQuestionViewModel, answer: str, selected: str = "") -> None:
            super().__init__()
            self.question = question
            self.answer = answer
            self.selected = selected

    def __init__(self, question: PlanQuestionViewModel, **kwargs: Any) -> None:
        self.question = question
        super().__init__("", classes="plan-card plan-question-card", **kwargs)

    def compose(self) -> ComposeResult:
        yield Label(Text("Plan question", style=f"bold {DRACULA_PURPLE}"), classes="plan-kicker")
        yield Label(self.question.question, classes="plan-title")
        with Horizontal(classes="plan-actions"):
            for index, option in enumerate(self.question.options):
                yield Button(f"{index + 1}. {option}", id=f"plan-question-{index}", classes="plan-button")
        if self.question.allow_free_text:
            yield Label("Type a different answer in the prompt.", classes="plan-hint")

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        button_id = event.button.id or ""
        try:
            index = int(button_id.rsplit("-", 1)[-1])
        except ValueError:
            return
        if index < 0 or index >= len(self.question.options):
            return
        answer = self.question.options[index]
        self.post_message(self.Resolved(self.question, answer, selected=answer))


class PlanReviewPrompt(Static):
    """Inline plan review controls."""

    class Resolved(Message):
        def __init__(self, plan: PlanReviewViewModel, decision: PlanDecision, feedback: str = "") -> None:
            super().__init__()
            self.plan = plan
            self.decision = decision
            self.feedback = feedback

    ACTIONS = [
        ("Approve default", PlanDecision.APPROVE_DEFAULT),
        ("Approve edits", PlanDecision.APPROVE_ACCEPT_EDITS),
        ("Approve auto", PlanDecision.APPROVE_AUTO),
        ("Keep planning", PlanDecision.CONTINUE_PLANNING),
        ("Cancel", PlanDecision.CANCEL),
    ]

    def __init__(self, plan: PlanReviewViewModel, **kwargs: Any) -> None:
        self.plan = plan
        super().__init__("", classes="plan-card plan-review-card", **kwargs)

    def compose(self) -> ComposeResult:
        yield Label(Text("Proposed plan", style=f"bold {DRACULA_PURPLE}"), classes="plan-kicker")
        yield Label(self.plan.title or "Untitled plan", classes="plan-title")
        yield Static(Markdown(self.plan.markdown), classes="plan-body")
        with Horizontal(classes="plan-actions"):
            for label, decision in self.ACTIONS:
                yield Button(label, id=f"plan-{decision.value}", classes="plan-button")
        yield Label("Type feedback in the prompt to keep planning.", classes="plan-hint")

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        button_id = event.button.id or ""
        raw = button_id.removeprefix("plan-")
        try:
            decision = PlanDecision(raw)
        except ValueError:
            return
        self.post_message(self.Resolved(self.plan, decision))


class PlanSummary(Static):
    """Resolved plan state with subdued status styling."""

    def __init__(self, plan: PlanReviewViewModel, **kwargs: Any) -> None:
        self.plan = plan
        super().__init__(self._summary_text(), classes=f"plan-summary plan-summary-{plan.status.value}", **kwargs)

    def _summary_text(self) -> Text:
        style = {
            PlanCardStatus.APPROVED: STYLE_SUCCESS,
            PlanCardStatus.FEEDBACK: STYLE_PLAN,
            PlanCardStatus.CANCELLED: STYLE_WARNING,
            PlanCardStatus.PROPOSED: STYLE_PLAN,
            PlanCardStatus.COMPLETED: STYLE_SUCCESS,
            PlanCardStatus.SUPERSEDED: STYLE_WARNING,
        }[self.plan.status]
        text = Text()
        text.append("plan ", style=style)
        text.append(self.plan.title or "Untitled plan", style="bold")
        text.append(f": {self.plan.status.value}", style=style)
        if self.plan.decision:
            text.append(f" ({self.plan.decision})", style=STYLE_MUTED)
        if self.plan.file_path:
            text.append(f" {self.plan.file_path}", style=STYLE_MUTED)
        return text


class ToolStepWidget(Vertical):
    """A compact, expandable tool step."""

    def __init__(self, step: ToolStepViewModel, **kwargs: Any) -> None:
        self.step = step
        self.collapsed = False
        self._mounted_once = False
        self._detail_signature: tuple[Any, ...] | None = None
        super().__init__(classes="tool-step", **kwargs)

    def compose(self) -> ComposeResult:
        yield Static("", classes="tool-summary")
        yield Vertical(classes="tool-detail")

    def on_mount(self) -> None:
        self._mounted_once = True
        self.refresh_from_model()

    async def on_click(self) -> None:
        self.collapsed = not self.collapsed
        self.step.collapsed = self.collapsed
        self.refresh_from_model()

    def refresh_from_model(self) -> None:
        presentation = present_tool(self.step)
        self.collapsed = self.step.collapsed if self.step.collapsed is not None else not presentation.expanded_by_default
        try:
            summary = self.query_one(".tool-summary", Static)
            detail = self.query_one(".tool-detail", Vertical)
        except NoMatches:
            return
        summary.update(self._summary(presentation))
        summary.set_class(self.step.status == ToolStepStatus.OK, "status-ok")
        summary.set_class(self.step.status == ToolStepStatus.ERROR, "status-error")
        summary.set_class(self.step.status == ToolStepStatus.DENIED, "status-denied")
        summary.set_class(self.step.status == ToolStepStatus.RUNNING, "status-running")
        summary.set_class(presentation.block, "tool-block-summary")

        detail.display = not self.collapsed
        if self.collapsed:
            self._detail_signature = None
            return
        signature = (
            self.step.status.value,
            self.step.result_excerpt,
            self.step.result,
            self.step.stdout,
            self.step.stderr,
            self.step.progress,
            self.step.undo_id,
            self.step.duration_ms,
            bool(self.step.approval and not self.step.approval.resolved),
            str(self.step.diff_preview),
            str(self.step.metadata),
        )
        if signature == self._detail_signature:
            return
        self._detail_signature = signature
        detail.remove_children()

        detail.mount(Static(Text(f"args {compact_arguments(self.step.name, self.step.arguments)}", style="dim"), classes="tool-detail-line"))
        if self.step.name == "run_shell":
            purpose = str(self.step.arguments.get("purpose") or "")
            expected = str(self.step.arguments.get("expected_effect") or "")
            if purpose:
                detail.mount(Static(Text(f"purpose {purpose}", style="dim"), classes="tool-detail-line"))
            if expected:
                detail.mount(Static(Text(f"expected {expected}", style="dim"), classes="tool-detail-line"))
        if self.step.permission_decision != "unknown":
            detail.mount(Static(Text(f"permission {self.step.permission_decision}", style="dim"), classes="tool-detail-line"))
        if self.step.metadata.get("permission_action") or self.step.metadata.get("permission_reason"):
            detail.mount(
                Static(
                    Text(
                        f"policy {self.step.metadata.get('permission_action', 'unknown')} "
                        f"risk={self.step.metadata.get('permission_risk', 'unknown')} "
                        f"reason={self.step.metadata.get('permission_reason', '')}",
                        style="dim",
                    ),
                    classes="tool-detail-line",
                )
            )
        if self.step.name == "run_shell" and self.step.metadata:
            detail.mount(
                Static(
                    Text(
                        "shell "
                        f"{self.step.metadata.get('shell_risk', 'unknown')} "
                        f"backend={self.step.metadata.get('shell_sandbox_backend', 'unknown')} "
                        f"network={self.step.metadata.get('shell_network', 'unknown')}/{self.step.metadata.get('shell_network_allowed', 'unknown')} "
                        f"write={self.step.metadata.get('shell_workspace_write', 'unknown')}",
                        style="dim",
                    ),
                    classes="tool-detail-line",
                )
            )
        if self.step.metadata.get("web"):
            sources = self.step.metadata.get("sources") or []
            usage = (
                f"web usage search={self.step.metadata.get('web_searches', 0)} "
                f"fetch={self.step.metadata.get('web_fetches', 0)} "
                f"backend={self.step.metadata.get('backend', 'unknown')}"
            )
            detail.mount(Static(Text(usage, style="dim"), classes="tool-detail-line"))
            if sources:
                detail.mount(Static(Text(f"sources {len(sources)}", style="dim"), classes="tool-detail-line"))
                for item in list(sources)[:3]:
                    if isinstance(item, dict):
                        title = str(item.get("title") or item.get("url") or "source")
                        url = str(item.get("url") or "")
                        detail.mount(Static(Text(f"- {title} {url}", style="dim"), classes="tool-detail-line"))
        if self.step.diff_preview:
            diff = str(self.step.diff_preview.get("diff") or "")
            error = self.step.diff_preview.get("error")
            if error:
                detail.mount(Static(Text(f"diff preview unavailable: {error}", style=STYLE_WARNING), classes="tool-detail-line"))
            elif diff or self.step.diff_preview.get("files"):
                detail.mount(DiffPreviewSummary(self.step.diff_preview, f"{tool_label(self.step.name)} diff"))
        if self.step.approval and not self.step.approval.resolved:
            detail.mount(Static(Text("approval waiting in the decision bar", style=STYLE_WARNING), classes="tool-detail-line"))
        output = self.step.result_excerpt
        if self.step.name == "run_shell":
            output = (self.step.stdout + ("\nSTDERR:\n" + self.step.stderr if self.step.stderr else "")).strip() or self.step.result_excerpt
        if output:
            limited, overflow = collapse_output(output, max_lines=10, max_chars=1400)
            detail.mount(Static(Text(limited), classes="tool-result"))
            if overflow or (self.step.result and self.step.result != limited):
                detail.mount(Static(Text("click to expand/collapse full tool detail", style="dim"), classes="tool-detail-line"))
        detail.mount(
            Static(
                Text(
                    f"context unknown | cost unknown | undo {self.step.undo_id}",
                    style="dim",
                ),
                classes="tool-detail-line",
            )
        )

    def _summary(self, presentation=None) -> Text:
        presentation = presentation or present_tool(self.step)
        status = self.step.status.value
        duration = f" {self.step.duration_ms}ms" if self.step.duration_ms is not None else ""
        marker = "▸" if self.collapsed else "▾"
        text = Text()
        text.append(f"{marker} ", style="dim" if presentation.block else presentation.style)
        text.append(f"{presentation.icon} ", style=presentation.style)
        text.append(presentation.title, style=presentation.style if self.step.status == ToolStepStatus.RUNNING else ("bold" if presentation.block else "dim"))
        if presentation.detail:
            text.append(f" {presentation.detail}", style="dim")
        text.append(f" {status}{duration}", style=status_style(self.step.status))
        return text


class ActivityItemWidget(Vertical):
    """Expandable non-tool runtime activity row."""

    def __init__(self, item: ActivityItemViewModel, **kwargs: Any) -> None:
        self.item = item
        self.collapsed = item.collapsed
        super().__init__(classes="activity-item", **kwargs)

    def compose(self) -> ComposeResult:
        yield Static("", classes="activity-summary")
        yield Vertical(classes="activity-detail")

    def on_mount(self) -> None:
        self.refresh_from_model()

    async def on_click(self) -> None:
        self.item.collapsed = not self.item.collapsed
        self.item.user_toggled = True
        self.refresh_from_model()

    def refresh_from_model(self) -> None:
        self.collapsed = self.item.collapsed
        presentation = present_activity(self.item)
        try:
            summary = self.query_one(".activity-summary", Static)
            detail = self.query_one(".activity-detail", Vertical)
        except NoMatches:
            return
        summary.update(self._summary(presentation))
        summary.set_class(self.item.status in {"ok", "completed"}, "status-ok")
        summary.set_class(self.item.status in {"error", "failed"}, "status-error")
        summary.set_class(self.item.status in {"running", "awaiting_approval"}, "status-running")
        detail.remove_children()
        detail.display = not self.collapsed
        if self.collapsed:
            return
        if self.item.detail:
            detail.mount(Static(Text(self.item.detail, style="dim"), classes="activity-detail-line"))
        for line in self.item.lines[-20:]:
            detail.mount(Static(Text(line), classes="activity-detail-line"))

    def _summary(self, presentation=None) -> Text:
        presentation = presentation or present_activity(self.item)
        marker = "▸" if self.collapsed else "▾"
        text = Text()
        text.append(f"{marker} ", style="dim")
        text.append(f"{presentation.icon} ", style=presentation.style)
        text.append(presentation.title, style=presentation.style)
        if presentation.detail:
            text.append(f" {excerpt(presentation.detail, 90).replace(chr(10), ' ')}", style="dim")
        text.append(f" {self.item.status}", style=activity_status_style(self.item.status))
        return text


class ToolSummaryWidget(Static):
    """Compact one-line summary for successful low-signal tool calls."""

    def __init__(self, stats: ToolStatsViewModel, **kwargs: Any) -> None:
        self.stats = stats
        super().__init__("", classes="tool-summary-row", **kwargs)

    def refresh_from_model(self) -> None:
        summary = self.stats.summary()
        self.display = bool(summary)
        if not summary:
            self.update("")
            return
        text = Text()
        text.append("% ", style="dim")
        text.append(summary, style="dim")
        self.update(text)


class TaskBlockWidget(Vertical):
    """Transcript Todos block that stays with the run."""

    def __init__(self, tasks: list[TaskItemViewModel], **kwargs: Any) -> None:
        self.tasks = tasks
        self._rows: dict[str, Static] = {}
        super().__init__(classes="task-block", **kwargs)

    def compose(self) -> ComposeResult:
        yield Static("", classes="task-block-title")
        yield Vertical(classes="task-block-lines")
        yield Static("", classes="task-block-summary")

    def on_mount(self) -> None:
        self.refresh_from_model()

    def refresh_from_model(self) -> None:
        self.display = bool(self.tasks)
        try:
            title = self.query_one(".task-block-title", Static)
            lines = self.query_one(".task-block-lines", Vertical)
            summary = self.query_one(".task-block-summary", Static)
        except NoMatches:
            return
        if not self.tasks:
            title.update("")
            summary.update("")
            for row in self._rows.values():
                row.remove()
            self._rows.clear()
            return
        presentation = present_task_block(self.tasks)
        title.update(Text(presentation.title, style=f"bold {STYLE_TEXT}"))
        visible_keys: list[str] = []
        for index, task in enumerate(self.tasks):
            key = task.id or f"task-{index}"
            visible_keys.append(key)
            row = self._rows.get(key)
            if row is None:
                row = Static("", classes="task-block-line")
                self._rows[key] = row
                lines.mount(row)
            row.update(self._line_text(task))
        for key in list(self._rows):
            if key not in visible_keys:
                self._rows.pop(key).remove()
        summary.update(Text(presentation.summary, style="dim"))

    def _line_text(self, task: TaskItemViewModel) -> Text:
        line = present_task_block([task]).lines[0]
        text = Text()
        text.append(f"{line.marker} ", style=line.style)
        text.append(line.title, style=line.style)
        if line.detail:
            text.append(f"  {excerpt(line.detail, 100).replace(chr(10), ' ')}", style=STYLE_MUTED)
        return text


class SubagentGroupWidget(Static):
    """Compact run-level view of subagent work."""

    def __init__(self, run: RunViewModel, **kwargs: Any) -> None:
        self.run = run
        super().__init__("", classes="subagent-group-row", **kwargs)

    def refresh_from_model(self) -> None:
        summary = self.run.subagent_group_summary
        self.display = bool(summary)
        if not summary:
            self.update("")
            return
        total = int(summary.get("total") or 0)
        text = Text()
        for subagent in list(summary.get("items") or [])[:5]:
            presented = present_subagent_compact(subagent)
            if text.plain:
                text.append("\n")
            text.append(presented.title, style=presented.style)
            if presented.agent_id:
                text.append(f"  {presented.agent_id}", style="dim")
            if presented.detail:
                text.append(f"\n  {presented.detail}", style=presented.detail_style)
        if total > 5:
            text.append(f"\n... {total - 5} more agents", style="dim")
        text.append("\nctrl+x view subagents · ctrl+b dock", style="dim")
        self.update(text)


class SubagentRunWidget(Vertical):
    """Legacy expandable subagent stream.

    Kept only for old tests/session inspection paths; child-session detail uses
    the same RunBlock presentation as the parent transcript.
    """

    def __init__(self, subagent: SubagentRunViewModel, loader: Callable[[SubagentRunViewModel], Awaitable[None]] | None = None, **kwargs: Any) -> None:
        self.subagent = subagent
        self.loader = loader
        self.collapsed = subagent.collapsed
        self._tool_widgets: dict[str, ToolStepWidget] = {}
        extra_classes = str(kwargs.pop("classes", "") or "")
        classes = "subagent-run" if not extra_classes else f"subagent-run {extra_classes}"
        super().__init__(classes=classes, **kwargs)

    def compose(self) -> ComposeResult:
        yield Static("", classes="subagent-summary")
        with VerticalScroll(classes="subagent-stream"):
            yield Vertical(classes="subagent-lines")
            yield Vertical(classes="subagent-tools")

    def on_mount(self) -> None:
        self.refresh_from_model()

    async def on_click(self, event) -> None:
        node = getattr(event, "widget", None) or getattr(event, "control", None)
        while node is not None and node is not self:
            if isinstance(node, ToolStepWidget):
                return
            node = getattr(node, "parent", None)
        self.subagent.collapsed = not self.subagent.collapsed
        self.subagent.user_toggled = True
        if not self.subagent.collapsed and self.loader is not None:
            await self.loader(self.subagent)
        self.refresh_from_model()
        event.stop()

    def refresh_from_model(self) -> None:
        self.collapsed = self.subagent.collapsed
        try:
            summary = self.query_one(".subagent-summary", Static)
            stream = self.query_one(".subagent-stream", VerticalScroll)
            lines = self.query_one(".subagent-lines", Vertical)
            tools = self.query_one(".subagent-tools", Vertical)
        except NoMatches:
            return
        summary.update(self._summary())
        summary.set_class(self.subagent.status in {"ok", "completed"}, "status-ok")
        summary.set_class(self.subagent.status in {"error", "failed"}, "status-error")
        summary.set_class(self.subagent.status == "running", "status-running")
        stream.display = not self.collapsed
        if self.collapsed:
            return
        lines.remove_children()
        for line in self.subagent.activity_lines[-80:]:
            lines.mount(Static(Text(line, style="dim"), classes="subagent-line"))
        for message in self.subagent.messages[-40:]:
            prefix = {"assistant": "assistant", "user": "user", "system": "system"}.get(message.role.value, message.role.value)
            style = STYLE_INFO if message.role == MessageRole.USER else (STYLE_MUTED if message.role == MessageRole.SYSTEM else STYLE_TEXT)
            lines.mount(Static(Text(f"{prefix}: {excerpt(message.content, 500)}", style=style), classes="subagent-line"))
        ordered_tool_ids = [
            *self.subagent.tool_order,
            *(tool_call_id for tool_call_id in self.subagent.tool_steps if tool_call_id not in self.subagent.tool_order),
        ]
        visible_tool_ids = set(ordered_tool_ids)
        for tool_call_id in list(self._tool_widgets):
            if tool_call_id not in visible_tool_ids:
                self._tool_widgets.pop(tool_call_id).remove()
        for tool_call_id in ordered_tool_ids:
            step = self.subagent.tool_steps[tool_call_id]
            widget = self._tool_widgets.get(tool_call_id)
            if widget is None:
                widget = ToolStepWidget(step)
                self._tool_widgets[tool_call_id] = widget
                tools.mount(widget)
            else:
                widget.step = step
                widget.refresh_from_model()

    def _summary(self) -> Text:
        marker = "▸" if self.collapsed else "▾"
        text = Text()
        text.append(f"{marker} ", style="dim")
        text.append(f"Agent {self.subagent.agent}", style=f"bold {STYLE_SUBAGENT}")
        if self.subagent.task_id:
            text.append(f" {self.subagent.task_id}", style="dim")
        if self.subagent.dispatch_id:
            text.append(f" batch {self.subagent.dispatch_id}", style=STYLE_INFO)
        label = self.subagent.task or self.subagent.summary
        if label:
            text.append(f" {excerpt(label, 90).replace(chr(10), ' ')}", style=STYLE_MUTED)
        text.append(f" {self.subagent.status}", style=activity_status_style(self.subagent.status))
        return text


class SubagentDockRow(Static):
    """Single-line subagent worker row for the bottom dock."""

    STYLES = {
        "queued": STYLE_MUTED,
        "running": STYLE_SUBAGENT,
        "waiting_permission": STYLE_WARNING,
        "completed": STYLE_SUCCESS,
        "blocked": STYLE_WARNING,
        "failed": STYLE_ERROR,
        "cancelled": STYLE_WARNING,
        "paused": STYLE_WARNING,
        "dismissed": STYLE_MUTED,
        "ok": STYLE_SUCCESS,
        "error": STYLE_ERROR,
    }

    MARKERS = {
        "queued": "○",
        "running": "○",
        "waiting_permission": "?",
        "completed": "✓",
        "blocked": "!",
        "failed": "×",
        "cancelled": "-",
        "paused": "‖",
        "dismissed": "-",
        "ok": "✓",
        "error": "×",
    }

    def __init__(self, subagent: SubagentRunViewModel, **kwargs: Any) -> None:
        self.subagent = subagent
        super().__init__("", classes="subagent-dock-row", **kwargs)

    def refresh_from_model(self) -> None:
        self.update(self._line())

    def _line(self) -> Text:
        presented = present_subagent_compact(self.subagent)
        text = Text()
        text.append(presented.title, style=presented.style)
        if presented.detail:
            text.append(f"  {presented.detail}", style=presented.detail_style)
        return text


def project_subagent_to_run(subagent: SubagentRunViewModel) -> RunViewModel:
    """Project a child worker into the same run model used by the main transcript."""

    status_map = {
        "queued": RunStatus.RUNNING,
        "running": RunStatus.RUNNING,
        "waiting_permission": RunStatus.AWAITING_APPROVAL,
        "completed": RunStatus.OK,
        "ok": RunStatus.OK,
        "blocked": RunStatus.ERROR,
        "failed": RunStatus.ERROR,
        "error": RunStatus.ERROR,
        "cancelled": RunStatus.CANCELLED,
        "paused": RunStatus.PAUSED,
    }
    run = RunViewModel(
        run_id=f"subagent-{subagent.sub_run_id}",
        user_text=subagent.task or subagent.summary or f"{subagent.agent or 'Agent'} task",
        status=status_map.get(subagent.status or "", RunStatus.RUNNING),
        messages=list(subagent.messages),
        tool_steps=dict(subagent.tool_steps),
        tool_order=[
            *subagent.tool_order,
            *(tool_call_id for tool_call_id in subagent.tool_steps if tool_call_id not in subagent.tool_order),
        ],
    )
    run.agent_status = child_run_status_detail(subagent)
    run.error = subagent.last_event or subagent.summary or subagent.status
    run.pause_reason = subagent.last_event or subagent.summary or "paused"
    run.usage.input_tokens = subagent.input_tokens
    run.usage.output_tokens = subagent.output_tokens
    for tool_call_id in run.tool_order:
        step = run.tool_steps.get(tool_call_id)
        if step is not None and step.is_minor_success:
            run.tool_stats.record(step)
    if subagent.summary and subagent.status in {"completed", "ok"} and not any(message.content == subagent.summary for message in run.messages):
        run.add_message(MessageRole.ASSISTANT, subagent.summary)
    return run


def child_run_status_detail(subagent: SubagentRunViewModel) -> str:
    if subagent.status == "waiting_permission":
        return subagent.waiting_for or subagent.current_tool or "approval"
    if subagent.current_tool:
        return f"Running {tool_label(subagent.current_tool)}"
    if subagent.phase in {"thinking", "initializing", "waiting_result", "running"}:
        return subagent.display_phase
    if subagent.last_event and subagent.status in {"queued", "running"}:
        return subagent.last_event
    return ""


class ActivityPanel(Vertical):
    """Run activity panel that separates tool/runtime details from conversation."""

    def __init__(self, run: RunViewModel, loader: Callable[[SubagentRunViewModel], Awaitable[None]] | None = None, **kwargs: Any) -> None:
        self.run = run
        self.loader = loader
        self._tool_widgets: dict[str, ToolStepWidget] = {}
        self._activity_widgets: dict[str, ActivityItemWidget] = {}
        self._tool_summary_widget: ToolSummaryWidget | None = None
        self._subagent_group_widget: SubagentGroupWidget | None = None
        super().__init__(classes="activity-panel", **kwargs)

    def compose(self) -> ComposeResult:
        yield Static("", classes="activity-title")
        yield Vertical(classes="activity-body")

    def on_mount(self) -> None:
        self.refresh_from_model()

    def refresh_from_model(self) -> None:
        try:
            title = self.query_one(".activity-title", Static)
            body = self.query_one(".activity-body", Vertical)
        except NoMatches:
            return
        visible_tool_ids = [
            tool_call_id
            for tool_call_id in [
                *self.run.tool_order,
                *(tool_call_id for tool_call_id in self.run.tool_steps if tool_call_id not in self.run.tool_order),
            ]
            if self.run.tool_steps[tool_call_id].should_show_inline
        ]
        visible_activities = [item for item in self.run.activities if item.kind != ActivityItemKind.SUBAGENT]
        has_subagent_group = bool(self.run.subagent_group_summary)
        count = len(visible_tool_ids) + len(visible_activities) + (1 if self.run.tool_stats.total else 0) + (1 if has_subagent_group else 0)
        self.display = count > 0
        title.update(self._title_text(count))
        if not count:
            self._clear_body()
            return
        if has_subagent_group:
            if self._subagent_group_widget is None:
                self._subagent_group_widget = SubagentGroupWidget(self.run)
                body.mount(self._subagent_group_widget)
            else:
                self._subagent_group_widget.run = self.run
            self._subagent_group_widget.refresh_from_model()
        elif self._subagent_group_widget is not None:
            self._subagent_group_widget.remove()
            self._subagent_group_widget = None
        if self.run.tool_stats.total:
            if self._tool_summary_widget is None:
                self._tool_summary_widget = ToolSummaryWidget(self.run.tool_stats)
                body.mount(self._tool_summary_widget)
            else:
                self._tool_summary_widget.stats = self.run.tool_stats
            self._tool_summary_widget.refresh_from_model()
        elif self._tool_summary_widget is not None:
            self._tool_summary_widget.remove()
            self._tool_summary_widget = None
        stale_tool_ids = set(self._tool_widgets) - set(visible_tool_ids)
        for tool_call_id in stale_tool_ids:
            self._tool_widgets.pop(tool_call_id).remove()
        for tool_call_id in visible_tool_ids:
            step = self.run.tool_steps[tool_call_id]
            widget = self._tool_widgets.get(tool_call_id)
            if widget is None:
                widget = ToolStepWidget(step)
                self._tool_widgets[tool_call_id] = widget
                body.mount(widget)
            else:
                widget.step = step
                widget.refresh_from_model()
        stale_activity_ids = set(self._activity_widgets) - {item.id for item in visible_activities}
        for item_id in stale_activity_ids:
            self._activity_widgets.pop(item_id).remove()
        for item in visible_activities:
            widget = self._activity_widgets.get(item.id)
            if widget is None:
                widget = ActivityItemWidget(item)
                self._activity_widgets[item.id] = widget
                body.mount(widget)
            else:
                widget.item = item
                widget.refresh_from_model()

    def _clear_body(self) -> None:
        for widget in self._tool_widgets.values():
            widget.remove()
        self._tool_widgets.clear()
        for widget in self._activity_widgets.values():
            widget.remove()
        self._activity_widgets.clear()
        if self._tool_summary_widget is not None:
            self._tool_summary_widget.remove()
            self._tool_summary_widget = None
        if self._subagent_group_widget is not None:
            self._subagent_group_widget.remove()
            self._subagent_group_widget = None

    def _title_text(self, count: int) -> Text:
        presented = present_run_status(self.run)
        text = Text()
        if self.run.status in {RunStatus.RUNNING, RunStatus.AWAITING_APPROVAL, RunStatus.PAUSED, RunStatus.CANCELLED, RunStatus.ERROR}:
            text.append(presented.title, style=presented.style)
            if presented.detail:
                text.append(f": {excerpt(presented.detail, 80).replace(chr(10), ' ')}", style=STYLE_MUTED)
        elif any(step.status == ToolStepStatus.ERROR for step in self.run.tool_steps.values()) or any(item.status in {"error", "failed"} for item in self.run.activities):
            text.append("Issue found", style=f"bold {STYLE_ERROR}")
        else:
            text.append("Activity", style=f"bold {STYLE_MUTED}")
        text.append(f" ({count} items)", style=STYLE_MUTED)
        return text


class RunBlock(Vertical):
    """One user request with assistant messages and tool chain."""

    def __init__(self, model: RunViewModel, loader: Callable[[SubagentRunViewModel], Awaitable[None]] | None = None, **kwargs: Any) -> None:
        self.model = model
        self.loader = loader
        self._message_count = 0
        self._message_widgets: list[Static] = []
        self._question_signature: tuple[tuple[str, bool, str], ...] = ()
        self._plan_signature: tuple[tuple[str, str, str], ...] = ()
        extra_classes = str(kwargs.pop("classes", "") or "")
        classes = "run-block" if not extra_classes else f"run-block {extra_classes}"
        super().__init__(classes=classes, **kwargs)

    def compose(self) -> ComposeResult:
        yield UserMessage(self.model.user_text)
        yield Static("", classes="run-agent-status")
        yield TaskBlockWidget(self.model.todo_items)
        yield ActivityPanel(self.model, loader=self.loader)
        yield Vertical(classes="run-messages")
        yield Vertical(classes="run-questions")
        yield Vertical(classes="run-plans")
        yield Static("", classes="run-footer")

    def on_mount(self) -> None:
        self.refresh_from_model()

    def update_model(self, model: RunViewModel) -> None:
        reset_messages = model.run_id != self.model.run_id or len(model.messages) < self._message_count
        self.model = model
        if reset_messages:
            self._message_count = 0
            self._message_widgets.clear()
            self._question_signature = ()
            self._plan_signature = ()
            try:
                self.query_one(".run-messages", Vertical).remove_children()
                self.query_one(".run-questions", Vertical).remove_children()
                self.query_one(".run-plans", Vertical).remove_children()
                self.query_one(ActivityPanel)._clear_body()
            except NoMatches:
                pass
        self.refresh_from_model()

    def refresh_messages_from_model(self) -> bool:
        try:
            messages = self.query_one(".run-messages", Vertical)
        except NoMatches:
            return False
        for index, message in enumerate(self.model.messages[: self._message_count]):
            if index >= len(self._message_widgets):
                continue
            widget = self._message_widgets[index]
            if message.role == MessageRole.ASSISTANT and isinstance(widget, AssistantMessage):
                widget.set_content(message.content)
        for message in self.model.messages[self._message_count :]:
            if message.role == MessageRole.ASSISTANT:
                widget = AssistantMessage(message.content)
            elif message.role == MessageRole.USER:
                widget = UserMessage(message.content)
            else:
                widget = SystemMessage(message.content)
            self._message_widgets.append(widget)
            messages.mount(widget)
        self._message_count = len(self.model.messages)
        return True

    def refresh_activity_from_model(self) -> bool:
        try:
            activity = self.query_one(ActivityPanel)
            tasks = self.query_one(TaskBlockWidget)
            footer = self.query_one(".run-footer", Static)
            status = self.query_one(".run-agent-status", Static)
        except NoMatches:
            return False
        tasks.tasks = self.model.todo_items
        tasks.refresh_from_model()
        activity.run = self.model
        activity.refresh_from_model()
        footer.update(self._footer_text())
        status_text = self._agent_status_text()
        status.display = bool(status_text.plain)
        status.update(status_text)
        return True

    def refresh_from_model(self) -> None:
        if not self.refresh_messages_from_model():
            return

        self.refresh_activity_from_model()

        questions = self.query_one(".run-questions", Vertical)
        question_signature = tuple((question.question, question.resolved, question.answer) for question in self.model.plan_questions)
        if question_signature != self._question_signature:
            questions.remove_children()
            for question in self.model.plan_questions:
                if not question.resolved:
                    questions.mount(PlanQuestionPrompt(question))
                else:
                    questions.mount(Static(Text(f"plan question answered: {question.answer}", style="dim"), classes="plan-summary"))
            self._question_signature = question_signature

        plans = self.query_one(".run-plans", Vertical)
        plan_signature = tuple((plan.plan_id, plan.status.value, plan.updated_at or plan.decision or plan.feedback) for plan in self.model.plans)
        if plan_signature != self._plan_signature:
            plans.remove_children()
            for plan in self.model.plans:
                if plan.status.value == "proposed":
                    plans.mount(PlanReviewPrompt(plan))
                else:
                    plans.mount(PlanSummary(plan))
            self._plan_signature = plan_signature

        footer = self.query_one(".run-footer", Static)
        footer.update(self._footer_text())
        status = self.query_one(".run-agent-status", Static)
        status_text = self._agent_status_text()
        status.display = bool(status_text.plain)
        status.update(status_text)

    def _footer_text(self) -> Text:
        presented = present_run_status(self.model)
        if self.model.status == RunStatus.RUNNING:
            text = Text()
            text.append(f"{presented.icon} ", style=presented.style)
            text.append(presented.title, style=presented.style)
            if presented.detail:
                text.append(f": {excerpt(presented.detail, 120).replace(chr(10), ' ')}", style=STYLE_MUTED)
            return text
        if self.model.status == RunStatus.AWAITING_APPROVAL:
            return Text("! Waiting for confirmation", style=STYLE_WARNING)
        if self.model.status == RunStatus.ERROR:
            return Text(self.model.error or "run failed", style=STYLE_ERROR)
        if self.model.status == RunStatus.PAUSED:
            return Text(self.model.pause_reason or "paused", style=STYLE_WARNING)
        if self.model.status == RunStatus.CANCELLED:
            return Text("cancelled", style=STYLE_WARNING)
        return Text("")

    def _agent_status_text(self) -> Text:
        presented = present_run_status(self.model)
        text = Text()
        if presented.kind.value not in {"idle", "done"}:
            text.append(f"{presented.icon} ", style=presented.style)
            text.append(presented.title, style=presented.style)
            if presented.detail:
                text.append(f": {excerpt(presented.detail, 160).replace(chr(10), ' ')}", style=STYLE_MUTED)
        if self.model.parallel_batches:
            prefix = " | " if text.plain else ""
            text.append(f"{prefix}{self.model.parallel_batches[-1]}", style=STYLE_INFO)
        if self.model.subagents:
            prefix = " | " if text.plain else ""
            active = sum(1 for item in self.model.subagent_runs.values() if item.status == "running")
            text.append(f"{prefix}agents {active}/{len(self.model.subagent_runs) or len(self.model.subagents)} running", style=STYLE_SUBAGENT)
        return text

    def _task_text(self) -> Text:
        if not self.model.todo_items:
            return Text("")
        total = len(self.model.todo_items)
        completed = sum(1 for item in self.model.todo_items if item.status == TaskItemStatus.COMPLETED)
        current = next((item for item in self.model.todo_items if item.status == TaskItemStatus.IN_PROGRESS), None)
        text = Text()
        if self.model.todo_items:
            pending = sum(1 for item in self.model.todo_items if item.status == TaskItemStatus.PENDING)
            in_progress = sum(1 for item in self.model.todo_items if item.status == TaskItemStatus.IN_PROGRESS)
            text.append(f"tasks {completed}/{total} done p{pending} i{in_progress}", style=f"bold {STYLE_TEXT}")
        if current:
            active = current.active_form or current.subject
            text.append(f" | now {active}", style=STYLE_INFO)
        if self.model.subagents:
            prefix = " | " if text.plain else ""
            text.append(f"{prefix}agents {', '.join(self.model.subagents)}", style=STYLE_SUBAGENT)
        if self.model.parallel_batches:
            prefix = " | " if text.plain else ""
            text.append(f"{prefix}{self.model.parallel_batches[-1]}", style=STYLE_INFO)
        for item in self.model.todo_items:
            marker = {
                "pending": "[.]",
                "in_progress": "[>]",
                "completed": "[x]",
                "cancelled": "[-]",
            }[item.status.value]
            style = {
                TaskItemStatus.PENDING: STYLE_MUTED,
                TaskItemStatus.IN_PROGRESS: STYLE_INFO,
                TaskItemStatus.COMPLETED: STYLE_SUCCESS,
                TaskItemStatus.CANCELLED: STYLE_WARNING,
            }[item.status]
            label = item.active_form if item.status == TaskItemStatus.IN_PROGRESS and item.active_form else item.subject
            text.append(f"\n{marker} {label}", style=style)
            if item.blocker_reason:
                text.append(f" | blocked {item.blocker_reason[:80]}", style=STYLE_WARNING)
            elif item.next_action:
                text.append(f" | next {item.next_action[:80]}", style=STYLE_MUTED)
        return text


class TranscriptView(VerticalScroll):
    """Scrollable structured transcript."""

    def __init__(self, *, subagent_loader: Callable[[SubagentRunViewModel], Awaitable[None]] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.auto_follow = True
        self.subagent_loader = subagent_loader
        self.runs: dict[str, RunViewModel] = {}
        self._run_widgets: dict[str, RunBlock] = {}

    async def add_system(self, text: str) -> None:
        await self.mount(SystemMessage(text))
        self.follow_end()

    async def add_compaction(self, title: str, summary: str) -> None:
        body = title if not summary.strip() else f"{title}\n\n{summary.strip()}"
        await self.add_system(body)

    async def add_run(self, run_id: str, user_text: str) -> RunViewModel:
        model = RunViewModel(run_id=run_id, user_text=user_text, status=RunStatus.RUNNING)
        self.runs[run_id] = model
        block = RunBlock(model, loader=self.subagent_loader)
        self._run_widgets[run_id] = block
        await self.mount(block)
        self.follow_end()
        return model

    def get_or_create_run(self, run_id: str, user_text: str = "") -> RunViewModel:
        run = self.runs.get(run_id)
        if run is not None:
            return run
        run = RunViewModel(run_id=run_id, user_text=user_text or "(restored run)", status=RunStatus.RUNNING)
        self.runs[run_id] = run
        block = RunBlock(run, loader=self.subagent_loader)
        self._run_widgets[run_id] = block
        self.mount(block)
        self.follow_end()
        return run

    def refresh_run(self, run_id: str) -> None:
        widget = self._run_widgets.get(run_id)
        if widget is None:
            run = self.runs[run_id]
            widget = RunBlock(run, loader=self.subagent_loader)
            self._run_widgets[run_id] = widget
            self.mount(widget)
        else:
            widget.refresh_from_model()
        self.follow_end()

    def refresh_run_messages(self, run_id: str) -> None:
        widget = self._run_widgets.get(run_id)
        if widget is None:
            self.refresh_run(run_id)
            return
        widget.refresh_messages_from_model()
        self.follow_end()

    def refresh_run_activity(self, run_id: str) -> None:
        widget = self._run_widgets.get(run_id)
        if widget is None:
            self.refresh_run(run_id)
            return
        widget.refresh_activity_from_model()
        self.follow_end()

    def refresh_run_tasks(self, run_id: str) -> None:
        widget = self._run_widgets.get(run_id)
        if widget is None:
            self.refresh_run(run_id)
            return
        try:
            tasks = widget.query_one(TaskBlockWidget)
        except NoMatches:
            self.refresh_run(run_id)
            return
        run = self.runs[run_id]
        tasks.tasks = run.todo_items
        tasks.refresh_from_model()
        self.follow_end()

    def clear_transcript(self) -> None:
        self.remove_children()
        self.runs.clear()
        self._run_widgets.clear()
        self.auto_follow = True
        self.scroll_to(y=0, animate=False)

    def pause_follow(self) -> None:
        self.auto_follow = False

    def follow_end(self) -> None:
        if not self.auto_follow:
            return
        self.call_after_refresh(self._follow_end_after_refresh)

    def _follow_end_after_refresh(self) -> None:
        if self.auto_follow:
            self.scroll_end(animate=False)

    def scroll_lines(self, lines: int) -> None:
        if lines < 0:
            self.pause_follow()
        self.scroll_relative(y=lines, animate=False)
        if lines > 0:
            self._restore_follow_if_bottom()

    def scroll_page(self, direction: int) -> None:
        if direction < 0:
            self.pause_follow()
            self.scroll_page_up(animate=False)
        else:
            self.scroll_page_down(animate=False)
            self._restore_follow_if_bottom()

    def scroll_transcript_up(self, lines: int = SCROLL_SPEED) -> None:
        self.scroll_lines(-abs(lines))

    def scroll_transcript_down(self, lines: int = SCROLL_SPEED) -> None:
        self.scroll_lines(abs(lines))

    def scroll_transcript_page_up(self) -> None:
        self.scroll_page(-1)

    def scroll_transcript_page_down(self) -> None:
        self.scroll_page(1)

    def scroll_home(self) -> None:
        self.pause_follow()
        super().scroll_home(animate=False)

    def scroll_end(self, *args: Any, **kwargs: Any) -> None:
        self.auto_follow = True
        super().scroll_end(*args, **kwargs)

    def scroll_transcript_home(self) -> None:
        self.scroll_home()

    def scroll_transcript_end(self) -> None:
        self.scroll_end(animate=False)

    def _restore_follow_if_bottom(self) -> None:
        if self.scroll_y >= self.max_scroll_y:
            self.auto_follow = True


class SubagentDetailView(Vertical):
    """Child-session style view for one subagent execution flow."""

    def __init__(
        self,
        loader: Callable[[SubagentRunViewModel], Awaitable[None]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(id="subagent-detail-view", **kwargs)
        self.loader = loader
        self.subagent: SubagentRunViewModel | None = None
        self.index = 0
        self.total = 0
        self._run_widget: RunBlock | None = None
        self._child_run: RunViewModel | None = None
        self.display = False

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="subagent-detail-scroll"):
            yield Vertical(classes="subagent-detail-body")
        yield Static("", classes="subagent-detail-footer")

    async def show_subagent(self, subagent: SubagentRunViewModel, *, index: int, total: int) -> None:
        self.subagent = subagent
        self.index = index
        self.total = total
        self.display = True
        if self.loader is not None:
            await self.loader(subagent)
        self.refresh_from_model()
        self.call_after_refresh(self._scroll_end_after_refresh)

    def refresh_from_model(self) -> None:
        subagent = self.subagent
        if subagent is None:
            self.display = False
            return
        try:
            body = self.query_one(".subagent-detail-body", Vertical)
            footer = self.query_one(".subagent-detail-footer", Static)
        except NoMatches:
            return
        child_run = project_subagent_to_run(subagent)
        if self._run_widget is None:
            self._child_run = child_run
            self._run_widget = RunBlock(child_run, loader=self.loader, classes="subagent-detail-run")
            body.mount(self._run_widget)
        else:
            self._child_run = child_run
            self._run_widget.update_model(child_run)
        presented = present_child_session_footer(subagent, self.index, self.total)
        footer_text = Text()
        footer_text.append(presented.left, style=presented.style)
        footer_text.append("    ")
        footer_text.append(presented.right, style="dim")
        footer.update(footer_text)

    def hide_detail(self) -> None:
        self.display = False

    def _scroll_end_after_refresh(self) -> None:
        try:
            scroll = self.query_one(".subagent-detail-scroll", VerticalScroll)
        except NoMatches:
            return
        scroll.scroll_end(animate=False)


class SlashMenu(Vertical):
    """Filterable slash command suggestions."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(id="slash-menu", classes="slash-menu", **kwargs)
        self.commands: list[SlashCommandViewModel] = []

    def update_suggestions(self, commands: list[SlashCommandViewModel]) -> None:
        self.commands = commands[:8]
        self.remove_children()
        if not self.commands:
            self.display = False
            return
        self.display = True
        for index, command in enumerate(self.commands):
            style = "reverse" if index == 0 else ""
            self.mount(Static(Text(command.display, style=style), classes="slash-item"))


@dataclass(slots=True)
class CommandFlowItem:
    id: str
    title: str
    detail: str = ""
    keywords: str = ""


@dataclass(slots=True)
class CommandFlow:
    name: str
    title: str
    mode: str
    items: list[CommandFlowItem]
    on_select: Callable[[CommandFlowItem], Awaitable[None]] | None = None
    on_submit: Callable[[str], Awaitable[None]] | None = None
    placeholder: str = "Filter..."
    empty_text: str = "No matches."
    selected_index: int = 0

    def filtered_items(self, query: str) -> list[CommandFlowItem]:
        if self.mode != "select":
            return []
        normalized = query.strip().lower()
        if not normalized:
            return self.items
        return [
            item
            for item in self.items
            if normalized in item.title.lower() or normalized in item.detail.lower() or normalized in item.keywords.lower()
        ]


class CommandFlowPanel(Vertical):
    """Small reusable panel for slash command follow-up selection/input."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(id="command-flow", classes="command-flow", **kwargs)
        self.flow: CommandFlow | None = None
        self.filtered: list[CommandFlowItem] = []

    def update_flow(self, flow: CommandFlow | None, query: str = "") -> None:
        self.flow = flow
        self.remove_children()
        if flow is None:
            self.display = False
            self.filtered = []
            return
        self.display = True
        title = Text(flow.title, style="bold")
        title.append("  Esc cancel", style="dim")
        self.mount(Static(title, classes="command-flow-title"))
        if flow.mode == "input":
            self.mount(Static(Text(flow.empty_text, style="dim"), classes="command-flow-hint"))
            return
        self.filtered = flow.filtered_items(query)
        if not self.filtered:
            self.mount(Static(Text(flow.empty_text, style="dim"), classes="command-flow-item"))
            return
        flow.selected_index = min(max(flow.selected_index, 0), len(self.filtered) - 1)
        for index, item in enumerate(self.filtered[:8]):
            style = "reverse" if index == flow.selected_index else ""
            line = Text(item.title, style=style)
            if item.detail:
                line.append(f"  {item.detail}", style=("reverse dim" if index == flow.selected_index else "dim"))
            self.mount(Static(line, classes="command-flow-item"))


class TaskDockRow(Static):
    """Single task row keyed by task id."""

    def __init__(self, task: TaskItemViewModel, **kwargs: Any) -> None:
        self.task_item = task
        super().__init__("", classes="task-dock-item", **kwargs)

    def refresh_from_model(self) -> None:
        task = present_task(self.task_item)
        text = Text()
        text.append(f"{task.icon} ", style=task.style)
        text.append(task.title, style=task.style)
        if task.detail:
            text.append(f"  {excerpt(task.detail, 80)}", style=STYLE_MUTED)
        self.update(text)


class TaskDock(Vertical):
    """Transient bottom summary for active backend tasks."""

    MARKERS = {
        TaskItemStatus.COMPLETED: "✓",
        TaskItemStatus.IN_PROGRESS: "→",
        TaskItemStatus.PENDING: "…",
        TaskItemStatus.CANCELLED: "-",
    }

    STYLES = {
        TaskItemStatus.COMPLETED: STYLE_SUCCESS,
        TaskItemStatus.IN_PROGRESS: STYLE_INFO,
        TaskItemStatus.PENDING: STYLE_MUTED,
        TaskItemStatus.CANCELLED: STYLE_WARNING,
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(id="task-dock", classes="task-dock", **kwargs)
        self.tasks: list[TaskItemViewModel] = []
        self.collapsed = False
        self._header: Static | None = None
        self._rows: dict[str, TaskDockRow] = {}
        self._more: Static | None = None

    def update_tasks(self, tasks: list[TaskItemViewModel], *, collapsed: bool | None = None) -> None:
        self.tasks = tasks
        if collapsed is not None:
            self.collapsed = collapsed
        visible = self._visible_tasks(tasks)
        self.display = bool(visible)
        if not visible:
            for row in self._rows.values():
                row.remove()
            self._rows.clear()
            if self._header is not None:
                self._header.remove()
                self._header = None
            if self._more is not None:
                self._more.remove()
                self._more = None
            return
        if self._header is None:
            self._header = Static("", classes="task-dock-header")
            self.mount(self._header)
        self._header.update(self._header_text())
        if self.collapsed:
            self._clear_rows()
            return
        visible = visible[:5]
        visible_ids = {task.id for task in visible if task.id}
        for task_id in list(self._rows):
            if task_id not in visible_ids:
                self._rows.pop(task_id).remove()
        for task in visible:
            if not task.id:
                continue
            row = self._rows.get(task.id)
            if row is None:
                row = TaskDockRow(task)
                self._rows[task.id] = row
                self.mount(row)
            else:
                row.task_item = task
            row.refresh_from_model()
        overflow = len(self._visible_tasks(self.tasks)) - len(visible)
        if overflow > 0:
            if self._more is None:
                self._more = Static("", classes="task-dock-item")
                self.mount(self._more)
            self._more.update(Text(f"... {overflow} more active", style="dim"))
        elif self._more is not None:
            self._more.remove()
            self._more = None

    async def on_click(self, event) -> None:
        node = getattr(event, "widget", None) or getattr(event, "control", None)
        if isinstance(node, Static) and node.has_class("task-dock-header"):
            self.collapsed = not self.collapsed
            self.update_tasks(self.tasks)
            event.stop()

    def _header_text(self) -> Text:
        completed = sum(1 for task in self.tasks if task.status == TaskItemStatus.COMPLETED)
        visible = self._visible_tasks(self.tasks)
        active = next((task for task in self.tasks if task.status == TaskItemStatus.IN_PROGRESS), None)
        marker = "▸" if self.collapsed else "▾"
        header = Text(f"{marker} Tasks ", style=f"bold {STYLE_TEXT}")
        header.append(f"{len(visible)} open · {completed}/{len(self.tasks)} completed", style=STYLE_MUTED)
        if active:
            header.append("  now ", style=STYLE_MUTED)
            header.append(active.active_form or active.subject, style=STYLE_INFO)
        return header

    def _visible_tasks(self, tasks: list[TaskItemViewModel]) -> list[TaskItemViewModel]:
        return [
            task
            for task in tasks
            if task.status
            in {
                TaskItemStatus.IN_PROGRESS,
                TaskItemStatus.PENDING,
            }
        ]

    def _clear_rows(self) -> None:
        for row in self._rows.values():
            row.remove()
        self._rows.clear()
        if self._more is not None:
            self._more.remove()
            self._more = None


class SubagentDock(Vertical):
    """Transient bottom summary and entry point for subagent detail."""

    STYLES = {
        "queued": STYLE_MUTED,
        "running": STYLE_SUBAGENT,
        "waiting_permission": STYLE_WARNING,
        "completed": STYLE_SUCCESS,
        "blocked": STYLE_WARNING,
        "failed": STYLE_ERROR,
        "cancelled": STYLE_WARNING,
        "paused": STYLE_WARNING,
        "dismissed": STYLE_MUTED,
        "ok": STYLE_SUCCESS,
        "error": STYLE_ERROR,
    }

    MARKERS = {
        "queued": "…",
        "running": "→",
        "waiting_permission": "?",
        "completed": "✓",
        "blocked": "!",
        "failed": "×",
        "cancelled": "-",
        "paused": "‖",
        "dismissed": "-",
        "ok": "✓",
        "error": "×",
    }

    def __init__(
        self,
        loader: Callable[[SubagentRunViewModel], Awaitable[None]] | None = None,
        opener: Callable[[str], Awaitable[None]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(id="subagent-dock", classes="subagent-dock", **kwargs)
        self.loader = loader
        self.opener = opener
        self.subagents: list[SubagentRunViewModel] = []
        self.collapsed = False
        self._header: Static | None = None
        self._rows: dict[str, SubagentDockRow] = {}
        self._more: Static | None = None

    def update_subagents(self, subagents: list[SubagentRunViewModel], *, collapsed: bool | None = None) -> None:
        self.subagents = subagents
        if collapsed is not None:
            self.collapsed = collapsed
        visible_subagents = self._visible_subagents(subagents)
        self.display = bool(visible_subagents)
        if not visible_subagents:
            self._clear_rows()
            if self._header is not None:
                self._header.remove()
                self._header = None
            return
        if self._header is None:
            self._header = Static("", classes="subagent-dock-header")
            self.mount(self._header)
        self._header.update(self._header_text())
        if self.collapsed:
            self._clear_rows()
            return
        for subagent in visible_subagents[:5]:
            row = self._rows.get(subagent.sub_run_id)
            if row is None:
                row = SubagentDockRow(subagent)
                self._rows[subagent.sub_run_id] = row
                self.mount(row)
            else:
                row.subagent = subagent
            row.refresh_from_model()
        visible_ids = {subagent.sub_run_id for subagent in visible_subagents[:5]}
        for sub_run_id in list(self._rows):
            if sub_run_id not in visible_ids:
                self._rows.pop(sub_run_id).remove()
        overflow = len(visible_subagents) - len(visible_ids)
        if overflow > 0:
            if self._more is None:
                self._more = Static("", classes="subagent-dock-item")
                self.mount(self._more)
            self._more.update(Text(f"... {overflow} more active", style="dim"))
        elif self._more is not None:
            self._more.remove()
            self._more = None

    async def on_click(self, event) -> None:
        node = getattr(event, "widget", None) or getattr(event, "control", None)
        if isinstance(node, Static) and node.has_class("subagent-dock-header"):
            self.collapsed = not self.collapsed
            self.update_subagents(self.subagents)
            event.stop()
            return
        if isinstance(node, SubagentDockRow):
            if self.opener is not None:
                await self.opener(node.subagent.sub_run_id)
            event.stop()
            return
        event.stop()

    def _header_text(self) -> Text:
        visible = self._visible_subagents(self.subagents)
        running = sum(1 for item in visible if item.status in {"running", "queued"})
        waiting = sum(1 for item in visible if item.status == "waiting_permission")
        failed = sum(1 for item in visible if item.status in {"blocked", "failed", "error"})
        marker = "▸" if self.collapsed else "▾"
        text = Text(f"{marker} Agents ", style=f"bold {STYLE_SUBAGENT}")
        text.append(f"{len(visible)} active", style=STYLE_MUTED)
        if running:
            text.append(f" {running} running", style=STYLE_SUBAGENT)
        if waiting:
            text.append(f" {waiting} waiting", style=STYLE_WARNING)
        if failed:
            text.append(f" {failed} attention", style=STYLE_ERROR)
        text.append("  ctrl+x view", style=STYLE_MUTED)
        return text

    def _subagent_line(self, subagent: SubagentRunViewModel) -> Text:
        status = subagent.status or "running"
        style = self.STYLES.get(status, "dim")
        marker = self.MARKERS.get(status, "•")
        text = Text()
        text.append(f"{marker} ", style=style)
        text.append(subagent.agent or "subagent", style=f"bold {STYLE_SUBAGENT}")
        label = subagent.task or subagent.summary or subagent.sub_run_id
        if label:
            text.append(f" {excerpt(label, 54).replace(chr(10), ' ')}", style=style)
        detail = subagent.waiting_for or subagent.last_event
        if detail:
            text.append(f"  {excerpt(detail, 60).replace(chr(10), ' ')}", style=STYLE_MUTED)
        text.append(f" {status}", style=activity_status_style(status))
        return text

    def _clear_rows(self) -> None:
        for row in self._rows.values():
            row.remove()
        self._rows.clear()
        if self._more is not None:
            self._more.remove()
            self._more = None

    def _visible_subagents(self, subagents: list[SubagentRunViewModel]) -> list[SubagentRunViewModel]:
        return [
            subagent
            for subagent in subagents
            if subagent.status
            in {
                "queued",
                "running",
                "waiting_permission",
                "blocked",
                "failed",
                "error",
                "paused",
            }
        ]


class WorkspaceDock(Horizontal):
    """Side-by-side bottom dock for workers and backend tasks."""

    def __init__(
        self,
        loader: Callable[[SubagentRunViewModel], Awaitable[None]] | None = None,
        opener: Callable[[str], Awaitable[None]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(id="workspace-dock", **kwargs)
        self.loader = loader
        self.opener = opener

    def compose(self) -> ComposeResult:
        with Vertical(classes="dock-column"):
            yield SubagentDock(loader=self.loader, opener=self.opener)
        with Vertical(classes="dock-column"):
            yield TaskDock()


class DecisionBar(Vertical):
    """Compact fixed approval controls above the prompt."""

    class Resolved(Message):
        def __init__(self, approval: ApprovalViewModel, action: ApprovalAction) -> None:
            super().__init__()
            self.approval = approval
            self.action = action

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(id="decision-bar", classes="decision-bar", **kwargs)
        self.approval: ApprovalViewModel | None = None

    def update_approval(self, approval: ApprovalViewModel | None) -> None:
        self.approval = approval
        self.remove_children()
        self.display = approval is not None and not approval.resolved
        if approval is None or approval.resolved:
            return
        args = compact_arguments(approval.tool_name, approval.arguments)
        title = Text("Decision ", style=f"bold {DRACULA_ORANGE}")
        subagent = dict(approval.metadata.get("subagent") or {})
        if subagent:
            title.append(f"Subagent {subagent.get('agent') or subagent.get('sub_run_id') or 'worker'} requests ", style=f"bold {STYLE_SUBAGENT}")
        title.append(f"{approval.tool_name}", style=f"bold {STYLE_TEXT}")
        if args:
            title.append(f" {excerpt(args, 100).replace(chr(10), ' ')}", style=STYLE_WARNING)
        title.append(f"  {approval.risk}", style=STYLE_MUTED)
        self.mount(Static(title, classes="decision-title"))
        metadata = approval.metadata
        hints: list[str] = []
        if approval.tool_name == "run_shell":
            purpose = str(approval.arguments.get("purpose") or "")
            expected = str(approval.arguments.get("expected_effect") or "")
            if purpose:
                hints.append(f"purpose {purpose}")
            if expected:
                hints.append(f"expected {expected}")
        if metadata.get("permission_risk") or metadata.get("permission_reason"):
            risk = str(metadata.get("permission_risk") or "unknown")
            reason = str(metadata.get("permission_reason") or "")
            hints.append("risk " + risk + (f" | {reason}" if reason else ""))
        if hints:
            self.mount(Static(Text("  ".join(excerpt(item, 140) for item in hints), style=STYLE_MUTED), classes="decision-hint"))
        self.mount(
            Horizontal(
                Button("1 Approve", id="decision-approve", variant="default", classes="decision-button"),
                Button("2 Reject", id="decision-reject", variant="default", classes="decision-button"),
                Button("3 Tell Agent", id="decision-guidance", variant="default", classes="decision-button"),
                classes="decision-actions",
            )
        )
        self.mount(Static(Text("Enter/y approve | Esc/n reject | type feedback and press Enter", style=STYLE_MUTED), classes="decision-hint"))

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self.approval is None:
            return
        button_id = event.button.id or ""
        if button_id == "decision-approve":
            action = ApprovalAction.APPROVE
        elif button_id == "decision-guidance":
            action = ApprovalAction.GUIDANCE
        else:
            action = ApprovalAction.DENY
        self.post_message(self.Resolved(self.approval, action))


class StatusBar(Static):
    """Compact status line."""

    def update_status(
        self,
        *,
        cwd: Path,
        model: str,
        session_id: str,
        mode: PermissionMode,
        run_state: str = "idle",
        git_branch: str = "unknown",
        context: str = "unknown",
        cost: str = "unknown",
    ) -> None:
        theme = mode_theme(mode)
        view = StatusLineViewModel(
            cwd=cwd.name or str(cwd),
            git_branch=git_branch,
            model=model,
            permission_mode=mode.value,
            run_state=run_state,
            session_id=session_id,
            context=context,
            cost=cost,
        )
        line = Text(" ")
        line.append("Build", style=theme.text_style)
        line.append(" · ", style=STYLE_MUTED)
        line.append(view.model, style=STYLE_TEXT)
        line.append(" · ", style=STYLE_MUTED)
        line.append(theme.label, style=theme.text_style)
        line.append(" · ", style=STYLE_MUTED)
        line.append(view.run_state, style=run_state_style(view.run_state))
        line.append(f"    ctx {view.context}", style=STYLE_MUTED)
        line.append(f" · {view.cost}", style=STYLE_MUTED)
        line.append(" · / commands", style=STYLE_MUTED)
        self.update(line)

    def update_clipboard_notice(self, copied_chars: int) -> None:
        line = Text(" ")
        line.append("Copied selection", style=f"bold {STYLE_SUCCESS}")
        line.append(f"  {copied_chars} chars", style=STYLE_MUTED)
        self.update(line)


@dataclass(slots=True)
class SlashCommand:
    view: SlashCommandViewModel
    handler: Callable[[str], Awaitable[None]]


class SlashCommandRegistry:
    """Small internal command registry for TUI slash commands."""

    def __init__(self) -> None:
        self._commands: dict[str, SlashCommand] = {}

    def register(
        self,
        name: str,
        description: str,
        handler: Callable[[str], Awaitable[None]],
        *,
        argument_hint: str = "",
        implemented: bool = True,
        category: str = "general",
    ) -> None:
        self._commands[name] = SlashCommand(
            SlashCommandViewModel(
                name=name,
                description=description,
                argument_hint=argument_hint,
                implemented=implemented,
                category=category,
            ),
            handler,
        )

    def suggest(self, text: str) -> list[SlashCommandViewModel]:
        query = text.strip()
        if query.startswith("/"):
            query = query[1:]
        query = query.lower()
        commands = sorted(self._commands.values(), key=lambda item: item.view.name)
        if not query:
            return [item.view for item in commands]
        return [
            item.view
            for item in commands
            if query in item.view.name.lower() or query in item.view.description.lower()
        ]

    async def execute(self, text: str) -> bool:
        text = text.strip()
        if not text.startswith("/"):
            return False
        name, _, rest = text[1:].partition(" ")
        command = self._commands.get(name)
        if command is None:
            return False
        await command.handler(rest.strip())
        return True

    def get(self, name: str) -> SlashCommandViewModel | None:
        command = self._commands.get(name)
        return command.view if command else None


class AgentLabApp(App):
    """Fullscreen AgentLab TUI with structured transcript."""

    CSS = """
    Screen {
        layout: vertical;
        background: #282A36;
    }

    #session-line {
        height: 1;
        color: #6272A4;
        padding: 0 1;
        background: #2B2E3B;
    }

    #transcript {
        height: 1fr;
        padding: 1 1;
        scrollbar-size-vertical: 1;
        background: #282A36;
    }

    #subagent-detail-view {
        height: 1fr;
        padding: 1 1;
        background: #282A36;
        display: none;
    }

    #diff-review-view {
        height: 1fr;
        padding: 1 1;
        background: #282A36;
        display: none;
    }

    .diff-review-title, .diff-review-footer {
        height: 1;
        padding: 0 1;
        background: #2B2E3B;
    }

    .diff-review-body {
        height: 1fr;
    }

    .diff-review-file-scroll {
        width: 32;
        min-width: 24;
        border-right: solid #44475A;
        scrollbar-size-vertical: 1;
    }

    .diff-review-files {
        height: auto;
    }

    .diff-review-file-row {
        height: 1;
        padding: 0 1;
    }

    .diff-review-patch-scroll {
        width: 1fr;
        scrollbar-size-vertical: 1;
        padding: 0 1;
    }

    .diff-review-patch {
        height: auto;
    }

    .subagent-detail-scroll {
        height: 1fr;
        scrollbar-size-vertical: 1;
    }

    .subagent-detail-body {
        height: auto;
        margin: 0;
        padding: 0;
    }

    .subagent-detail-footer {
        height: 1;
        color: #6272A4;
        background: #2B2E3B;
        padding: 0 1;
    }

    .run-block {
        margin: 0 0 1 0;
        padding: 0;
        height: auto;
    }

    .run-messages, .run-questions, .run-plans, .run-tasks {
        margin: 0;
        padding: 0;
        height: auto;
    }

    .run-agent-status {
        height: auto;
        margin: 1 0 0 0;
        padding: 0 1 0 2;
        color: #FFB86C;
    }

    .message {
        margin: 0;
        padding: 0 1;
        height: auto;
    }

    .user-message {
        color: #F8F8F2;
        background: #383A59;
        border-left: solid #BD93F9;
        padding: 1 2;
        margin: 0 0 1 0;
    }

    .subagent-detail-run .user-message {
        background: #2B3A35;
        border-left: solid #50FA7B;
    }

    .assistant-message {
        color: #F8F8F2;
        padding: 1 2;
    }

    .system-message {
        color: #6272A4;
    }

    .activity-panel {
        height: auto;
        margin: 0 0 0 1;
        padding: 0 0 0 1;
        border-left: solid #44475A;
    }

    .activity-title {
        height: 1;
        margin: 0;
        padding: 0;
        color: #6272A4;
    }

    .activity-body, .activity-item, .activity-detail {
        height: auto;
        margin: 0;
        padding: 0;
    }

    .task-block {
        height: auto;
        margin: 0 0 1 1;
        padding: 0 0 0 1;
        border-left: solid #44475A;
        color: #6272A4;
    }

    .task-block-title, .task-block-line, .task-block-summary {
        height: auto;
        margin: 0;
        padding: 0;
    }

    .activity-summary, .activity-detail-line {
        height: auto;
        margin: 0;
        padding: 0;
    }

    .subagent-run {
        height: auto;
        margin: 0;
        padding: 0 0 0 1;
    }

    .subagent-summary {
        height: auto;
        margin: 0;
        padding: 0;
    }

    .subagent-stream {
        height: auto;
        max-height: 12;
        margin: 0;
        padding: 0 0 0 2;
        scrollbar-size-vertical: 1;
        border-left: solid #BD93F9;
    }

    .subagent-lines, .subagent-tools, .subagent-line {
        height: auto;
        margin: 0;
        padding: 0;
    }

    .tool-step {
        margin: 0;
        padding: 0 0 0 1;
        height: auto;
    }

    .tool-summary {
        height: auto;
        margin: 0;
        padding: 0;
        color: #6272A4;
    }

    .tool-block-summary {
        color: #F8F8F2;
    }

    .tool-detail {
        height: auto;
        margin: 0;
        padding: 0 0 0 2;
        border-left: solid #44475A;
    }

    .tool-detail-line, .tool-result, .diff-preview, .diff-preview-summary {
        height: auto;
        margin: 0;
        padding: 0;
        color: #6272A4;
    }

    .approval {
        height: auto;
        margin: 1 0 0 0;
        padding: 0 1;
        border-left: thick #FFB86C;
        color: #FFB86C;
    }

    .approval-actions {
        height: auto;
        margin: 0;
        padding: 0;
    }

    .approval-button {
        min-width: 10;
        margin: 0 1 0 0;
    }

    .approval-hint {
        height: auto;
        color: $text-muted;
    }

    .plan-card {
        height: auto;
        margin: 1 0;
        padding: 1 2;
        border: solid #BD93F9;
        background: #313442;
        color: #F8F8F2;
    }

    .plan-question-card {
        border: round #8BE9FD;
        background: #2B2E3B;
    }

    .plan-review-card {
        border: round #BD93F9;
        background: #313442;
    }

    .plan-kicker, .plan-title, .plan-body, .plan-hint, .plan-summary {
        height: auto;
        margin: 0;
        padding: 0;
    }

    .plan-title {
        text-style: bold;
        margin-bottom: 1;
    }

    .plan-body {
        margin-bottom: 1;
    }

    .plan-hint {
        color: $text-muted;
    }

    .plan-summary {
        margin: 0 0 0 2;
        padding: 0 1;
        border-left: solid #BD93F9;
    }

    .plan-summary-approved {
        border-left: solid #50FA7B;
    }

    .plan-summary-feedback {
        border-left: solid #BD93F9;
    }

    .plan-summary-cancelled {
        border-left: solid #FFB86C;
    }

    .plan-actions {
        height: auto;
        margin: 0;
        padding: 0;
    }

    .plan-button {
        min-width: 14;
        margin: 0 1 0 0;
    }

    #composer {
        height: auto;
        min-height: 3;
        padding: 0 1 1 1;
        border-top: solid #44475A;
        background: #282A36;
    }

    #workspace-dock {
        height: auto;
        max-height: 12;
        layout: horizontal;
        margin: 0;
        padding: 0;
        border-bottom: solid #44475A;
    }

    .dock-column {
        width: 1fr;
        height: auto;
        max-height: 12;
        margin: 0 1 0 0;
        padding: 0;
    }

    #subagent-dock, #task-dock {
        height: auto;
        max-height: 11;
        margin: 0;
        padding: 0 1;
        display: none;
    }

    .subagent-dock-header, .subagent-dock-item, .subagent-dock-row, .task-dock-header, .task-dock-item {
        height: 1;
        margin: 0;
        padding: 0;
    }

    .tool-summary-row, .subagent-group-row {
        height: 1;
        margin: 0;
        padding: 0;
        color: $text-muted;
    }

    .subagent-group-row {
        height: auto;
    }

    #subagent-dock .subagent-run {
        max-height: 8;
        margin: 0;
        padding: 0;
    }

    #slash-menu {
        height: auto;
        max-height: 9;
        border: solid #44475A;
        padding: 0 1;
        display: none;
        background: #313442;
    }

    .slash-item {
        height: 1;
        margin: 0;
        padding: 0;
    }

    #command-flow {
        height: auto;
        max-height: 10;
        border: solid #44475A;
        padding: 0 1;
        display: none;
        background: #313442;
    }

    .command-flow-title {
        height: 1;
        margin: 0;
        padding: 0;
    }

    .command-flow-hint {
        height: 1;
        margin: 0;
        padding: 0;
    }

    .command-flow-item {
        height: 1;
        margin: 0;
        padding: 0;
    }

    #decision-bar {
        height: auto;
        max-height: 7;
        margin: 0;
        padding: 0 1;
        border-left: solid #FFB86C;
        background: #332E2B;
        display: none;
    }

    .decision-title, .decision-hint {
        height: auto;
        margin: 0;
        padding: 0;
    }

    .decision-actions {
        height: auto;
        margin: 0;
        padding: 0;
    }

    .decision-button {
        min-width: 12;
        margin: 0 1 0 0;
    }

    #prompt {
        height: 3;
        margin: 0;
        background: #383A59;
        color: #F8F8F2;
    }

    #status {
        height: 1;
        background: #282A36;
        color: #6272A4;
    }

    Screen.mode-default #session-line {
        color: #8BE9FD;
    }

    Screen.mode-default #prompt {
        border: tall #8BE9FD;
    }

    Screen.mode-default #status {
        background: #282A36;
    }

    Screen.mode-accept-edits #session-line {
        color: #50FA7B;
    }

    Screen.mode-accept-edits #prompt {
        border: tall #50FA7B;
    }

    Screen.mode-accept-edits #status {
        background: #282A36;
    }

    Screen.mode-plan #session-line {
        color: #BD93F9;
    }

    Screen.mode-plan #prompt {
        border: tall #BD93F9;
    }

    Screen.mode-plan #status {
        background: #282A36;
    }

    Screen.mode-auto #session-line {
        color: #FFB86C;
    }

    Screen.mode-auto #prompt {
        border: tall #FFB86C;
    }

    Screen.mode-auto #status {
        background: #282A36;
    }

    Screen.mode-dont-ask #session-line {
        color: #FF5555;
    }

    Screen.mode-dont-ask #prompt {
        border: tall #FF5555;
    }

    Screen.mode-dont-ask #status {
        background: #282A36;
    }

    Footer {
        display: none;
    }
    """

    BINDINGS = [
        Binding("shift+tab", "cycle_mode", "Mode", priority=True),
        Binding("alt+m", "cycle_mode", "Mode", priority=True),
        Binding("pageup", "page_up", "Page up", priority=True),
        Binding("pagedown", "page_down", "Page down", priority=True),
        Binding("ctrl+home", "scroll_home", "Top", priority=True),
        Binding("ctrl+end", "scroll_end", "Bottom", priority=True),
        Binding("ctrl+c", "cancel_or_quit", "Cancel/Quit", priority=True),
        Binding("ctrl+d", "quit", "Quit", priority=True),
        Binding("ctrl+b", "toggle_workspace_dock", "Dock", priority=True),
        Binding("ctrl+g", "open_diff_review", "Diff", priority=True),
        Binding("ctrl+x", "open_subagent_detail", "Subagents", priority=True),
        Binding("ctrl+l", "clear_prompt", "Clear prompt", priority=True),
    ]

    def __init__(
        self,
        *,
        cwd: Path,
        model: str = DEFAULT_MODEL,
        permission_mode: PermissionMode = PermissionMode.DEFAULT,
        resume_session: str | None = None,
        debug: bool = False,
        provider: LLMProvider | None = None,
        mcp_manager: McpManager | None = None,
        shell_sandbox_backend: ShellSandboxBackend | None = None,
        shell_network_policy: ShellNetworkPolicy | None = None,
        shell_auto_allow_sandboxed: bool | None = None,
        run_config: AgentRunConfig | None = None,
        startup_prompt: str = "",
        approve_callback: ApprovalCallback | None = None,
        user_input_callback: UserInputCallback | None = None,
        plan_review_callback: PlanReviewCallback | None = None,
        sandbox_review_callback: SandboxReviewCallback | None = None,
        run_completed_callback: RunCompletedCallback | None = None,
    ) -> None:
        super().__init__()
        self.cwd = cwd.resolve()
        load_agentlab_env(self.cwd)
        self.model = model
        self.permission_mode = PermissionMode.normalize(permission_mode)
        if run_config is None:
            shell_config = apply_shell_config_overrides(
                load_shell_config(self.cwd),
                sandbox_backend=shell_sandbox_backend,
                network_policy=shell_network_policy,
                auto_allow_sandboxed=shell_auto_allow_sandboxed,
            )
            validate_shell_config(shell_config, self.permission_mode)
            run_config = AgentRunConfig(
                shell_sandbox_backend=shell_config.sandbox_backend,
                shell_network_policy=shell_config.network_policy,
                shell_auto_allow_sandboxed=shell_config.auto_allow_sandboxed,
                shell_rules=shell_config.rules,
            )
        self.run_config = run_config
        self.startup_prompt = startup_prompt.strip()
        self.approve_callback = approve_callback
        self.user_input_callback = user_input_callback
        self.plan_review_callback = plan_review_callback
        self.sandbox_review_callback = sandbox_review_callback
        self.run_completed_callback = run_completed_callback
        self.debug_enabled = debug
        self.store = SessionStore(self.cwd, resume_session)
        self.mcp_manager = mcp_manager or McpManager(self.cwd)
        self.registry = create_default_registry(self.cwd, mcp_manager=self.mcp_manager)
        self.provider = provider
        self.agent: CodingAgent | None = None
        self.commands = SlashCommandRegistry()
        self.pending_approval: ApprovalViewModel | None = None
        self.pending_plan_question: PlanQuestionViewModel | None = None
        self.pending_plan_review: PlanReviewViewModel | None = None
        self.pending_sandbox_review: SandboxReviewViewModel | None = None
        self.tui_state = TuiState()
        self.busy = False
        self.current_task: asyncio.Task[Any] | None = None
        self._run_started_by_model: dict[str, bool] = {}
        self._active_transaction_id: str | None = None
        self._context_summary: str = "unknown"
        self._context_usage_text: str = "unknown"
        self._last_usage: str = "unknown"
        self._last_model_calls: int = 0
        self._last_verifications: int = 0
        self._last_tool_steps: int = 0
        self._tasks: dict[str, TaskItemViewModel] = {}
        self._task_order: list[str] = []
        self._subagents: dict[str, SubagentRunViewModel] = {}
        self._subagent_order: list[str] = []
        self._task_dock_collapsed = False
        self._subagent_dock_collapsed = False
        self._workspace_dock_hidden = False
        self._restoring_runtime_events = False
        self._view_mode = "parent"
        self._selected_subagent_id = ""
        self._subagent_detail_order: list[str] = []
        self._command_flow: CommandFlow | None = None
        self._approval_guidance_mode = False
        self._interrupt_armed_at: float = 0.0
        self._interrupt_reset_task: asyncio.Task[Any] | None = None
        self._last_auto_copied_selection = ""
        self._clipboard_notice_until = 0.0
        self._assistant_delta_buffers: dict[str, list[str]] = {}
        self._assistant_delta_tasks: dict[str, asyncio.Task[Any]] = {}
        self._tool_progress_dirty: set[str] = set()
        self._tool_progress_flush_task: asyncio.Task[Any] | None = None
        self._prompt_placeholder = "Ask AgentLab, type / for commands"
        self._register_commands()

    def compose(self) -> ComposeResult:
        yield Static("", id="session-line")
        yield TranscriptView(subagent_loader=self._load_subagent_transcript, id="transcript")
        yield SubagentDetailView(loader=self._load_subagent_transcript)
        yield DiffReviewView()
        with Container(id="composer"):
            yield WorkspaceDock(loader=self._load_subagent_transcript, opener=self._open_subagent_detail)
            yield SlashMenu()
            yield CommandFlowPanel()
            yield DecisionBar()
            yield Input(placeholder=self._prompt_placeholder, id="prompt")
        yield StatusBar(id="status")
        yield Footer()

    async def on_mount(self) -> None:
        self.theme = "dracula"
        self.console.push_theme(RICH_DRACULA_THEME)
        self._ensure_agent()
        self._refresh_status()
        await self._restore_session()
        self.query_one("#prompt", Input).focus()
        if self.startup_prompt:
            await self._start_agent_run(self.startup_prompt)

    async def on_unmount(self) -> None:
        for task in self._assistant_delta_tasks.values():
            if not task.done():
                task.cancel()
        if self._tool_progress_flush_task and not self._tool_progress_flush_task.done():
            self._tool_progress_flush_task.cancel()
        if self.agent is not None:
            await self.agent.subagent_supervisor.pause_all()
        await self.mcp_manager.close()

    def _ensure_agent(self) -> CodingAgent:
        if self.agent is None:
            provider = self.provider
            if provider is None:
                provider = DeepSeekProvider()
            self.provider = provider
            self.agent = CodingAgent(
                cwd=self.cwd,
                model=self.model,
                provider=provider,
                registry=self.registry,
                session=self.store,
                permission_mode=self.permission_mode,
                approve=self.approve_callback or self._approve_tool,
                emit=self._handle_agent_event,
                request_user_input=self.user_input_callback or self._request_plan_user_input,
                review_plan=self.plan_review_callback or self._review_plan,
                review_sandbox=self.sandbox_review_callback or self._review_sandbox,
                debug=self.debug_enabled,
                run_config=self.run_config,
            )
        return self.agent

    async def _restore_session(self) -> None:
        self._set_tasks([TaskItemViewModel.from_payload(task.to_dict()) for task in self.store.latest_tasks()])
        transcript = self.query_one("#transcript", TranscriptView)
        events = self.store.load()
        if not events:
            self._refresh_task_dock()
            await transcript.add_system("AgentLab ready. Type / for commands.")
            return
        await transcript.add_system(f"Restored session {self.store.session_id}")
        runtime_events = self.store.load_runtime_events()
        if runtime_events:
            try:
                self._restoring_runtime_events = True
                for event in runtime_events:
                    await self._restore_runtime_event(event)
            finally:
                self._restoring_runtime_events = False
            transcript.scroll_transcript_end()
            self._refresh_task_dock()
            self._restore_subagent_snapshot()
            return
        fallback_index = 0
        for event in events:
            if event.type == "compaction":
                self._context_summary = self._format_compaction_status(event.payload)
                await transcript.add_compaction(
                    self._format_compaction_title(event.payload),
                    str(event.payload.get("summary_markdown") or event.payload.get("summary") or ""),
                )
            elif event.type == "plan_event":
                plan = PlanReviewViewModel.from_payload(event.payload)
                run = transcript.get_or_create_run(plan.run_id or f"plan-{plan.plan_id}", plan.prompt or "(restored plan)")
                self._upsert_run_plan(run, plan)
                transcript.refresh_run(run.run_id)
            elif event.type == "message":
                role = event.payload.get("role")
                content = str(event.payload.get("content", ""))
                if role == "user":
                    fallback_index += 1
                    run_id = f"restored-{fallback_index}"
                    run = await transcript.add_run(run_id, content)
                    run.finish(RunStatus.OK)
                    transcript.refresh_run(run_id)
                elif role == "assistant" and transcript.runs:
                    run = list(transcript.runs.values())[-1]
                    run.add_message(MessageRole.ASSISTANT, content)
                    transcript.refresh_run(run.run_id)
        transcript.scroll_transcript_end()
        self._refresh_task_dock()
        self._restore_subagent_snapshot()

    async def _restore_runtime_event(self, event) -> None:
        await self._handle_agent_event(event.event, {"run_id": event.run_id, **event.payload})

    def _restore_subagent_snapshot(self) -> None:
        for record in self.store.latest_agents():
            view = SubagentRunViewModel.from_payload(record.to_dict())
            if view.sub_run_id:
                self._upsert_global_subagent(view)
        self._refresh_subagent_dock()

    async def on_input_changed(self, event: Input.Changed) -> None:
        if self.pending_approval and not self._approval_guidance_mode:
            value = event.value.strip().lower()
            if value in {"1", "y"}:
                event.input.value = ""
                await self._resolve_pending_approval(True)
                return
            if value in {"2", "n"}:
                event.input.value = ""
                await self._resolve_pending_approval(False)
                return
            if value == "3":
                event.input.value = ""
                self._approval_guidance_mode = True
                event.input.placeholder = "Tell the agent what to do instead"
                return
        if self._command_flow is not None:
            self._refresh_command_flow()
            return
        menu = self.query_one("#slash-menu", SlashMenu)
        value = event.value.strip()
        if value.startswith("/"):
            menu.update_suggestions(self.commands.suggest(value))
        else:
            menu.display = False

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.rstrip()
        event.input.value = ""
        self.query_one("#slash-menu", SlashMenu).display = False
        if not text:
            if self._command_flow is not None:
                await self._submit_command_flow("")
            return
        if self._command_flow is not None:
            await self._submit_command_flow(text)
            return
        if self.pending_plan_question:
            await self._resolve_plan_question(text, selected="")
            return
        if self.pending_plan_review:
            await self._resolve_plan_review(PlanDecision.CONTINUE_PLANNING, feedback=text)
            return
        if self.pending_approval and self._approval_guidance_mode:
            await self._resolve_pending_approval(ApprovalAction.GUIDANCE, feedback=text)
            return
        if self.pending_approval and text.lower() in {"y", "yes"}:
            await self._resolve_pending_approval(True)
            return
        if self.pending_approval and text.lower() in {"n", "no"}:
            await self._resolve_pending_approval(False)
            return
        if self.pending_approval:
            await self._resolve_pending_approval(ApprovalAction.GUIDANCE, feedback=text)
            return
        if text.startswith("/"):
            if not await self.commands.execute(text):
                await self._add_system(f"Unknown command: {text}")
            return
        if text.startswith("!") and len(text) > 1:
            self.current_task = asyncio.create_task(self._run_shell_shortcut(text[1:].strip()))
            return
        text = self._expand_file_mentions(text)
        await self._start_agent_run(text)

    async def on_key(self, event: Key) -> None:
        prompt = self.query_one("#prompt", Input)
        if self._view_mode == "diff_review":
            detail = self.query_one(DiffReviewView)
            if event.key == "escape":
                event.stop()
                self._close_diff_review()
                return
            if event.key in {"left", "right"}:
                event.stop()
                detail.select_file_delta(-1 if event.key == "left" else 1)
                return
            if event.key in {"[", "]", "left_square_bracket", "right_square_bracket"}:
                event.stop()
                detail.jump_hunk(-1 if event.key in {"[", "left_square_bracket"} else 1)
                return
            if event.key == "c":
                event.stop()
                self._copy_text_to_clipboard(detail.current_patch())
                return
        if self._view_mode == "subagent_detail":
            if event.key == "escape":
                event.stop()
                self._close_subagent_detail()
                return
            if event.key in {"left", "right"} and not prompt.value:
                event.stop()
                await self._cycle_subagent_detail(-1 if event.key == "left" else 1)
                return
        if self._command_flow is not None:
            if event.key == "escape":
                event.stop()
                await self._cancel_command_flow()
                return
            if event.key in {"up", "down"}:
                event.stop()
                self._move_command_flow(-1 if event.key == "up" else 1)
                return
        if self.pending_approval:
            if event.key == "enter" and prompt.value.strip():
                return
            if self._approval_guidance_mode:
                if event.key == "escape":
                    event.stop()
                    self._approval_guidance_mode = False
                    prompt.placeholder = self._prompt_placeholder
                return
            if event.key in {"1", "y", "enter"}:
                event.stop()
                await self._resolve_pending_approval(True)
            elif event.key in {"2", "n", "escape"}:
                event.stop()
                await self._resolve_pending_approval(False)
            elif event.key == "3":
                event.stop()
                self._approval_guidance_mode = True
                prompt.focus()
                prompt.placeholder = "Tell the agent what to do instead"
            return
        if self.pending_plan_review and event.key == "escape":
            event.stop()
            await self._resolve_plan_review(PlanDecision.CANCEL)
            return
        if self.busy and event.key == "escape":
            event.stop()
            await self._handle_run_interrupt_key()
            return
        if event.key == "up" and not prompt.value:
            event.stop()
            self.query_one("#transcript", TranscriptView).scroll_transcript_up(1)
        elif event.key == "down" and not prompt.value:
            event.stop()
            self.query_one("#transcript", TranscriptView).scroll_transcript_down(1)
        elif event.key == "ctrl+j":
            event.stop()
            prompt.value = prompt.value + "\n"

    async def on_mouse_scroll_up(self, event: MouseScrollUp) -> None:
        event.stop()
        if self._scroll_subagent_target(event, -SCROLL_SPEED):
            return
        self.query_one("#transcript", TranscriptView).scroll_transcript_up(SCROLL_SPEED)

    async def on_mouse_scroll_down(self, event: MouseScrollDown) -> None:
        event.stop()
        if self._scroll_subagent_target(event, SCROLL_SPEED):
            return
        self.query_one("#transcript", TranscriptView).scroll_transcript_down(SCROLL_SPEED)

    async def on_mouse_up(self, event: MouseUp) -> None:
        self.call_later(self._copy_selected_text_after_mouse_up)

    async def on_approval_prompt_resolved(self, event: ApprovalPrompt.Resolved) -> None:
        event.stop()
        if event.action == ApprovalAction.GUIDANCE:
            await self._add_system("Type guidance for the agent in the prompt, then press Enter.")
            return
        await self._resolve_pending_approval(event.action)

    def on_diff_preview_summary_requested(self, event: DiffPreviewSummary.Requested) -> None:
        event.stop()
        self._open_diff_review(event.review, event.title)

    async def on_decision_bar_resolved(self, event: DecisionBar.Resolved) -> None:
        event.stop()
        if event.action == ApprovalAction.GUIDANCE:
            prompt = self.query_one("#prompt", Input)
            self._approval_guidance_mode = True
            prompt.placeholder = "Tell the agent what to do instead"
            prompt.focus()
            return
        await self._resolve_pending_approval(event.action)

    def _scroll_subagent_target(self, event: MouseScrollDown | MouseScrollUp, lines: int) -> bool:
        node = getattr(event, "widget", None)
        if isinstance(node, TranscriptView):
            return False
        if node is None:
            node = getattr(event, "control", None)
        while node is not None:
            if isinstance(node, VerticalScroll) and (
                node.has_class("subagent-stream")
                or node.has_class("subagent-detail-scroll")
                or node.has_class("diff-review-patch-scroll")
                or node.has_class("diff-review-file-scroll")
            ):
                node.scroll_relative(y=lines, animate=False)
                return True
            node = getattr(node, "parent", None)
        return False

    async def on_plan_question_prompt_resolved(self, event: PlanQuestionPrompt.Resolved) -> None:
        event.stop()
        await self._resolve_plan_question(event.answer, selected=event.selected)

    async def on_plan_review_prompt_resolved(self, event: PlanReviewPrompt.Resolved) -> None:
        event.stop()
        await self._resolve_plan_review(event.decision, feedback=event.feedback)

    def action_cycle_mode(self) -> None:
        self.permission_mode = self.permission_mode.next_interactive()
        if self.agent:
            self.agent.set_permission_mode(self.permission_mode)
        self._refresh_status()

    def action_page_up(self) -> None:
        self.query_one("#transcript", TranscriptView).scroll_transcript_page_up()

    def action_page_down(self) -> None:
        self.query_one("#transcript", TranscriptView).scroll_transcript_page_down()

    def action_scroll_home(self) -> None:
        self.query_one("#transcript", TranscriptView).scroll_transcript_home()

    def action_scroll_end(self) -> None:
        self.query_one("#transcript", TranscriptView).scroll_transcript_end()

    def action_clear_prompt(self) -> None:
        self.query_one("#prompt", Input).value = ""
        self.query_one("#slash-menu", SlashMenu).display = False
        if self._command_flow is not None:
            self._end_command_flow()

    def action_toggle_workspace_dock(self) -> None:
        self._workspace_dock_hidden = not self._workspace_dock_hidden
        self._refresh_workspace_dock()

    async def action_open_subagent_detail(self) -> None:
        await self._open_subagent_detail(self._selected_subagent_id or None)

    async def action_open_diff_review(self) -> None:
        review = self._latest_diff_review()
        if review is None:
            await self._add_system("No AgentLab diff is available yet.")
            return
        payload, title = review
        self._open_diff_review(payload, title)

    def action_cancel_or_quit(self) -> None:
        if self.current_task and not self.current_task.done():
            self._request_run_cancel()
            return
        self.exit()

    def _copy_selected_text_after_mouse_up(self) -> None:
        if not self._selection_is_in_transcript():
            return
        selected = self.screen.get_selected_text()
        if not selected:
            return
        selected = selected.rstrip()
        if not selected or selected == self._last_auto_copied_selection:
            return
        if self._copy_text_to_clipboard(selected):
            self._last_auto_copied_selection = selected
            self._show_clipboard_notice(len(selected))

    def _selection_is_in_transcript(self) -> bool:
        for widget in self.screen.selections:
            node: Any = widget
            while node is not None:
                if isinstance(node, TranscriptView):
                    return True
                node = getattr(node, "parent", None)
        return False

    def _copy_text_to_clipboard(self, text: str) -> bool:
        if copy_to_system_clipboard(text):
            return True
        try:
            self.copy_to_clipboard(text)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            return False
        return True

    def _show_clipboard_notice(self, copied_chars: int) -> None:
        self._clipboard_notice_until = monotonic() + 1.5
        self.query_one("#status", StatusBar).update_clipboard_notice(copied_chars)
        self.set_timer(1.5, self._clear_clipboard_notice)

    def _clear_clipboard_notice(self) -> None:
        if monotonic() < self._clipboard_notice_until:
            return
        self._clipboard_notice_until = 0.0
        self._refresh_status()

    async def _handle_run_interrupt_key(self) -> None:
        now = monotonic()
        if self._interrupt_armed_at and now - self._interrupt_armed_at <= 5:
            self._interrupt_armed_at = 0.0
            self._cancel_interrupt_reset()
            self._request_run_cancel()
            await self._add_system("interrupt requested")
            return
        self._interrupt_armed_at = now
        self._cancel_interrupt_reset()
        self._interrupt_reset_task = asyncio.create_task(self._reset_interrupt_window())
        await self._add_system("Press Esc again within 5s to interrupt the current run.")

    async def _reset_interrupt_window(self) -> None:
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            return
        self._interrupt_armed_at = 0.0
        self._interrupt_reset_task = None

    def _cancel_interrupt_reset(self) -> None:
        if self._interrupt_reset_task and not self._interrupt_reset_task.done():
            self._interrupt_reset_task.cancel()
        self._interrupt_reset_task = None

    def _request_run_cancel(self) -> None:
        if self.agent:
            self.agent.request_cancel()
        if self.current_task and not self.current_task.done():
            self.current_task.cancel()

    async def _start_agent_run(self, text: str) -> None:
        if self.busy:
            await self._add_system("A run is already active.")
            return
        self.busy = True
        self._interrupt_armed_at = 0.0
        self._cancel_interrupt_reset()
        self._refresh_status()
        self.current_task = asyncio.create_task(self._run_agent_task(text))

    async def _run_agent_task(self, text: str) -> None:
        try:
            result = await self._ensure_agent().run(text)
            if result.stop_reason.value == "success":
                await self._add_system(f"run complete | model calls {result.model_calls} | verifications {result.verifications} | tool steps {result.tool_steps}")
            else:
                await self._add_system(
                    f"run paused ({result.stop_reason.value}) | model calls {result.model_calls} | verifications {result.verifications} | tool steps {result.tool_steps}"
                )
            if self.run_completed_callback is not None:
                completion_message = await self.run_completed_callback(result)
                if completion_message:
                    await self._add_system(completion_message)
        except asyncio.CancelledError:
            await self._mark_current_cancelled()
            await self._add_system("run cancelled")
        except Exception as exc:  # pragma: no cover - defensive UI boundary
            await self._add_system(f"run failed: {exc}")
        finally:
            self.busy = False
            self._interrupt_armed_at = 0.0
            self._cancel_interrupt_reset()
            self.pending_approval = None
            self.pending_plan_question = None
            self.pending_plan_review = None
            self.pending_sandbox_review = None
            self.tui_state.pending_approval = None
            self.tui_state.pending_plan_question = None
            self.tui_state.pending_plan_review = None
            self.tui_state.pending_sandbox_review = None
            self._refresh_status()

    async def _mark_current_cancelled(self) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        if not transcript.runs:
            return
        run = list(transcript.runs.values())[-1]
        run.finish(RunStatus.CANCELLED)
        transcript.refresh_run(run.run_id)

    def _queue_assistant_delta(self, run_id: str, delta: str) -> None:
        self._assistant_delta_buffers.setdefault(run_id, []).append(delta)
        task = self._assistant_delta_tasks.get(run_id)
        if task is not None and not task.done():
            return
        self._assistant_delta_tasks[run_id] = asyncio.create_task(self._flush_assistant_delta_later(run_id))

    async def _flush_assistant_delta_later(self, run_id: str) -> None:
        try:
            await asyncio.sleep(ASSISTANT_DELTA_FLUSH_SECONDS)
            self._flush_assistant_delta(run_id)
        except asyncio.CancelledError:
            return
        finally:
            self._assistant_delta_tasks.pop(run_id, None)

    def _flush_assistant_delta(self, run_id: str) -> None:
        parts = self._assistant_delta_buffers.pop(run_id, [])
        if not parts:
            return
        try:
            transcript = self.query_one("#transcript", TranscriptView)
        except NoMatches:
            return
        run = transcript.runs.get(run_id)
        if run is None:
            return
        run.append_assistant_delta("".join(parts))
        transcript.refresh_run_messages(run_id)

    def _queue_tool_progress_refresh(self, run_id: str) -> None:
        self._tool_progress_dirty.add(run_id)
        if self._tool_progress_flush_task is not None and not self._tool_progress_flush_task.done():
            return
        self._tool_progress_flush_task = asyncio.create_task(self._flush_tool_progress_later())

    async def _flush_tool_progress_later(self) -> None:
        try:
            await asyncio.sleep(TOOL_PROGRESS_FLUSH_SECONDS)
            run_ids = sorted(self._tool_progress_dirty)
            self._tool_progress_dirty.clear()
            try:
                transcript = self.query_one("#transcript", TranscriptView)
            except NoMatches:
                return
            for run_id in run_ids:
                transcript.refresh_run_activity(run_id)
        except asyncio.CancelledError:
            return
        finally:
            self._tool_progress_flush_task = None

    async def _handle_agent_event(self, event_type: str, payload: dict[str, Any]) -> None:
        canonical_type = canonical_event_name(event_type)
        event_result = reduce_tui_event(self.tui_state, canonical_type, payload)
        transcript = self.query_one("#transcript", TranscriptView)
        run_id = str(payload.get("run_id", ""))
        if not run_id:
            return
        if canonical_type in {"run_started", "model_started"}:
            if run_id not in transcript.runs:
                run = await transcript.add_run(run_id, str(payload.get("user_text", "")))
                self.tui_state.runs[run_id] = run
            else:
                run = transcript.runs[run_id]
                if canonical_type == "model_started":
                    run.status = RunStatus.RUNNING
                    transcript.refresh_run_activity(run_id)
            return
        run = transcript.get_or_create_run(run_id, str(payload.get("user_text", "")))
        self.tui_state.runs[run_id] = run
        refresh_run = True
        if canonical_type == "assistant_delta":
            delta = str(payload.get("delta", ""))
            if delta:
                self._queue_assistant_delta(run_id, delta)
            return
        elif canonical_type == "assistant_message":
            self._flush_assistant_delta(run_id)
            content = str(payload.get("content", ""))
            run.finalize_streaming_assistant(content)
            run.status = RunStatus.RUNNING
        elif canonical_type == "assistant_progress":
            content = str(payload.get("content", ""))
            if content:
                run.agent_status = content
            run.status = RunStatus.RUNNING
        elif canonical_type == "verification_started":
            run.status = RunStatus.RUNNING
            run.verifications = int(payload.get("verifications") or run.verifications)
            run.add_activity(ActivityItemKind.SYSTEM, "Verification", detail=str(payload.get("reason") or "started"), status="running", item_id=f"verification-{run.verifications}", collapsed=False)
        elif canonical_type == "verification_finished":
            run.verifications = int(payload.get("verifications") or run.verifications)
            status = str(payload.get("status") or "finished")
            run.add_activity(ActivityItemKind.SYSTEM, "Verification", detail=str(payload.get("reason") or payload.get("next_action") or ""), status=status, item_id=f"verification-{run.verifications}", collapsed=status != "complete")
        elif canonical_type == "verification_skipped":
            run.verifications = int(payload.get("verifications") or run.verifications)
            run.add_activity(ActivityItemKind.SYSTEM, "Verification skipped", detail=str(payload.get("reason") or ""), status="skipped", item_id=f"verification-skipped-{run.verifications}", collapsed=True)
        elif canonical_type == "tool_requested":
            run.status = RunStatus.RUNNING
            step = self._step_from_payload(payload)
            run.upsert_tool(step)
        elif canonical_type == "permission_requested":
            run.status = RunStatus.AWAITING_APPROVAL
            tool_call_id = str(payload.get("tool_call_id", ""))
            step = run.tool_steps.get(tool_call_id) or run.upsert_tool(self._step_from_payload(payload))
            approval = ApprovalViewModel(
                run_id=run_id,
                tool_call_id=tool_call_id,
                tool_name=step.name,
                arguments=step.arguments,
                risk=self._risk_text(step.name, {**step.arguments, "_metadata": step.metadata}),
                decision=str(payload.get("decision", "ask")),
                metadata=step.metadata,
            )
            step.mark_awaiting_approval(approval)
            self.pending_approval = approval
            self.tui_state.pending_approval = approval
            self._bubble_subagent_approval(run, approval)
            self._refresh_decision_bar()
            transcript.refresh_run(run_id)
        elif canonical_type == "tool_started":
            run.status = RunStatus.RUNNING
            tool_call_id = str(payload.get("tool_call_id", ""))
            step = run.tool_steps.get(tool_call_id)
            if step:
                step.mark_running()
        elif canonical_type == "tool_progress":
            tool_call_id = str(payload.get("tool_call_id", ""))
            step = run.tool_steps.get(tool_call_id)
            if step:
                progress = payload.get("progress", {})
                step.progress = str(progress)
                if isinstance(progress, dict):
                    chunk = str(progress.get("chunk", ""))
                    channel = str(progress.get("channel", "stdout"))
                    if channel == "stderr":
                        step.stderr += chunk
                    else:
                        step.stdout += chunk
                    excerpt_text = (step.stdout + ("\nSTDERR:\n" + step.stderr if step.stderr else "")).strip()
                    step.result_excerpt = excerpt(excerpt_text, 600)
                    self._queue_tool_progress_refresh(run_id)
                    refresh_run = False
        elif canonical_type == "tool_finished":
            tool_call_id = str(payload.get("tool_call_id", ""))
            step = run.mark_tool_finished(tool_call_id, str(payload.get("status", "ok")), str(payload.get("result", "")))
            if step:
                metadata = dict(payload.get("metadata") or {})
                step.metadata.update(metadata)
                step.stdout = str(metadata.get("stdout", step.stdout))
                step.stderr = str(metadata.get("stderr", step.stderr))
                if payload.get("checkpoint_id"):
                    step.undo_id = str(payload.get("checkpoint_id"))
            if self.pending_approval and self.pending_approval.tool_call_id == tool_call_id:
                self.pending_approval = None
                self.tui_state.pending_approval = None
                self._refresh_decision_bar()
        elif canonical_type == "sandbox_started":
            run.status = RunStatus.RUNNING
            run.add_activity(
                ActivityItemKind.SYSTEM,
                "Sandbox started",
                detail=f"{payload.get('sandbox_id')} at {payload.get('sandbox_path')}",
                status="running",
                item_id=f"sandbox-{payload.get('sandbox_id') or 'active'}",
                collapsed=True,
            )
        elif canonical_type == "sandbox_diff_ready":
            diff = str(payload.get("diff") or "")
            changed = [str(item) for item in payload.get("changed_files", [])]
            diff_review = dict(payload.get("diff_review") or {})
            run.sandbox_review = SandboxReviewViewModel(
                run_id=run_id,
                sandbox_id=str(payload.get("sandbox_id") or ""),
                sandbox_path=str(payload.get("sandbox_path") or ""),
                diff=diff,
                changed_files=changed,
                diff_review=diff_review,
            )
            activity = run.add_activity(
                ActivityItemKind.SYSTEM,
                "Sandbox diff ready",
                detail=f"{len(changed)} changed files",
                status="awaiting_approval" if self.permission_mode == PermissionMode.DEFAULT else "ok",
                item_id=f"sandbox-diff-{run.sandbox_review.sandbox_id}",
                collapsed=False,
            )
            if diff_review:
                additions = sum(int(item.get("additions") or 0) for item in diff_review.get("files", []) if isinstance(item, dict))
                deletions = sum(int(item.get("deletions") or 0) for item in diff_review.get("files", []) if isinstance(item, dict))
                activity.lines = [f"+{additions} -{deletions}"]
            elif diff:
                activity.lines = ["legacy patch available"]
            if self.permission_mode == PermissionMode.DEFAULT:
                self._ensure_sandbox_apply_prompt(run)
        elif canonical_type == "sandbox_apply_requested":
            run.status = RunStatus.AWAITING_APPROVAL
            if run.sandbox_review is None:
                run.sandbox_review = SandboxReviewViewModel(
                    run_id=run_id,
                    sandbox_id=str(payload.get("sandbox_id") or ""),
                    sandbox_path=str(payload.get("sandbox_path") or ""),
                    diff=str(payload.get("diff") or ""),
                    changed_files=[str(item) for item in payload.get("changed_files", [])],
                    diff_review=dict(payload.get("diff_review") or {}),
                )
            self._ensure_sandbox_apply_prompt(run)
            run.add_activity(
                ActivityItemKind.SYSTEM,
                "Sandbox apply requested",
                detail=f"{len(run.sandbox_review.changed_files) if run.sandbox_review else 0} changed files",
                status="awaiting_approval",
                item_id=f"sandbox-apply-{run.sandbox_review.sandbox_id if run.sandbox_review else run_id}",
                collapsed=False,
            )
        elif canonical_type == "sandbox_applied":
            tx_id = str(payload.get("transaction_id") or "")
            self._active_transaction_id = tx_id
            run.add_activity(ActivityItemKind.SYSTEM, "Sandbox applied", detail=tx_id, status="ok", item_id=f"sandbox-applied-{tx_id or run_id}", collapsed=True)
            if self.pending_approval and self.pending_approval.tool_name == "sandbox_apply":
                self.pending_approval = None
                self.tui_state.pending_approval = None
                self._refresh_decision_bar()
            self.pending_sandbox_review = None
            self.tui_state.pending_sandbox_review = None
        elif canonical_type == "sandbox_discarded":
            run.add_activity(ActivityItemKind.SYSTEM, "Sandbox discarded", detail=str(payload.get("reason", "")), status="denied", item_id=f"sandbox-discarded-{run_id}", collapsed=True)
            if self.pending_approval and self.pending_approval.tool_name == "sandbox_apply":
                self.pending_approval = None
                self.tui_state.pending_approval = None
                self._refresh_decision_bar()
            self.pending_sandbox_review = None
            self.tui_state.pending_sandbox_review = None
        elif canonical_type == "sandbox_apply_failed":
            run.status = RunStatus.ERROR
            run.add_activity(ActivityItemKind.SYSTEM, "Sandbox apply failed", detail=str(payload.get("error", "")), status="error", item_id=f"sandbox-apply-failed-{run_id}", collapsed=False)
            if self.pending_approval and self.pending_approval.tool_name == "sandbox_apply":
                self.pending_approval = None
                self.tui_state.pending_approval = None
                self._refresh_decision_bar()
            self.pending_sandbox_review = None
            self.tui_state.pending_sandbox_review = None
        elif canonical_type == "sandbox_verification_finished":
            status = str(payload.get("status") or "unknown")
            run.add_activity(ActivityItemKind.SYSTEM, "Sandbox verification", detail=status, status=status, item_id=f"sandbox-verification-{run_id}", collapsed=status == "ok")
        elif canonical_type == "undo_applied":
            run.add_activity(ActivityItemKind.SYSTEM, "Undo applied", detail=str(payload.get("transaction_id", "")), status="ok", item_id=f"undo-{payload.get('transaction_id', run_id)}", collapsed=True)
        elif canonical_type == "run_failed":
            self._flush_assistant_delta(run_id)
            run.status = RunStatus.ERROR
            run.error = str(payload.get("error", "run failed"))
        elif canonical_type == "run_cancelled":
            self._flush_assistant_delta(run_id)
            run.finish(RunStatus.CANCELLED)
        elif canonical_type == "run_finished":
            self._flush_assistant_delta(run_id)
            run.finish(RunStatus.OK, str(payload.get("final_text", "")))
        elif canonical_type == "run_paused":
            self._flush_assistant_delta(run_id)
            run.status = RunStatus.PAUSED
            run.final_text = str(payload.get("final_text", ""))
            run.pause_reason = str(payload.get("reason") or payload.get("stop_reason") or "paused")
            run.next_action = str(payload.get("next_action") or "")
        elif canonical_type == "context_compacted":
            self._context_summary = self._format_compaction_status(payload)
            title = self._format_compaction_title(payload)
            summary = str(payload.get("summary_markdown") or payload.get("summary") or "")
            item = run.add_activity(ActivityItemKind.SYSTEM, title, detail=summary, status="ok", item_id=f"compaction-{payload.get('compaction_id', run_id)}", collapsed=True)
            if summary:
                item.lines = summary.splitlines()
        elif canonical_type in {"task_created", "task_updated", "subagent_task_updated", "agent_task_updated"}:
            task_payload = dict(payload.get("task") or {})
            task = TaskItemViewModel.from_payload(task_payload)
            if task.id:
                self._upsert_global_task(task)
                self._upsert_run_task(run, task)
                transcript.refresh_run_tasks(run_id)
                refresh_run = False
        elif canonical_type in {"subagent_started", "subagent_finished", "subagent_failed", "agent_started", "agent_finished", "agent_failed"}:
            self._handle_subagent_lifecycle(run, canonical_type, payload)
        elif canonical_type in {
            "subagent_model_started",
            "subagent_assistant_message",
            "subagent_tool_requested",
            "subagent_tool_started",
            "subagent_tool_finished",
            "agent_model_started",
            "agent_assistant_message",
            "agent_tool_requested",
            "agent_tool_started",
            "agent_tool_finished",
        }:
            self._handle_subagent_stream(run, canonical_type, payload)
            transcript.refresh_run_activity(run_id)
            refresh_run = False
        elif canonical_type == "parallel_subagents_started":
            total = len(payload.get("task_ids", []) or [])
            dispatch_id = str(payload.get("dispatch_id") or f"parallel-{len(run.parallel_batches) + 1}")
            run.parallel_batches.append(f"parallel research 0/{total} finished")
            run.add_activity(
                ActivityItemKind.BATCH,
                "Parallel subagents",
                detail=f"{dispatch_id} | 0/{total} finished",
                status="running",
                item_id=f"parallel-{dispatch_id}",
                collapsed=False,
            )
        elif canonical_type == "parallel_subagents_finished":
            results = payload.get("results", []) or []
            skipped = payload.get("skipped", []) or []
            finished = len(results)
            blocked = sum(1 for item in results if isinstance(item, dict) and item.get("open_questions"))
            failed = sum(1 for item in results if isinstance(item, dict) and str(item.get("status") or "") == "error")
            total = len(results) + len(skipped)
            summary = f"parallel research {finished}/{total} finished"
            if blocked:
                summary += f", {blocked} blocked"
            if failed:
                summary += f", {failed} failed"
            if skipped:
                summary += f", {len(skipped)} skipped"
            run.parallel_batches.append(summary)
            dispatch_id = str(payload.get("dispatch_id") or f"parallel-{len(run.parallel_batches)}")
            run.add_activity(
                ActivityItemKind.BATCH,
                "Parallel subagents",
                detail=f"{dispatch_id} | {summary}",
                status="ok" if not failed else "failed",
                item_id=f"parallel-{dispatch_id}",
                collapsed=not failed and not blocked,
            )
            for item in payload.get("tasks", []) or []:
                task = TaskItemViewModel.from_payload(dict(item))
                if task.id:
                    self._upsert_global_task(task)
                    self._upsert_run_task(run, task)
        elif canonical_type == "task_listed":
            for item in payload.get("tasks", []) or []:
                task = TaskItemViewModel.from_payload(dict(item))
                if task.id:
                    self._upsert_global_task(task)
                    self._upsert_run_task(run, task)
        elif canonical_type == "plan_question_requested":
            question = PlanQuestionViewModel(
                run_id=run_id,
                question=str(payload.get("question") or ""),
                options=[str(item) for item in payload.get("options", [])],
                allow_free_text=bool(payload.get("allow_free_text", True)),
            )
            self.pending_plan_question = question
            self.tui_state.pending_plan_question = question
            self._upsert_run_question(run, question)
        elif canonical_type == "plan_question_answered":
            question = self.pending_plan_question
            if question is None:
                question = PlanQuestionViewModel(
                    run_id=run_id,
                    question=str(payload.get("question") or ""),
                    options=[str(item) for item in payload.get("options", [])],
                    allow_free_text=bool(payload.get("allow_free_text", True)),
                )
            question.resolved = True
            question.answer = str(payload.get("answer") or "")
            question.selected = str(payload.get("selected") or "")
            self._upsert_run_question(run, question)
        elif canonical_type in {"plan_proposed", "plan_reviewed", "plan_tool_result"}:
            plan = PlanReviewViewModel.from_payload(payload)
            if plan.plan_id:
                self._upsert_run_plan(run, plan)
                if plan.status.value == "proposed":
                    self.pending_plan_review = plan
                    self.tui_state.pending_plan_review = plan
                elif self.pending_plan_review and self.pending_plan_review.plan_id == plan.plan_id:
                    self.pending_plan_review = None
                    self.tui_state.pending_plan_review = None
        usage = payload.get("usage")
        if usage:
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)
            self._last_usage = f"in {input_tokens} / out {output_tokens}"
        if "model_calls" in payload:
            self._last_model_calls = int(payload.get("model_calls") or 0)
        if "verifications" in payload:
            self._last_verifications = int(payload.get("verifications") or 0)
        if "tool_steps" in payload:
            self._last_tool_steps = int(payload.get("tool_steps") or 0)
        if refresh_run:
            transcript.refresh_run(run_id)
        if event_result.refresh_subagents or canonical_type not in {"assistant_delta", "tool_progress"}:
            self._refresh_subagent_dock()
        if event_result.refresh_status or canonical_type not in {"assistant_delta", "tool_progress"}:
            self._refresh_status()

    def _upsert_run_task(self, run: RunViewModel, task: TaskItemViewModel) -> None:
        for index, existing in enumerate(run.todo_items):
            if existing.id == task.id:
                run.todo_items[index] = task
                return
        run.todo_items.append(task)

    def _bubble_subagent_approval(self, run: RunViewModel, approval: ApprovalViewModel) -> None:
        subagent_source = dict(approval.metadata.get("subagent") or {})
        sub_run_id = str(
            subagent_source.get("sub_run_id")
            or subagent_source.get("subRunId")
            or subagent_source.get("agent_id")
            or subagent_source.get("agentId")
            or ""
        )
        if not sub_run_id:
            return
        subagent = run.subagent_runs.get(sub_run_id)
        if subagent is None:
            subagent = self._restore_subagent_view_from_store(sub_run_id) or SubagentRunViewModel(
                run_id=run.run_id,
                sub_run_id=sub_run_id,
                agent=str(subagent_source.get("agent") or subagent_source.get("agent_name") or "agent"),
                task=str(subagent_source.get("task") or ""),
            )
            run.upsert_subagent(subagent)
        subagent.status = "waiting_permission"
        subagent.waiting_for = approval.tool_name
        subagent.current_tool = approval.tool_name
        subagent.phase = "waiting_permission"
        subagent.last_event = f"needs {approval.tool_name}"
        self._upsert_global_subagent(subagent)

    def _subagent_from_payload(self, run: RunViewModel, payload: dict[str, Any]) -> SubagentRunViewModel:
        sub_run_id = str(payload.get("agent_id") or payload.get("agentId") or payload.get("sub_run_id") or payload.get("subRunId") or "")
        if not sub_run_id:
            sub_run_id = f"agent-{len(run.subagent_order) + 1}"
        existing = run.subagent_runs.get(sub_run_id)
        if existing is not None:
            if payload.get("agent_name") or payload.get("agent"):
                existing.agent = str(payload.get("agent_name") or payload.get("agent"))
            if payload.get("task_id"):
                existing.task_id = str(payload.get("task_id"))
            if payload.get("task"):
                existing.task = str(payload.get("task"))
            if payload.get("focus"):
                existing.focus = str(payload.get("focus"))
            if payload.get("dispatch_id"):
                existing.dispatch_id = str(payload.get("dispatch_id"))
            if payload.get("result_ref") or payload.get("handoff_ref"):
                existing.handoff_ref = str(payload.get("result_ref") or payload.get("handoff_ref"))
            if payload.get("transcript_ref"):
                existing.transcript_ref = str(payload.get("transcript_ref"))
            if payload.get("last_event"):
                existing.last_event = str(payload.get("last_event"))
            if payload.get("waiting_for"):
                existing.waiting_for = str(payload.get("waiting_for"))
            if payload.get("tool_count") or payload.get("toolCount"):
                existing.tool_count = int(payload.get("tool_count") or payload.get("toolCount") or existing.tool_count)
            if payload.get("phase"):
                existing.phase = str(payload.get("phase"))
            if payload.get("current_tool") or payload.get("currentTool"):
                existing.current_tool = str(payload.get("current_tool") or payload.get("currentTool"))
            if payload.get("artifact_state") or payload.get("artifactState"):
                existing.artifact_state = str(payload.get("artifact_state") or payload.get("artifactState"))
            if payload.get("started_at") or payload.get("startedAt"):
                existing.started_at = str(payload.get("started_at") or payload.get("startedAt"))
            if payload.get("updated_at") or payload.get("updatedAt"):
                existing.updated_at = str(payload.get("updated_at") or payload.get("updatedAt"))
            if payload.get("completed_at") or payload.get("completedAt"):
                existing.completed_at = str(payload.get("completed_at") or payload.get("completedAt"))
            return existing
        subagent = SubagentRunViewModel(
            run_id=run.run_id,
            sub_run_id=sub_run_id,
            agent=str(payload.get("agent_name") or payload.get("agent") or "agent"),
            task_id=str(payload.get("task_id") or ""),
            task=str(payload.get("task") or ""),
            focus=str(payload.get("focus") or ""),
            dispatch_id=str(payload.get("dispatch_id") or ""),
            tools=[str(item) for item in payload.get("tools", []) or []],
            mode=str(payload.get("mode") or ("background" if payload.get("background") else "foreground")),
            transcript_ref=str(payload.get("transcript_ref") or ""),
            handoff_ref=str(payload.get("result_ref") or payload.get("handoff_ref") or ""),
            last_event=str(payload.get("last_event") or ""),
            waiting_for=str(payload.get("waiting_for") or ""),
            parent_run_id=str(payload.get("parent_run_id") or payload.get("run_id") or ""),
            phase=str(payload.get("phase") or "initializing"),
            current_tool=str(payload.get("current_tool") or payload.get("currentTool") or ""),
            artifact_state=str(payload.get("artifact_state") or payload.get("artifactState") or "pending"),
            started_at=str(payload.get("started_at") or payload.get("startedAt") or ""),
            updated_at=str(payload.get("updated_at") or payload.get("updatedAt") or ""),
            completed_at=str(payload.get("completed_at") or payload.get("completedAt") or ""),
        )
        return run.upsert_subagent(subagent)

    def _handle_subagent_lifecycle(self, run: RunViewModel, event_type: str, payload: dict[str, Any]) -> None:
        subagent = self._subagent_from_payload(run, payload)
        if event_type in {"subagent_started", "agent_started"}:
            subagent.status = "running"
            subagent.phase = "initializing"
            subagent.artifact_state = "pending"
            subagent.add_line("started")
            if subagent.tools:
                subagent.add_line("tools " + ", ".join(subagent.tools[:10]))
            self._upsert_subagent_activity(run, subagent, "running")
            self._upsert_global_subagent(subagent)
            return
        payload_status = str(payload.get("status") or "ok")
        subagent.status = "failed" if event_type in {"subagent_failed", "agent_failed"} else ("completed" if payload_status == "ok" else payload_status)
        subagent.phase = subagent.status
        subagent.current_tool = ""
        subagent.summary = str(payload.get("summary") or subagent.summary)
        subagent.handoff_ref = str(payload.get("result_ref") or payload.get("handoff_ref") or subagent.handoff_ref)
        subagent.transcript_ref = str(payload.get("transcript_ref") or subagent.transcript_ref)
        subagent.artifact_state = "ready" if subagent.handoff_ref else "missing"
        subagent.last_event = str(payload.get("headline") or payload.get("last_event") or subagent.summary or subagent.last_event)
        subagent.waiting_for = ""
        if event_type in {"subagent_failed", "agent_failed"} and not subagent.user_toggled:
            subagent.collapsed = False
        if subagent.summary:
            subagent.add_line("summary " + excerpt(subagent.summary, 500).replace("\n", " "))
        self._upsert_subagent_activity(run, subagent, subagent.status)
        self._upsert_global_subagent(subagent)

    def _upsert_subagent_activity(self, run: RunViewModel, subagent: SubagentRunViewModel, status: str) -> None:
        if self._restoring_runtime_events:
            return
        detail_parts = [subagent.agent or "agent"]
        label = subagent.task or subagent.summary or subagent.sub_run_id
        if label:
            detail_parts.append(excerpt(label, 120).replace("\n", " "))
        if subagent.handoff_ref:
            detail_parts.append(f"result {subagent.handoff_ref}")
        run.add_activity(
            ActivityItemKind.SUBAGENT,
            "Agent",
            detail=" | ".join(detail_parts),
            status=status,
            item_id=f"subagent-{subagent.sub_run_id}",
            collapsed=status not in {"failed", "error", "blocked"},
            metadata={
                "sub_run_id": subagent.sub_run_id,
                "agent_id": subagent.sub_run_id,
                "agent": subagent.agent,
                "result_ref": subagent.handoff_ref,
                "handoff_ref": subagent.handoff_ref,
                "transcript_ref": subagent.transcript_ref,
            },
        )

    def _handle_subagent_stream(self, run: RunViewModel, event_type: str, payload: dict[str, Any]) -> None:
        subagent = self._subagent_from_payload(run, payload)
        if event_type in {"subagent_model_started", "agent_model_started"}:
            subagent.status = "running"
            subagent.phase = "thinking"
            subagent.current_tool = ""
            model = str(payload.get("model") or "")
            model_call = str(payload.get("model_call") or "")
            subagent.add_line("model call " + " ".join(part for part in [model_call, model] if part))
            subagent.last_event = subagent.activity_lines[-1]
            self._upsert_global_subagent(subagent)
            return
        if event_type in {"subagent_assistant_message", "agent_assistant_message"}:
            subagent.status = str(payload.get("status") or subagent.status or "running")
            if subagent.status == "running":
                subagent.phase = "waiting_result"
            subagent.add_message(MessageRole.ASSISTANT, str(payload.get("content") or ""))
            subagent.last_event = excerpt(str(payload.get("content") or ""), 120)
            self._upsert_global_subagent(subagent)
            return
        if event_type in {"subagent_tool_requested", "agent_tool_requested"}:
            step = self._subagent_step_from_payload(run.run_id, payload)
            subagent.upsert_tool(step)
            subagent.tool_count = max(subagent.tool_count, len(subagent.tool_steps))
            subagent.current_tool = step.name
            subagent.phase = "waiting_result" if str(payload.get("decision") or "") == "ask" else "running"
            subagent.add_line(f"tool requested {tool_label(step.name)}")
            if str(payload.get("decision") or "") == "ask":
                subagent.status = "waiting_permission"
                subagent.waiting_for = step.name
            subagent.last_event = subagent.activity_lines[-1]
            self._upsert_global_subagent(subagent)
            return
        if event_type in {"subagent_tool_started", "agent_tool_started"}:
            tool_call_id = str(payload.get("tool_call_id") or "")
            step = subagent.tool_steps.get(tool_call_id) or subagent.upsert_tool(self._subagent_step_from_payload(run.run_id, payload))
            step.mark_running()
            subagent.tool_count = max(subagent.tool_count, len(subagent.tool_steps))
            subagent.status = "running"
            subagent.phase = "running"
            subagent.current_tool = step.name
            subagent.waiting_for = ""
            subagent.last_event = f"tool running {tool_label(step.name)}"
            self._upsert_global_subagent(subagent)
            return
        if event_type in {"subagent_tool_finished", "agent_tool_finished"}:
            tool_call_id = str(payload.get("tool_call_id") or "")
            step = subagent.tool_steps.get(tool_call_id) or subagent.upsert_tool(self._subagent_step_from_payload(run.run_id, payload))
            status = str(payload.get("status") or "ok")
            step.mark_finished(status, str(payload.get("result") or ""))
            step.metadata.update(dict(payload.get("metadata") or {}))
            subagent.tool_count = max(subagent.tool_count, len(subagent.tool_steps))
            subagent.current_tool = ""
            if payload.get("checkpoint_id"):
                step.undo_id = str(payload.get("checkpoint_id"))
            subagent.add_line(f"tool finished {tool_label(step.name)} {status}")
            subagent.status = "running"
            subagent.phase = "waiting_result"
            subagent.waiting_for = ""
            subagent.last_event = subagent.activity_lines[-1]
            self._upsert_global_subagent(subagent)

    def _subagent_step_from_payload(self, run_id: str, payload: dict[str, Any]) -> ToolStepViewModel:
        step = ToolStepViewModel(
            run_id=run_id,
            tool_call_id=str(payload.get("tool_call_id") or ""),
            name=str(payload.get("name") or "unknown_tool"),
            arguments=dict(payload.get("arguments") or {}),
            permission_decision=str(payload.get("decision") or payload.get("permission_decision") or "unknown"),
            metadata=dict(payload.get("metadata") or {}),
        )
        return step

    async def _load_subagent_transcript(self, subagent: SubagentRunViewModel) -> None:
        if subagent.transcript_loaded or subagent.messages or subagent.tool_steps:
            subagent.transcript_loaded = True
            return
        safe_id = "".join(char if char.isalnum() or char in {"-", "_", "."} else "-" for char in subagent.sub_run_id.strip()).strip(".-")
        if not safe_id:
            subagent.transcript_missing = True
            subagent.transcript_loaded = True
            return
        transcript_path = self.store.agents_dir / safe_id / "transcript.jsonl"
        try:
            lines = transcript_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            subagent.transcript_missing = True
            subagent.transcript_loaded = True
            subagent.add_line("legacy transcript not found")
            return
        for line in lines:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") != "message":
                continue
            payload = dict(event.get("payload") or {})
            role = str(payload.get("role") or "system")
            content = str(payload.get("content") or "")
            if role == "tool":
                tool_call_id = str(payload.get("tool_call_id") or payload.get("id") or f"legacy-{len(subagent.tool_steps) + 1}")
                metadata = dict(payload.get("metadata") or {})
                step = ToolStepViewModel(
                    run_id=subagent.run_id,
                    tool_call_id=tool_call_id,
                    name=str(payload.get("name") or metadata.get("tool_name") or "tool"),
                    arguments={},
                    status=ToolStepStatus.OK,
                    result=content,
                    result_excerpt=excerpt(content),
                    metadata=metadata,
                )
                subagent.upsert_tool(step)
            elif role in {"assistant", "user", "system"}:
                subagent.add_message(MessageRole(role), content)
        subagent.transcript_loaded = True

    def _set_tasks(self, tasks: list[TaskItemViewModel]) -> None:
        self._tasks = {}
        self._task_order = []
        self.tui_state.tasks.clear()
        self.tui_state.task_order.clear()
        for task in tasks:
            self._upsert_global_task(task)
        self._refresh_task_dock()

    def _upsert_global_task(self, task: TaskItemViewModel) -> None:
        if not task.id:
            return
        if task.id not in self._tasks:
            self._task_order.append(task.id)
        if task.id not in self.tui_state.tasks:
            self.tui_state.task_order.append(task.id)
        self._tasks[task.id] = task
        self.tui_state.tasks[task.id] = task
        self._refresh_task_dock()

    def _ordered_tasks(self) -> list[TaskItemViewModel]:
        ordered = [self._tasks[task_id] for task_id in self._task_order if task_id in self._tasks]
        extras = [task for task_id, task in self._tasks.items() if task_id not in self._task_order]
        return [*ordered, *extras]

    def _refresh_task_dock(self) -> None:
        try:
            dock = self.query_one(TaskDock)
        except NoMatches:
            return
        dock.update_tasks(self._ordered_tasks(), collapsed=self._task_dock_collapsed)

    def _upsert_global_subagent(self, subagent: SubagentRunViewModel) -> None:
        if not subagent.sub_run_id:
            return
        existing = self._subagents.get(subagent.sub_run_id)
        if existing is None:
            self._subagent_order.append(subagent.sub_run_id)
            self._subagents[subagent.sub_run_id] = subagent
            if subagent.sub_run_id not in self.tui_state.subagents:
                self.tui_state.subagent_order.append(subagent.sub_run_id)
            self.tui_state.subagents[subagent.sub_run_id] = subagent
        else:
            existing.agent = subagent.agent or existing.agent
            existing.task_id = subagent.task_id or existing.task_id
            existing.task = subagent.task or existing.task
            existing.focus = subagent.focus or existing.focus
            existing.dispatch_id = subagent.dispatch_id or existing.dispatch_id
            existing.status = subagent.status or existing.status
            existing.summary = subagent.summary or existing.summary
            existing.mode = subagent.mode or existing.mode
            existing.transcript_ref = subagent.transcript_ref or existing.transcript_ref
            existing.handoff_ref = subagent.handoff_ref or existing.handoff_ref
            existing.last_event = subagent.last_event or existing.last_event
            existing.waiting_for = subagent.waiting_for
            existing.previous_sub_run_id = subagent.previous_sub_run_id or existing.previous_sub_run_id
            existing.parent_run_id = subagent.parent_run_id or existing.parent_run_id
            existing.tools = subagent.tools or existing.tools
            existing.messages = subagent.messages or existing.messages
            existing.tool_steps = subagent.tool_steps or existing.tool_steps
            existing.tool_order = subagent.tool_order or existing.tool_order
            existing.activity_lines = subagent.activity_lines or existing.activity_lines
            existing.collapsed = subagent.collapsed
            existing.user_toggled = subagent.user_toggled
            self.tui_state.subagents[subagent.sub_run_id] = existing
        self._refresh_subagent_dock()
        self._sync_subagent_detail_order()
        self._refresh_subagent_detail_view(subagent.sub_run_id)

    def _ordered_subagents(self) -> list[SubagentRunViewModel]:
        ordered = [self._subagents[sub_run_id] for sub_run_id in self._subagent_order if sub_run_id in self._subagents]
        extras = [subagent for sub_run_id, subagent in self._subagents.items() if sub_run_id not in self._subagent_order]
        return [*ordered, *extras]

    def _refresh_subagent_dock(self) -> None:
        try:
            dock = self.query_one(SubagentDock)
        except NoMatches:
            return
        dock.update_subagents(self._ordered_subagents(), collapsed=self._subagent_dock_collapsed)

    def _refresh_workspace_dock(self) -> None:
        try:
            workspace = self.query_one("#workspace-dock", WorkspaceDock)
        except NoMatches:
            return
        workspace.display = not self._workspace_dock_hidden
        self._refresh_task_dock()
        self._refresh_subagent_dock()

    async def _open_subagent_detail(self, agent_id: str | None = None) -> None:
        self._sync_subagent_detail_order()
        if not self._subagent_detail_order:
            await self._add_system("No subagents yet.")
            return
        target = agent_id or self._selected_subagent_id or self._subagent_detail_order[0]
        if target not in self._subagents:
            restored = self._restore_subagent_view_from_store(target)
            if restored is not None:
                self._upsert_global_subagent(restored)
                self._sync_subagent_detail_order()
        if target not in self._subagents:
            await self._add_system(f"subagent not found: {target}")
            return
        self._selected_subagent_id = target
        self.tui_state.selected_subagent_id = target
        self._view_mode = "subagent_detail"
        self.tui_state.view_mode = "subagent_detail"
        transcript = self.query_one("#transcript", TranscriptView)
        detail = self.query_one(SubagentDetailView)
        transcript.display = False
        index = self._subagent_detail_order.index(target) if target in self._subagent_detail_order else 0
        await detail.show_subagent(self._subagents[target], index=index, total=len(self._subagent_detail_order))
        self._refresh_status()

    def _close_subagent_detail(self) -> None:
        self._view_mode = "parent"
        self.tui_state.view_mode = "parent"
        try:
            detail = self.query_one(SubagentDetailView)
            detail.hide_detail()
            self.query_one("#transcript", TranscriptView).display = True
        except NoMatches:
            return
        self._refresh_status()

    def _open_diff_review(self, review: dict[str, Any], title: str) -> None:
        self._view_mode = "diff_review"
        self.tui_state.view_mode = "diff_review"
        transcript = self.query_one("#transcript", TranscriptView)
        transcript.display = False
        try:
            self.query_one(SubagentDetailView).hide_detail()
            detail = self.query_one(DiffReviewView)
            detail.show_review(review, title)
        except NoMatches:
            return
        self._refresh_status()

    def _close_diff_review(self) -> None:
        self._view_mode = "parent"
        self.tui_state.view_mode = "parent"
        try:
            self.query_one(DiffReviewView).hide_review()
            self.query_one("#transcript", TranscriptView).display = True
        except NoMatches:
            return
        self._refresh_status()

    def _latest_diff_review(self) -> tuple[dict[str, Any], str] | None:
        transcript = self.query_one("#transcript", TranscriptView)
        for run in reversed(list(transcript.runs.values())):
            if run.sandbox_review is not None:
                review = run.sandbox_review.diff_review
                if review or run.sandbox_review.diff:
                    return review or {"path": "sandbox", "diff": run.sandbox_review.diff}, "Sandbox diff"
            for tool_call_id in reversed(run.tool_order):
                step = run.tool_steps.get(tool_call_id)
                if step is not None and step.diff_preview:
                    return step.diff_preview, f"{tool_label(step.name)} diff"
        return None

    async def _cycle_subagent_detail(self, delta: int) -> None:
        self._sync_subagent_detail_order()
        if not self._subagent_detail_order:
            self._close_subagent_detail()
            return
        current = self._selected_subagent_id
        try:
            index = self._subagent_detail_order.index(current)
        except ValueError:
            index = 0
        next_id = self._subagent_detail_order[(index + delta) % len(self._subagent_detail_order)]
        await self._open_subagent_detail(next_id)

    def _sync_subagent_detail_order(self) -> None:
        ordered = [sub_run_id for sub_run_id in self._subagent_order if sub_run_id in self._subagents]
        extras = [sub_run_id for sub_run_id in self._subagents if sub_run_id not in ordered]
        self._subagent_detail_order = [*ordered, *extras]
        self.tui_state.subagent_detail_order = list(self._subagent_detail_order)

    def _restore_subagent_view_from_store(self, agent_id: str) -> SubagentRunViewModel | None:
        record = self.store.get_agent(agent_id)
        if record is None:
            return None
        return SubagentRunViewModel.from_payload(record.to_dict())

    def _refresh_subagent_detail_view(self, sub_run_id: str = "") -> None:
        if self._view_mode != "subagent_detail":
            return
        target = sub_run_id or self._selected_subagent_id
        if not target or target != self._selected_subagent_id:
            return
        try:
            detail = self.query_one(SubagentDetailView)
        except NoMatches:
            return
        detail.subagent = self._subagents.get(target) or detail.subagent
        self._sync_subagent_detail_order()
        if target in self._subagent_detail_order:
            detail.index = self._subagent_detail_order.index(target)
            detail.total = len(self._subagent_detail_order)
        detail.refresh_from_model()

    def _refresh_decision_bar(self) -> None:
        try:
            bar = self.query_one(DecisionBar)
        except NoMatches:
            return
        bar.update_approval(self.pending_approval)

    def _upsert_run_plan(self, run: RunViewModel, plan: PlanReviewViewModel) -> None:
        for index, existing in enumerate(run.plans):
            if existing.plan_id == plan.plan_id:
                run.plans[index] = plan
                return
        run.plans.append(plan)

    def _upsert_run_question(self, run: RunViewModel, question: PlanQuestionViewModel) -> None:
        for index, existing in enumerate(run.plan_questions):
            if existing.question == question.question and existing.run_id == question.run_id:
                run.plan_questions[index] = question
                return
        run.plan_questions.append(question)

    def _ensure_sandbox_apply_prompt(self, run: RunViewModel) -> None:
        review = run.sandbox_review
        if review is None:
            return
        self.pending_sandbox_review = review
        self.tui_state.pending_sandbox_review = review
        tool_call_id = f"sandbox-{review.sandbox_id}"
        existing = run.tool_steps.get(tool_call_id)
        if existing and existing.approval and not existing.approval.resolved:
            self.pending_approval = existing.approval
            self.tui_state.pending_approval = existing.approval
            return
        approval = ApprovalViewModel(
            run_id=run.run_id,
            tool_call_id=tool_call_id,
            tool_name="sandbox_apply",
            arguments={"changed_files": review.changed_files},
            risk=f"apply sandbox diff: {len(review.changed_files)} files",
            decision="ask",
            metadata={},
        )
        step = existing or ToolStepViewModel(
            run_id=run.run_id,
            tool_call_id=tool_call_id,
            name="sandbox_apply",
            arguments={"changed_files": review.changed_files},
            diff_preview=review.diff_review or {"path": "sandbox", "diff": review.diff, "error": None},
            permission_decision="ask",
        )
        step.diff_preview = review.diff_review or {"path": "sandbox", "diff": review.diff, "error": None}
        step.mark_awaiting_approval(approval)
        run.upsert_tool(step)
        self.pending_approval = approval
        self.tui_state.pending_approval = approval
        self._refresh_decision_bar()

    async def _approve_tool(self, tool_call: ToolCall, decision: PermissionDecision) -> ApprovalDecision:
        while self.pending_approval is not None and self.pending_approval.tool_call_id != tool_call.id:
            await asyncio.sleep(0.05)
        if self.pending_approval is None:
            arguments = dict(tool_call.arguments)
            subagent_source = dict(arguments.pop("_agentlab_subagent", {}) or {})
            approval = ApprovalViewModel(
                run_id="unknown",
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                arguments=arguments,
                risk=self._risk_text(tool_call.name, arguments),
                decision=decision.value,
                metadata={"subagent": subagent_source} if subagent_source else {},
            )
            self.pending_approval = approval
            self.tui_state.pending_approval = approval
            self._bubble_pending_subagent_approval(approval)
            self._refresh_decision_bar()
        if self.pending_approval.resolved and self.pending_approval.approved is not None:
            return ApprovalDecision(approved=bool(self.pending_approval.approved), remember="none")
        future: asyncio.Future[ApprovalDecision] = asyncio.get_running_loop().create_future()
        self.pending_approval.future = future
        self.tui_state.pending_approval = self.pending_approval
        self._refresh_decision_bar()
        return await future

    def _bubble_pending_subagent_approval(self, approval: ApprovalViewModel) -> None:
        subagent_source = dict(approval.metadata.get("subagent") or {})
        sub_run_id = str(subagent_source.get("sub_run_id") or subagent_source.get("subRunId") or subagent_source.get("agent_id") or subagent_source.get("agentId") or "")
        if not sub_run_id:
            return
        try:
            transcript = self.query_one("#transcript", TranscriptView)
        except NoMatches:
            return
        run = None
        for candidate in transcript.runs.values():
            if sub_run_id in candidate.subagent_runs:
                run = candidate
                break
        if run is None:
            parent_run_id = str(subagent_source.get("parent_run_id") or subagent_source.get("run_id") or approval.run_id or "")
            run = transcript.runs.get(parent_run_id) if parent_run_id else None
        if run is not None:
            self._bubble_subagent_approval(run, approval)

    async def _review_sandbox(self, payload: dict[str, Any]) -> SandboxReviewDecision:
        review = self.pending_sandbox_review
        if review is None or review.sandbox_id != str(payload.get("sandbox_id") or ""):
            review = SandboxReviewViewModel(
                run_id=str(payload.get("run_id") or ""),
                sandbox_id=str(payload.get("sandbox_id") or ""),
                sandbox_path=str(payload.get("sandbox_path") or ""),
                diff=str(payload.get("diff") or ""),
                changed_files=[str(item) for item in payload.get("changed_files", [])],
                diff_review=dict(payload.get("diff_review") or {}),
            )
            self.pending_sandbox_review = review
            self.tui_state.pending_sandbox_review = review
        if review.resolved and review.approved is not None:
            return SandboxReviewDecision(approved=bool(review.approved))
        future: asyncio.Future[SandboxReviewDecision] = asyncio.get_running_loop().create_future()
        review.future = future
        return await future

    async def _resolve_pending_approval(self, decision: bool | ApprovalAction, feedback: str = "") -> None:
        approval = self.pending_approval
        if approval is None:
            return
        self.query_one("#prompt", Input).placeholder = self._prompt_placeholder
        self._approval_guidance_mode = False
        if isinstance(decision, bool):
            action = ApprovalAction.APPROVE if decision else ApprovalAction.DENY
        else:
            action = decision
        approved = action == ApprovalAction.APPROVE
        if approval.tool_name == "sandbox_apply":
            if action == ApprovalAction.GUIDANCE:
                await self._add_system("Sandbox apply needs approve or reject; guidance is not available for final apply.")
                return
            sandbox = self.pending_sandbox_review
            if sandbox is not None:
                sandbox.resolved = True
                sandbox.approved = approved
                if sandbox.future is not None and not sandbox.future.done():
                    sandbox.future.set_result(SandboxReviewDecision(approved=approved))
            self.pending_sandbox_review = None
            self.tui_state.pending_sandbox_review = None
            approval.resolved = True
            approval.approved = approved
            self.pending_approval = None
            self.tui_state.pending_approval = None
            self._refresh_decision_bar()
            transcript = self.query_one("#transcript", TranscriptView)
            run = transcript.runs.get(approval.run_id)
            if run and approval.tool_call_id in run.tool_steps:
                step = run.tool_steps[approval.tool_call_id]
                step.status = ToolStepStatus.OK if approved else ToolStepStatus.DENIED
                step.result_excerpt = "Sandbox apply approved" if approved else "Sandbox apply denied"
                transcript.refresh_run(approval.run_id)
            self._refresh_status()
            return
        approval.resolved = True
        approval.approved = approved
        approval.feedback = feedback
        if approval.future is not None and not approval.future.done():
            if action == ApprovalAction.GUIDANCE:
                approval.future.set_result(ApprovalDecision.guidance(feedback))
            else:
                approval.future.set_result(ApprovalDecision.approve() if approved else ApprovalDecision.deny())
        self.pending_approval = None
        self.tui_state.pending_approval = None
        self._refresh_decision_bar()
        self._resolve_subagent_approval_state(approval, approved=approved)
        transcript = self.query_one("#transcript", TranscriptView)
        run = transcript.runs.get(approval.run_id)
        if run and approval.tool_call_id in run.tool_steps:
            step = run.tool_steps[approval.tool_call_id]
            if action == ApprovalAction.GUIDANCE:
                step.status = ToolStepStatus.DENIED
                step.result_excerpt = f"User guidance: {feedback}"
            elif not approved:
                step.status = ToolStepStatus.DENIED
                step.result_excerpt = f"User denied tool: {approval.tool_name}"
            transcript.refresh_run(approval.run_id)
        self._refresh_status()

    def _resolve_subagent_approval_state(self, approval: ApprovalViewModel, *, approved: bool) -> None:
        subagent_source = dict(approval.metadata.get("subagent") or {})
        sub_run_id = str(
            subagent_source.get("sub_run_id")
            or subagent_source.get("subRunId")
            or subagent_source.get("agent_id")
            or subagent_source.get("agentId")
            or ""
        )
        if not sub_run_id:
            return
        subagent = self._subagents.get(sub_run_id)
        if subagent is None:
            return
        subagent.current_tool = ""
        subagent.waiting_for = ""
        subagent.phase = "running" if approved else "blocked"
        subagent.status = "running" if approved else "blocked"
        subagent.last_event = "approval granted" if approved else f"approval denied for {approval.tool_name}"
        self._upsert_global_subagent(subagent)

    async def _request_plan_user_input(self, payload: dict) -> dict:
        run_id = str(payload.get("run_id") or "unknown")
        question_text = str(payload.get("question") or "")
        question = self.pending_plan_question
        if question is None or question.run_id != run_id or question.question != question_text:
            question = PlanQuestionViewModel(
                run_id=run_id,
                question=question_text,
                options=[str(item) for item in payload.get("options", [])],
                allow_free_text=bool(payload.get("allow_free_text", True)),
            )
            transcript = self.query_one("#transcript", TranscriptView)
            run = transcript.get_or_create_run(run_id)
            self._upsert_run_question(run, question)
            transcript.refresh_run(run_id)
        self.pending_plan_question = question
        self.tui_state.pending_plan_question = question
        future: asyncio.Future[dict] = asyncio.get_running_loop().create_future()
        question.future = future
        return await future

    async def _resolve_plan_question(self, answer: str, *, selected: str = "") -> None:
        question = self.pending_plan_question
        if question is None:
            return
        question.resolved = True
        question.answer = answer
        question.selected = selected
        if question.future is not None and not question.future.done():
            question.future.set_result({"answer": answer, "selected": selected})
        self.pending_plan_question = None
        self.tui_state.pending_plan_question = None
        transcript = self.query_one("#transcript", TranscriptView)
        run = transcript.runs.get(question.run_id)
        if run:
            self._upsert_run_question(run, question)
            run.add_message(MessageRole.USER, answer)
            transcript.refresh_run(question.run_id)
        self._refresh_status()

    async def _review_plan(self, payload: dict) -> PlanReviewResult:
        plan = PlanReviewViewModel.from_payload(payload)
        self.pending_plan_review = plan
        self.tui_state.pending_plan_review = plan
        future: asyncio.Future[PlanReviewResult] = asyncio.get_running_loop().create_future()
        plan.future = future
        transcript = self.query_one("#transcript", TranscriptView)
        run = transcript.get_or_create_run(plan.run_id or "unknown")
        self._upsert_run_plan(run, plan)
        transcript.refresh_run(run.run_id)
        return await future

    async def _resolve_plan_review(self, decision: PlanDecision, feedback: str = "") -> None:
        plan = self.pending_plan_review
        if plan is None:
            return
        plan.decision = decision.value
        plan.feedback = feedback
        if decision == PlanDecision.CONTINUE_PLANNING:
            plan.status = PlanCardStatus.FEEDBACK
        elif decision == PlanDecision.CANCEL:
            plan.status = PlanCardStatus.CANCELLED
        else:
            plan.status = PlanCardStatus.APPROVED
            next_mode = {
                PlanDecision.APPROVE_DEFAULT: PermissionMode.DEFAULT,
                PlanDecision.APPROVE_ASK: PermissionMode.DEFAULT,
                PlanDecision.APPROVE_ACCEPT_EDITS: PermissionMode.ACCEPT_EDITS,
                PlanDecision.APPROVE_AUTO: PermissionMode.AUTO,
            }[decision]
            self.permission_mode = next_mode
            if self.agent:
                self.agent.set_permission_mode(next_mode)
        result = PlanReviewResult(
            decision=decision,
            feedback=feedback,
            next_permission_mode=self.permission_mode.value,
        )
        if plan.future is not None and not plan.future.done():
            plan.future.set_result(result)
        self.pending_plan_review = None
        self.tui_state.pending_plan_review = None
        transcript = self.query_one("#transcript", TranscriptView)
        run = transcript.runs.get(plan.run_id)
        if run:
            self._upsert_run_plan(run, plan)
            if feedback:
                run.add_message(MessageRole.USER, feedback)
            transcript.refresh_run(plan.run_id)
        self._refresh_status()

    def _step_from_payload(self, payload: dict[str, Any]) -> ToolStepViewModel:
        arguments = dict(payload.get("arguments") or {})
        subagent_source = arguments.pop("_agentlab_subagent", None)
        metadata = dict(payload.get("metadata") or {})
        if subagent_source and "subagent" not in metadata:
            metadata["subagent"] = dict(subagent_source)
        step = ToolStepViewModel(
            run_id=str(payload.get("run_id", "")),
            tool_call_id=str(payload.get("tool_call_id", "")),
            name=str(payload.get("name", "unknown_tool")),
            arguments=arguments,
            diff_preview=payload.get("diff_preview"),
            permission_decision=str(payload.get("decision", payload.get("permission_decision", "unknown"))),
            metadata=metadata,
        )
        return step

    async def _run_shell_shortcut(self, command: str) -> None:
        if not command:
            return
        from agentlab.core.models import RunState, RunStatus as CoreRunStatus

        agent = self._ensure_agent()
        run_id = f"local-{uuid4().hex}"
        transcript = self.query_one("#transcript", TranscriptView)
        run = await transcript.add_run(run_id, f"!{command}")
        run_state = RunState(run_id=run_id, user_text=f"!{command}", status=CoreRunStatus.STARTED)
        sandbox = GitWorktreeSandbox(
            cwd=self.cwd,
            session=self.store,
            run_id=run_id,
            worktree_base=agent.run_config.sandbox_worktree_base,
        )
        previous_sandbox = agent.executor.sandbox
        previous_active = agent._active_sandbox
        agent.executor.sandbox = sandbox
        agent._active_sandbox = sandbox
        tool_call = ToolCall(
            f"shell-{uuid4().hex[:8]}",
            "run_shell",
            {
                "command": command,
                "purpose": "User requested shell shortcut",
                "expected_effect": "Run the command exactly as typed by the user",
            },
        )
        try:
            step, decision, outcome = agent.executor.plan(run_id, tool_call)
            payload = {
                "run_id": run_id,
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "arguments": tool_call.arguments,
                "decision": decision.value,
                "metadata": step.metadata,
            }
            await self._handle_agent_event("tool_requested", payload)
            if decision == PermissionDecision.ASK:
                await self._handle_agent_event("permission_requested", payload)
                approval = await self._approve_tool(tool_call, decision)
                if isinstance(approval, bool):
                    approval = ApprovalDecision.approve() if approval else ApprovalDecision.deny()
                agent.executor.remember_approval(tool_call, approval)
                if approval.action == ApprovalAction.GUIDANCE:
                    result = ToolResult(
                        ToolStatus.DENIED,
                        f"User provided guidance instead of approving run_shell: {approval.feedback}",
                        {"error_type": "needs_user_guidance", "status": "needs_user_guidance", "feedback": approval.feedback, "original_command": command, **outcome.metadata_dict()},
                    )
                    step.status = ToolStatus.DENIED.value
                elif not approval.approved:
                    result = ToolResult(ToolStatus.DENIED, "User denied tool: run_shell", {"error_type": "user_denied", **outcome.metadata_dict()})
                    step.status = ToolStatus.DENIED.value
                else:
                    decision = PermissionDecision.ALLOW
                    step.permission_decision = decision.value
                    result = (await agent.executor.execute_many([PlannedToolCall(step=step, tool_call=tool_call, decision=decision, outcome=outcome)]))[0][1]
            elif decision == PermissionDecision.DENY:
                result = ToolResult(ToolStatus.DENIED, f"Permission denied for tool: run_shell\n\n{outcome.agent_instruction}", {"error_type": outcome.action.value, **outcome.metadata_dict()})
                step.status = ToolStatus.DENIED.value
            else:
                result = (await agent.executor.execute_many([PlannedToolCall(step=step, tool_call=tool_call, decision=decision, outcome=outcome)]))[0][1]
            if result.status not in {ToolStatus.DENIED, ToolStatus.CANCELLED}:
                await self._handle_agent_event("tool_started", payload)
            await self._handle_agent_event(
                "tool_finished",
                {
                    **payload,
                    "result": result.content,
                    "status": result.status.value,
                    "metadata": result.metadata,
                    "duration_ms": step.duration_ms,
                    "checkpoint_id": step.checkpoint_id,
                    "error_type": step.error_type,
                },
            )
            final_text = await agent._finalize_sandbox(run_state, "")
            if final_text:
                run.final_text = final_text
            run.finish(RunStatus.OK, final_text)
        finally:
            if sandbox.active:
                await sandbox.discard()
            agent.executor.sandbox = previous_sandbox
            agent._active_sandbox = previous_active
            transcript.refresh_run(run_id)

    def _expand_file_mentions(self, text: str) -> str:
        mentions = re.findall(r"@([A-Za-z0-9_./\\-]+)", text)
        if not mentions:
            return text
        blocks: list[str] = []
        for mention in mentions[:5]:
            try:
                path = (self.cwd / mention).resolve()
                path.relative_to(self.cwd)
            except ValueError:
                blocks.append(f"\n\n[File @{mention} skipped: outside workspace]")
                continue
            if not path.exists() or not path.is_file():
                blocks.append(f"\n\n[File @{mention} not found]")
                continue
            content = path.read_bytes()[:MAX_INLINE_FILE_BYTES].decode("utf-8", errors="replace")
            blocks.append(f"\n\n[File @{mention}]\n```text\n{content}\n```")
        return text + "".join(blocks)

    def _start_command_flow(self, flow: CommandFlow) -> None:
        self._command_flow = flow
        prompt = self.query_one("#prompt", Input)
        prompt.value = ""
        prompt.placeholder = flow.placeholder
        self.query_one("#slash-menu", SlashMenu).display = False
        self._refresh_command_flow()

    def _refresh_command_flow(self) -> None:
        self.query_one("#command-flow", CommandFlowPanel).update_flow(
            self._command_flow,
            self.query_one("#prompt", Input).value,
        )

    def _move_command_flow(self, delta: int) -> None:
        flow = self._command_flow
        if flow is None or flow.mode != "select":
            return
        filtered = flow.filtered_items(self.query_one("#prompt", Input).value)
        if not filtered:
            return
        flow.selected_index = (flow.selected_index + delta) % min(len(filtered), 8)
        self._refresh_command_flow()

    async def _submit_command_flow(self, text: str) -> None:
        flow = self._command_flow
        if flow is None:
            return
        if flow.mode == "input":
            if flow.on_submit is not None:
                await flow.on_submit(text.strip())
            return
        filtered = flow.filtered_items(text)
        if not filtered:
            await self._add_system(flow.empty_text)
            return
        selected = filtered[min(flow.selected_index, len(filtered) - 1)]
        self._end_command_flow()
        if flow.on_select is not None:
            await flow.on_select(selected)

    async def _cancel_command_flow(self) -> None:
        name = self._command_flow.name if self._command_flow else "command"
        self._end_command_flow()
        await self._add_system(f"{name} cancelled")

    def _end_command_flow(self) -> None:
        self._command_flow = None
        self.query_one("#command-flow", CommandFlowPanel).update_flow(None)
        prompt = self.query_one("#prompt", Input)
        prompt.value = ""
        prompt.placeholder = self._prompt_placeholder

    def _register_commands(self) -> None:
        async def placeholder(rest: str) -> None:
            name = rest or "feature"
            await self._add_system(f"{name}: not available yet")

        self.commands.register("help", "Show available commands", self._cmd_help)
        self.commands.register("clear", "Clear transcript", self._cmd_clear)
        self.commands.register("mode", "Set or cycle permission mode", self._cmd_mode, argument_hint="[ask|plan|auto|next]")
        self.commands.register("plan", "Enter plan mode, inspect plan artifacts, or plan one prompt", self._cmd_plan, argument_hint="[show|open|prompt]")
        self.commands.register("model", "Show or set model", self._cmd_model, argument_hint="[name]")
        self.commands.register("resume", "Resume from local session history", self._cmd_resume, argument_hint="[session_id]")
        self.commands.register("rename", "Rename current session", self._cmd_rename, argument_hint="[title]")
        self.commands.register("init", "Ask agent to create project instructions", self._cmd_init)
        self.commands.register("status", "Show runtime status", self._cmd_status)
        self.commands.register("diff", "Review the latest AgentLab diff", self._cmd_diff, argument_hint="[latest]")
        self.commands.register("tasks", "Show backend task list", self._cmd_tasks)
        self.commands.register("dock", "Toggle bottom Agents/Tasks dock", self._cmd_dock, argument_hint="tasks|agents|all|none|toggle")
        self.commands.register("parallel", "Run explicit parallel research agents", self._cmd_parallel, argument_hint="research [task_id ...] [--max N] [--focus TEXT]")
        self.commands.register("compact", "Compact transcript/context", self._cmd_compact, argument_hint="[focus]")
        self.commands.register("undo", "Undo applied sandbox transaction", self._cmd_undo, argument_hint="[latest|transaction_id]")
        self.commands.register("rewind", "Legacy rewind to checkpoint", self._cmd_rewind, argument_hint="[latest|checkpoint_id] [code|conversation|both]")
        self.commands.register("agents", "Manage subagents", self._cmd_agents)
        self.commands.register("mcp", "Inspect MCP servers", self._cmd_mcp, argument_hint="[refresh|tools] [server]")
        self.commands.register("doctor", "Run local configuration checks", self._cmd_doctor)
        self.commands.register("exit", "Exit AgentLab", self._cmd_exit)
        for name, description in {
            "memory": "Manage project memory",
            "hooks": "Inspect hooks",
            "statusline": "Configure status line",
            "theme": "Configure theme",
            "config": "Open configuration",
        }.items():
            async def handler(rest: str, feature: str = name) -> None:
                await self._add_system(f"{feature}: not available yet")

            self.commands.register(name, description, handler, implemented=False)

    async def _cmd_help(self, _: str) -> None:
        commands = self.commands.suggest("/")
        await self._add_system("Commands:\n" + "\n".join(command.display for command in commands))

    async def _cmd_clear(self, _: str) -> None:
        self.query_one("#transcript", TranscriptView).clear_transcript()

    async def _cmd_mode(self, rest: str) -> None:
        if not rest or rest == "next":
            self.action_cycle_mode()
            await self._add_system(f"mode {self.permission_mode.value}")
            return
        aliases = {mode.value.lower(): PermissionMode.normalize(mode) for mode in PermissionMode}
        mode = aliases.get(rest.lower())
        if mode is None:
            await self._add_system(f"unknown interactive mode: {rest}")
            return
        self.permission_mode = PermissionMode.normalize(mode)
        if self.agent:
            self.agent.set_permission_mode(self.permission_mode)
        self._refresh_status()
        await self._add_system(f"mode {self.permission_mode.value}")

    async def _cmd_plan(self, rest: str) -> None:
        prompt = rest.strip()
        if prompt == "show":
            await self._cmd_plan_show()
            return
        if prompt == "open":
            await self._cmd_plan_open()
            return
        self.permission_mode = PermissionMode.PLAN
        if self.agent:
            self.agent.set_permission_mode(PermissionMode.PLAN)
        self._refresh_status()
        if not prompt:
            await self._add_system("mode plan")
            return
        await self._start_agent_run(prompt)

    async def _cmd_plan_show(self) -> None:
        self.store.sync_plan_files()
        plan = self.store.latest_approved_plan() or self.store.latest_plan()
        if plan is None:
            await self._add_system("Plan: none")
            return
        lines = [
            f"Plan: {plan.plan_id}",
            f"title: {plan.title or 'Untitled plan'}",
            f"status: {plan.status.value}",
            f"source: {plan.source or 'unknown'}",
        ]
        if plan.file_path:
            lines.append(f"file: {self.store.session_dir / plan.file_path}")
        if plan.file_hash:
            lines.append(f"hash: {plan.file_hash[:16]}")
        await self._add_system("\n".join(lines))

    async def _cmd_plan_open(self) -> None:
        self.store.sync_plan_files()
        plan = self.store.latest_approved_plan() or self.store.latest_plan()
        if plan is None or not plan.file_path:
            await self._add_system("Plan file: none")
            return
        await self._add_system(f"Plan file:\n{self.store.session_dir / plan.file_path}")

    async def _cmd_model(self, rest: str) -> None:
        if not rest:
            await self._add_system(f"model {self.model}")
            return
        self.model = rest
        if self.agent:
            self.agent.set_model(rest)
        self._refresh_status()
        await self._add_system(f"model {self.model}")

    async def _cmd_resume(self, rest: str) -> None:
        if not rest:
            summaries = [summary for summary in SessionStore.list_session_summaries(self.cwd) if summary.session_id != self.store.session_id]
            if not summaries:
                await self._add_system("No previous sessions.")
                return

            async def select_session(item: CommandFlowItem) -> None:
                await self._resume_session(item.id)

            self._start_command_flow(
                CommandFlow(
                    name="resume",
                    title="Resume session",
                    mode="select",
                    items=[self._session_flow_item(summary) for summary in summaries[:30]],
                    on_select=select_session,
                    placeholder="Search sessions",
                    empty_text="No matching sessions.",
                )
            )
            return
        await self._resume_session(rest)

    async def _resume_session(self, session_id: str) -> None:
        try:
            self.store = SessionStore(self.cwd, session_id)
        except FileNotFoundError as exc:
            await self._add_system(str(exc))
            return
        self.agent = None
        self._ensure_agent()
        self.query_one("#transcript", TranscriptView).clear_transcript()
        await self._restore_session()
        self._refresh_status()

    async def _cmd_rename(self, rest: str) -> None:
        title = rest.strip()
        if title:
            await self._rename_current_session(title)
            return

        async def submit_title(value: str) -> None:
            if not value:
                await self._add_system("usage: /rename TITLE")
                return
            self._end_command_flow()
            await self._rename_current_session(value)

        self._start_command_flow(
            CommandFlow(
                name="rename",
                title="Rename current session",
                mode="input",
                items=[],
                on_submit=submit_title,
                placeholder="New session title",
                empty_text=f"Current: {self.store.title() or self.store.session_id}",
            )
        )

    async def _rename_current_session(self, title: str) -> None:
        clean = " ".join(title.split())
        if not clean:
            await self._add_system("usage: /rename TITLE")
            return
        self.store.set_title(clean)
        await self._add_system(f"session renamed: {clean}")
        self._refresh_status()

    async def _cmd_init(self, _: str) -> None:
        await self._start_agent_run("Create or update AGENTS.md with concise project instructions for future coding agents.")

    async def _cmd_status(self, _: str) -> None:
        compaction = self.store.latest_compaction()
        compaction_text = "none"
        if compaction is not None:
            compaction_text = (
                f"{compaction.strategy} before {compaction.before_tokens} tokens / "
                f"after {compaction.after_tokens} tokens / target {compaction.target_tokens or 'unknown'} / "
                f"window {compaction.model_context_window_tokens or 'unknown'} / {compaction.created_at or 'unknown time'}"
            )
        await self._add_system(
            f"cwd {self.cwd}\nmodel {self.model}\nmode {self.permission_mode.value}\nsession {self.store.session_id}\n"
            f"context {self._context_summary}\ncompaction {compaction_text}\nusage {self._last_usage}\nverification mode {self._ensure_agent().run_config.verification_mode}\nmodel calls {self._last_model_calls}\nverifications {self._last_verifications}\ntool steps {self._last_tool_steps}\nundo {self._active_transaction_id or 'none'}\nhooks pending\nmcp {self._mcp_status_text()}"
            f"\ntasks {self._task_status_text()}"
            f"\nagents {self._subagent_status_text()}"
        )

    async def _cmd_diff(self, rest: str) -> None:
        target = rest.strip().lower()
        if target not in {"", "latest"}:
            await self._add_system("Usage: /diff [latest]")
            return
        await self.action_open_diff_review()

    async def _cmd_tasks(self, _: str) -> None:
        tasks = self.store.latest_tasks()
        self._tasks = {task.id: TaskItemViewModel.from_payload(task.to_dict()) for task in tasks}
        if not tasks:
            await self._add_system("Tasks: none")
            return
        lines = ["Tasks:"]
        for task in tasks:
            label = task.active_form if task.status.value == "in_progress" and task.active_form else task.subject
            lines.append(f"- [{task.status.value}] {task.id} ({task.owner}) {label}")
            if task.depends_on:
                lines.append(f"  depends_on: {', '.join(task.depends_on)}")
            if task.execution_hint and task.execution_hint != "auto":
                lines.append(f"  hint: {task.execution_hint}")
            if task.workspace_scope:
                lines.append(f"  scope: {', '.join(task.workspace_scope[:5])}")
            if task.parallel_group:
                lines.append(f"  parallel_group: {task.parallel_group}")
            if task.acceptance_criteria:
                lines.append(f"  acceptance: {'; '.join(task.acceptance_criteria[:3])}")
            if task.verify_commands:
                lines.append(f"  verify: {' && '.join(task.verify_commands[:2])}")
            if task.evidence:
                latest = task.evidence[-1]
                lines.append(f"  evidence: {latest.type} {latest.status} {latest.summary[:160]}")
            if task.blocker_reason:
                lines.append(f"  blocked: {task.blocker_reason}")
            if task.next_action:
                lines.append(f"  next: {task.next_action}")
        await self._add_system("\n".join(lines))

    async def _cmd_dock(self, rest: str) -> None:
        target = (rest.strip() or "toggle").lower()
        if target == "tasks":
            self._task_dock_collapsed = not self._task_dock_collapsed
        elif target in {"subagents", "agents"}:
            self._subagent_dock_collapsed = not self._subagent_dock_collapsed
        elif target == "all":
            self._workspace_dock_hidden = False
            self._task_dock_collapsed = False
            self._subagent_dock_collapsed = False
        elif target == "none":
            self._workspace_dock_hidden = True
        elif target == "toggle":
            self._workspace_dock_hidden = not self._workspace_dock_hidden
        else:
            await self._add_system("usage: /dock tasks|agents|all|none|toggle")
            return
        self._refresh_workspace_dock()
        await self._add_system(
            "dock "
            + ("hidden" if self._workspace_dock_hidden else f"agents={'collapsed' if self._subagent_dock_collapsed else 'open'} tasks={'collapsed' if self._task_dock_collapsed else 'open'}")
        )

    async def _cmd_parallel(self, rest: str) -> None:
        try:
            args = shlex.split(rest)
        except ValueError as exc:
            await self._add_system(f"parallel parse failed: {exc}")
            return
        if not args or args[0] != "research":
            await self._add_system("usage: /parallel research [task_id ...] [--max N] [--focus TEXT]")
            return
        task_ids: list[str] = []
        max_agents = 3
        focus = ""
        index = 1
        while index < len(args):
            item = args[index]
            if item == "--max":
                if index + 1 >= len(args):
                    await self._add_system("usage: /parallel research [task_id ...] [--max N] [--focus TEXT]")
                    return
                try:
                    max_agents = int(args[index + 1])
                except ValueError:
                    await self._add_system(f"invalid --max value: {args[index + 1]}")
                    return
                index += 2
                continue
            if item == "--focus":
                if index + 1 >= len(args):
                    await self._add_system("usage: /parallel research [task_id ...] [--max N] [--focus TEXT]")
                    return
                focus = args[index + 1]
                index += 2
                continue
            task_ids.append(item)
            index += 1
        if max_agents < 1:
            await self._add_system("invalid --max value: must be >= 1")
            return
        prompt_lines = [
            "The user explicitly requested parallel subagent research.",
            "Start multiple Agent calls with agent=explore and background=true, then use SendMessage(wait=true) to join each result.",
            f"max_agents={max_agents}",
        ]
        if task_ids:
            prompt_lines.append("task_ids=" + ", ".join(task_ids))
        else:
            prompt_lines.append("task_ids=auto-ready")
        if focus:
            prompt_lines.append(f"focus={focus}")
        prompt_lines.append("After background subagent results complete, summarize findings and update or replan backend tasks; do not mark tasks completed without evidence.")
        await self._start_agent_run("\n".join(prompt_lines))

    async def _cmd_compact(self, rest: str) -> None:
        args = rest.strip().split(maxsplit=1)
        if args and args[0] == "list":
            await self._add_system(self._compact_list_text())
            return
        if args and args[0] == "show":
            target = args[1].strip() if len(args) > 1 else "latest"
            await self._add_system(self._compact_show_text(target))
            return
        focus = rest.strip()
        compacted = self._ensure_agent().context.compact(focus, trigger_reason="manual", phase="standalone")
        event = self.store.append_compaction({"run_id": "local", **compacted.payload})
        self._context_summary = self._format_compaction_status(event.payload)
        await self.query_one("#transcript", TranscriptView).add_compaction(
            self._format_compaction_title(event.payload),
            str(event.payload.get("summary_markdown") or event.payload.get("summary") or ""),
        )

    async def _cmd_rewind(self, rest: str) -> None:
        parts = rest.split()
        if not parts:
            checkpoints = self.store.list_checkpoints()
            if not checkpoints:
                await self._add_system("No checkpoints.")
                return

            async def select_checkpoint(item: CommandFlowItem) -> None:
                await self._rewind_checkpoint(item.id, "both")

            self._start_command_flow(
                CommandFlow(
                    name="rewind",
                    title="Rewind to checkpoint",
                    mode="select",
                    items=[self._checkpoint_flow_item(checkpoint) for checkpoint in reversed(checkpoints[-30:])],
                    on_select=select_checkpoint,
                    placeholder="Search checkpoints",
                    empty_text="No matching checkpoints.",
                )
            )
            return
        target = parts[0] if parts else "latest"
        scope = parts[1] if len(parts) > 1 else "both"
        if scope not in {"code", "conversation", "both"}:
            await self._add_system(f"unknown rewind scope: {scope}")
            return
        await self._rewind_checkpoint(target, scope)

    async def _rewind_checkpoint(self, target: str, scope: str) -> None:
        checkpoint = None
        if target == "latest":
            checkpoint = self.store.latest_checkpoint()
        else:
            checkpoint = self.store.get_checkpoint(target)
        if checkpoint is None:
            await self._add_system(f"checkpoint not found: {target}")
            return
        self.store.rewind(checkpoint.checkpoint_id, scope)
        if scope in {"conversation", "both"}:
            transcript = self.query_one("#transcript", TranscriptView)
            transcript.clear_transcript()
            await self._restore_session()
        await self._add_system(f"rewound {checkpoint.checkpoint_id} ({scope})")

    async def _cmd_undo(self, rest: str) -> None:
        target = rest.strip() or "latest"
        if target == "latest":
            transaction = self.store.latest_apply_transaction()
        else:
            transaction = self.store.get_apply_transaction(target)
        if transaction is None:
            await self._add_system(f"apply transaction not found: {target}")
            return
        try:
            record = self.store.undo_apply_transaction(transaction.transaction_id)
        except Exception as exc:
            await self._add_system(f"undo failed: {exc}")
            return
        await self._add_system(f"undone {record.transaction_id}")
        await self._handle_agent_event(
            "undo_applied",
            {"run_id": f"local-{uuid4().hex}", "transaction_id": record.transaction_id, "files": [file.path for file in record.files]},
        )

    async def _cmd_agents(self, rest: str) -> None:
        text = rest.strip()
        registry = load_subagent_registry(self.cwd)
        if not text:
            lines = ["Agents:"]
            for profile in registry.list_profiles():
                lines.append(
                    f"- {profile.name} ({profile.permission_mode.value}, {profile.source}): "
                    f"{profile.description or 'custom subagent'}"
                )
            if registry.errors:
                lines.append("Errors:")
                lines.extend(f"- {error}" for error in registry.errors)
            workers = self.store.latest_agents()
            if workers:
                lines.append("Subagent workers:")
                for worker in workers[-12:]:
                    lines.append(f"- [{worker.status.value}] {worker.agent_id} {worker.agent_name}: {worker.task[:120]}")
            await self._add_system("\n".join(lines))
            return
        if text.startswith("stop "):
            target = text.split(maxsplit=1)[1].strip()
            agent = self._ensure_agent()
            if target == "all":
                await agent.agent_supervisor.stop_all()
                await self._add_system("stopped all background subagents")
                self._restore_subagent_snapshot()
                return
            stopped = await agent.agent_supervisor.stop(target)
            await self._add_system(("stopped " if stopped else "subagent not running: ") + target)
            self._restore_subagent_snapshot()
            return
        if text.startswith("show "):
            target = text.split(maxsplit=1)[1].strip()
            record = self.store.get_agent(target)
            if record is None and target not in self._subagents:
                await self._add_system(f"subagent not found: {target}")
                return
            if record is not None and target not in self._subagents:
                self._upsert_global_subagent(SubagentRunViewModel.from_payload(record.to_dict()))
            await self._open_subagent_detail(target)
            return
        resume_agent_id = ""
        if text.startswith("resume "):
            resume_agent_id = text.split(maxsplit=1)[1].strip()
            previous = self.store.get_agent(resume_agent_id)
            if previous is None:
                await self._add_system(f"subagent not found: {resume_agent_id}")
                return
            agent_name = previous.agent_name
            task = previous.task
            focus = previous.description or "resume same subagent transcript"
        elif text.startswith("run "):
            parts = text.split(maxsplit=2)
            if len(parts) < 3:
                await self._add_system("usage: /agents run <agent> <task>")
                return
            agent_name = parts[1]
            task = parts[2]
            focus = ""
        else:
            agent_name = "explore"
            task = text or "Explore the current workspace and summarize notable files."
            focus = ""
        profile = registry.get(agent_name)
        if profile is None:
            await self._add_system(f"unknown subagent: {agent_name}")
            return
        if profile.permission_mode != PermissionMode.PLAN or profile.isolation.value != "readonly":
            await self._add_system(f"subagent {profile.name} is reserved for a later write-capable phase")
            return
        agent = self._ensure_agent()
        runner = SubagentRunner(
            self.cwd,
            profile=profile,
            provider=agent.provider,
            model=agent.model,
            parent_session=self.store,
            run_config=agent.run_config,
            permission_mode=effective_subagent_permission(self.permission_mode, profile.permission_mode),
            apply_permission_mode=self.permission_mode,
            approve=agent.approve,
            request_user_input=agent.request_user_input,
            review_plan=agent.review_plan,
            parent_run_id="local",
            run_mode=AgentWorkerMode.BACKGROUND,
            sub_run_id=resume_agent_id or None,
        )
        record = agent.agent_supervisor.start(runner, task=task, focus=focus, parent_run_id="local")
        await self._handle_agent_event(
            "agent_started",
            {
                "run_id": "local",
                "agent_name": profile.name,
                "agent_id": record.agent_id,
                "task": task,
                "focus": focus,
                "background": True,
                "status": record.status.value,
                "transcript_ref": record.transcript_ref,
                "result_ref": record.result_ref,
            },
        )
        verb = "resumed" if resume_agent_id else "started background"
        await self._add_system(f"{verb} subagent {record.agent_id} ({profile.name})")

    async def _cmd_mcp(self, rest: str) -> None:
        args = rest.split()
        if not args:
            await self._add_system(self._mcp_servers_text())
            return
        command = args[0]
        server = args[1] if len(args) > 1 else ""
        if command == "refresh":
            try:
                tools = await self.mcp_manager.refresh(server)
            except Exception as exc:
                await self._add_system(f"mcp refresh failed: {self._safe_error(exc)}")
                return
            target = server or "all"
            await self._add_system(f"mcp refreshed {target}: {len(tools)} tools\n\n{self._mcp_tools_text(tools)}")
            return
        if command == "tools":
            try:
                tools = await self.mcp_manager.list_tools(server)
            except Exception as exc:
                await self._add_system(f"mcp tools failed: {self._safe_error(exc)}")
                return
            await self._add_system(self._mcp_tools_text(tools))
            return
        await self._add_system("usage: /mcp [refresh|tools] [server]")

    def _format_compaction_status(self, payload: dict[str, object]) -> str:
        after = int(payload.get("after_tokens") or 0)
        before = int(payload.get("before_tokens") or 0)
        strategy = str(payload.get("strategy") or "local")
        if before <= 0 and after <= 0:
            return strategy
        window = int(payload.get("model_context_window_tokens") or 0)
        if window > 0:
            return f"{strategy} {before}->{after}/{window} tokens"
        return f"{strategy} {before}->{after} tokens"

    def _format_compaction_title(self, payload: dict[str, object]) -> str:
        before = int(payload.get("before_tokens") or payload.get("active_tokens_before") or 0)
        after = int(payload.get("after_tokens") or payload.get("active_tokens_after") or 0)
        strategy = str(payload.get("strategy") or "local")
        reason = str(payload.get("trigger_reason") or "manual")
        target = int(payload.get("target_tokens") or 0)
        suffix = f" target {target}" if target else ""
        return f"Context compacted ({strategy}, {reason}) {before} -> {after} tokens{suffix}"

    def _compact_list_text(self) -> str:
        rows = ["Compactions:"]
        found = False
        for event in self.store.load():
            if event.type != "compaction":
                continue
            found = True
            payload = event.payload
            rows.append(
                f"- {payload.get('compaction_id', 'unknown')} "
                f"{payload.get('strategy', 'local')} "
                f"{payload.get('before_tokens', 0)}->{payload.get('after_tokens', 0)} "
                f"{payload.get('trigger_reason', '')} {event.created_at}"
            )
        return "\n".join(rows if found else ["Compactions: none"])

    def _compact_show_text(self, target: str) -> str:
        events = [event for event in self.store.load() if event.type == "compaction"]
        if not events:
            return "Compaction not found."
        event = events[-1] if target in {"", "latest"} else next((item for item in events if item.payload.get("compaction_id") == target), None)
        if event is None:
            return f"Compaction not found: {target}"
        payload = event.payload
        summary = str(payload.get("summary_markdown") or payload.get("summary") or "")
        return self._format_compaction_title(payload) + ("\n\n" + summary if summary else "")

    async def _cmd_doctor(self, _: str) -> None:
        checks = [
            f"DEEPSEEK_API_KEY {'ok' if has_deepseek_key() else 'missing'}",
            f"cwd {self.cwd}",
            f"session dir {self.store.root}",
            "streaming enabled",
            f"mcp {self._mcp_status_text()}",
        ]
        await self._add_system("Doctor:\n" + "\n".join(checks))

    async def _cmd_exit(self, _: str) -> None:
        await self.mcp_manager.close()
        self.exit()

    def _mcp_status_text(self) -> str:
        statuses = self.mcp_manager.server_statuses()
        if not statuses:
            return "none"
        errors = sum(1 for item in statuses if item.get("error"))
        warnings = sum(1 for item in statuses if item.get("warning"))
        enabled = sum(1 for item in statuses if not item.get("disabled") and item.get("name") != "config")
        cached = sum(int(item.get("cached_tools") or 0) for item in statuses)
        suffix = f", errors={errors}" if errors else ""
        if warnings:
            suffix += f", warnings={warnings}"
        return f"servers={enabled}, cached_tools={cached}{suffix}"

    def _mcp_servers_text(self) -> str:
        statuses = self.mcp_manager.server_statuses()
        if not statuses:
            return "MCP servers: none configured"
        lines = ["MCP servers:"]
        for item in statuses:
            name = str(item.get("name") or "unknown")
            if name == "config":
                if item.get("warning"):
                    lines.append(f"- config warning: {item.get('warning')}")
                elif item.get("error"):
                    lines.append(f"- config error: {item.get('error')}")
                continue
            state = "disabled" if item.get("disabled") else "enabled"
            transport = str(item.get("transport") or "unknown")
            scope = str(item.get("scope") or "unknown")
            cached = int(item.get("cached_tools") or 0)
            always = ", alwaysLoad" if item.get("always_load") else ""
            error = str(item.get("error") or "")
            suffix = f" error={error}" if error else ""
            lines.append(f"- {name} [{state}, {transport}, {scope}{always}] cached_tools={cached}{suffix}")
        return "\n".join(lines)

    def _mcp_tools_text(self, tools: list[object]) -> str:
        if not tools:
            return "MCP tools: none"
        lines = ["MCP tools:"]
        for item in sorted(tools, key=lambda tool: (getattr(tool, "server", ""), getattr(tool, "name", ""))):
            markers = []
            if getattr(item, "read_only", False):
                markers.append("read-only")
            if getattr(item, "plan_safe", False):
                markers.append("plan-safe")
            if getattr(item, "destructive", False):
                markers.append("destructive")
            marker_text = ", ".join(markers) or "unclassified"
            lines.append(f"- {getattr(item, 'direct_name', '')} -> {getattr(item, 'server', '')}.{getattr(item, 'name', '')} [{marker_text}]")
        return "\n".join(lines)

    def _safe_error(self, exc: Exception) -> str:
        text = " ".join(str(exc).split())
        return text[:500] or exc.__class__.__name__

    async def _add_system(self, text: str) -> None:
        await self.query_one("#transcript", TranscriptView).add_system(text)

    def _risk_text(self, tool_name: str, arguments: dict[str, Any]) -> str:
        if tool_name in {"write_file", "edit_file"}:
            return f"will modify {arguments.get('path', 'unknown path')}"
        if tool_name == "apply_patch":
            return "will apply a multi-file patch"
        if tool_name == "sandbox_apply":
            return f"will apply sandbox diff for {len(arguments.get('changed_files', []))} files"
        if tool_name == "run_shell":
            metadata = arguments.get("_metadata")
            if isinstance(metadata, dict) and metadata.get("shell_policy_reason"):
                return (
                    f"shell {metadata.get('shell_risk', 'unknown')} "
                    f"via {metadata.get('shell_sandbox_backend', 'unknown')}: "
                    f"{metadata.get('shell_policy_reason')}"
                )
            command = str(arguments.get("command", ""))
            if self.permission_mode == PermissionMode.PLAN:
                return f"plan shell risk: {classify_plan_shell_command(command).value}"
            return f"shell command risk: {classify_shell_command(command).value}"
        metadata = arguments.get("_metadata")
        if isinstance(metadata, dict) and metadata.get("mcp"):
            server = metadata.get("mcp_server") or arguments.get("server") or "unknown"
            tool = metadata.get("mcp_tool") or arguments.get("tool") or tool_name
            scope = metadata.get("mcp_scope") or "unknown"
            transport = metadata.get("mcp_transport") or "unknown"
            destructive = ", destructive" if metadata.get("mcp_destructive") else ""
            return f"MCP {server}.{tool} [{scope}, {transport}{destructive}] may affect external state"
        return "tool requires approval"

    def _refresh_status(self) -> None:
        self._refresh_context_usage()
        self._refresh_decision_bar()
        if self._view_mode == "subagent_detail":
            state = "subagent detail"
        elif self._view_mode == "diff_review":
            state = "diff review"
        elif self.pending_approval:
            state = "approval"
        elif self.pending_plan_question or self.pending_plan_review:
            state = "plan input"
        else:
            state = "busy" if self.busy else "idle"
        theme = mode_theme(self.permission_mode)
        self._apply_mode_theme()
        try:
            prompt = self.query_one("#prompt", Input)
            if self._approval_guidance_mode:
                prompt.placeholder = "Tell the agent what to do instead"
            elif self.pending_approval:
                prompt.placeholder = "Approve, reject, or type guidance"
            elif self.pending_plan_question:
                prompt.placeholder = "Answer the plan question"
            elif self.pending_plan_review:
                prompt.placeholder = "Type plan feedback or choose an action"
            elif self.busy:
                prompt.placeholder = "AgentLab is working..."
            elif self._command_flow is None:
                prompt.placeholder = self._prompt_placeholder
        except NoMatches:
            pass
        self.query_one("#status", StatusBar).update_status(
            cwd=self.cwd,
            model=self.model,
            session_id=self.store.session_id,
            mode=self.permission_mode,
            run_state=state,
            git_branch=self._git_branch(),
            context=self._context_usage_text,
            cost=self._last_usage,
        )
        session_line = Text(" AgentLab ", style="bold")
        session_line.append(f"| {self.cwd.name or self.cwd} | ", style=STYLE_MUTED)
        session_line.append(f"{theme.label}", style=theme.text_style)
        session_line.append(f" · {theme.hint}", style=STYLE_MUTED)
        if self._view_mode == "subagent_detail" and self._selected_subagent_id:
            session_line.append(f" · viewing {self._selected_subagent_id}", style=STYLE_SUCCESS)
        elif self._view_mode == "diff_review":
            session_line.append(" · reviewing diff", style=STYLE_SUCCESS)
        session_line.append(" · / commands", style=STYLE_MUTED)
        self.query_one("#session-line", Static).update(session_line)

    def _apply_mode_theme(self) -> None:
        active = mode_class_name(self.permission_mode)
        for mode in PermissionMode:
            class_name = mode_class_name(mode)
            self.screen.set_class(class_name == active, class_name)

    def _task_status_text(self) -> str:
        tasks = list(self._tasks.values()) or [TaskItemViewModel.from_payload(task.to_dict()) for task in self.store.latest_tasks()]
        if not tasks:
            return "none"
        completed = sum(1 for task in tasks if task.status == TaskItemStatus.COMPLETED)
        pending = sum(1 for task in tasks if task.status == TaskItemStatus.PENDING)
        in_progress = sum(1 for task in tasks if task.status == TaskItemStatus.IN_PROGRESS)
        current = next((task for task in tasks if task.status == TaskItemStatus.IN_PROGRESS), None)
        suffix = f", current {current.active_form or current.subject}" if current else ""
        return f"{completed}/{len(tasks)} completed, pending {pending}, in_progress {in_progress}{suffix}"

    def _subagent_status_text(self) -> str:
        subagents = list(self._subagents.values()) or [SubagentRunViewModel.from_payload(record.to_dict()) for record in self.store.latest_agents()]
        if not subagents:
            return "none"
        running = sum(1 for item in subagents if item.status in {"queued", "running"})
        waiting = sum(1 for item in subagents if item.status == "waiting_permission")
        done = sum(1 for item in subagents if item.status in {"completed", "ok"})
        paused = sum(1 for item in subagents if item.status == "paused")
        failed = sum(1 for item in subagents if item.status in {"failed", "error"})
        return f"{running} running, {waiting} waiting, {done} done, {paused} paused, {failed} failed"

    def _session_flow_item(self, summary: SessionSummary) -> CommandFlowItem:
        timestamp = short_timestamp(summary.updated_at)
        detail_parts = [timestamp, summary.session_id, f"{summary.event_count} events"]
        detail = " | ".join(part for part in detail_parts if part)
        keywords = f"{summary.session_id} {summary.title} {summary.fallback_summary}"
        return CommandFlowItem(id=summary.session_id, title=summary.title, detail=detail, keywords=keywords)

    def _checkpoint_flow_item(self, checkpoint: CheckpointRecord) -> CommandFlowItem:
        detail = f"{short_timestamp(checkpoint.created_at)} | {len(checkpoint.files)} files"
        keywords = f"{checkpoint.checkpoint_id} {checkpoint.label}"
        return CommandFlowItem(id=checkpoint.checkpoint_id, title=checkpoint.label or checkpoint.checkpoint_id, detail=detail, keywords=keywords)

    def _refresh_context_usage(self) -> None:
        try:
            status = self._ensure_agent().context.window_status()
        except Exception:
            self._context_usage_text = "unknown"
            return
        self._context_usage_text = format_context_usage(status.active_tokens, status.context_window_tokens)

    def _git_branch(self) -> str:
        head = self.cwd / ".git" / "HEAD"
        try:
            content = head.read_text(encoding="utf-8").strip()
        except OSError:
            return "no-git"
        if content.startswith("ref: refs/heads/"):
            return content.rsplit("/", 1)[-1]
        return content[:7] if content else "unknown"


def compact_arguments(tool_name: str, arguments: dict[str, Any]) -> str:
    if tool_name in {"read_file", "write_file", "edit_file"}:
        return str(arguments.get("path", ""))
    if tool_name == "apply_patch":
        return "multi-file patch"
    if tool_name == "sandbox_apply":
        changed = arguments.get("changed_files", [])
        return f"{len(changed)} files"
    if tool_name == "list_dir":
        return str(arguments.get("path", "."))
    if tool_name == "search_text":
        pattern = arguments.get("pattern", "")
        path = arguments.get("path", ".")
        return f"{pattern!r} in {path}"
    if tool_name == "web_search":
        return str(arguments.get("query", ""))
    if tool_name == "web_fetch":
        return str(arguments.get("url", ""))
    if tool_name == "run_shell":
        command = str(arguments.get("command", ""))
        return command if len(command) <= 80 else command[:77] + "..."
    if not arguments:
        return ""
    return excerpt(str(arguments), 120).replace("\n", " ")


def task_line_text(task: TaskItemViewModel) -> Text:
    markers = {
        TaskItemStatus.COMPLETED: "✓",
        TaskItemStatus.IN_PROGRESS: "→",
        TaskItemStatus.PENDING: "…",
        TaskItemStatus.CANCELLED: "-",
    }
    styles = {
        TaskItemStatus.COMPLETED: STYLE_SUCCESS,
        TaskItemStatus.IN_PROGRESS: STYLE_INFO,
        TaskItemStatus.PENDING: STYLE_MUTED,
        TaskItemStatus.CANCELLED: STYLE_WARNING,
    }
    marker = markers.get(task.status, "?")
    style = styles.get(task.status, "dim")
    label = task.active_form if task.status == TaskItemStatus.IN_PROGRESS and task.active_form else task.subject
    text = Text()
    text.append(f"{marker} ", style=style)
    text.append(label or task.id or "untitled task", style=style)
    if task.owner and task.owner != "main":
        text.append(f"  {task.owner}", style=STYLE_MUTED)
    if task.blocker_reason:
        text.append(f"  {excerpt(task.blocker_reason, 80)}", style=STYLE_WARNING)
    elif task.next_action:
        text.append(f"  next {excerpt(task.next_action, 80)}", style=STYLE_MUTED)
    return text


def subagent_status_marker(subagent: SubagentRunViewModel) -> str:
    markers = {
        "queued": "○",
        "running": "○",
        "waiting_permission": "?",
        "completed": "✓",
        "ok": "✓",
        "blocked": "!",
        "failed": "×",
        "error": "×",
        "cancelled": "-",
        "paused": "‖",
        "dismissed": "-",
    }
    return markers.get(subagent.status or "", "•")


def subagent_status_style(status: str) -> str:
    styles = {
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
    }
    return styles.get(status, STYLE_MUTED)


def compact_subagent_facts(subagent: SubagentRunViewModel, *, include_status: bool = False) -> list[str]:
    facts: list[str] = []
    if include_status:
        facts.append(subagent.display_phase)
    elapsed = subagent_elapsed_text(subagent)
    if elapsed:
        facts.append(elapsed)
    facts.append(f"{subagent.tool_count} tools")
    token_text = token_usage_text(subagent.input_tokens, subagent.output_tokens)
    if token_text:
        facts.append(token_text)
    elif subagent.usage_unknown:
        facts.append("tokens unknown")
    if subagent.handoff_ref and subagent.terminal:
        facts.append("result")
    elif subagent.waiting_for_handoff:
        facts.append("result pending")
    if subagent.waiting_for:
        facts.append(f"needs {excerpt(subagent.waiting_for, 24)}")
    return facts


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
    from datetime import datetime, timezone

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


def tool_summary(name: str, arguments: dict[str, Any]) -> str:
    labels = {
        "read_file": "读取文件",
        "list_dir": "查看目录",
        "search_text": "搜索文本",
        "web_search": "网页搜索",
        "web_fetch": "读取网页",
        "write_file": "写入文件",
        "edit_file": "修改文件",
        "apply_patch": "应用补丁",
        "run_shell": "运行命令",
        "sandbox_apply": "应用沙箱变更",
    }
    if name.startswith("mcp__"):
        parts = name.split("__")
        if len(parts) >= 3:
            return f"调用 MCP 工具 {parts[1]}.{parts[2]}"
    return labels.get(name, f"调用工具 {name}")


def activity_title(title: str) -> str:
    labels = {
        "Verification": "检查结果",
        "Verification skipped": "跳过检查",
        "Sandbox started": "准备隔离执行",
        "Sandbox diff ready": "准备查看改动",
        "Sandbox apply requested": "等待应用改动确认",
        "Sandbox applied": "已应用改动",
        "Sandbox discarded": "已丢弃沙箱改动",
        "Sandbox apply failed": "应用沙箱改动失败",
        "Sandbox verification": "检查沙箱结果",
        "Undo applied": "已回滚改动",
        "Parallel subagents": "并行 Agent 处理中",
    }
    if title.startswith("Context compacted"):
        return "压缩上下文"
    if title.startswith("Compaction"):
        return "压缩上下文"
    return labels.get(title, title)


def tool_label(name: str) -> str:
    labels = {
        "read_file": "Read",
        "list_dir": "List",
        "search_text": "Search",
        "web_search": "WebSearch",
        "web_fetch": "WebFetch",
        "write_file": "Write",
        "edit_file": "Edit",
        "apply_patch": "ApplyPatch",
        "run_shell": "Shell",
        "sandbox_apply": "Apply",
    }
    return labels.get(name, name)


def status_style(status: ToolStepStatus) -> str:
    return {
        ToolStepStatus.OK: STYLE_SUCCESS,
        ToolStepStatus.ERROR: STYLE_ERROR,
        ToolStepStatus.DENIED: STYLE_WARNING,
        ToolStepStatus.CANCELLED: STYLE_WARNING,
        ToolStepStatus.AWAITING_APPROVAL: STYLE_WARNING,
        ToolStepStatus.RUNNING: STYLE_INFO,
        ToolStepStatus.REQUESTED: STYLE_MUTED,
    }[status]


def activity_status_style(status: str) -> str:
    return style_for_status(status)


def run_state_style(state: str) -> str:
    return {
        "idle": STYLE_MUTED,
        "busy": STYLE_RUNNING,
        "approval": style_for_status("approval", bold=True),
        "plan input": f"bold {STYLE_PLAN}",
        "subagent detail": f"bold {STYLE_SUCCESS}",
    }.get(state, STYLE_MUTED)


def canonical_event_name(event_type: str) -> str:
    return event_type


def has_deepseek_key() -> bool:
    return bool(os.getenv("DEEPSEEK_API_KEY"))


def format_context_usage(active_tokens: int, window_tokens: int) -> str:
    percent = round((active_tokens / max(1, window_tokens)) * 100)
    return f"{format_token_count(active_tokens)}/{format_token_count(window_tokens)} ({percent}%)"


def format_token_count(tokens: int) -> str:
    if tokens < 1000:
        return str(tokens)
    return f"{round(tokens / 1000)}k"


def short_timestamp(value: str) -> str:
    if not value:
        return ""
    text = value.replace("T", " ")
    if "." in text:
        text = text.split(".", 1)[0]
    if "+" in text:
        text = text.split("+", 1)[0]
    return text[:16]
