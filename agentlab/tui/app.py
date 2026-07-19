"""Kimi Code-inspired fullscreen Textual application."""

from __future__ import annotations

import asyncio
import os
import shlex
import subprocess
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from time import monotonic
from typing import Any

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.css.query import NoMatches
from textual.theme import Theme
from textual.widgets import TextArea

from agentlab.config import DEFAULT_MODEL
from agentlab.core.agent import AgentRunResult, ApprovalCallback, PlanReviewCallback, SandboxReviewCallback, UserInputCallback
from agentlab.core.models import (
    AgentRunConfig,
    ApprovalDecision,
    PlanDecision,
    PlanReviewResult,
    SandboxReviewDecision,
)
from agentlab.mcp import McpManager
from agentlab.permissions import PermissionMode
from agentlab.providers import LLMProvider
from agentlab.session import SessionStore
from agentlab.shell_config import ShellNetworkPolicy, ShellSandboxBackend
from agentlab.tui.clipboard import copy_to_system_clipboard
from agentlab.tui.commands import SlashCommandRegistry
from agentlab.tui.components import (
    ActivityPane,
    ComposerSlot,
    DecisionPanel,
    PromptEditor,
    QueuePane,
    TranscriptEntryWidget,
    TranscriptView,
    TwoLineFooter,
    WorkspacePane,
)
from agentlab.tui.config import TuiConfig, configured_editor, default_config_path, resolve_theme
from agentlab.tui.controllers import StreamingController, SubmissionController
from agentlab.tui.decisions import DecisionBroker, DecisionKind, DecisionRequest
from agentlab.tui.events import Region, adapt_session_event
from agentlab.tui.mentions import quote_mention, workspace_candidates
from agentlab.tui.runtime import AgentLabRuntime, LegacySessionError
from agentlab.tui.screens import DiffScreen, SubagentScreen
from agentlab.tui.state import (
    AppState,
    ComposerMode,
    FooterState,
    PromptSubmission,
    QueueItem,
    ThemeMode,
    TranscriptEntry,
    TranscriptKind,
    TranscriptState,
)


RunCompletedCallback = Callable[[AgentRunResult], Awaitable[str | None]]


DARK_THEME = Theme(
    name="agentlab-dark",
    primary="#61AFEF",
    secondary="#C678DD",
    warning="#E5C07B",
    error="#E06C75",
    success="#98C379",
    accent="#56B6C2",
    foreground="#E6E8EB",
    background="#17191D",
    surface="#202329",
    panel="#272B32",
    dark=True,
)

LIGHT_THEME = Theme(
    name="agentlab-light",
    primary="#1769AA",
    secondary="#7B3FA1",
    warning="#9A6700",
    error="#C62828",
    success="#2E7D32",
    accent="#007C91",
    foreground="#202124",
    background="#FAFAF9",
    surface="#F1F2F3",
    panel="#E7E9EC",
    dark=False,
)


class AgentLabApp(App[None]):
    """Fullscreen TUI with a data-only projection and runtime facade."""

    CSS = """
    Screen {
        layout: vertical;
        background: $background;
        color: $text;
    }

    #transcript {
        height: 1fr;
        padding: 1 3 0 3;
        scrollbar-size-vertical: 1;
        background: $background;
    }

    .transcript-entry {
        height: auto;
        min-height: 1;
        padding: 0 1 0 2;
        margin: 0 0 1 0;
        color: $text;
    }

    .entry-user {
        border-left: solid $primary;
        background: $surface;
        padding: 1 2;
    }

    .entry-assistant {
        padding: 0 2;
    }

    .entry-thinking, .entry-tool, .entry-tool_group, .entry-status, .entry-compaction {
        color: $text-muted;
        margin-bottom: 0;
    }

    .entry-plan {
        border-left: solid $secondary;
        padding-left: 2;
    }

    #live-activity {
        height: auto;
        max-height: 7;
        margin: 0 4;
        padding: 0 1 0 2;
        border-left: solid $primary;
        color: $text-muted;
        display: none;
    }

    #workspace-pane {
        height: auto;
        max-height: 12;
        margin: 0 3;
        padding: 0 2;
        border-top: solid $panel;
        color: $text-muted;
        display: none;
    }

    #queue-pane {
        height: auto;
        max-height: 6;
        margin: 0 3;
        padding: 0 2;
        border-top: solid $panel;
        display: none;
    }

    #composer-slot {
        height: auto;
        min-height: 4;
        max-height: 18;
        padding: 0 3;
        background: $background;
    }

    #completion-menu {
        height: auto;
        max-height: 9;
        margin: 0 1;
        padding: 0 1;
        border: round $panel;
        background: $surface;
        display: none;
    }

    #prompt-editor {
        height: 3;
        min-height: 3;
        max-height: 10;
        padding: 0 1;
        border: round $primary;
        background: $surface;
        color: $text;
    }

    #prompt-editor.shell-mode {
        border: round $warning;
    }

    #decision-panel {
        height: auto;
        max-height: 15;
        padding: 0 1 1 2;
        border-left: solid $warning;
        background: $surface;
        display: none;
    }

    #decision-title, #decision-body {
        height: auto;
    }

    #decision-title {
        color: $warning;
    }

    #decision-body {
        max-height: 7;
        overflow-y: auto;
        color: $text-muted;
    }

    #decision-editor {
        height: 3;
        margin-top: 1;
        border: round $panel;
    }

    #decision-actions {
        height: 3;
        margin-top: 1;
    }

    #decision-actions Button {
        width: 1fr;
        min-width: 7;
        height: 3;
        margin-right: 0;
    }

    #two-line-footer {
        height: 2;
        min-height: 2;
        padding: 0 2;
        background: $surface;
        color: $text-muted;
    }

    #footer-primary, #footer-secondary {
        height: 1;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    .screen-title, .screen-footer {
        height: 1;
        padding: 0 2;
        background: $surface;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    .screen-body {
        height: 1fr;
        padding: 1 2;
        scrollbar-size-vertical: 1;
    }

    .diff-body, .subagent-body {
        height: auto;
    }

    #diff-layout {
        padding: 0;
    }

    #diff-files-scroll {
        width: 28;
        min-width: 20;
        height: 1fr;
        border-right: solid $panel;
        scrollbar-size-vertical: 1;
    }

    #diff-patch-scroll {
        width: 1fr;
        height: 1fr;
        padding: 0 1;
        scrollbar-size-vertical: 1;
    }

    #diff-files, #diff-patch {
        height: auto;
    }
    """

    BINDINGS = [
        Binding("shift+tab", "cycle_mode", "Mode", priority=True),
        Binding("ctrl+g", "external_editor", "Editor", priority=True),
        Binding("ctrl+o", "toggle_details", "Details", priority=True),
        Binding("ctrl+s", "steer", "Steer", priority=True),
        Binding("ctrl+t", "toggle_tasks", "Tasks", priority=True),
        Binding("ctrl+minus", "undo_latest", "Undo", priority=True),
        Binding("ctrl+e", "open_diff", "Diff"),
        Binding("ctrl+x", "open_subagent", "Agent"),
        Binding("ctrl+b", "toggle_workspace", "Workspace", priority=True),
        Binding("ctrl+c", "cancel_run", "Cancel", priority=True),
        Binding("ctrl+d", "eof_or_quit", "Quit", priority=True),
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
        self.tui_config = TuiConfig.load()
        resolved_theme = resolve_theme(self.tui_config.theme)
        super().__init__()
        self.state = AppState()
        self.state.theme.configured = self.tui_config.theme
        self.state.theme.resolved = resolved_theme
        self.state.footer = FooterState(
            mode=PermissionMode.normalize(permission_mode).value,
            model=model,
            cwd=str(cwd.resolve()),
            git_branch=_git_branch(cwd.resolve()),
        )
        self.broker = DecisionBroker(self._on_decision_changed)
        self.runtime = AgentLabRuntime(
            cwd=cwd,
            model=model,
            permission_mode=permission_mode,
            resume_session=resume_session,
            debug=debug,
            provider=provider,
            mcp_manager=mcp_manager,
            shell_sandbox_backend=shell_sandbox_backend,
            shell_network_policy=shell_network_policy,
            shell_auto_allow_sandboxed=shell_auto_allow_sandboxed,
            run_config=run_config,
            approve_callback=approve_callback or self.broker.approve_tool,
            user_input_callback=user_input_callback or self.broker.request_user_input,
            plan_review_callback=plan_review_callback or self.broker.review_plan,
            sandbox_review_callback=sandbox_review_callback or self.broker.review_sandbox,
            event_sink=self._on_runtime_event,
        )
        self.startup_prompt = startup_prompt.strip()
        self.run_completed_callback = run_completed_callback
        self.streaming = StreamingController(self.state, self._refresh_regions)
        self.submissions = SubmissionController(state=self.state, runtime=self.runtime, launch=self._launch_submission)
        self.commands = SlashCommandRegistry()
        self.current_task: asyncio.Task[Any] | None = None
        self._system_index = 0
        self._interrupt_armed_at = 0.0
        self._last_copied = ""
        self._register_commands()

    @property
    def cwd(self) -> Path:
        return self.runtime.cwd

    @property
    def model(self) -> str:
        return self.runtime.model

    @property
    def permission_mode(self) -> PermissionMode:
        return self.runtime.permission_mode

    @property
    def store(self) -> SessionStore:
        return self.runtime.store

    @property
    def provider(self) -> LLMProvider | None:
        return self.runtime.provider

    @property
    def mcp_manager(self) -> McpManager:
        return self.runtime.mcp_manager

    @property
    def agent(self):
        return self.runtime.agent

    @property
    def busy(self) -> bool:
        return self.runtime.busy

    def compose(self) -> ComposeResult:
        yield TranscriptView(self.state)
        yield ActivityPane(self.state)
        yield WorkspacePane(self.state)
        yield QueuePane(self.state)
        yield ComposerSlot(self.state)
        yield TwoLineFooter(self.state)

    async def on_mount(self) -> None:
        self.register_theme(DARK_THEME)
        self.register_theme(LIGHT_THEME)
        self.theme = "agentlab-light" if self.state.theme.resolved == ThemeMode.LIGHT else "agentlab-dark"
        self.runtime.ensure_agent()
        await self._restore_session()
        self._restore_workspace()
        self._refresh_context()
        await self._refresh_regions(Region.TRANSCRIPT | Region.LIVE | Region.WORKSPACE | Region.QUEUE | Region.COMPOSER | Region.FOOTER)
        self.query_one(PromptEditor).focus()
        if self.startup_prompt:
            await self.submissions.submit(self.startup_prompt)

    async def on_unmount(self) -> None:
        await self.broker.cancel_all()
        await self.streaming.close()
        if self.current_task is not None and not self.current_task.done():
            self.runtime.request_cancel()
            self.current_task.cancel()
        await self.runtime.close()

    async def _on_runtime_event(self, event_type: str, payload: dict[str, Any]) -> None:
        if event_type == "model_context_prepared":
            self.state.footer.context_tokens = int(payload.get("estimated_input_tokens") or 0)
            self.state.footer.context_window = int(payload.get("context_window_tokens") or 0)
        if event_type == "run_started":
            self.state.footer.busy = True
        if event_type in {"run_finished", "run_failed", "run_cancelled", "run_paused"}:
            self.state.footer.busy = False
        await self.streaming.handle(event_type, payload)

    async def _restore_session(self) -> None:
        events = self.runtime.replay_events()
        if not events:
            self._add_welcome()
            return
        has_runtime = any(event.type == "runtime_event" for event in events)
        projected = []
        fallback_index = 0
        current_fallback_run = ""
        for event in events:
            if has_runtime and event.type == "message":
                continue
            if not has_runtime and event.type == "message" and event.payload.get("role") == "user":
                fallback_index += 1
                current_fallback_run = f"restored-{fallback_index}"
                event.payload.setdefault("metadata", {})["run_id"] = current_fallback_run
            elif not has_runtime and event.type == "message" and current_fallback_run:
                event.payload.setdefault("metadata", {})["run_id"] = current_fallback_run
            adapted = adapt_session_event(event, fallback_index=fallback_index)
            if adapted is not None:
                projected.append(adapted)
        await self.streaming.replay(projected)
        pending_steers = self.store.pending_steers()
        if pending_steers:
            self.state.footer.notice = f"{len(pending_steers)} pending steer message{'s' if len(pending_steers) != 1 else ''} will join the next run"
        await self._add_system(f"Restored session {self.store.session_id}")

    def _restore_workspace(self) -> None:
        for task in self.store.latest_tasks():
            payload = task.to_dict()
            task_id = task.id
            self.state.workspace.tasks[task_id] = payload
            self.state.workspace.task_order.append(task_id)
        for agent in self.store.latest_agents():
            payload = agent.to_dict()
            agent_id = agent.agent_id
            self.state.workspace.agents[agent_id] = payload
            self.state.workspace.agent_order.append(agent_id)
        self._update_active_counts()

    def _add_welcome(self) -> None:
        entry = TranscriptEntry(
            id="welcome",
            kind=TranscriptKind.STATUS,
            title="AgentLab",
            content="Coding agent ready. Type / for commands.",
        )
        entry.touch()
        self.state.transcript.upsert(entry)

    async def _refresh_regions(self, regions: Region) -> None:
        if not self.is_mounted:
            return
        if regions & Region.TRANSCRIPT:
            await self.query_one(TranscriptView).sync()
        if regions & Region.LIVE:
            self.query_one(ActivityPane).sync()
        if regions & Region.WORKSPACE:
            self.query_one(WorkspacePane).sync()
        if regions & Region.QUEUE:
            self.query_one(QueuePane).sync()
        if regions & Region.COMPOSER:
            self.query_one(ComposerSlot).sync(self.broker.current)
        if regions & Region.FOOTER:
            self.query_one(TwoLineFooter).sync()

    async def _launch_submission(self, submission: PromptSubmission) -> None:
        if self.current_task is not None and not self.current_task.done():
            self.state.queue.items.append(QueueItem(submission))
            await self._refresh_regions(Region.QUEUE)
            return
        self.current_task = asyncio.create_task(self._run_submission(submission))
        await asyncio.sleep(0)

    async def _run_submission(self, submission: PromptSubmission) -> None:
        self.state.footer.busy = True
        await self._refresh_regions(Region.FOOTER)
        try:
            if submission.shell:
                await self.runtime.run_shell(submission.model_text)
            else:
                result = await self.runtime.run_prompt(submission.display_text, submission.model_text)
                if self.run_completed_callback is not None:
                    notice = await self.run_completed_callback(result)
                    if notice:
                        await self._add_system(str(notice))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._add_system(f"Run failed: {_safe_error(exc)}")
        finally:
            self.state.footer.busy = False
            self.current_task = None
            self._refresh_context()
            await self._refresh_regions(Region.FOOTER | Region.QUEUE)
            await self.submissions.schedule_next()

    async def on_prompt_editor_submitted(self, message: PromptEditor.Submitted) -> None:
        if self.state.composer.completion_items:
            self._accept_completion()
            return
        text = message.text.strip()
        editor = self.query_one(PromptEditor)
        if not text:
            return
        editor.load_text("")
        self.state.composer.draft = ""
        self._clear_completions()
        if text.startswith("/"):
            if not await self.commands.execute(text):
                await self._add_system(f"Unknown command: {text.split()[0]}")
            return
        result = await self.submissions.submit(text)
        if result == "queued":
            self.state.footer.notice = f"Queued message {len(self.state.queue.items)}"
        await self._refresh_regions(Region.QUEUE | Region.COMPOSER | Region.FOOTER)

    async def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if not isinstance(event.text_area, PromptEditor):
            return
        text = event.text_area.text
        self.state.composer.draft = text
        if text.startswith("!"):
            self.state.composer.mode = ComposerMode.SHELL
            self.state.composer.placeholder = "Run shell command"
        elif self.state.composer.mode == ComposerMode.SHELL:
            self.state.composer.mode = ComposerMode.PROMPT
            self.state.composer.placeholder = "Ask AgentLab, type / for commands"
        self._update_completions(text)
        self.query_one(ComposerSlot).sync(self.broker.current)

    async def on_prompt_editor_shell_cancelled(self, _: PromptEditor.ShellCancelled) -> None:
        self.state.composer.mode = ComposerMode.PROMPT
        self.state.composer.placeholder = "Ask AgentLab, type / for commands"
        self.query_one(PromptEditor).remove_class("shell-mode")

    async def on_prompt_editor_recall_requested(self, _: PromptEditor.RecallRequested) -> None:
        recalled = self.submissions.recall_latest()
        if not recalled:
            return
        editor = self.query_one(PromptEditor)
        editor.load_text(recalled)
        editor.focus()
        self.state.footer.notice = "Recalled queued message"
        await self._refresh_regions(Region.QUEUE | Region.COMPOSER | Region.FOOTER)

    async def on_transcript_entry_widget_toggled(self, message: TranscriptEntryWidget.Toggled) -> None:
        entry = self.state.transcript.entries.get(message.entry_id)
        if entry is None:
            return
        entry.expanded = not entry.expanded
        entry.touch()
        await self._refresh_regions(Region.TRANSCRIPT)

    async def on_transcript_view_load_older(self, _: TranscriptView.LoadOlder) -> None:
        if self.state.transcript.load_older():
            await self._refresh_regions(Region.TRANSCRIPT)

    async def on_decision_panel_resolved(self, message: DecisionPanel.Resolved) -> None:
        request = self.broker.current
        if request is None or request.id != message.request_id:
            return
        if request.kind == DecisionKind.APPROVAL:
            if message.action == "guidance":
                result = ApprovalDecision.guidance(message.text or "Do not run this tool; continue with a safer approach.")
            elif message.action == "approve_session":
                result = ApprovalDecision.approve(remember="session")
            else:
                result = ApprovalDecision.approve() if message.action == "approve" else ApprovalDecision.deny()
        elif request.kind == DecisionKind.QUESTION:
            if message.action == "cancel":
                result = {"answer": "", "selected": "", "cancelled": True}
            else:
                answer = message.text
                options = [str(item) for item in request.payload.get("options", [])]
                selected = answer if answer in options else ""
                result = {"answer": answer, "selected": selected}
        elif request.kind == DecisionKind.PLAN_REVIEW:
            decision = PlanDecision(message.action)
            next_mode = self.permission_mode.value
            if decision != PlanDecision.CONTINUE_PLANNING and decision != PlanDecision.CANCEL:
                next_mode = {
                    PlanDecision.APPROVE_ACCEPT_EDITS: PermissionMode.ACCEPT_EDITS.value,
                    PlanDecision.APPROVE_AUTO: PermissionMode.AUTO.value,
                    PlanDecision.APPROVE_DEFAULT: PermissionMode.DEFAULT.value,
                    PlanDecision.APPROVE_ASK: PermissionMode.DEFAULT.value,
                }[decision]
                self.runtime.set_permission_mode(next_mode)
                self.state.footer.mode = next_mode
            result = PlanReviewResult(decision, feedback=message.text, next_permission_mode=next_mode)
        else:
            if message.action == "diff":
                await self._open_decision_diff(request)
                return
            result = SandboxReviewDecision(approved=message.action == "approve")
        await self.broker.resolve(request.id, result)

    async def _on_decision_changed(self, request: DecisionRequest | None) -> None:
        if not self.is_mounted:
            return
        try:
            editor = self.query_one(PromptEditor)
        except NoMatches:
            return
        if request is not None:
            if self.state.composer.mode in {ComposerMode.PROMPT, ComposerMode.SHELL}:
                self.state.composer.saved_draft = editor.text
            self.state.composer.mode = {
                DecisionKind.APPROVAL: ComposerMode.APPROVAL,
                DecisionKind.QUESTION: ComposerMode.QUESTION,
                DecisionKind.PLAN_REVIEW: ComposerMode.PLAN_REVIEW,
                DecisionKind.SANDBOX_REVIEW: ComposerMode.SANDBOX_REVIEW,
            }[request.kind]
            self.state.composer.decision_id = request.id
            self.state.composer.decision_payload = request.payload
        else:
            self.state.composer.mode = ComposerMode.PROMPT
            self.state.composer.decision_id = ""
            self.state.composer.decision_payload = {}
            editor.load_text(self.state.composer.saved_draft)
            self.state.composer.saved_draft = ""
            self.call_after_refresh(editor.focus)
        await self._refresh_regions(Region.COMPOSER | Region.FOOTER)

    async def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            await self._handle_escape()
            return
        if self.state.composer.completion_items and event.key in {"up", "down"}:
            event.stop()
            size = len(self.state.composer.completion_items)
            delta = -1 if event.key == "up" else 1
            self.state.composer.completion_index = (self.state.composer.completion_index + delta) % size
            self.query_one(ComposerSlot).sync(self.broker.current)

    async def on_mouse_up(self, _: events.MouseUp) -> None:
        text = self.screen.get_selected_text()
        if text and text != self._last_copied and copy_to_system_clipboard(text):
            self._last_copied = text
            self.state.footer.notice = f"Copied {len(text)} characters"
            await self._refresh_regions(Region.FOOTER)

    async def _handle_escape(self) -> None:
        if self.state.composer.completion_items:
            self._clear_completions()
            await self._refresh_regions(Region.COMPOSER)
            return
        if self.broker.current is not None:
            request = self.broker.current
            if request.kind == DecisionKind.APPROVAL:
                await self.broker.resolve(request.id, ApprovalDecision.deny())
            elif request.kind == DecisionKind.QUESTION:
                await self.broker.resolve(request.id, {"answer": "", "selected": "", "cancelled": True})
            elif request.kind == DecisionKind.PLAN_REVIEW:
                await self.broker.resolve(request.id, PlanReviewResult(PlanDecision.CANCEL, next_permission_mode=self.permission_mode.value))
            else:
                await self.broker.resolve(request.id, SandboxReviewDecision(False))
            return
        if self.state.composer.mode == ComposerMode.SHELL and not self.query_one(PromptEditor).text:
            self.state.composer.mode = ComposerMode.PROMPT
            await self._refresh_regions(Region.COMPOSER)
            return
        if not self.busy:
            return
        now = monotonic()
        if now - self._interrupt_armed_at > 0.6:
            self._interrupt_armed_at = now
            self.state.footer.notice = "Press Esc again to interrupt"
            await self._refresh_regions(Region.FOOTER)
            return
        await self.action_cancel_run()

    def _update_completions(self, text: str) -> None:
        items: list[dict[str, str]] = []
        kind = ""
        if text.startswith("/resume "):
            kind = "command_value"
            query = text.removeprefix("/resume ").lower()
            items = [
                {
                    "label": summary.title,
                    "detail": f"{'v2' if summary.schema_version == 2 else 'Legacy'} · {summary.session_id}",
                    "value": f"/resume {summary.session_id}",
                }
                for summary in self.runtime.list_sessions()
                if summary.session_id != self.store.session_id
                and query in f"{summary.session_id} {summary.title}".lower()
            ][:8]
        elif text.startswith("/rewind "):
            kind = "command_value"
            query = text.removeprefix("/rewind ").lower()
            items = [
                {
                    "label": checkpoint.label or checkpoint.checkpoint_id,
                    "detail": checkpoint.checkpoint_id,
                    "value": f"/rewind {checkpoint.checkpoint_id} both",
                }
                for checkpoint in reversed(self.store.list_checkpoints())
                if query in f"{checkpoint.checkpoint_id} {checkpoint.label}".lower()
            ][:8]
        elif text.startswith("/agents show "):
            kind = "command_value"
            query = text.removeprefix("/agents show ").lower()
            items = [
                {
                    "label": record.agent_id,
                    "detail": f"{record.status.value} · {record.task[:80]}",
                    "value": f"/agents show {record.agent_id}",
                }
                for record in reversed(self.store.latest_agents())
                if query in f"{record.agent_id} {record.agent_name} {record.task}".lower()
            ][:8]
        elif text.startswith("/") and " " not in text:
            kind = "slash"
            items = [
                {"label": command.label, "detail": command.description, "value": f"/{command.name} "}
                for command in self.commands.suggest(text)
            ]
        else:
            at = text.rfind("@")
            if at >= 0 and not text[at + 1 :].endswith(" "):
                kind = "mention"
                query = text[at + 1 :]
                items = [
                    {"label": quote_mention(path), "detail": "workspace file", "value": quote_mention(path)}
                    for path in workspace_candidates(self.cwd, query, limit=8)
                ]
        self.state.composer.completion_kind = kind
        self.state.composer.completion_items = items
        self.state.composer.completion_index = min(self.state.composer.completion_index, max(0, len(items) - 1))

    def _accept_completion(self) -> None:
        items = self.state.composer.completion_items
        if not items:
            return
        selected = items[self.state.composer.completion_index]
        editor = self.query_one(PromptEditor)
        if self.state.composer.completion_kind in {"slash", "command_value"}:
            value = selected["value"]
        else:
            at = editor.text.rfind("@")
            value = editor.text[:at] + selected["value"] + " "
        self._clear_completions()
        editor.load_text(value)
        editor.focus()

    def _clear_completions(self) -> None:
        self.state.composer.completion_kind = ""
        self.state.composer.completion_items = []
        self.state.composer.completion_index = 0

    async def action_cycle_mode(self) -> None:
        mode = self.runtime.cycle_permission_mode()
        self.state.footer.mode = mode.value
        self.state.footer.notice = f"Mode {mode.value}"
        await self._refresh_regions(Region.FOOTER)

    async def action_external_editor(self) -> None:
        if self.state.composer.mode not in {ComposerMode.PROMPT, ComposerMode.SHELL}:
            self.state.footer.notice = "Resolve the current decision before editing the draft"
            await self._refresh_regions(Region.FOOTER)
            return
        command = configured_editor(self.tui_config)
        editor = self.query_one(PromptEditor)
        if not command:
            self.state.footer.notice = "Set $VISUAL, $EDITOR, or /editor COMMAND"
            await self._refresh_regions(Region.FOOTER)
            return
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            self.state.footer.notice = f"Editor command error: {exc}"
            await self._refresh_regions(Region.FOOTER)
            return
        descriptor, temporary = tempfile.mkstemp(prefix="agentlab-", suffix=".md")
        os.close(descriptor)
        path = Path(temporary)
        path.write_text(editor.text, encoding="utf-8")
        try:
            with self.suspend():
                completed = subprocess.run([*argv, str(path)], cwd=self.cwd, check=False)
            if completed.returncode != 0 or not path.exists():
                self.state.footer.notice = f"Editor exited with status {completed.returncode}; draft preserved"
            else:
                editor.load_text(path.read_text(encoding="utf-8"))
                self.state.footer.notice = "Draft updated from editor"
        except OSError as exc:
            self.state.footer.notice = f"Editor failed: {_safe_error(exc)}"
        finally:
            path.unlink(missing_ok=True)
        await self._refresh_regions(Region.COMPOSER | Region.FOOTER)

    async def action_toggle_details(self) -> None:
        expanded = not self.state.transcript.all_steps_expanded
        self.state.transcript.all_steps_expanded = expanded
        for entry in self.state.transcript.entries.values():
            if entry.kind in {TranscriptKind.THINKING, TranscriptKind.TOOL, TranscriptKind.TOOL_GROUP, TranscriptKind.COMPACTION}:
                entry.expanded = expanded
                entry.touch()
        await self._refresh_regions(Region.TRANSCRIPT)

    async def action_steer(self) -> None:
        editor = self.query_one(PromptEditor)
        sent = self.submissions.steer(editor.text)
        if sent:
            editor.load_text("")
            self.state.footer.notice = f"Steered {sent} message{'s' if sent != 1 else ''}"
        else:
            self.state.footer.notice = "Nothing to steer"
        await self._refresh_regions(Region.QUEUE | Region.COMPOSER | Region.FOOTER)

    async def action_toggle_tasks(self) -> None:
        self.state.workspace.tasks_expanded = not self.state.workspace.tasks_expanded
        self.state.workspace.pane_visible = True
        await self._refresh_regions(Region.WORKSPACE)

    async def action_undo_latest(self) -> None:
        await self._cmd_undo("latest")

    async def action_open_diff(self) -> None:
        request = self.broker.current
        if request is not None and request.kind == DecisionKind.SANDBOX_REVIEW:
            await self._open_decision_diff(request)
            return
        review = self._latest_diff()
        if review is None:
            await self._add_system("Diff: none")
            return
        self.push_screen(DiffScreen(review, title="Latest AgentLab diff"))

    async def action_open_subagent(self) -> None:
        agents = self.state.workspace.agent_order
        if not agents:
            await self._add_system("Subagents: none")
            return
        await self._open_subagent(agents[-1])

    async def action_toggle_workspace(self) -> None:
        self.state.workspace.pane_visible = not self.state.workspace.pane_visible
        await self._refresh_regions(Region.WORKSPACE)

    async def action_cancel_run(self) -> None:
        if not self.busy:
            self.exit()
            return
        self.runtime.request_cancel()
        if self.current_task is not None and not self.current_task.done():
            self.current_task.cancel()
        self.state.footer.notice = "Cancelling run"
        await self._refresh_regions(Region.FOOTER)

    async def action_eof_or_quit(self) -> None:
        editor = self.query_one(PromptEditor)
        if self.busy:
            await self.action_cancel_run()
        elif not editor.text:
            self.exit()

    async def _open_decision_diff(self, request: DecisionRequest) -> None:
        review = dict(request.payload.get("diff_review") or {})
        if not review:
            review = {"diff": request.payload.get("diff", ""), "changed_files": request.payload.get("changed_files", [])}
        self.push_screen(DiffScreen(review, title="Pending sandbox diff"))

    def _latest_diff(self) -> dict[str, Any] | None:
        for entry_id in reversed(self.state.transcript.order):
            entry = self.state.transcript.entries[entry_id]
            review = entry.metadata.get("diff_preview") or entry.metadata.get("diff_review")
            if isinstance(review, dict):
                return review
        transaction = self.store.latest_apply_transaction()
        if transaction is not None:
            return {"changed_files": [item.path for item in transaction.files]}
        return None

    async def _open_subagent(self, agent_id: str) -> None:
        payload = self.state.workspace.agents.get(agent_id)
        if payload is None:
            record = self.store.get_agent(agent_id)
            payload = record.to_dict() if record is not None else None
        if payload is None:
            await self._add_system(f"Subagent not found: {agent_id}")
            return
        transcript = ""
        reference = str(payload.get("transcript_ref") or "")
        if reference:
            path = self.store.session_dir / reference
            try:
                transcript = path.read_text(encoding="utf-8")[-30_000:]
            except OSError:
                transcript = ""
        self.push_screen(SubagentScreen(payload, transcript))

    async def _add_system(self, text: str) -> None:
        self._system_index += 1
        entry = TranscriptEntry(
            id=f"system:{self._system_index}",
            kind=TranscriptKind.STATUS,
            title="AgentLab",
            content=text,
        )
        entry.touch()
        self.state.transcript.upsert(entry)
        await self._refresh_regions(Region.TRANSCRIPT)

    def _refresh_context(self) -> None:
        try:
            active, window = self.runtime.context_usage()
        except Exception:
            return
        self.state.footer.context_tokens = active
        self.state.footer.context_window = window

    def _update_active_counts(self) -> None:
        self.state.footer.active_tasks = sum(
            str(item.get("status") or "") in {"pending", "in_progress", "running", "blocked"}
            for item in self.state.workspace.tasks.values()
        )
        self.state.footer.active_agents = sum(
            str(item.get("status") or "") in {"queued", "running", "waiting_permission", "paused"}
            for item in self.state.workspace.agents.values()
        )

    def _register_commands(self) -> None:
        register = self.commands.register
        register("help", "Show available commands", self._cmd_help)
        register("clear", "Clear the mounted transcript", self._cmd_clear)
        register("mode", "Set or cycle permission mode", self._cmd_mode, argument_hint="[MODE]")
        register("plan", "Enter plan mode or plan one prompt", self._cmd_plan, argument_hint="[show|open|PROMPT]")
        register("model", "Show or set model", self._cmd_model, argument_hint="[NAME]")
        register("resume", "Resume a schema v2 session", self._cmd_resume, argument_hint="[SESSION_ID]")
        register("rename", "Rename the current session", self._cmd_rename, argument_hint="TITLE")
        register("init", "Create or update project instructions", self._cmd_init)
        register("status", "Show runtime status", self._cmd_status)
        register("diff", "Open the latest diff", self._cmd_diff, argument_hint="[latest]")
        register("tasks", "Show backend tasks", self._cmd_tasks)
        register("dock", "Toggle Tasks/Agents pane", self._cmd_dock, argument_hint="[tasks|agents|all|none]")
        register("parallel", "Run explicit parallel research", self._cmd_parallel, argument_hint="research ...")
        register("compact", "Compact or inspect context", self._cmd_compact, argument_hint="[list|show|FOCUS]")
        register("undo", "Undo an apply transaction", self._cmd_undo, argument_hint="[latest|ID]")
        register("rewind", "Rewind checkpoint", self._cmd_rewind, argument_hint="[latest|ID] [SCOPE]")
        register("agents", "Inspect or stop subagents", self._cmd_agents, argument_hint="[show|stop]")
        register("mcp", "Inspect MCP servers and tools", self._cmd_mcp, argument_hint="[refresh|tools]")
        register("doctor", "Run local configuration checks", self._cmd_doctor)
        register("theme", "Set auto, dark, or light theme", self._cmd_theme, argument_hint="[auto|dark|light]")
        register("editor", "Set external editor command", self._cmd_editor, argument_hint="[COMMAND]")
        register("config", "Show or update TUI configuration", self._cmd_config, argument_hint="[theme|editor] VALUE")
        register("exit", "Exit AgentLab", self._cmd_exit)
        for name, description in {
            "memory": "Manage project memory",
            "hooks": "Inspect hooks",
            "statusline": "Configure status line",
        }.items():
            async def placeholder(_: str, feature: str = name) -> None:
                await self._add_system(f"{feature}: not available yet")

            register(name, description, placeholder, implemented=False)

    async def _cmd_help(self, _: str) -> None:
        await self._add_system("Commands:\n" + "\n".join(f"{item.label}  {item.description}" for item in self.commands.all()))

    async def _cmd_clear(self, _: str) -> None:
        self.state.transcript = TranscriptState()
        view = self.query_one(TranscriptView)
        view.state = self.state
        for widget in view.widgets.values():
            widget.state = self.state
        await view.sync(follow=False)

    async def _cmd_mode(self, rest: str) -> None:
        if not rest or rest == "next":
            await self.action_cycle_mode()
            return
        try:
            mode = self.runtime.set_permission_mode(rest)
        except ValueError:
            await self._add_system(f"Unknown mode: {rest}")
            return
        self.state.footer.mode = mode.value
        await self._add_system(f"mode {mode.value}")

    async def _cmd_plan(self, rest: str) -> None:
        if rest == "show":
            plan = self.store.latest_plan()
            await self._add_system("Plan: none" if plan is None else f"Plan {plan.plan_id}\n{plan.title}\n{plan.status.value}\n{plan.markdown}")
            return
        if rest == "open":
            plan = self.store.latest_plan()
            await self._add_system("Plan file: none" if plan is None or not plan.file_path else str(self.store.session_dir / plan.file_path))
            return
        self.runtime.set_permission_mode(PermissionMode.PLAN)
        self.state.footer.mode = PermissionMode.PLAN.value
        if rest:
            await self.submissions.submit(rest)
        else:
            await self._add_system("mode plan")

    async def _cmd_model(self, rest: str) -> None:
        if rest:
            self.runtime.set_model(rest)
            self.state.footer.model = self.runtime.model
        await self._add_system(f"model {self.runtime.model}")

    async def _cmd_resume(self, rest: str) -> None:
        if not rest:
            lines = ["Sessions:"]
            for summary in [item for item in self.runtime.list_sessions() if item.session_id != self.store.session_id][:30]:
                marker = "Legacy" if summary.schema_version != 2 else "v2"
                lines.append(f"- [{marker}] {summary.session_id}  {summary.title}")
            await self._add_system("\n".join(lines) if len(lines) > 1 else "No previous sessions.")
            editor = self.query_one(PromptEditor)
            editor.load_text("/resume ")
            editor.focus()
            return
        await self.broker.cancel_all()
        try:
            await self.runtime.switch_session(rest)
        except (FileNotFoundError, LegacySessionError) as exc:
            await self._add_system(str(exc))
            return
        self.state = AppState(footer=FooterState(mode=self.permission_mode.value, model=self.model, cwd=str(self.cwd), git_branch=_git_branch(self.cwd)))
        self.streaming = StreamingController(self.state, self._refresh_regions)
        self.submissions = SubmissionController(state=self.state, runtime=self.runtime, launch=self._launch_submission)
        self._rebind_components()
        await self._restore_session()
        self._restore_workspace()
        self._refresh_context()
        await self._refresh_regions(Region.TRANSCRIPT | Region.WORKSPACE | Region.QUEUE | Region.COMPOSER | Region.FOOTER)

    def _rebind_components(self) -> None:
        for widget_type in (TranscriptView, ActivityPane, WorkspacePane, QueuePane, ComposerSlot, TwoLineFooter):
            widget = self.query_one(widget_type)
            widget.state = self.state
        self.query_one(ComposerSlot).query_one("#completion-menu").state = self.state

    async def _cmd_rename(self, rest: str) -> None:
        if not rest:
            editor = self.query_one(PromptEditor)
            editor.load_text("/rename ")
            editor.focus()
            self.state.footer.notice = "Enter a new session title"
            await self._refresh_regions(Region.COMPOSER | Region.FOOTER)
            return
        try:
            title = self.runtime.rename_session(rest)
        except ValueError as exc:
            await self._add_system(str(exc))
            return
        await self._add_system(f"session renamed: {title}")

    async def _cmd_init(self, _: str) -> None:
        await self.submissions.submit("Create or update AGENTS.md with concise project instructions for future coding agents.")

    async def _cmd_status(self, _: str) -> None:
        active, window = self.runtime.context_usage()
        await self._add_system(
            f"cwd {self.cwd}\nmodel {self.model}\nmode {self.permission_mode.value}\n"
            f"session {self.store.session_id}\ncontext {active:,}/{window:,}\n"
            f"queue {len(self.state.queue.items)}\ntasks {len(self.state.workspace.tasks)}\nagents {len(self.state.workspace.agents)}"
        )

    async def _cmd_diff(self, rest: str) -> None:
        if rest not in {"", "latest"}:
            await self._add_system("usage: /diff [latest]")
            return
        await self.action_open_diff()

    async def _cmd_tasks(self, _: str) -> None:
        tasks = self.store.latest_tasks()
        if not tasks:
            await self._add_system("Tasks: none")
            return
        await self._add_system("Tasks:\n" + "\n".join(f"- [{item.status.value}] {item.id} {item.subject}" for item in tasks))

    async def _cmd_dock(self, rest: str) -> None:
        target = rest or "toggle"
        if target == "tasks":
            self.state.workspace.tasks_expanded = not self.state.workspace.tasks_expanded
        elif target in {"agents", "subagents"}:
            self.state.workspace.agents_expanded = not self.state.workspace.agents_expanded
        elif target == "all":
            self.state.workspace.pane_visible = True
            self.state.workspace.tasks_expanded = True
            self.state.workspace.agents_expanded = True
        elif target == "none":
            self.state.workspace.pane_visible = False
        elif target == "toggle":
            self.state.workspace.pane_visible = not self.state.workspace.pane_visible
        else:
            await self._add_system("usage: /dock tasks|agents|all|none|toggle")
            return
        await self._refresh_regions(Region.WORKSPACE)

    async def _cmd_parallel(self, rest: str) -> None:
        if not rest.startswith("research"):
            await self._add_system("usage: /parallel research [task_id ...] [--max N] [--focus TEXT]")
            return
        prompt = "The user explicitly requested parallel subagent research. Use background Agent calls, join every result, then summarize with evidence.\n" + rest
        await self.submissions.submit(prompt)

    async def _cmd_compact(self, rest: str) -> None:
        if rest == "list":
            records = self.store.list_compactions()
            await self._add_system("Compactions:\n" + "\n".join(f"- {item.compaction_id} {item.strategy} {item.before_tokens}->{item.after_tokens}" for item in records))
            return
        if rest.startswith("show"):
            target = rest.partition(" ")[2] or "latest"
            record = self.store.latest_compaction() if target == "latest" else self.store.get_compaction(target)
            await self._add_system("Compaction: none" if record is None else record.summary_markdown or record.summary)
            return
        event = self.runtime.compact(rest)
        adapted = adapt_session_event(event)
        if adapted is not None:
            await self.streaming.replay([adapted])

    async def _cmd_undo(self, rest: str) -> None:
        try:
            record = self.runtime.undo(rest or "latest")
        except Exception as exc:
            await self._add_system(f"undo failed: {_safe_error(exc)}")
            return
        await self._add_system(f"undone {record.transaction_id}")

    async def _cmd_rewind(self, rest: str) -> None:
        if not rest:
            checkpoints = self.store.list_checkpoints()
            if not checkpoints:
                await self._add_system("No checkpoints.")
                return
            await self._add_system(
                "Checkpoints:\n"
                + "\n".join(f"- {item.checkpoint_id} {item.label}" for item in reversed(checkpoints[-30:]))
            )
            editor = self.query_one(PromptEditor)
            editor.load_text("/rewind ")
            editor.focus()
            return
        parts = rest.split()
        target = parts[0] if parts else "latest"
        scope = parts[1] if len(parts) > 1 else "both"
        try:
            checkpoint = self.runtime.rewind(target, scope)
        except Exception as exc:
            await self._add_system(f"rewind failed: {_safe_error(exc)}")
            return
        await self._add_system(f"rewound {checkpoint.checkpoint_id} ({scope})")

    async def _cmd_agents(self, rest: str) -> None:
        parts = rest.split(maxsplit=1)
        if parts and parts[0] == "show" and len(parts) > 1:
            await self._open_subagent(parts[1])
            return
        if parts and parts[0] == "stop" and len(parts) > 1:
            stopped = await self.runtime.stop_subagent(parts[1])
            await self._add_system(f"stop requested: {parts[1]}" if stopped else f"subagent not running: {parts[1]}")
            return
        if parts and parts[0] == "resume" and len(parts) > 1:
            try:
                record = await self.runtime.start_subagent("", "", resume_agent_id=parts[1])
            except ValueError as exc:
                await self._add_system(str(exc))
                return
            await self._add_system(f"resumed subagent {record.agent_id} ({record.agent_name})")
            return
        if parts and parts[0] == "run" and len(parts) > 1:
            run_parts = parts[1].split(maxsplit=1)
            if len(run_parts) != 2:
                await self._add_system("usage: /agents run <agent> <task>")
                return
            try:
                record = await self.runtime.start_subagent(run_parts[0], run_parts[1])
            except ValueError as exc:
                await self._add_system(str(exc))
                return
            await self._add_system(f"started background subagent {record.agent_id} ({record.agent_name})")
            return
        records = self.store.latest_agents()
        profiles = self.runtime.agent_profiles()
        lines = [
            "Agents:",
            *(f"- {item.name} ({item.permission_mode.value}): {item.description or 'custom subagent'}" for item in profiles.list_profiles()),
        ]
        if records:
            lines.append("Workers:")
            lines.extend(f"- [{item.status.value}] {item.agent_id} {item.task}" for item in records)
        if profiles.errors:
            lines.append("Errors:")
            lines.extend(f"- {error}" for error in profiles.errors)
        await self._add_system("\n".join(lines))

    async def _cmd_mcp(self, rest: str) -> None:
        manager = self.runtime.mcp_manager
        try:
            if rest.startswith("refresh"):
                server = rest.partition(" ")[2]
                await manager.refresh(server)
            if rest.startswith("tools"):
                server = rest.partition(" ")[2]
                tools = await manager.list_tools(server)
                await self._add_system("MCP tools:\n" + "\n".join(f"- {item.direct_name}" for item in tools))
                return
            statuses = manager.server_statuses()
            await self._add_system("MCP: none" if not statuses else "MCP:\n" + "\n".join(f"- {item.get('name')}: {item.get('status', 'unknown')}" for item in statuses))
        except Exception as exc:
            await self._add_system(f"MCP failed: {_safe_error(exc)}")

    async def _cmd_doctor(self, _: str) -> None:
        key = "set" if os.getenv("DEEPSEEK_API_KEY") else "missing"
        await self._add_system(f"Doctor:\n- workspace: {self.cwd}\n- DEEPSEEK_API_KEY: {key}\n- session schema: {self.store.schema_version}\n- MCP: {len(self.runtime.mcp_manager.server_statuses())} servers")

    async def _cmd_theme(self, rest: str) -> None:
        if not rest:
            await self._add_system(f"theme {self.tui_config.theme.value} (resolved {self.state.theme.resolved.value})")
            return
        try:
            configured = ThemeMode(rest)
        except ValueError:
            await self._add_system("usage: /theme auto|dark|light")
            return
        self.tui_config.theme = configured
        self.tui_config.save()
        resolved = resolve_theme(configured, query_osc=False)
        self.state.theme.configured = configured
        self.state.theme.resolved = resolved
        self.theme = "agentlab-light" if resolved == ThemeMode.LIGHT else "agentlab-dark"
        self.state.footer.notice = f"Theme {configured.value}"
        await self._refresh_regions(Region.FOOTER)

    async def _cmd_editor(self, rest: str) -> None:
        if not rest:
            await self._add_system(f"editor {configured_editor(self.tui_config) or 'not configured'}")
            return
        self.tui_config.editor = "" if rest in {"clear", "default"} else rest
        self.tui_config.save()
        await self._add_system(f"editor {configured_editor(self.tui_config) or 'environment default'}")

    async def _cmd_config(self, rest: str) -> None:
        if not rest:
            await self._add_system(
                f"TUI config: {default_config_path()}\n"
                f"theme = {self.tui_config.theme.value}\neditor = {self.tui_config.editor or '(environment)'}"
            )
            return
        key, _, value = rest.partition(" ")
        if key == "theme":
            await self._cmd_theme(value)
        elif key == "editor":
            await self._cmd_editor(value)
        else:
            await self._add_system("usage: /config theme VALUE | /config editor COMMAND")

    async def _cmd_exit(self, _: str) -> None:
        self.exit()


def _git_branch(cwd: Path) -> str:
    head = cwd / ".git" / "HEAD"
    try:
        value = head.read_text(encoding="utf-8").strip()
    except OSError:
        return "no-git"
    if value.startswith("ref: refs/heads/"):
        return value.rsplit("/", 1)[-1]
    return value[:7] or "unknown"


def _safe_error(exc: Exception) -> str:
    return " ".join(str(exc).split())[:500] or exc.__class__.__name__


def format_context_usage(active_tokens: int, context_window_tokens: int) -> str:
    if context_window_tokens <= 0:
        return "unknown"
    return f"{active_tokens:,}/{context_window_tokens:,} ({min(100, round(active_tokens / context_window_tokens * 100))}%)"
