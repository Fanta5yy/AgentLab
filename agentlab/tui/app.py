"""Kimi Code-inspired fullscreen Textual application."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import Any

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.css.query import NoMatches
from textual.theme import Theme
from textual.widgets import Input, TextArea

from agentlab import __version__
from agentlab.config import DEFAULT_MODEL
from agentlab.model_config import (
    CUSTOM_PROVIDER_ID,
    DEEPSEEK_PROVIDER_ID,
    ModelSelection,
    OPENAI_PROVIDER_ID,
    all_models,
    create_custom_profile,
    delete_custom_profile,
    get_custom_profile,
    list_custom_profiles,
    load_model_picker_state,
    persist_api_key,
    persist_manual_model,
    credential_status,
    resolve_model,
    selection_from_reference,
    selection_to_reference,
    toggle_favorite_selection,
    update_custom_profile,
)
from agentlab.core.agent import AgentRunResult, ApprovalCallback, PlanReviewCallback, SandboxReviewCallback, UserInputCallback
from agentlab.core.models import (
    AgentRunConfig,
    ApprovalDecision,
    PlanDecision,
    PlanReviewResult,
    SandboxReviewDecision,
)
from agentlab.mcp import McpManager
from agentlab.permission_settings import persist_permission_rule, remove_permission_rule
from agentlab.permissions import PermissionMode, PermissionRuleAction, resolve_workspace_path
from agentlab.providers import LLMProvider
from agentlab.session_runtime import RewindCandidate, SessionRuntime
from agentlab.storage import PromptHistoryEntry, PromptHistoryStore
from agentlab.shell_analysis import shell_parser_diagnostic
from agentlab.shell_config import ShellSandboxBackend, shell_config_from_run_config
from agentlab.shell_sandbox import shell_sandbox_backend
from agentlab.tui.clipboard import copy_to_system_clipboard
from agentlab.tui.composer import apply_completion, completion_items, cursor_offset
from agentlab.skills import LoadedSkill, SkillCatalog, SkillDiagnostic
from agentlab.tui.commands import CommandAvailability, CommandKind, CommandSource, SlashCommandRegistry
from agentlab.tui.components import (
    AgentPanel,
    ActivityPane,
    CompletionMenu,
    ComposerSlot,
    DecisionPanel,
    PromptEditor,
    PromptFrame,
    QueuePane,
    TranscriptEntryWidget,
    TranscriptView,
    TwoLineFooter,
    WorkspacePane,
)
from agentlab.tui.config import TuiConfig, configured_editor, default_config_path, parse_theme_name, resolve_theme
from agentlab.tui.controllers import StreamingController, SubmissionController
from agentlab.tui.decisions import DecisionBroker, DecisionKind, DecisionRequest
from agentlab.tui.events import Region, adapt_session_event
from agentlab.tui.mentions import quote_mention, workspace_candidates
from agentlab.tui.palette import PALETTES, palette_for_name
from agentlab.tui.runtime import AgentLabRuntime
from agentlab.tui.screens import (
    SubagentScreen,
)
from agentlab.tui.overlays import (
    CommandPanelItem,
    ComposerSnapshot,
    HistorySearchResult,
    InlineDiff,
    OverlayRoute,
    SecondaryOverlayHost,
)
from agentlab.tui.state import (
    IDLE_AGENTS_ROW,
    AppState,
    AgentViewState,
    ComposerMode,
    FooterState,
    PromptSubmission,
    QueueItem,
    ThemeMode,
    ThemeName,
    TranscriptEntry,
    TranscriptKind,
    TranscriptState,
    VimMode,
)


RunCompletedCallback = Callable[[AgentRunResult], Awaitable[str | None]]


def _provider_label(provider_id: str) -> str:
    return {
        OPENAI_PROVIDER_ID: "OpenAI",
        DEEPSEEK_PROVIDER_ID: "DeepSeek",
        CUSTOM_PROVIDER_ID: "Custom",
    }.get(provider_id, provider_id.title())


THEME_DETAILS: dict[ThemeName, tuple[str, str]] = {
    ThemeName.CLAUDE: ("Absolutely", "warm graphite with a restrained terracotta accent"),
    ThemeName.CODEX: ("Gippity", "near-black with OpenAI green"),
    ThemeName.OPENCODE: ("Sesame", "neutral charcoal with amber and blue"),
    ThemeName.DRACULA: ("Dracula", "the familiar violet, cyan, and pink palette"),
    ThemeName.KIMI: ("Moonlit", "midnight blue with cool cyan highlights"),
}


def _theme_id(name: ThemeName, resolved: ThemeMode) -> str:
    suffix = "-light" if name == ThemeName.CLAUDE and resolved == ThemeMode.LIGHT else ""
    return f"agentlab-{name.value}{suffix}"


def _textual_theme(name: ThemeName, resolved: ThemeMode = ThemeMode.DARK) -> Theme:
    colors = palette_for_name(name, resolved)
    return Theme(
        name=_theme_id(name, resolved),
        primary=colors.primary,
        secondary=colors.shell_mode,
        warning=colors.warning,
        error=colors.error,
        success=colors.success,
        accent=colors.accent,
        foreground=colors.text,
        background=colors.background,
        surface=colors.surface,
        panel=colors.border,
        dark=resolved != ThemeMode.LIGHT,
    )


TEXTUAL_THEMES = tuple(_textual_theme(name) for name in PALETTES) + (_textual_theme(ThemeName.CLAUDE, ThemeMode.LIGHT),)


class AgentLabApp(App[None]):
    """Fullscreen TUI with a data-only projection and runtime facade."""

    CSS = """
    Screen {
        layout: vertical;
        layers: base completion;
        background: $background;
        color: $text;
    }

    #transcript {
        height: 1fr;
        padding: 0 1;
        scrollbar-size-vertical: 1;
        background: $background;
    }

    .transcript-entry {
        height: auto;
        min-height: 1;
        padding: 0;
        margin: 0;
        color: $text;
    }

    .entry-user, .entry-assistant, .entry-thinking, .entry-tool, .entry-activity_group,
    .entry-plan, .entry-compaction, .entry-step_summary {
        margin-top: 1;
    }

    .entry-user {
        padding: 0 1;
    }

    .details-expanded {
        padding: 1 1;
    }

    .entry-thinking, .entry-tool, .entry-activity_group, .entry-status, .entry-compaction, .entry-step_summary {
        color: $text-muted;
    }

    #lower-chrome {
        height: auto;
        background: $background;
    }

    #live-activity {
        height: auto;
        max-height: 3;
        padding: 0 1;
        background: $surface;
        color: $text-muted;
        text-wrap: nowrap;
        display: none;
    }

    #workspace-pane {
        height: auto;
        max-height: 12;
        overflow-y: hidden;
        padding: 0 1;
        background: $surface;
        color: $text-muted;
        display: none;
    }

    #queue-pane {
        height: auto;
        max-height: 7;
        overflow-y: hidden;
        padding: 0 1;
        background: $surface;
        display: none;
    }

    #composer-slot {
        height: auto;
        min-height: 2;
        max-height: 18;
        padding: 0 1;
        background: $background;
    }

    #secondary-overlay {
        height: auto;
        max-height: 18;
        min-height: 0;
        padding: 0 2;
        background: $background;
        display: none;
    }

    #secondary-overlay-divider, #secondary-overlay-title, #secondary-overlay-description,
    #secondary-overlay-footer {
        height: 1;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    #secondary-overlay-title {
        margin-top: 1;
    }

    #secondary-overlay-description {
        color: $text-muted;
    }

    #secondary-overlay-filter-row {
        height: 1;
        display: none;
    }

    #secondary-overlay-filter-label {
        width: auto;
        color: $text-muted;
    }

    #secondary-overlay-filter, #secondary-overlay-question {
        height: 1;
        min-height: 1;
        margin: 0;
        padding: 0;
        border: none;
        background: $background;
        color: $text;
    }

    #secondary-overlay-filter {
        width: 1fr;
    }

    #secondary-overlay-question {
        display: none;
    }

    #secondary-overlay-scroll {
        height: 1fr;
        min-height: 0;
        max-height: 12;
        margin-top: 1;
        margin-bottom: 1;
        scrollbar-size-vertical: 1;
    }

    #secondary-overlay-body {
        height: auto;
    }

    #agent-panel {
        height: auto;
        max-height: 8;
        overflow-y: hidden;
        padding: 0 1;
        background: $surface;
        color: $text-muted;
        display: none;
    }

    #completion-menu {
        height: 3;
        position: absolute;
        layer: completion;
        padding: 0 1;
        background: $surface;
        display: none;
    }

    #prompt-frame {
        height: 3;
        min-height: 3;
        max-height: 10;
        padding: 0;
        border: round $panel;
        background: $surface;
    }

    #prompt-frame:focus-within {
        border: round $primary;
    }

    #prompt-frame.shell-mode {
        border: round $secondary;
        border-title-color: $secondary;
    }

    #prompt-marker {
        width: 2;
        height: 1;
        color: $text;
    }

    #prompt-editor {
        width: 1fr;
        height: 1;
        min-height: 1;
        max-height: 8;
        padding: 0;
        border: none;
        background: $surface;
        color: $text;
    }

    #decision-panel {
        height: auto;
        max-height: 18;
        overflow-y: auto;
        scrollbar-size-vertical: 1;
        padding: 0 2;
        border-top: solid $warning;
        border-bottom: solid $warning;
        background: $background;
        display: none;
    }

    #decision-title, #decision-body, #decision-options, #decision-hint {
        height: auto;
    }

    #decision-title {
        color: $warning;
    }

    #decision-body {
        max-height: 6;
        overflow-y: auto;
        margin-top: 1;
    }

    #decision-editor {
        height: 3;
        margin-top: 1;
        border: round $panel;
        background: $background;
    }

    #decision-options, #decision-hint {
        margin-top: 1;
    }

    #two-line-footer {
        height: 2;
        min-height: 2;
        padding: 0 1;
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
        padding: 0 1;
        background: $background;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    .screen-body {
        height: 1fr;
        padding: 1;
        scrollbar-size-vertical: 1;
    }

    #resume-session-search {
        height: 3;
        margin: 0 1;
        border: round $panel;
        background: $background;
    }

    #command-panel-search, #history-search-input, #btw-input {
        height: 3;
        margin: 0 1;
        border: round $panel;
        background: $background;
    }

    .diff-body, .subagent-body {
        height: auto;
    }

    #diff-scroll {
        padding: 0 1;
    }

    #diff-content {
        height: auto;
    }
    """

    BINDINGS = [
        Binding("shift+tab", "cycle_mode", "Mode", priority=True),
        Binding("ctrl+x ctrl+e", "external_editor", "Editor", priority=True),
        Binding("ctrl+o", "toggle_details", "Details", priority=True),
        Binding("ctrl+t", "toggle_tasks", "Tasks", priority=True),
        Binding("ctrl+minus", "undo_latest", "Undo", priority=True),
        Binding("ctrl+c", "cancel_run", "Cancel", priority=True),
        Binding("ctrl+d", "eof_or_quit", "Quit", priority=True),
    ]

    def __init__(
        self,
        *,
        cwd: Path,
        model: str | None = None,
        permission_mode: PermissionMode | None = None,
        resume_session: str | None = None,
        debug: bool = False,
        provider: LLMProvider | None = None,
        mcp_manager: McpManager | None = None,
        shell_sandbox_backend: ShellSandboxBackend | None = None,
        dangerously_skip_permissions: bool = False,
        run_config: AgentRunConfig | None = None,
        startup_prompt: str = "",
        startup_agent: str | None = None,
        agent_definitions: tuple[Path, ...] = (),
        approve_callback: ApprovalCallback | None = None,
        user_input_callback: UserInputCallback | None = None,
        plan_review_callback: PlanReviewCallback | None = None,
        sandbox_review_callback: SandboxReviewCallback | None = None,
        run_completed_callback: RunCompletedCallback | None = None,
    ) -> None:
        self.tui_config = TuiConfig.load()
        resolved_theme = self._resolved_theme_mode(self.tui_config.theme, query_osc=True)
        super().__init__()
        self.state = AppState()
        self.state.composer.vim_enabled = self.tui_config.vim_mode
        self.state.composer.vim_mode = VimMode.NORMAL if self.tui_config.vim_mode else VimMode.INSERT
        self.state.theme.name = self.tui_config.theme
        self.state.theme.configured = self.tui_config.appearance
        self.state.theme.resolved = resolved_theme
        self.state.theme.syntax_highlighting = self.tui_config.syntax_highlighting
        self.state.footer = FooterState(
            mode=PermissionMode.normalize(permission_mode).value,
            model=model or DEFAULT_MODEL,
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
            dangerously_skip_permissions=dangerously_skip_permissions,
            run_config=run_config,
            approve_callback=approve_callback or self.broker.approve_tool,
            user_input_callback=user_input_callback or self.broker.request_user_input,
            plan_review_callback=plan_review_callback or self.broker.review_plan,
            sandbox_review_callback=sandbox_review_callback or self.broker.review_sandbox,
            event_sink=self._on_runtime_event,
            startup_agent=startup_agent,
            agent_definitions=agent_definitions,
        )
        # Settings can select an initial mode, so the footer follows the
        # runtime's resolved permission context rather than only the CLI value.
        self.state.footer.mode = self.runtime.permission_mode.value
        self.state.footer.model = self.runtime.model
        self.state.footer.session_id = self.runtime.session_id
        self.state.footer.version = __version__
        self.state.footer.mcp_summary = _mcp_summary(self.runtime.mcp_manager)
        self.startup_prompt = startup_prompt.strip()
        self.run_completed_callback = run_completed_callback
        self.streaming = StreamingController(self.state, self._refresh_regions)
        self.submissions = SubmissionController(
            state=self.state,
            runtime=self.runtime,
            launch=self._launch_submission,
            prompt_history=PromptHistoryStore(self.runtime.store.paths),
        )
        self.commands = SlashCommandRegistry()
        self.skills = SkillCatalog()
        self.current_task: asyncio.Task[Any] | None = None
        self._btw_task: asyncio.Task[None] | None = None
        self._background_completions: dict[str, dict[str, Any]] = {}
        self._shell_job_completions: list[dict[str, Any]] = []
        self._completion_flush_task: asyncio.Task[None] | None = None
        self._system_index = 0
        self._interrupt_armed_at = 0.0
        self._escape_gesture = ""
        self._history_navigation_update = False
        self._preserve_composer_mode_once = False
        self._overlay_snapshot: ComposerSnapshot | None = None
        self._overlay_restore_draft = False
        self._rewind_in_progress = False
        self._last_copied = ""
        self._provider_startup_error = ""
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
    def store(self) -> SessionRuntime:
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

    @property
    def secondary_overlay_active(self) -> bool:
        return self.is_mounted and self.query_one(SecondaryOverlayHost).active

    def _resolved_theme_mode(self, name: ThemeName, *, query_osc: bool = False) -> ThemeMode:
        if name != ThemeName.CLAUDE:
            return ThemeMode.DARK
        return resolve_theme(self.tui_config.appearance, query_osc=query_osc)

    def _open_inline_overlay(self, route: OverlayRoute, *, restore_draft: bool = False) -> None:
        """Open or nest a transient pane without replacing the application Screen."""

        host = self.query_one(SecondaryOverlayHost)
        if not host.active:
            editor = self.query_one(PromptEditor)
            self._overlay_snapshot = ComposerSnapshot(
                text=editor.text,
                cursor_offset=cursor_offset(editor.text, editor.cursor_location),
                mode=self.state.composer.mode.value,
                completion_items=tuple(dict(item) for item in self.state.composer.completion_items),
                completion_index=self.state.composer.completion_index,
            )
            self._overlay_restore_draft = restore_draft
            self._clear_completions()
        route.data.setdefault("restore_draft", restore_draft)
        host.open(route)
        self.query_one(ComposerSlot).sync(self.broker.current)
        self.set_focus(host)
        self.call_after_refresh(lambda: self.set_focus(host))
        self._reset_flow_limits()
        self.call_after_refresh(self._sync_flow_layout)

    async def _restore_after_overlay(self, root: OverlayRoute, *, cancelled: bool) -> None:
        host = self.query_one(SecondaryOverlayHost)
        if root.kind == "theme" and cancelled:
            original = root.data.get("original_theme")
            if isinstance(original, ThemeName):
                self.state.theme.syntax_highlighting = bool(
                    root.data.get("original_syntax_highlighting", self.tui_config.syntax_highlighting)
                )
                await self._apply_theme(original, persist=False)
        snapshot = self._overlay_snapshot
        # A history selection deliberately replaces the draft, while /btw is
        # a side conversation and always gives the Composer back unchanged.
        restore = (self._overlay_restore_draft or bool(root.data.get("restore_draft"))) and (cancelled or root.kind == "btw")
        self._overlay_snapshot = None
        self._overlay_restore_draft = False
        if restore and snapshot is not None:
            try:
                self.state.composer.mode = ComposerMode(snapshot.mode)
            except ValueError:
                self.state.composer.mode = ComposerMode.PROMPT
            self.state.composer.placeholder = "Run shell command" if self.state.composer.mode == ComposerMode.SHELL else "Ask AgentLab, type / for commands"
            self.state.composer.completion_items = [dict(item) for item in snapshot.completion_items]
            self.state.composer.completion_index = snapshot.completion_index
        self.query_one(ComposerSlot).sync(self.broker.current)
        await self._refresh_regions(Region.COMPOSER | Region.FOOTER)
        editor = self.query_one(PromptEditor)
        if restore and snapshot is not None:
            editor.load_text(snapshot.text)
            self._set_editor_cursor(snapshot.cursor_offset)
        editor.focus()
        # ``host`` is intentionally retained as a mounted child.  The local
        # binding keeps this routine honest if a close races a resize refresh.
        _ = host

    async def on_secondary_overlay_host_closed(self, message: SecondaryOverlayHost.Closed) -> None:
        if message.root.kind == "btw":
            self._cancel_btw()
        await self._restore_after_overlay(message.root, cancelled=message.cancelled)

    async def on_secondary_overlay_host_selected(self, message: SecondaryOverlayHost.Selected) -> None:
        host = self.query_one(SecondaryOverlayHost)
        route = message.route
        callback = route.callback
        if callback is None:
            host.close_all(cancelled=False)
            return
        depth = host.depth
        result = callback(message.value)
        if asyncio.iscoroutine(result):
            result = await result
        if result is False:
            return
        if host.current is route and host.depth == depth:
            host.close_all(cancelled=False)

    async def on_secondary_overlay_host_history_selected(self, message: SecondaryOverlayHost.HistorySelected) -> None:
        result = message.result
        if result is None:
            return
        editor = self.query_one(PromptEditor)
        editor.load_text(result.text)
        self._set_editor_cursor(len(result.text))
        if result.execute:
            await self.on_prompt_editor_submitted(PromptEditor.Submitted(result.text))

    async def on_secondary_overlay_host_btw_question(self, message: SecondaryOverlayHost.BtwQuestion) -> None:
        host = self.query_one(SecondaryOverlayHost)
        if self._btw_task is not None and not self._btw_task.done():
            return
        previous = host.btw_turns()
        host.begin_btw(message.question)
        self._btw_task = asyncio.create_task(self._run_btw_question(message.question, previous))

    async def on_secondary_overlay_host_secret_submitted(self, message: SecondaryOverlayHost.SecretSubmitted) -> None:
        try:
            provider_id = str(message.route.data.get("provider_id") or self.runtime.model_selection.provider_id)
            field = str(message.route.data.get("field") or "api_key")
            profile_id = str(message.route.data.get("custom_profile_id") or "")
            host = self.query_one(SecondaryOverlayHost)
            if field == "custom_profile_name":
                message.route.data["profile_label"] = message.value
                message.route.data["field"] = "custom_profile_base_url"
                message.route.title = "Custom connection Base URL"
                message.route.data["placeholder"] = "https://provider.example/v1"
                self.query_one("#secondary-overlay-question", Input).value = ""
                host.refresh_view()
                self.query_one("#secondary-overlay-question", Input).focus()
                return
            if field == "custom_profile_base_url":
                if message.route.data.get("profile_label"):
                    message.route.data["profile_base_url"] = message.value
                    message.route.data["field"] = "custom_profile_api_key"
                    message.route.title = "Custom connection API key"
                    message.route.data["placeholder"] = "API key"
                    self.query_one("#secondary-overlay-question", Input).value = ""
                    host.refresh_view()
                    self.query_one("#secondary-overlay-question", Input).focus()
                    return
                update_custom_profile(profile_id, base_url=message.value)
                if self.runtime.model_selection.custom_profile_id == profile_id:
                    self.runtime.provider = None
                    self.runtime.set_model(self.runtime.model_selection)
                notice = "Custom connection Base URL saved"
            elif field == "custom_profile_api_key":
                profile = create_custom_profile(
                    str(message.route.data.get("profile_label") or ""),
                    str(message.route.data.get("profile_base_url") or ""),
                    message.value,
                )
                notice = f"Custom connection {profile.label} saved"
            elif field == "custom_profile_key":
                update_custom_profile(profile_id, api_key=message.value)
                if self.runtime.model_selection.custom_profile_id == profile_id:
                    self.runtime.provider = None
                    self.runtime.set_model(self.runtime.model_selection)
                notice = "Custom connection API key saved"
            elif field == "custom_profile_label":
                profile = update_custom_profile(profile_id, label=message.value)
                notice = f"Custom connection renamed to {profile.label}"
            elif field == "model_id":
                spec = persist_manual_model(message.value, custom_profile_id=profile_id)
                self.runtime.set_model(ModelSelection(spec.provider_id, spec.model_id, custom_profile_id=spec.custom_profile_id))
                self.state.footer.model = self.runtime.model
                notice = f"model {self.runtime.model}"
            else:
                persist_api_key(provider_id, message.value, custom_profile_id=profile_id or None)
                if provider_id == self.runtime.model_selection.provider_id and (
                    provider_id != CUSTOM_PROVIDER_ID or self.runtime.model_selection.custom_profile_id == profile_id
                ):
                    self.runtime.provider = None
                    self.runtime.set_model(self.runtime.model_selection)
                notice = "API key saved"
            if field == "api_key" and provider_id == OPENAI_PROVIDER_ID:
                _, refresh_notice = await self.runtime.refresh_models(provider_id)
                if refresh_notice:
                    notice = f"API key saved. {refresh_notice}"
            if field == "custom_profile_api_key":
                host.dismiss_current()
                parent = host.current
                if parent is not None and parent.title == "Providers":
                    parent.items = self._provider_items()
                    parent.notice = notice
                    host.refresh_view()
                return
            route = host.current
            if route is not None:
                route.notice = notice
                host.dismiss_current()
        except Exception as exc:
            message.route.notice = str(exc)
            self.query_one(SecondaryOverlayHost).refresh_view()

    async def on_secondary_overlay_host_btw_cancelled(self, _: SecondaryOverlayHost.BtwCancelled) -> None:
        self._cancel_btw()
        self.query_one(SecondaryOverlayHost).finish_btw(error="Cancelled")

    async def on_secondary_overlay_host_theme_focused(self, message: SecondaryOverlayHost.ThemeFocused) -> None:
        await self._apply_theme(message.name, persist=False)

    async def on_secondary_overlay_host_theme_selected(self, message: SecondaryOverlayHost.ThemeSelected) -> None:
        # The picker previews both palette and syntax treatment in memory.
        # Commit the two preferences together only after an explicit accept.
        self.tui_config.theme = message.name
        self.tui_config.syntax_highlighting = self.state.theme.syntax_highlighting
        self.tui_config.save()
        await self._apply_theme(message.name, persist=False)
        self.state.footer.notice = f"Theme {THEME_DETAILS[message.name][0]}"
        await self._refresh_regions(Region.FOOTER)
        self.query_one(SecondaryOverlayHost).close_all(cancelled=False)

    async def on_secondary_overlay_host_theme_syntax_toggle(self, _: SecondaryOverlayHost.ThemeSyntaxToggle) -> None:
        self.state.theme.syntax_highlighting = not self.state.theme.syntax_highlighting
        for entry in self.state.transcript.entries.values():
            entry.touch()
        await self._refresh_regions(Region.TRANSCRIPT | Region.FOOTER)

    def compose(self) -> ComposeResult:
        yield TranscriptView(self.state)
        with Vertical(id="lower-chrome"):
            yield ActivityPane(self.state)
            yield WorkspacePane(self.state)
            yield QueuePane(self.state)
            yield ComposerSlot(self.state)
            yield SecondaryOverlayHost()
            yield AgentPanel(self.state)
            yield TwoLineFooter(self.state)
        yield CompletionMenu(self.state)

    async def on_mount(self) -> None:
        for theme in TEXTUAL_THEMES:
            self.register_theme(theme)
        self.theme = _theme_id(self.state.theme.name, self.state.theme.resolved)
        try:
            self.runtime.ensure_agent()
            self.state.footer.mode = self.runtime.permission_mode.value
        except RuntimeError as exc:
            self._provider_startup_error = _safe_error(exc)
        self._reload_skills()
        await self._restore_session()
        self._restore_workspace()
        if self.runtime.project_trust_pending:
            context = self.runtime.run_config.permission_context
            trusted = await self.broker.review_project_trust(
                {
                    "workspace": str(self.cwd),
                    "settings_digest": getattr(context, "project_settings_digest", ""),
                    "ignored_fields": list(getattr(context, "ignored_untrusted_fields", ())),
                }
            )
            if trusted:
                self.runtime.trust_current_workspace_settings()
                self.state.footer.mode = self.runtime.permission_mode.value
            else:
                self.state.footer.notice = "Workspace settings remain restricted until trusted."
        if not self._provider_startup_error:
            self._refresh_context()
        else:
            await self._add_system(
                "Provider is not configured. Choose a provider and enter its API key. Environment variables remain available for CI and legacy scripts.\n"
                f"Details: {self._provider_startup_error}"
            )
            self._open_provider_picker()
        parser = shell_parser_diagnostic()
        if not parser.available:
            diagnostic = (
                "Shell AST parser unavailable; Bash commands require approval. "
                "Run /doctor for details."
            )
            self.state.footer.notice = f"{self.state.footer.notice} · {diagnostic}".strip(" ·")
        await self._refresh_regions(Region.TRANSCRIPT | Region.LIVE | Region.WORKSPACE | Region.QUEUE | Region.COMPOSER | Region.FOOTER | Region.AGENT_PANEL)
        if not self.query_one(SecondaryOverlayHost).active:
            self.query_one(PromptEditor).focus()
        if self.startup_prompt and not self._provider_startup_error:
            await self.submissions.submit(self.startup_prompt)

    def on_resize(self, _: events.Resize) -> None:
        self._reset_flow_limits()
        self.call_after_refresh(self._sync_flow_layout)

    async def on_unmount(self) -> None:
        await self.broker.cancel_all()
        await self.streaming.close()
        if self._completion_flush_task is not None and not self._completion_flush_task.done():
            self._completion_flush_task.cancel()
        if self.current_task is not None and not self.current_task.done():
            self.runtime.request_cancel()
            self.current_task.cancel()
        if self._btw_task is not None and not self._btw_task.done():
            self._btw_task.cancel()
        await self.runtime.close()

    def _clear_background_completions(self) -> None:
        self._background_completions.clear()
        if self._completion_flush_task is not None and not self._completion_flush_task.done():
            self._completion_flush_task.cancel()
        self._completion_flush_task = None

    async def _on_runtime_event(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.runtime._closed:
            return
        if event_type == "tool_finished" and payload.get("status") == "ok" and payload.get("metadata", {}).get("event") == "plan_entered":
            self.runtime.set_permission_mode(PermissionMode.PLAN)
            self.state.footer.mode = PermissionMode.PLAN.value
        if event_type == "plan_tool_result" and payload.get("plan_exit"):
            mode = PermissionMode.normalize(payload.get("next_permission_mode"))
            self.runtime.set_permission_mode(mode)
            self.state.footer.mode = mode.value
        if event_type in {"run_started", "run_finished", "run_failed", "run_cancelled", "run_paused"}:
            self._reset_escape_gesture()
        if event_type == "model_context_prepared":
            self.state.footer.context_tokens = int(payload.get("estimated_input_tokens") or 0)
            self.state.footer.context_window = int(payload.get("context_window_tokens") or 0)
            self.state.footer.context_remaining = int(payload.get("remaining_tokens") or 0)
            self.state.footer.context_auto_threshold = int(payload.get("compact_trigger_tokens") or 0)
        if event_type == "context_compacted":
            self.state.footer.context_last_compact = "full"
        if event_type in {"run_auto_continued", "run_paused", "run_finished"}:
            usage = dict(payload.get("usage") or {})
            self.state.footer.main_model_calls = int(usage.get("main_model_calls") or payload.get("main_model_calls") or payload.get("model_calls") or 0)
            self.state.footer.auxiliary_model_calls = int(usage.get("auxiliary_model_calls") or payload.get("auxiliary_model_calls") or 0)
            self.state.footer.budget_continuations = int(usage.get("budget_continuations") or payload.get("budget_continuations") or 0)
        if event_type == "run_started":
            self.state.footer.busy = True
        if event_type in {"run_finished", "run_failed", "run_cancelled", "run_paused"}:
            self.state.footer.busy = False
        await self.streaming.handle(event_type, payload)
        if event_type in {"agent_finished", "agent_failed", "agent_blocked", "agent_paused"} and payload.get("background"):
            self._queue_background_completion(payload)
        # Foreground Bash results are already rendered in the tool transcript. Only
        # surface completion notifications for commands that kept running in background.
        if event_type in {"shell_job_completed", "shell_job_stopped", "shell_job_interrupted", "shell_job_awaiting_input"} and payload.get("backgrounded"):
            if self.state.footer.busy:
                self._shell_job_completions.append(dict(payload))
            else:
                await self._add_system(_shell_job_notification(payload))
        if event_type in {"run_finished", "run_failed", "run_cancelled", "run_paused"} and self._shell_job_completions:
            pending, self._shell_job_completions = self._shell_job_completions, []
            for item in pending:
                await self._add_system(_shell_job_notification(item))

    def _queue_background_completion(self, payload: dict[str, Any]) -> None:
        agent_id = str(payload.get("agent_id") or payload.get("sub_run_id") or "")
        if not agent_id:
            return
        self._background_completions[agent_id] = dict(payload)
        # Completion bursts often arrive one event-loop turn apart. Restart the
        # delay so the notification describes the full trailing batch.
        if self._completion_flush_task is not None and not self._completion_flush_task.done():
            self._completion_flush_task.cancel()
        self._completion_flush_task = asyncio.create_task(self._flush_background_completions())

    async def _flush_background_completions(self) -> None:
        await asyncio.sleep(0.5)
        await self._launch_background_notification_if_idle()

    def _background_notification_payload(self) -> dict[str, Any]:
        workers: list[dict[str, Any]] = []
        for payload in self._background_completions.values():
            result = payload.get("result")
            workers.append(
                {
                    "agent_id": str(payload.get("agent_id") or payload.get("sub_run_id") or ""),
                    "agent_name": str(payload.get("agent_name") or payload.get("agent") or "agent"),
                    "status": str(payload.get("status") or "completed"),
                    "headline": str((result or {}).get("headline") if isinstance(result, dict) else payload.get("summary") or ""),
                    "result": result if isinstance(result, dict) else {},
                    "result_ref": str(payload.get("result_ref") or ""),
                    "transcript_ref": str(payload.get("transcript_ref") or ""),
                    "termination_reason": str(payload.get("termination_reason") or ""),
                }
            )
        active = [
            {
                "agent_id": record.agent_id,
                "agent_name": record.agent_name,
                "status": record.status.value,
                "task": record.task,
            }
            for record in self.store.latest_agents()
            if record.status.value in {"queued", "running", "waiting_permission", "idle"}
        ]
        return {
            "source": "background_agent_notification",
            "workers": workers,
            "active_workers": active,
            "instruction": (
                "These background subagents have just reached a terminal state. Use their compact handoffs directly. "
                "If active_workers is non-empty, do not claim the overall task is complete or wait by polling; continue "
                "independent work or give a concise progress update. If no workers remain, synthesize only when the completed "
                "handoffs are sufficient for the user's request."
            ),
        }

    async def _launch_background_notification_if_idle(self) -> bool:
        if not self._background_completions or self.runtime.busy or self.state.queue.items:
            return False
        if self.current_task is not None and not self.current_task.done():
            return False
        notification = self._background_notification_payload()
        self._background_completions.clear()
        self.current_task = asyncio.create_task(self._run_background_notification(notification))
        await asyncio.sleep(0)
        return True

    async def _run_background_notification(self, notification: dict[str, Any]) -> None:
        self.state.footer.busy = True
        await self._refresh_regions(Region.FOOTER)
        try:
            await self.runtime.run_background_notification(notification)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._add_system(f"Background notification failed: {_safe_error(exc)}")
        finally:
            self.state.footer.busy = False
            self.current_task = None
            self._refresh_context()
            await self._refresh_regions(Region.FOOTER | Region.QUEUE)
            if not await self.submissions.schedule_next():
                await self._launch_background_notification_if_idle()

    async def _restore_session(self, *, announce: bool = True) -> None:
        events = self.runtime.replay_events()
        # Fresh sessions now write a policy audit snapshot before the UI
        # mounts. A security-only transcript is not a resumable conversation.
        if not any(event.type != "security_event" for event in events):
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
        if announce:
            await self._add_system(f"Restored session {self.store.session_id}")

    def _restore_workspace(self) -> None:
        for task in self.store.tasks.list():
            payload = task.to_dict()
            task_id = task.id
            self.state.workspace.tasks[task_id] = payload
            if task_id not in self.state.workspace.task_order:
                self.state.workspace.task_order.append(task_id)
        for agent in self.store.latest_agents():
            payload = agent.to_dict()
            agent_id = agent.agent_id
            record_state = AgentViewState.from_payload(payload)
            current = self.state.workspace.agents.get(agent_id)
            if current is None:
                self.state.workspace.agents[agent_id] = record_state
            else:
                current.name = current.name or record_state.name
                current.task = current.task or record_state.task
                current.parent_tool_call_id = current.parent_tool_call_id or record_state.parent_tool_call_id
                current.transcript_ref = current.transcript_ref or record_state.transcript_ref
                current.result_ref = current.result_ref or record_state.result_ref
                current.phase = current.phase if current.phase not in {"", "queued"} else record_state.phase
                current.background = current.background or record_state.background
                current.tool_count = max(current.tool_count, record_state.tool_count)
                current.model_calls = max(current.model_calls, record_state.model_calls)
                current.input_tokens = max(current.input_tokens, record_state.input_tokens)
                current.output_tokens = max(current.output_tokens, record_state.output_tokens)
                current.duration_ms = max(current.duration_ms, record_state.duration_ms)
                current.result = current.result or record_state.result
                current.error = current.error or record_state.error
            if agent_id not in self.state.workspace.agent_order:
                self.state.workspace.agent_order.append(agent_id)
        # Runtime events may have been compacted or replayed out of order.
        # Durable worker records carry the canonical parent tool id, so restore
        # the link after both transcript and agent snapshots are available.
        for agent_id in self.state.workspace.agent_order:
            agent = self.state.workspace.agents.get(agent_id)
            if agent is None or not agent.parent_tool_call_id:
                continue
            for entry in self.state.transcript.entries.values():
                if entry.kind == TranscriptKind.TOOL and entry.tool_call_id == agent.parent_tool_call_id:
                    entry.metadata["agent_id"] = agent_id
                    agent.step_key = entry.step_key or agent.step_key
                    entry.touch()
                    break
        self._update_active_counts()

    def _add_welcome(self) -> None:
        entry = TranscriptEntry(
            id="welcome",
            kind=TranscriptKind.STATUS,
            title="AgentLab",
            content="Coding agent ready. Type / for commands.",
            metadata={
                "cwd": str(self.cwd),
                "session_id": self.store.session_id,
                "model": self.model,
                "version": __version__,
                "mcp_summary": _mcp_summary(self.runtime.mcp_manager),
            },
        )
        entry.touch()
        self.state.transcript.upsert(entry)

    async def _refresh_regions(self, regions: Region) -> None:
        if not self.is_mounted:
            return
        if regions & Region.TRANSCRIPT:
            await self.query_one(TranscriptView).sync()
        if self.runtime._closed:
            return
        if regions & (Region.LIVE | Region.COMPOSER):
            self.query_one(ActivityPane).sync()
        if regions & Region.WORKSPACE:
            self.query_one(WorkspacePane).sync()
        if regions & Region.AGENT_PANEL:
            self._sync_agent_panel()
            self.query_one(ComposerSlot).sync(self.broker.current)
        if regions & Region.QUEUE:
            self.query_one(QueuePane).sync()
        if regions & Region.COMPOSER:
            self.query_one(ComposerSlot).sync(self.broker.current)
        if regions & Region.FOOTER:
            self.query_one(TwoLineFooter).sync()
        self.query_one(SecondaryOverlayHost).refresh_view()
        self._reset_flow_limits()
        self.call_after_refresh(self._sync_flow_layout)

    def _reset_flow_limits(self) -> None:
        if not self.is_mounted:
            return
        self.query_one(WorkspacePane).styles.max_height = 12
        self.query_one(QueuePane).styles.max_height = 7
        self.query_one(ComposerSlot).styles.max_height = 18
        self.query_one(SecondaryOverlayHost).styles.max_height = 18
        self.query_one(AgentPanel).styles.max_height = 8
        self.query_one(DecisionPanel).styles.max_height = 18

    def _sync_flow_layout(self) -> None:
        if not self.is_mounted:
            return
        transcript = self.query_one(TranscriptView)
        lower = self.query_one("#lower-chrome", Vertical)
        activity = self.query_one(ActivityPane)
        workspace = self.query_one(WorkspacePane)
        queue = self.query_one(QueuePane)
        composer = self.query_one(ComposerSlot)
        overlay = self.query_one(SecondaryOverlayHost)
        agent_panel = self.query_one(AgentPanel)
        decision = self.query_one(DecisionPanel)
        footer = self.query_one(TwoLineFooter)

        # ``outer_size`` may still reflect the previous prompt frame when a
        # decision panel has just been populated. Ask the container for its
        # current content height so the lower chrome reserves space before it
        # is laid out, especially on short terminals.
        declared_composer_height = composer.styles.height
        declared_height_value = getattr(declared_composer_height, "value", None)
        composer_height = (
            max(3, int(declared_height_value))
            if declared_height_value is not None
            else max(3, composer.get_content_height(self.size, self.size, self.size.width))
        )
        if not composer.display:
            composer_height = 0
        # The pane owns a flexing scroll region. Its intrinsic content height
        # is therefore only the fixed header/footer rows, not the useful
        # review height. Reserve its visual budget explicitly and let small
        # terminals reduce it through the normal band allocator below.
        overlay_height = 18 if overlay.display else 0
        activity_height = (
            min(3, activity.get_content_height(self.size, self.size, self.size.width))
            if activity.display
            else 0
        )
        workspace_height = (
            min(12, workspace.get_content_height(self.size, self.size, self.size.width))
            if workspace.display
            else 0
        )
        queue_height = (
            min(7, queue.get_content_height(self.size, self.size, self.size.width))
            if queue.display
            else 0
        )
        agent_panel_height = (
            min(8, agent_panel.get_content_height(self.size, self.size, self.size.width))
            if agent_panel.display
            else 0
        )
        bands = [
            ("activity", activity, activity_height, 1),
            ("workspace", workspace, workspace_height, 1),
            ("queue", queue, queue_height, 2),
            ("composer", composer, composer_height, 3),
            ("overlay", overlay, overlay_height, 5 if overlay.display else 0),
            ("agent_panel", agent_panel, agent_panel_height, 1),
        ]
        footer_height = footer.outer_size.height or 2
        # A pane is part of the normal flow rather than a replacement screen.
        # Preserve one transcript row whenever the terminal has enough room
        # for the footer, so opening a large selector never turns the app into
        # a bottom-only dialog on a 40x16 terminal.
        minimum_transcript = 1 if self.size.height > footer_height else 0
        band_budget = max(0, self.size.height - footer_height - minimum_transcript)
        desired_total = sum(desired for _, _, desired, _ in bands)
        allocated = {name: desired for name, _, desired, _ in bands}
        if desired_total > band_budget:
            allocated = {}
            for name, _, desired, minimum in bands:
                # While an inline pane is active, its contents take precedence
                # over optional lower bands. The transcript keeps whatever is
                # left instead of being replaced by a Screen.
                effective_minimum = 0 if overlay.display and name in {"activity", "workspace", "queue", "agent_panel"} else minimum
                allocated[name] = min(desired, effective_minimum) if desired else 0
            remaining = max(0, band_budget - sum(allocated.values()))
            growth_order = ("overlay", "composer", "agent_panel", "queue", "workspace", "activity") if overlay.display else (
                "composer", "agent_panel", "queue", "workspace", "activity", "overlay"
            )
            for name in growth_order:
                desired = next(item[2] for item in bands if item[0] == name)
                growth = min(max(0, desired - allocated[name]), remaining)
                allocated[name] += growth
                remaining -= growth

        activity.styles.height = max(0, allocated["activity"])
        activity.styles.max_height = max(0, allocated["activity"])
        workspace.styles.height = max(0, allocated["workspace"])
        workspace.styles.max_height = max(0, allocated["workspace"])
        queue.styles.height = max(0, allocated["queue"])
        queue.styles.max_height = max(0, allocated["queue"])
        composer.styles.height = max(3, allocated["composer"]) if composer.display else 0
        composer.styles.max_height = max(3, allocated["composer"]) if composer.display else 0
        overlay.styles.height = max(0, allocated["overlay"])
        overlay.styles.max_height = max(0, allocated["overlay"])
        agent_panel.styles.height = max(0, allocated["agent_panel"])
        agent_panel.styles.max_height = max(0, allocated["agent_panel"])
        decision.styles.height = max(3, allocated["composer"])
        decision.styles.max_height = max(3, allocated["composer"])
        planned_lower_height = footer_height + sum(allocated.values())
        available = max(0, self.size.height - planned_lower_height)
        transcript.display = available > 0
        transcript.styles.height = available
        transcript.styles.max_height = available
        lower.styles.height = planned_lower_height
        self.call_after_refresh(self._sync_completion_overlay)

    def _sync_completion_overlay(self) -> None:
        menu = self.query_one(CompletionMenu)
        frame = self.query_one(PromptFrame)
        if self.query_one(SecondaryOverlayHost).active:
            menu.sync(visible_items=0)
            return
        max_rows = min(CompletionMenu.VISIBLE_ITEMS, frame.region.y)
        if not self.state.composer.completion_items or not frame.display or max_rows <= 0:
            menu.sync(visible_items=0)
            return

        menu.styles.width = max(1, frame.region.width)
        menu.styles.height = max_rows
        menu.styles.offset = (frame.region.x, frame.region.y - max_rows)
        menu.sync(visible_items=max_rows)

    async def _launch_submission(self, submission: PromptSubmission) -> None:
        if self.current_task is not None and not self.current_task.done():
            self.state.queue.items.append(QueueItem(submission))
            await self._refresh_regions(Region.QUEUE)
            return
        self.current_task = asyncio.create_task(self._run_submission(submission))
        await asyncio.sleep(0)

    async def _launch_compaction(
        self,
        focus: str = "",
        *,
        direction: str = "full",
        pivot_message_id: str = "",
    ) -> None:
        """Start a foreground compact without blocking Textual's message pump."""

        if self.current_task is not None and not self.current_task.done():
            self.state.footer.notice = "AgentLab is already running"
            await self._refresh_regions(Region.FOOTER)
            return
        self.current_task = asyncio.create_task(
            self._run_compaction(focus, direction=direction, pivot_message_id=pivot_message_id)
        )
        await asyncio.sleep(0)

    async def _run_compaction(
        self,
        focus: str,
        *,
        direction: str,
        pivot_message_id: str,
    ) -> None:
        self.state.footer.busy = True
        await self._refresh_regions(Region.FOOTER)
        try:
            event = await self.runtime.compact(
                focus=focus,
                direction=direction,
                pivot_message_id=pivot_message_id,
            )
        except asyncio.CancelledError:
            await self._on_runtime_event("compact_cancelled", {"run_id": self.runtime.active_run_id})
            raise
        except Exception as exc:
            await self._add_system(f"compact failed: {_safe_error(exc)}")
        else:
            adapted = adapt_session_event(event)
            if adapted is not None:
                await self.streaming.replay([adapted])
        finally:
            self.state.footer.busy = False
            if self.current_task is asyncio.current_task():
                self.current_task = None
            self._refresh_context()
            await self._refresh_regions(Region.FOOTER | Region.QUEUE)
            if not await self.submissions.schedule_next():
                await self._launch_background_notification_if_idle()

    async def _run_submission(self, submission: PromptSubmission) -> None:
        self.state.footer.busy = True
        await self._refresh_regions(Region.FOOTER)
        try:
            if submission.shell:
                await self.runtime.run_shell(submission.model_text)
            else:
                result = await self.runtime.run_prompt(
                    submission.display_text,
                    submission.model_text,
                    message_metadata=submission.message_metadata,
                    tool_allowlist=submission.tool_allowlist,
                )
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
            if not await self.submissions.schedule_next():
                await self._launch_background_notification_if_idle()

    async def on_prompt_editor_submitted(self, message: PromptEditor.Submitted) -> None:
        self._reset_escape_gesture()
        raw_text = message.text
        text = raw_text.strip()
        if self._rewind_in_progress:
            self.state.footer.notice = "Rewind is in progress"
            await self._refresh_regions(Region.FOOTER)
            return
        editor = self.query_one(PromptEditor)
        if self.state.composer.completion_items:
            completion = self._selected_completion()
            if completion is not None and completion.get("kind") == "slash":
                command_name = str(completion.get("command_name") or "")
                command, _ = self.commands.resolve(command_name)
                token, _, _ = text.removeprefix("/").partition(" ")
                token = token.casefold()
                exact, _ = self.commands.resolve(token)
                unique = len(self.state.composer.completion_items) == 1
                if command is not None and (unique or exact is command):
                    self._accept_completion(add_space=command.argument.required)
                    if command.argument.required:
                        return
                    raw_text = editor.text
                    text = raw_text.strip()
                elif text.startswith("/"):
                    self.state.footer.notice = "Choose a command with Tab or continue typing"
                    await self._refresh_regions(Region.FOOTER)
                    return
        if self.state.navigation.agent_panel_active and not text:
            await self._open_selected_agent_view()
            return
        if not text:
            return
        self.submissions.record_history(raw_text, mode="shell" if text.startswith("!") else "prompt")
        self.submissions.reset_history_navigation()
        editor.remove_class("history-navigation")
        editor.load_text("")
        self.state.composer.draft = ""
        self._clear_completions()
        if text.startswith("/"):
            invocation = self.commands.parse(text)
            if not await self.commands.execute(text):
                await self._add_system(f"Unknown command: {text.split()[0]}")
            elif invocation is not None:
                self.tui_config.remember_command(invocation.name)
                try:
                    self.tui_config.save()
                except OSError:
                    pass
            return
        if self.state.navigation.view == "agent":
            agent_id = self.state.navigation.viewed_subagent_id
            accepted = await self.runtime.send_subagent_message(agent_id, text)
            self.state.footer.notice = "Sent direction to subagent" if accepted else "Subagent already finished; return to main to continue"
            await self._refresh_regions(Region.TRANSCRIPT | Region.AGENT_PANEL | Region.COMPOSER | Region.FOOTER)
            return
        result = await self.submissions.submit(text)
        if result == "queued":
            self.state.footer.notice = f"Queued message {len(self.state.queue.items)}"
        await self._refresh_regions(Region.QUEUE | Region.COMPOSER | Region.FOOTER)

    async def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if not isinstance(event.text_area, PromptEditor):
            return
        text = event.text_area.text
        preserve_composer_mode = self._preserve_composer_mode_once
        self._preserve_composer_mode_once = False
        if self._history_navigation_update:
            self._history_navigation_update = False
        else:
            self.submissions.reset_history_navigation()
            event.text_area.remove_class("history-navigation")
        self._reset_escape_gesture()
        self.state.composer.draft = text
        self.state.composer.cursor_offset = cursor_offset(text, event.text_area.cursor_location)
        if text.startswith("!"):
            self.state.composer.mode = ComposerMode.SHELL
            self.state.composer.placeholder = "Run shell command"
        elif self.state.composer.mode == ComposerMode.SHELL and not preserve_composer_mode:
            self.state.composer.mode = ComposerMode.PROMPT
            self.state.composer.placeholder = "Ask AgentLab, type / for commands"
        self._update_completions(text, self.state.composer.cursor_offset)
        await self._refresh_regions(Region.COMPOSER)

    def on_prompt_editor_layout_changed(self, _: PromptEditor.LayoutChanged) -> None:
        self.call_after_refresh(self._sync_flow_layout)

    async def on_prompt_editor_shell_cancelled(self, _: PromptEditor.ShellCancelled) -> None:
        self._reset_escape_gesture()
        self.state.composer.mode = ComposerMode.PROMPT
        self.state.composer.placeholder = "Ask AgentLab, type / for commands"
        await self._refresh_regions(Region.COMPOSER)

    async def on_prompt_editor_completion_accepted(self, _: PromptEditor.CompletionAccepted) -> None:
        if not self.state.composer.completion_items:
            return
        self._reset_escape_gesture()
        self._accept_completion(add_space=True)
        await self._refresh_regions(Region.COMPOSER)

    async def on_completion_menu_selected(self, message: CompletionMenu.Selected) -> None:
        if not self.state.composer.completion_items:
            return
        self.state.composer.completion_index = message.index
        self._accept_completion(add_space=True)
        await self._refresh_regions(Region.COMPOSER)

    async def on_prompt_editor_history_search_requested(self, _: PromptEditor.HistorySearchRequested) -> None:
        await self.action_history_search()

    async def on_prompt_editor_help_requested(self, _: PromptEditor.HelpRequested) -> None:
        await self._open_shortcut_help()

    async def on_prompt_editor_stash_requested(self, _: PromptEditor.StashRequested) -> None:
        await self.action_stash()

    async def on_prompt_editor_external_editor_requested(self, _: PromptEditor.ExternalEditorRequested) -> None:
        await self.action_external_editor()

    async def on_prompt_editor_history_navigation_requested(self, message: PromptEditor.HistoryNavigationRequested) -> None:
        self._reset_escape_gesture()
        editor = self.query_one(PromptEditor)
        if message.direction == "up":
            recalled_queue = self.submissions.reclaim_editable_queue(editor.text)
            if recalled_queue:
                self._load_history_entry(PromptHistoryEntry(recalled_queue, "prompt", "", ""))
                editor.add_class("history-navigation")
                self.state.footer.notice = "Recalled queued messages"
                await self._refresh_regions(Region.QUEUE | Region.COMPOSER | Region.FOOTER)
                return
            entry = self.submissions.previous_history(editor.text, mode=self.state.composer.mode.value)
        else:
            entry = self.submissions.next_history()
        if entry is None:
            if message.direction == "down" and self.state.panel_background_agent_ids():
                await self.on_prompt_editor_agent_navigation_requested(PromptEditor.AgentNavigationRequested("down"))
            return
        self._load_history_entry(entry)
        self.state.footer.notice = "Recalled prompt history"
        await self._refresh_regions(Region.QUEUE | Region.COMPOSER | Region.FOOTER)

    async def on_prompt_editor_recall_latest_requested(self, _: PromptEditor.RecallLatestRequested) -> None:
        self._reset_escape_gesture()
        recalled = self.submissions.recall_latest()
        if not recalled:
            return
        self._load_history_entry(PromptHistoryEntry(recalled, "prompt", "", ""))
        await self._refresh_regions(Region.QUEUE | Region.COMPOSER | Region.FOOTER)

    async def on_prompt_editor_agent_navigation_requested(self, message: PromptEditor.AgentNavigationRequested) -> None:
        self._reset_escape_gesture()
        active = self.state.panel_background_agent_ids()
        if not active:
            return
        navigation = self.state.navigation
        if not navigation.agent_panel_active:
            if message.direction == "down":
                navigation.agent_panel_active = True
                navigation.selected_subagent_id = ""
                await self._refresh_regions(Region.AGENT_PANEL)
            return
        rows = ["", *active]
        try:
            index = rows.index(navigation.selected_subagent_id)
        except ValueError:
            index = 0
        target = index + (-1 if message.direction == "up" else 1)
        if target < 0:
            navigation.agent_panel_active = False
            navigation.selected_subagent_id = ""
        elif target < len(rows):
            navigation.selected_subagent_id = rows[target]
        await self._refresh_regions(Region.AGENT_PANEL)

    async def on_prompt_editor_stop_selected_agent_requested(self, _: PromptEditor.StopSelectedAgentRequested) -> None:
        self._reset_escape_gesture()
        agent_id = self.state.navigation.selected_subagent_id
        if not agent_id or agent_id == IDLE_AGENTS_ROW:
            return
        stopped = await self.runtime.stop_subagent(agent_id)
        self.state.footer.notice = "Stopping subagent" if stopped else "Subagent is no longer running"
        await self._refresh_regions(Region.AGENT_PANEL | Region.FOOTER)

    async def on_prompt_editor_open_selected_agent_requested(self, _: PromptEditor.OpenSelectedAgentRequested) -> None:
        self._reset_escape_gesture()
        await self._open_selected_agent_view()

    def _load_history_entry(self, entry: PromptHistoryEntry) -> None:
        editor = self.query_one(PromptEditor)
        self._history_navigation_update = True
        shell = entry.mode == "shell"
        self._preserve_composer_mode_once = shell
        self.state.composer.mode = ComposerMode.SHELL if shell else ComposerMode.PROMPT
        self.state.composer.placeholder = "Run shell command" if shell else "Ask AgentLab, type / for commands"
        editor.set_class(self.submissions.history_navigation_active, "history-navigation")
        editor.load_text(entry.text)
        editor.focus()

    async def _open_selected_agent_view(self) -> None:
        navigation = self.state.navigation
        agent_id = navigation.selected_subagent_id
        if agent_id == IDLE_AGENTS_ROW:
            navigation.idle_agents_expanded = True
            navigation.selected_subagent_id = ""
            await self._refresh_regions(Region.AGENT_PANEL)
            return
        navigation.agent_panel_active = False
        if not agent_id:
            await self._show_main_transcript()
            return
        detail = self.runtime.load_subagent_detail(agent_id)
        if detail is None:
            self.state.footer.notice = "Subagent transcript is unavailable"
            await self._refresh_regions(Region.AGENT_PANEL | Region.FOOTER)
            return
        self.state.workspace.agent_transcripts[agent_id] = detail.transcript
        existing = self.state.workspace.agents.get(agent_id)
        if existing is not None:
            existing.result = existing.result or detail.agent.result
            existing.error = existing.error or detail.agent.error
        navigation.view = "agent"
        navigation.viewed_subagent_id = agent_id
        editor = self.query_one(PromptEditor)
        editor.placeholder = f"Message {detail.agent.name}; / commands stay in main"
        editor.focus()
        await self._refresh_regions(Region.TRANSCRIPT | Region.AGENT_PANEL | Region.COMPOSER | Region.FOOTER)

    async def _show_main_transcript(self) -> None:
        navigation = self.state.navigation
        navigation.view = "main"
        navigation.viewed_subagent_id = ""
        navigation.selected_subagent_id = ""
        navigation.agent_panel_active = False
        navigation.idle_agents_expanded = False
        editor = self.query_one(PromptEditor)
        editor.placeholder = "Ask AgentLab, type / for commands"
        editor.focus()
        await self._refresh_regions(Region.TRANSCRIPT | Region.AGENT_PANEL | Region.COMPOSER | Region.FOOTER)

    async def on_transcript_entry_widget_toggled(self, message: TranscriptEntryWidget.Toggled) -> None:
        transcript = self.state.displayed_transcript()
        entry = transcript.entries.get(message.entry_id)
        if entry is None:
            return
        entry.expanded = not entry.expanded
        entry.touch()
        row_id = str(entry.metadata.get("presentation_row_id") or "")
        row = transcript.presentation.rows.get(row_id)
        if row is not None:
            row.expanded = entry.expanded
            row.touch()
        await self._refresh_regions(Region.TRANSCRIPT)

    async def on_transcript_view_load_older(self, _: TranscriptView.LoadOlder) -> None:
        if self.state.displayed_transcript().load_older():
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
            elif message.action == "approve_user_web_host":
                result = ApprovalDecision.approve(remember="user_web_host")
            elif message.action in {"approve_user", "approve_project", "approve_local"}:
                remember = {
                    "approve_user": "user_permission",
                    "approve_project": "project_permission",
                    "approve_local": "local_permission",
                }[message.action]
                result = ApprovalDecision.approve(remember=remember)  # type: ignore[arg-type]
            else:
                result = ApprovalDecision.approve() if message.action == "approve" else ApprovalDecision.deny()
        elif request.kind == DecisionKind.QUESTION:
            if message.action == "cancel":
                result = {"cancelled": True, "questions": []}
            else:
                try:
                    result = json.loads(message.text or "{}")
                except json.JSONDecodeError:
                    result = {"answer": message.text, "selected": ""}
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
            result = PlanReviewResult(decision, feedback=message.text, next_permission_mode=next_mode)
        elif request.kind == DecisionKind.PROJECT_TRUST:
            result = message.action == "trust"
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
                DecisionKind.PROJECT_TRUST: ComposerMode.PROJECT_TRUST,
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
        host = self.query_one(SecondaryOverlayHost)
        if host.active and await host.handle_key(event):
            event.stop()
            event.prevent_default()
            return
        if event.key == "escape":
            event.stop()
            await self._handle_escape()
            return
        self._reset_escape_gesture()
        bindings = self.tui_config.effective_keybindings()
        previous = set(bindings.get("history_previous", ("up",)))
        following = set(bindings.get("history_next", ("down",)))
        if self.state.composer.completion_items and event.key in previous | following:
            event.stop()
            size = len(self.state.composer.completion_items)
            delta = -1 if event.key in previous else 1
            self.state.composer.completion_index = (self.state.composer.completion_index + delta) % size
            self._sync_completion_overlay()

    async def on_mouse_up(self, _: events.MouseUp) -> None:
        text = self.screen.get_selected_text()
        if text and text != self._last_copied and copy_to_system_clipboard(text):
            self._last_copied = text
            self.state.footer.notice = f"Copied {len(text)} characters"
            await self._refresh_regions(Region.FOOTER)

    async def _handle_escape(self) -> None:
        if self.state.composer.completion_items:
            self._reset_escape_gesture()
            self._clear_completions()
            await self._refresh_regions(Region.COMPOSER)
            return
        if self.broker.current is not None:
            self._reset_escape_gesture()
            request = self.broker.current
            if request.kind == DecisionKind.APPROVAL:
                await self.broker.resolve(request.id, ApprovalDecision.deny())
            elif request.kind == DecisionKind.QUESTION:
                await self.broker.resolve(request.id, {"answer": "", "selected": "", "cancelled": True})
            elif request.kind == DecisionKind.PLAN_REVIEW:
                await self.broker.resolve(request.id, PlanReviewResult(PlanDecision.CANCEL, next_permission_mode=self.permission_mode.value))
            elif request.kind == DecisionKind.PROJECT_TRUST:
                await self.broker.resolve(request.id, False)
            else:
                await self.broker.resolve(request.id, SandboxReviewDecision(False))
            return
        if self.state.navigation.agent_panel_active:
            self._reset_escape_gesture()
            self.state.navigation.agent_panel_active = False
            self.state.navigation.selected_subagent_id = ""
            self.state.navigation.idle_agents_expanded = False
            await self._refresh_regions(Region.AGENT_PANEL)
            return
        if self.state.navigation.view == "agent":
            self._reset_escape_gesture()
            await self._show_main_transcript()
            return
        if self.state.composer.mode == ComposerMode.SHELL and not self.query_one(PromptEditor).text:
            self._reset_escape_gesture()
            self.state.composer.mode = ComposerMode.PROMPT
            self.state.composer.placeholder = "Ask AgentLab, type / for commands"
            await self._refresh_regions(Region.COMPOSER)
            return
        if self._rewind_in_progress:
            return
        editor = self.query_one(PromptEditor)
        gesture = "interrupt" if self.busy else "clear" if editor.text else "rewind"
        now = monotonic()
        if self._escape_gesture != gesture or now - self._interrupt_armed_at > 0.6:
            self._interrupt_armed_at = now
            self._escape_gesture = gesture
            self.state.footer.notice = {
                "interrupt": "Press Esc again to interrupt",
                "clear": "Press Esc again to clear and save the draft",
                "rewind": "Press Esc again to open rewind",
            }[gesture]
            await self._refresh_regions(Region.FOOTER)
            return
        self._reset_escape_gesture()
        if gesture == "interrupt":
            await self.action_cancel_run()
            return
        if gesture == "clear":
            self.submissions.record_history(editor.text, mode=self.state.composer.mode.value)
            self._preserve_composer_mode_once = True
            editor.load_text("")
            self.state.composer.draft = ""
            self.state.footer.notice = "Draft saved to prompt history"
            await self._refresh_regions(Region.COMPOSER | Region.FOOTER)
            return
        await self._open_rewind_candidates()

    def _reset_escape_gesture(self) -> None:
        self._interrupt_armed_at = 0.0
        self._escape_gesture = ""

    def _update_completions(self, text: str, cursor: int | None = None) -> None:
        items: list[dict[str, Any]] = []
        kind = ""
        cursor = len(text) if cursor is None else cursor
        if text.startswith("/agents show "):
            kind = "command_value"
            query = text.removeprefix("/agents show ").lower()
            items = [
                {
                    "label": record.agent_id,
                    "detail": f"{record.status.value} · {record.task[:80]}",
                    "value": f"/agents show {record.agent_id}",
                    "kind": "command_value",
                    "replace_start": 0,
                    "replace_end": cursor,
                }
                for record in reversed(self.store.latest_agents())
                if query in f"{record.agent_id} {record.agent_name} {record.task}".lower()
            ][:8]
        else:
            history = self.submissions.prompt_history.read() if self.submissions.prompt_history is not None else []
            completions = completion_items(
                text=text,
                cursor=cursor,
                cwd=self.cwd,
                commands=self.commands,
                recent_commands=self.tui_config.recent_commands,
                shell_history=[entry.text for entry in history if entry.mode == "shell"],
                agent_definitions=self.runtime.agent_definitions,
            )
            items = [item.to_dict() for item in completions]
            kind = str(items[0]["kind"]) if items else ""
        self.state.composer.completion_kind = kind
        self.state.composer.completion_items = items
        self.state.composer.completion_index = min(self.state.composer.completion_index, max(0, len(items) - 1))

    def _selected_completion(self) -> dict[str, Any] | None:
        items = self.state.composer.completion_items
        if not items:
            return None
        return items[min(self.state.composer.completion_index, len(items) - 1)]

    def _accept_completion(self, *, add_space: bool = False) -> None:
        items = self.state.composer.completion_items
        if not items:
            return
        selected = self._selected_completion()
        if selected is None:
            return
        editor = self.query_one(PromptEditor)
        value, offset = apply_completion(editor.text, selected, add_space=add_space)
        self._clear_completions()
        self._sync_completion_overlay()
        editor.load_text(value)
        self._set_editor_cursor(offset)
        editor.focus()

    def _set_editor_cursor(self, offset: int) -> None:
        editor = self.query_one(PromptEditor)
        offset = max(0, min(len(editor.text), offset))
        before = editor.text[:offset]
        editor.cursor_location = (before.count("\n"), len(before.rsplit("\n", 1)[-1]))
        self.state.composer.cursor_offset = offset

    def _clear_completions(self) -> None:
        self.state.composer.completion_kind = ""
        self.state.composer.completion_items = []
        self.state.composer.completion_index = 0

    async def action_cycle_mode(self) -> None:
        if self.secondary_overlay_active:
            return
        mode = self.runtime.cycle_permission_mode()
        self.state.footer.mode = mode.value
        self.state.footer.notice = ""
        await self._refresh_regions(Region.FOOTER)

    async def action_stash(self) -> None:
        """Toggle the single in-memory Composer stash without polluting history."""

        editor = self.query_one(PromptEditor)
        composer = self.state.composer
        if editor.text.strip():
            composer.stashed_draft = editor.text
            composer.stashed_cursor_offset = cursor_offset(editor.text, editor.cursor_location)
            composer.stashed_mode = composer.mode
            self._preserve_composer_mode_once = True
            editor.load_text("")
            composer.draft = ""
            self.state.footer.notice = "Draft stashed"
        elif composer.stashed_draft:
            composer.mode = composer.stashed_mode
            composer.placeholder = "Run shell command" if composer.mode == ComposerMode.SHELL else "Ask AgentLab, type / for commands"
            editor.load_text(composer.stashed_draft)
            self._set_editor_cursor(composer.stashed_cursor_offset)
            composer.stashed_draft = ""
            composer.stashed_cursor_offset = 0
            self.state.footer.notice = "Draft restored"
        else:
            self.state.footer.notice = "No stashed draft"
        await self._refresh_regions(Region.COMPOSER | Region.FOOTER)

    async def action_history_search(self) -> None:
        if self.state.composer.mode not in {ComposerMode.PROMPT, ComposerMode.SHELL}:
            return
        history = self.submissions.prompt_history
        if history is None:
            return
        mode = self.state.composer.mode.value
        entries = [entry for entry in reversed(history.read()) if entry.mode == mode]
        if not entries:
            self.state.footer.notice = "No prompt history"
            await self._refresh_regions(Region.FOOTER)
            return

        self._open_inline_overlay(
            OverlayRoute("history", "History search", entries=entries, data={"mode": mode}),
            restore_draft=True,
        )

    async def _open_shortcut_help(self) -> None:
        self._open_inline_overlay(
            OverlayRoute("help", "Composer shortcuts", data={"bindings": self.tui_config.effective_keybindings()}),
        )

    async def action_external_editor(self) -> None:
        if self.secondary_overlay_active:
            return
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
        if self.secondary_overlay_active:
            return
        transcript = self.state.displayed_transcript()
        expanded = not transcript.all_steps_expanded
        transcript.all_steps_expanded = expanded
        for entry_id in transcript.visible_ids():
            entry = transcript.entries[entry_id]
            if entry.kind in {
                TranscriptKind.THINKING,
                TranscriptKind.TOOL,
                TranscriptKind.ACTIVITY_GROUP,
                TranscriptKind.COMPACTION,
                TranscriptKind.STEP_SUMMARY,
            }:
                entry.expanded = expanded
                entry.touch()
                row_id = str(entry.metadata.get("presentation_row_id") or "")
                row = transcript.presentation.rows.get(row_id)
                if row is not None:
                    row.expanded = expanded
                    row.touch()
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
        host = self.query_one(SecondaryOverlayHost)
        if host.active:
            if host.current is not None and host.current.kind == "theme":
                host.post_message(SecondaryOverlayHost.ThemeSyntaxToggle())
            return
        self.state.workspace.tasks_expanded = not self.state.workspace.tasks_expanded
        self.state.workspace.pane_visible = True
        await self._refresh_regions(Region.WORKSPACE)

    async def action_undo_latest(self) -> None:
        if self.secondary_overlay_active:
            return
        await self._cmd_undo("latest")

    async def action_open_diff(self) -> None:
        request = self.broker.current
        if request is not None and request.kind == DecisionKind.SANDBOX_REVIEW:
            await self._open_decision_diff(request)
            return
        self._open_inline_overlay(
            OverlayRoute("diff", "Diff review", data={"diff": InlineDiff(title="Diff review", cwd=self.cwd, session=self.store)}),
        )

    async def action_open_subagent(self) -> None:
        agents = self.state.workspace.agent_order
        if not agents:
            self.state.footer.notice = "No subagents to manage"
            await self._refresh_regions(Region.FOOTER)
            return
        await self._open_subagent(agents[-1])

    async def action_toggle_workspace(self) -> None:
        self.state.workspace.pane_visible = not self.state.workspace.pane_visible
        await self._refresh_regions(Region.WORKSPACE)

    async def action_cancel_run(self) -> None:
        if self.secondary_overlay_active and self.query_one(SecondaryOverlayHost).cancel_current_request():
            return
        if self._rewind_in_progress:
            return
        if not self.busy:
            self.exit()
            return
        self.runtime.request_cancel()
        if self.current_task is not None and not self.current_task.done():
            self.current_task.cancel()
        self.state.footer.notice = "Cancelling run"
        await self._refresh_regions(Region.FOOTER)

    async def action_eof_or_quit(self) -> None:
        if self.secondary_overlay_active:
            return
        editor = self.query_one(PromptEditor)
        if self.busy:
            await self.action_cancel_run()
        elif not editor.text:
            self.exit()

    async def _open_decision_diff(self, request: DecisionRequest) -> None:
        review = dict(request.payload.get("diff_review") or {})
        if not review:
            review = {"diff": request.payload.get("diff", ""), "changed_files": request.payload.get("changed_files", [])}
        self._open_inline_overlay(
            OverlayRoute("diff", "Pending sandbox diff", data={"diff": InlineDiff(review, title="Pending sandbox diff")}),
        )

    def _latest_diff(self) -> dict[str, Any] | None:
        return self.store.latest_run_diff()

    async def _open_subagent(self, agent_id: str) -> None:
        detail = self.runtime.load_subagent_detail(agent_id)
        if detail is None:
            await self._add_system(f"Subagent not found: {agent_id}")
            return
        self.push_screen(SubagentScreen(detail))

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
            details = self.runtime.context_details()
        except Exception:
            return
        self.state.footer.context_tokens = int(details["active_tokens"])
        self.state.footer.context_window = int(details["effective_window"])
        self.state.footer.context_remaining = int(details["remaining_tokens"])
        self.state.footer.context_auto_threshold = int(details["auto_compact_threshold"])
        self.state.footer.context_last_compact = str(details["last_compact_type"])

    def _update_active_counts(self) -> None:
        self.state.footer.active_tasks = sum(
            str(item.get("status") or "") in {"pending", "in_progress", "running", "blocked"}
            for item in self.state.workspace.tasks.values()
        )
        self.state.footer.active_agents = sum(
            item.phase in {"queued", "running", "waiting_permission", "paused"}
            for item in self.state.workspace.agents.values()
        )

    def _sync_agent_panel(self) -> None:
        active = self.state.panel_background_agent_ids()
        navigation = self.state.navigation
        if navigation.selected_subagent_id and navigation.selected_subagent_id not in active:
            navigation.selected_subagent_id = ""
            navigation.agent_panel_active = bool(active)
        self.query_one(AgentPanel).sync()

    async def _reset_session_projection(self, *, announce_restore: bool = True) -> None:
        """Rebuild the visual projection after swapping the runtime session."""
        theme = self.state.theme
        self.state = AppState()
        self.state.theme.name = theme.name
        self.state.theme.configured = theme.configured
        self.state.theme.resolved = theme.resolved
        self.state.theme.syntax_highlighting = theme.syntax_highlighting
        self.state.footer = FooterState(
            mode=self.runtime.permission_mode.value,
            model=self.runtime.model,
            cwd=str(self.cwd),
            git_branch=_git_branch(self.cwd),
            session_id=self.store.session_id,
            version=__version__,
            mcp_summary=_mcp_summary(self.runtime.mcp_manager),
        )
        self.streaming = StreamingController(self.state, self._refresh_regions)
        self.submissions = SubmissionController(
            state=self.state,
            runtime=self.runtime,
            launch=self._launch_submission,
            prompt_history=PromptHistoryStore(self.runtime.store.paths),
        )
        self._rebind_components()
        await self._restore_session(announce=announce_restore)
        self._restore_workspace()
        self._refresh_context()
        await self._refresh_regions(Region.TRANSCRIPT | Region.LIVE | Region.WORKSPACE | Region.QUEUE | Region.COMPOSER | Region.FOOTER | Region.AGENT_PANEL)
        self.query_one(PromptEditor).focus()

    def _open_command_panel(
        self,
        title: str,
        items: list[CommandPanelItem],
        on_select: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._open_inline_overlay(OverlayRoute("selector", title, items=items, callback=on_select))

    def _open_resume_session_picker(self, items: list[CommandPanelItem]) -> None:
        self._open_inline_overlay(
            OverlayRoute("resume", "Resume conversation", items=items, callback=self._resume_session),
        )

    async def _select_help_command(self, value: str) -> None:
        editor = self.query_one(PromptEditor)
        command, _ = self.commands.resolve(value)
        editor.load_text(f"/{command.name} " if command is not None and command.argument.hint else f"/{value}")
        editor.focus()

    async def _select_model(self, value: str) -> bool | None:
        if value.startswith("__toggle_favorite__:"):
            selection = selection_from_reference(value.removeprefix("__toggle_favorite__:"))
            added = toggle_favorite_selection(selection)
            route = self.query_one(SecondaryOverlayHost).current
            if route is not None and route.kind == "model_picker":
                replacement = self._model_picker_route(str(route.data.get("scope_profile_id") or "") or None)
                route.items = replacement.items
                route.data.update(replacement.data)
                route.notice = "Added to favorites" if added else "Removed from favorites"
                self.query_one(SecondaryOverlayHost).refresh_view()
            return False
        if value == "__providers_add_custom__":
            self._open_text_input(
                "New custom connection",
                "Connection name",
                provider_id=CUSTOM_PROVIDER_ID,
                field="custom_profile_name",
            )
            return None
        if value.startswith("__providers_official__:"):
            self._open_provider_settings(value.partition(":")[2])
            return None
        if value.startswith("__providers_custom__:"):
            self._open_custom_profile_menu(value.partition(":")[2])
            return None
        if value.startswith("__provider_key__:"):
            self._open_secret(value.partition(":")[2])
            return None
        if value.startswith("__provider_refresh__:"):
            provider_id = value.partition(":")[2]
            _, notice = await self.runtime.refresh_models(provider_id)
            if notice:
                await self._add_system(notice)
            self._open_provider_settings(provider_id)
            return None
        if value == "__model_search__":
            self._open_model_picker()
            return None
        if value.startswith("__profile_search__:"):
            self._open_model_picker(value.partition(":")[2])
            return None
        if value.startswith("__profile_refresh__:"):
            profile_id = value.partition(":")[2]
            _, notice = await self.runtime.refresh_models(CUSTOM_PROVIDER_ID, custom_profile_id=profile_id)
            if notice:
                await self._add_system(notice)
            self._open_custom_profile_menu(profile_id)
            return None
        if value.startswith("__profile_model__:"):
            profile_id = value.partition(":")[2]
            self._open_text_input("Add model ID", "Model ID", provider_id=CUSTOM_PROVIDER_ID, field="model_id", custom_profile_id=profile_id)
            return None
        if value.startswith("__profile_key__:"):
            profile_id = value.partition(":")[2]
            self._open_text_input("Configure custom connection API key", "API key", provider_id=CUSTOM_PROVIDER_ID, field="custom_profile_key", custom_profile_id=profile_id)
            return None
        if value.startswith("__profile_base_url__:"):
            profile_id = value.partition(":")[2]
            self._open_text_input("Configure custom connection Base URL", "https://provider.example/v1", provider_id=CUSTOM_PROVIDER_ID, field="custom_profile_base_url", custom_profile_id=profile_id)
            return None
        if value.startswith("__profile_label__:"):
            profile_id = value.partition(":")[2]
            self._open_text_input("Rename custom connection", "Connection name", provider_id=CUSTOM_PROVIDER_ID, field="custom_profile_label", custom_profile_id=profile_id)
            return None
        if value.startswith("__profile_delete__:"):
            profile_id = value.partition(":")[2]
            profile = get_custom_profile(profile_id)
            self._open_command_panel(
                f"Delete {profile.label}?",
                [
                    CommandPanelItem("Cancel", value="__delete_cancel__"),
                    CommandPanelItem("Delete connection", value=f"__profile_delete_confirm__:{profile_id}", detail="Credentials, model cache, favorites, and recent models will be removed."),
                ],
                self._select_model,
            )
            return None
        if value == "__delete_cancel__":
            self.query_one(SecondaryOverlayHost).dismiss_current()
            return False
        if value.startswith("__profile_delete_confirm__:"):
            profile_id = value.partition(":")[2]
            profile = get_custom_profile(profile_id)
            delete_custom_profile(profile_id)
            invalidated = self.runtime.invalidate_deleted_custom_profile(profile_id)
            if invalidated:
                self.state.footer.model = f"{self.runtime.model} (connection deleted)"
            await self._add_system(f"Deleted custom connection {profile.label}")
            host = self.query_one(SecondaryOverlayHost)
            host.close_all(cancelled=False)
            self.call_after_refresh(self._open_providers)
            return False
        try:
            selection = selection_from_reference(value)
        except ValueError:
            await self._cmd_model(value)
            return None
        self.runtime.set_model(selection)
        self.state.footer.model = self.runtime.model
        await self._add_system(f"model {self.runtime.model}")
        if self.runtime.credential_source == "missing":
            if selection.provider_id == CUSTOM_PROVIDER_ID:
                self._open_text_input(
                    "Configure custom connection API key",
                    "API key",
                    provider_id=CUSTOM_PROVIDER_ID,
                    field="custom_profile_key",
                    custom_profile_id=selection.custom_profile_id or "",
                )
            else:
                self._open_secret(selection.provider_id)
        return None

    def _open_secret(self, provider_id: str, *, custom_profile_id: str = "") -> None:
        label = _provider_label(provider_id)
        self.query_one(SecondaryOverlayHost).open(
            OverlayRoute("secret", f"Configure {label} API key", data={"provider_id": provider_id, "custom_profile_id": custom_profile_id, "field": "api_key"})
        )

    def _open_text_input(self, title: str, placeholder: str, *, provider_id: str, field: str, custom_profile_id: str = "") -> None:
        self.query_one(SecondaryOverlayHost).open(
            OverlayRoute("secret", title, data={"provider_id": provider_id, "custom_profile_id": custom_profile_id, "field": field, "placeholder": placeholder})
        )

    def _open_providers(self) -> None:
        self._open_command_panel("Providers", self._provider_items(), self._select_model)

    def _provider_items(self) -> list[CommandPanelItem]:
        items = [
            CommandPanelItem("Official OpenAI", value=f"__providers_official__:{OPENAI_PROVIDER_ID}", detail=self._provider_detail(OPENAI_PROVIDER_ID, "Responses API · GPT models")),
            CommandPanelItem("Official DeepSeek", value=f"__providers_official__:{DEEPSEEK_PROVIDER_ID}", detail=self._provider_detail(DEEPSEEK_PROVIDER_ID, "OpenAI-compatible Chat Completions")),
        ]
        for profile in list_custom_profiles():
            items.append(
                CommandPanelItem(
                    f"Custom {profile.label}",
                    value=f"__providers_custom__:{profile.id}",
                    detail=f"Responses endpoint · API key: {credential_status(CUSTOM_PROVIDER_ID, custom_profile_id=profile.id, cwd=self.cwd)}",
                    group="Custom connections",
                )
            )
        items.append(CommandPanelItem("Add custom connection", value="__providers_add_custom__", detail="Name, Responses Base URL, and API key"))
        return items

    def _open_provider_picker(self) -> None:
        """Compatibility alias for startup paths that used the old picker."""

        self._open_providers()

    def _provider_detail(self, provider_id: str, protocol: str) -> str:
        current = "current · " if self.runtime.model_selection.provider_id == provider_id else ""
        return f"{current}{protocol} · API key: {credential_status(provider_id, cwd=self.cwd)}"

    def _open_provider_settings(self, provider_id: str) -> None:
        if provider_id not in {OPENAI_PROVIDER_ID, DEEPSEEK_PROVIDER_ID}:
            return
        items = [
            CommandPanelItem("Search models", value="__model_search__", detail="Open the global model search"),
            CommandPanelItem("Configure API key", value=f"__provider_key__:{provider_id}", detail=f"current source: {credential_status(provider_id, cwd=self.cwd)}"),
        ]
        if provider_id == OPENAI_PROVIDER_ID:
            items.append(CommandPanelItem("Refresh models", value=f"__provider_refresh__:{provider_id}", detail="Fetch models visible to this API key"))
        self._open_command_panel(f"Provider · {_provider_label(provider_id)}", items, self._select_model)

    def _open_custom_profile_menu(self, profile_id: str) -> None:
        profile = get_custom_profile(profile_id)
        items = [
            CommandPanelItem("Search this connection", value=f"__profile_search__:{profile.id}", detail="Search only models cached for this connection"),
            CommandPanelItem("Refresh models", value=f"__profile_refresh__:{profile.id}", detail="Fetch models visible to this connection API key"),
            CommandPanelItem("Add model ID", value=f"__profile_model__:{profile.id}", detail="Keep a model missing from this connection catalog"),
            CommandPanelItem("Rename connection", value=f"__profile_label__:{profile.id}", detail=profile.label),
            CommandPanelItem("Configure Base URL", value=f"__profile_base_url__:{profile.id}", detail=profile.base_url or "not configured"),
            CommandPanelItem("Configure API key", value=f"__profile_key__:{profile.id}", detail=f"current source: {credential_status(CUSTOM_PROVIDER_ID, custom_profile_id=profile.id, cwd=self.cwd)}"),
            CommandPanelItem("Delete connection", value=f"__profile_delete__:{profile.id}", detail="Remove this connection and its local model state"),
        ]
        self._open_command_panel(f"Custom · {profile.label}", items, self._select_model)

    def _open_model_picker(self, profile_id: str | None = None) -> None:
        self._open_inline_overlay(self._model_picker_route(profile_id))

    def _model_picker_route(self, profile_id: str | None = None) -> OverlayRoute:
        models = all_models(
            provider_id=CUSTOM_PROVIDER_ID if profile_id else None,
            custom_profile_id=profile_id,
        )
        items: list[CommandPanelItem] = []
        by_key: dict[str, CommandPanelItem] = {}
        for spec in models:
            selection = ModelSelection(spec.provider_id, spec.model_id, custom_profile_id=spec.custom_profile_id)
            item = self._model_panel_item(selection, spec)
            items.append(item)
            by_key[selection.key] = item
        favorites, recent = load_model_picker_state()
        current = self.runtime.model_selection
        empty_items: list[CommandPanelItem] = []
        current_item = by_key.get(current.key)
        if current_item is not None:
            empty_items.append(replace(current_item, group="Current"))
        else:
            empty_items.append(CommandPanelItem(f"{current.model_id} · connection unavailable", detail="Choose another model before sending a request.", disabled=True, group="Current"))
        seen = {current.key}
        for group, selections in (("Favorites", favorites), ("Recent", recent)):
            for selection in selections:
                if selection.key in seen or (profile_id and selection.custom_profile_id != profile_id):
                    continue
                item = by_key.get(selection.key)
                if item is not None:
                    empty_items.append(replace(item, group=group))
                    seen.add(selection.key)
        return OverlayRoute(
            "model_picker",
            "Select model",
            items=items,
            callback=self._select_model,
            data={
                "empty_items": empty_items,
                "scope_profile_id": profile_id or "",
                "filter_placeholder": "Search models, providers, or connections",
            },
        )

    def _model_panel_item(self, selection: ModelSelection, spec: Any) -> CommandPanelItem:
        if spec.provider_id == OPENAI_PROVIDER_ID:
            source = "Official OpenAI"
        elif spec.provider_id == DEEPSEEK_PROVIDER_ID:
            source = "Official DeepSeek"
        else:
            source = f"Custom {spec.custom_profile_label or selection.custom_profile_id or 'connection'}"
        current = "current · " if selection.key == self.runtime.model_selection.key else ""
        detail = f"{current}{spec.model_id} · {', '.join(option.label for option in spec.effort_options)} · API key: {credential_status(spec.provider_id, custom_profile_id=spec.custom_profile_id, cwd=self.cwd)}"
        return CommandPanelItem(
            f"{spec.label} · {source}",
            value=selection_to_reference(selection),
            detail=detail,
            source_label=source,
        )

    async def _select_config(self, value: str) -> None:
        if value == "theme":
            await self._cmd_theme("")
            return
        if value == "syntax":
            await self._cmd_config_syntax("off" if self.tui_config.syntax_highlighting else "on")
            return
        editor = self.query_one(PromptEditor)
        editor.load_text(f"/config {value} ")
        editor.focus()

    async def _select_theme(self, value: str) -> None:
        await self._cmd_theme(value)

    async def _select_mcp(self, value: str) -> None:
        action, _, server = value.partition(":")
        if action == "tools":
            await self._cmd_mcp(f"tools {server}")
        elif action == "refresh":
            await self._cmd_mcp(f"refresh {server}")

    async def _select_agent(self, value: str) -> None:
        await self._cmd_agents(f"show {value}")

    def _reload_skills(self) -> None:
        self.commands.unregister_source(CommandSource.USER_SKILL)
        self.commands.unregister_source(CommandSource.PROJECT_SKILL)
        builtin_names = {item.name for item in self.commands.all()}
        self.skills = SkillCatalog.load(self.cwd, builtin_names=builtin_names)
        for skill in self.skills.skills.values():
            async def run(arguments: str, loaded: LoadedSkill = skill) -> None:
                await self._cmd_skill(loaded, arguments)
            try:
                self.commands.register_spec(skill.command_spec().model_copy(update={"handler": run}))
            except ValueError as exc:
                self.skills.diagnostics.append(SkillDiagnostic(skill.path, str(exc)))

    async def _cmd_skill(self, skill: LoadedSkill, arguments: str) -> None:
        try:
            workflow = skill.render(arguments)
        except ValueError as exc:
            await self._add_system(str(exc))
            return
        raw = f"/{skill.name}{' ' + arguments if arguments else ''}"
        submission = PromptSubmission(
            display_text=raw,
            model_text="Follow this user-invoked AgentLab workflow.\n\n" + workflow,
            message_metadata={"slash_command": skill.name, "command_source": skill.source.value},
            tool_allowlist=skill.tool_allowlist,
        )
        await self.submissions.submit_submission(submission)

    def _register_commands(self) -> None:
        register = self.commands.register
        register("help", "Browse commands and workflows", self._cmd_help, category="Session", kind=CommandKind.PANEL)
        register("clear", "Start a fresh resumable session", self._cmd_clear, aliases=("reset", "new"), category="Session")
        register("resume", "Resume a previous conversation", self._cmd_resume, aliases=("continue",), argument_hint="[SESSION_ID]", category="Session", kind=CommandKind.PANEL)
        register("rename", "Rename the current session", self._cmd_rename, argument_hint="TITLE", argument_required=True, category="Session")
        register("status", "Show runtime status", self._cmd_status, category="Session")
        register("exit", "Exit AgentLab", self._cmd_exit, category="Session")
        register("config", "Open configuration controls", self._cmd_config, aliases=("settings",), category="Configuration", kind=CommandKind.PANEL)
        register("model", "Show or set the session model", self._cmd_model, argument_hint="[NAME]", category="Configuration", kind=CommandKind.PANEL)
        register("providers", "Manage official providers and custom connections", self._cmd_providers, category="Configuration", kind=CommandKind.PANEL)
        register("effort", "Choose the current model's reasoning level", self._cmd_effort, argument_hint="[off|low|high|xhigh|max|auto]", category="Configuration", kind=CommandKind.PANEL)
        register("theme", "Choose a visual color theme", self._cmd_theme, argument_hint="[claude|codex|opencode|dracula|kimi]", category="Configuration", kind=CommandKind.PANEL)
        register("permissions", "Manage permission mode and rules", self._cmd_permissions, aliases=("allowed-tools",), category="Configuration", kind=CommandKind.PANEL)
        register("mcp", "Inspect MCP servers and tools", self._cmd_mcp, argument_hint="[refresh|tools]", category="Configuration", kind=CommandKind.PANEL)
        register("doctor", "Run local configuration checks", self._cmd_doctor, category="Configuration")
        register("plan", "Enter plan mode or inspect the current plan", self._cmd_plan, argument_hint="[show|open]", category="Context")
        register("goal", "Set, inspect, or clear the active session goal", self._cmd_goal, argument_hint="[CONDITION|clear]", category="Context")
        register("context", "Inspect context usage and compaction", self._cmd_context, category="Context", kind=CommandKind.PANEL)
        register("compact", "Compact or inspect context", self._cmd_compact, argument_hint="[list|show|FOCUS]", category="Context")
        register("memory", "Manage project instruction files", self._cmd_memory, argument_hint="[AGENTS.md]", category="Context", kind=CommandKind.PANEL)
        register("diff", "Review current Git and session diffs", self._cmd_diff, category="Context", kind=CommandKind.PANEL)
        register("init", "Create or update project instructions", self._cmd_init, category="Work")
        register("tasks", "List backend tasks and shell jobs", self._cmd_tasks, category="Work", kind=CommandKind.PANEL)
        register("bashes", "Open shell jobs", self._cmd_bashes, category="Work", kind=CommandKind.PANEL)
        register("sandbox", "Inspect Bash sandbox policy", self._cmd_sandbox, category="Configuration", kind=CommandKind.PANEL)
        register("agents", "Inspect or control subagents", self._cmd_agents, argument_hint="[show|stop|run]", category="Work", kind=CommandKind.PANEL)
        register("subtask", "Fork the current context into a background subagent", self._cmd_subtask, argument_hint="PROMPT", argument_required=True, category="Work", source=CommandSource.AGENTLAB)
        register("skills", "Browse AgentLab Markdown workflows", self._cmd_skills, argument_hint="[reload]", category="Work", kind=CommandKind.PANEL)
        register("undo", "Undo an apply transaction", self._cmd_undo, argument_hint="[latest|ID]", category="AgentLab", source=CommandSource.AGENTLAB)
        register("rewind", "Restore a previous message checkpoint", self._cmd_rewind, argument_hint="[MESSAGE_OR_CHECKPOINT]", category="AgentLab", kind=CommandKind.PANEL, source=CommandSource.AGENTLAB)
        register("recovery", "Resolve blocked workspace transactions", self._cmd_recovery, category="AgentLab", kind=CommandKind.PANEL, source=CommandSource.AGENTLAB)
        register("parallel", "Run explicit parallel research", self._cmd_parallel, argument_hint="research ...", category="AgentLab", source=CommandSource.AGENTLAB)
        register("steer", "Send an immediate direction to the running agent", self._cmd_steer, argument_hint="MESSAGE", argument_required=True, category="AgentLab", source=CommandSource.AGENTLAB)
        register("vim", "Enable or disable Vim input mode", self._cmd_vim, argument_hint="[on|off]", category="Configuration")
        register("btw", "Ask an ephemeral side question", self._cmd_btw, argument_hint="[QUESTION]", category="Session")
        for name, description, reason in (
            ("hooks", "Inspect hook configuration", "Hook execution is not implemented yet."),
            ("statusline", "Configure a status line", "AgentLab has no external status-line protocol yet."),
            ("cost", "Show provider cost", "The active provider does not expose a reliable pricing catalog yet."),
            ("export", "Export the current conversation", "Transcript export formats are not implemented yet."),
            ("add-dir", "Add another workspace directory", "Additional writable workspace roots need an explicit safety design."),
            ("files", "List files in active context", "Per-turn context file accounting is not implemented yet."),
            ("plugin", "Manage AgentLab plugins", "Plugin packaging is outside the current extension scope."),
        ):
            async def placeholder(_: str, feature: str = name, detail: str = reason) -> None:
                self._open_command_panel(feature, [CommandPanelItem(feature, detail=detail, disabled=True)])

            register(
                name,
                description,
                placeholder,
                category="Planned",
                kind=CommandKind.PLACEHOLDER,
                availability=CommandAvailability.PLANNED,
                disabled_reason=reason,
            )

    async def _cmd_help(self, _: str) -> None:
        items = [
            CommandPanelItem(
                item.label,
                value=item.name,
                detail=(item.description + (" · planned" if not item.implemented else "")),
                disabled=not item.implemented,
            )
            for item in self.commands.all()
        ]
        self._open_command_panel("Commands", items, self._select_help_command)

    async def _cmd_clear(self, _: str) -> None:
        await self.broker.cancel_all()
        await self.runtime.start_new_session()
        self._clear_background_completions()
        await self._reset_session_projection()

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
            await self._add_system("Plan: none" if plan is None else f"Plan {plan.slug}\n{plan.title}\n{plan.status}\n{plan.markdown}")
            return
        if rest == "open":
            plan = self.store.latest_plan()
            await self._add_system("Plan file: none" if plan is None else str(self.store.plans.read(plan.slug).path))
            return

    async def _cmd_goal(self, rest: str) -> None:
        value = rest.strip()
        if value == "clear":
            goal = self.store.clear_goal(reason="cleared by user")
            await self._add_system("Goal cleared" if goal else "No active Goal")
            return
        goal = self.store.current_goal()
        if not value:
            if goal is None:
                await self._add_system("Goal: none")
                return
            await self._add_system(
                f"Goal {goal.goal_id} [{goal.status.value}]\n{goal.condition}\n"
                f"started {goal.started_at} · evaluations {goal.evaluated_turns} · token spend {goal.token_spend}\n"
                f"last verdict {goal.last_verdict.value if goal.last_verdict else 'none'} · {goal.last_reason or 'none'}"
            )
            return
        try:
            goal = self.store.set_goal(value)
        except ValueError as exc:
            await self._add_system(str(exc))
            return
        await self._add_system(f"Goal set: {goal.condition}")
        await self.submissions.submit(
            "Begin working toward the active Goal.",
            message_metadata={"synthetic": True, "source": "goal_set", "goal_id": goal.goal_id},
        )
        self.runtime.set_permission_mode(PermissionMode.PLAN)
        self.state.footer.mode = PermissionMode.PLAN.value
        if rest:
            await self.submissions.submit(rest)
        else:
            await self._add_system("mode plan")

    async def _cmd_model(self, rest: str) -> None:
        command = rest.strip()
        if command == "refresh":
            _, notice = await self.runtime.refresh_models()
            await self._add_system(notice or "Model catalog refreshed")
            return
        if command:
            try:
                self.runtime.set_model(command)
            except (ValueError, RuntimeError) as exc:
                await self._add_system(str(exc))
                return
            self.state.footer.model = self.runtime.model
            await self._add_system(f"model {self.runtime.model}")
            if self.runtime.credential_source == "missing":
                if self.runtime.model_selection.provider_id == CUSTOM_PROVIDER_ID:
                    self._open_text_input(
                        "Configure custom connection API key",
                        "API key",
                        provider_id=CUSTOM_PROVIDER_ID,
                        field="custom_profile_key",
                        custom_profile_id=self.runtime.model_selection.custom_profile_id or "",
                    )
                else:
                    self._open_secret(self.runtime.model_selection.provider_id)
            return
        self._open_model_picker()

    async def _cmd_providers(self, _: str) -> None:
        self._open_providers()

    async def _cmd_effort(self, rest: str) -> None:
        value = rest.strip().lower()
        if value == "auto":
            value = ""
        if value:
            try:
                selection = self.runtime.set_effort(value)
            except (ValueError, RuntimeError) as exc:
                await self._add_system(str(exc))
                return
            await self._add_system(f"effort {selection.effort or 'auto'}")
            return
        spec = resolve_model(
            self.runtime.model,
            self.runtime.model_selection.provider_id,
            custom_profile_id=self.runtime.model_selection.custom_profile_id,
        )
        self._open_command_panel(
            f"Effort · {spec.label}",
            [CommandPanelItem(option.label, value=option.id, detail=f"{option.detail} · effective: {option.effective_label}") for option in spec.effort_options],
            self._select_effort,
        )

    async def _select_effort(self, value: str) -> None:
        await self._cmd_effort(value)

    async def _cmd_resume(self, rest: str) -> None:
        session_id = rest.strip()
        if not session_id:
            sessions = [summary for summary in self.runtime.list_sessions() if summary.session_id != self.store.session_id]
            items = [
                CommandPanelItem(
                    summary.title,
                    value=summary.session_id,
                    detail=f"v{summary.schema_version} · {summary.session_id} · updated {summary.updated_at[:19].replace('T', ' ')}",
                )
                for summary in sessions
            ]
            if not items:
                await self._add_system("No previous sessions in this workspace.")
                return
            self._open_resume_session_picker(items)
            return
        await self._resume_session(session_id)

    async def _resume_session(self, session_id: str) -> None:
        """Switch runtime storage first, then rebuild every session-derived TUI view."""
        await self.broker.cancel_all()
        summary = next((item for item in self.runtime.list_sessions() if item.session_id == session_id), None)
        if summary is not None and summary.schema_version != self.runtime.store.schema_version:
            try:
                events = self.runtime.view_legacy_session(session_id)
            except Exception as exc:
                await self._add_system(f"legacy viewer failed: {_safe_error(exc)}")
                return
            messages = [event for event in events if event.type == "message"]
            self._open_command_panel(
                f"Legacy v{summary.schema_version} · {summary.title}",
                [
                    CommandPanelItem(
                        str(event.payload.get("role") or "message"),
                        detail=str(event.payload.get("content") or "")[:500],
                        disabled=True,
                    )
                    for event in messages
                ] or [CommandPanelItem("No messages", disabled=True)],
            )
            return
        try:
            await self.runtime.switch_session(session_id)
        except FileNotFoundError as exc:
            await self._add_system(str(exc))
            return
        self._clear_background_completions()
        await self._reset_session_projection()

    def _rebind_components(self) -> None:
        for widget_type in (TranscriptView, ActivityPane, WorkspacePane, QueuePane, ComposerSlot, AgentPanel, CompletionMenu, TwoLineFooter):
            widget = self.query_one(widget_type)
            widget.state = self.state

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

    async def _cmd_steer(self, rest: str) -> None:
        text = rest.strip()
        if not text:
            await self._add_system("usage: /steer MESSAGE")
            return
        if self.runtime.request_steer(text):
            await self._add_system("Steer sent to the active run")
        else:
            await self._add_system("No active run to steer")

    async def _cmd_vim(self, rest: str) -> None:
        value = rest.strip().casefold()
        if value not in {"", "on", "off"}:
            await self._add_system("usage: /vim [on|off]")
            return
        composer = self.state.composer
        if not value:
            await self._add_system(f"vim {'on' if composer.vim_enabled else 'off'}")
            return
        composer.vim_enabled = value == "on"
        composer.vim_mode = VimMode.NORMAL if composer.vim_enabled else VimMode.INSERT
        self.tui_config.vim_mode = composer.vim_enabled
        try:
            self.tui_config.save()
        except OSError:
            pass
        editor = self.query_one(PromptEditor)
        editor.set_class(composer.vim_enabled, "vim-enabled")
        editor.set_class(composer.vim_mode == VimMode.NORMAL, "vim-normal")
        self.state.footer.notice = f"Vim mode {'enabled' if composer.vim_enabled else 'disabled'}"
        await self._refresh_regions(Region.COMPOSER | Region.FOOTER)

    async def _cmd_btw(self, rest: str) -> None:
        self._open_btw(rest.strip())

    def _open_btw(self, question: str = "") -> None:
        if self._btw_task is not None and not self._btw_task.done():
            self.state.footer.notice = "A side question is already running"
            return

        self._open_inline_overlay(
            OverlayRoute("btw", "By the way", data={"turns": [], "partial": "", "busy": False}),
            restore_draft=True,
        )
        if question:
            self.call_after_refresh(
                lambda: self.query_one(SecondaryOverlayHost).post_message(SecondaryOverlayHost.BtwQuestion(question))
            )

    def _cancel_btw(self) -> None:
        if self._btw_task is not None and not self._btw_task.done():
            self._btw_task.cancel()
        self._btw_task = None

    async def _run_btw_question(self, question: str, previous: list[tuple[str, str]]) -> None:
        try:
            async for event in self.runtime.stream_side_question(question, turns=previous):
                host = self.query_one(SecondaryOverlayHost)
                if not host.active or host.current is None or host.current.kind != "btw":
                    return
                if event.type == "delta":
                    host.append_btw_delta(event.content)
                elif event.type == "completed":
                    host.finish_btw()
                elif event.type == "error":
                    host.finish_btw(error=event.error)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            host = self.query_one(SecondaryOverlayHost)
            if host.active and host.current is not None and host.current.kind == "btw":
                host.finish_btw(error=_safe_error(exc))
        finally:
            if self._btw_task is asyncio.current_task():
                self._btw_task = None

    async def _cmd_init(self, _: str) -> None:
        await self.submissions.submit("Create or update AGENTS.md with concise project instructions for future coding agents.")

    async def _cmd_status(self, _: str) -> None:
        active, window = self.runtime.context_usage()
        await self._add_system(
            f"cwd {self.cwd}\nmodel {self.model}\neffort {self.runtime.effort}\ncredential {self.runtime.credential_source}\nmode {self.permission_mode.value}\n"
            f"session {self.store.session_id}\ncontext {active:,}/{window:,}\n"
            f"queue {len(self.state.queue.items)}\ntasks {len(self.state.workspace.tasks)}\nagents {len(self.state.workspace.agents)}"
        )

    async def _cmd_diff(self, rest: str) -> None:
        if rest:
            await self._add_system("usage: /diff")
            return
        await self.action_open_diff()

    async def _cmd_context(self, _: str) -> None:
        details = self.runtime.context_details()
        records = self.store.list_compactions()
        context_line = (
            f"effective window {details['effective_window']:,}; active {details['active_tokens']:,}; "
            f"remaining {details['remaining_tokens']:,}"
        )
        self._open_command_panel(
            "Context",
            [
                CommandPanelItem("Context usage", detail=context_line, disabled=True),
                CommandPanelItem(
                    "Compaction thresholds",
                    detail=(
                        f"auto {details['auto_compact_threshold']:,}; warning {details['warning_threshold']:,}; "
                        f"blocking {details['blocking_threshold']:,}"
                    ),
                    disabled=True,
                ),
                CommandPanelItem(
                    "Automatic compaction",
                    detail=f"{details['until_auto_percent']}% until auto-compact",
                    disabled=True,
                ),
                CommandPanelItem(
                    "Prompt sources",
                    detail=", ".join(details["prompt_diagnostics"].get("prompt_section_ids", [])) or "none",
                    disabled=True,
                ),
                CommandPanelItem("Last compact", detail=details["last_compact_type"], disabled=True),
                CommandPanelItem("Compactions", detail=str(len(records)), disabled=True),
                CommandPanelItem("Compact now", value="compact", detail="generate a model handoff summary"),
            ],
            lambda value: self._cmd_compact("") if value == "compact" else self._cmd_context(""),
        )

    async def _cmd_memory(self, rest: str) -> None:
        allowed = ("AGENTS.md",)
        create, _, requested = rest.partition(" ")
        if create == "create":
            if requested not in allowed:
                await self._add_system("usage: /memory create AGENTS.md")
                return
            path = resolve_workspace_path(self.cwd, requested)
            if path.exists():
                await self._add_system(f"{requested} already exists.")
                return
            command = configured_editor(self.tui_config)
            if not command:
                await self._add_system("Set $VISUAL, $EDITOR, or /config editor COMMAND before creating project memory.")
                return
            try:
                argv = shlex.split(command)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# Project instructions\n", encoding="utf-8")
                with self.suspend():
                    completed = subprocess.run([*argv, str(path)], cwd=self.cwd, check=False)
                await self._add_system(
                    f"Created {requested}" if completed.returncode == 0 else f"Editor exited with status {completed.returncode}; {requested} was created."
                )
            except (OSError, ValueError) as exc:
                await self._add_system(f"Could not create project memory: {_safe_error(exc)}")
            return
        if rest:
            if rest not in allowed:
                await self._add_system("usage: /memory AGENTS.md | /memory create AGENTS.md")
                return
            path = resolve_workspace_path(self.cwd, rest)
            if not path.exists():
                await self._add_system(f"{rest} does not exist. Select it from /memory only when ready to create it.")
                return
            await self._add_system(f"Project instruction file: {path}")
            return
        self._open_command_panel(
            "Project memory",
            [
                CommandPanelItem(name, value=name, detail="loaded when present" if resolve_workspace_path(self.cwd, name).exists() else "not created")
                for name in allowed
            ],
            lambda value: self._cmd_memory(value),
        )

    async def _cmd_permissions(self, rest: str) -> None:
        parts = rest.split(maxsplit=3)
        if len(parts) == 4 and parts[0] in {"add", "remove"} and parts[1] in {"user", "project", "local"}:
            try:
                action = PermissionRuleAction(parts[2])
                if parts[0] == "add":
                    path = persist_permission_rule(self.cwd, scope=parts[1], action=action, rule=parts[3])
                    message = f"Added {action.value} rule in {path}"
                else:
                    removed = remove_permission_rule(self.cwd, scope=parts[1], action=action, rule=parts[3])
                    message = "Removed permission rule" if removed else "Permission rule was not found"
                self.runtime.reload_configuration()
                await self._add_system(message)
            except (ValueError, OSError) as exc:
                await self._add_system(f"Permission update failed: {_safe_error(exc)}")
            return
        if rest:
            await self._cmd_mode(rest)
            return
        context = self.runtime.run_config.permission_context
        rules = getattr(context, "rules", None)
        detail = "no persisted rules" if rules is None else f"{len(rules.allow)} allow, {len(rules.ask)} ask, {len(rules.deny)} deny"
        sources = ", ".join(getattr(context, "settings_sources", ()) or ()) or "defaults"
        trusted = bool(getattr(context, "project_trusted", False))
        digest = str(getattr(context, "project_settings_digest", ""))[:16]
        ignored = list(getattr(context, "ignored_untrusted_fields", ()) or ())
        sandbox_status = str(getattr(context, "sandbox_backend_status", "unknown") or "unknown")
        self._open_command_panel(
            "Permissions",
            [
                CommandPanelItem(mode.value, value=mode.value, detail="current" if mode == self.permission_mode else "")
                for mode in (PermissionMode.DEFAULT, PermissionMode.ACCEPT_EDITS, PermissionMode.PLAN, PermissionMode.AUTO)
            ]
            + [
                CommandPanelItem("Rules", detail=detail, disabled=True),
                CommandPanelItem("Effective sources", detail=sources, disabled=True),
                CommandPanelItem("Project trust", detail=(f"trusted ({digest})" if trusted else f"restricted ({digest})"), disabled=True),
                CommandPanelItem("Ignored workspace fields", detail=", ".join(ignored) if ignored else "none", disabled=True),
                CommandPanelItem("Shell sandbox", detail=sandbox_status, disabled=True),
            ],
            self._cmd_mode,
        )

    async def _cmd_skills(self, rest: str) -> None:
        if rest == "reload":
            self._reload_skills()
            await self._add_system(f"Skills reloaded: {len(self.skills.skills)} available, {len(self.skills.diagnostics)} diagnostics")
            return
        items = [
            CommandPanelItem(f"/{skill.name}", value=skill.name, detail=f"{skill.source.value}: {skill.frontmatter.description}")
            for skill in self.skills.skills.values()
        ]
        items.extend(CommandPanelItem("Invalid skill", detail=f"{item.path.name}: {item.message}", disabled=True) for item in self.skills.diagnostics)
        self._open_command_panel("Skills", items or [CommandPanelItem("No user-invocable skills", disabled=True)])

    async def _cmd_tasks(self, _: str) -> None:
        tasks = self.store.tasks.list()
        jobs = self.store.shell_jobs.list()
        items = [CommandPanelItem("Tasks", detail=f"{len(tasks)} total", disabled=True)]
        items.extend(CommandPanelItem(item.subject, detail=f"[{item.status}] {item.id}", disabled=True) for item in tasks)
        items.append(CommandPanelItem("Shell Jobs", detail=f"{len(jobs)} total", disabled=True))
        items.extend(
            CommandPanelItem(item.command[:72], value=item.job_id, detail=f"[{item.status}] {item.job_id}")
            for item in jobs
        )
        self._open_command_panel(
            "Tasks",
            items,
            self._select_shell_job,
        )

    async def _cmd_bashes(self, _: str) -> None:
        jobs = self.store.shell_jobs.list()
        self._open_command_panel(
            "Shell Jobs",
            [
                CommandPanelItem(item.command[:72], value=item.job_id, detail=f"[{item.status}] {item.job_id}")
                for item in jobs
            ] or [CommandPanelItem("No shell jobs", disabled=True)],
            self._select_shell_job,
        )

    async def _select_shell_job(self, job_id: str) -> None:
        record = self.store.shell_jobs.read(job_id)
        if record is None:
            await self._add_system(f"Shell job not found: {job_id}")
            return
        output, next_offset, has_more = self.store.shell_jobs.read_output(job_id, offset=0, limit=2_000)
        items = [
            CommandPanelItem("Command", detail=record.command, disabled=True),
            CommandPanelItem("Status", detail=f"{record.status}; pid={record.pid}; exit={record.return_code}", disabled=True),
            CommandPanelItem("Output", detail=output[-500:].replace("\n", " "), disabled=True),
            CommandPanelItem("Artifact", detail=record.output_ref or f"offset={next_offset}; more={has_more}", disabled=True),
        ]
        if record.status in {"queued", "running"}:
            items.append(CommandPanelItem("Stop", value=f"stop:{job_id}", detail="terminate the entire process group"))
        self._open_command_panel("Shell Job", items, self._select_shell_job_action)

    async def _select_shell_job_action(self, value: str) -> None:
        action, _, job_id = value.partition(":")
        if action == "stop" and job_id:
            record = await self.store.shell_jobs.stop(job_id)
            await self._add_system(f"Shell job {job_id}: {record.status if record else 'not found'}")

    async def _cmd_sandbox(self, _: str) -> None:
        shell = shell_config_from_run_config(self.runtime.run_config)
        context = self.runtime.run_config.permission_context
        self._open_command_panel(
            "Sandbox",
            [
                CommandPanelItem("Mode", detail=f"backend={shell.sandbox_backend}; enabled={shell.enabled}; behavior follows {self.permission_mode.value}", disabled=True),
                CommandPanelItem("Filesystem", detail=f"allowWrite={list(shell.filesystem.allow_write) or ['workspace']}; denyWrite={list(shell.filesystem.deny_write)}; denyRead={list(shell.filesystem.deny_read)}", disabled=True),
                CommandPanelItem("Network", detail=f"ports={list(shell.network.allowed_ports)}; allow={list(shell.network.allowed_domains)}; deny={list(shell.network.denied_domains)}; session={sorted(self.runtime.run_config.shell_session_allowed_domains)}", disabled=True),
                CommandPanelItem("Runtime", detail=f"fail-closed; unsandboxedFallback={shell.allow_unsandboxed_fallback}; interactiveStallMs={shell.interactive_stall_ms}; trustedBootstrap={shell.trusted_bootstrap}; projectTrusted={getattr(context, 'project_trusted', False)}", disabled=True),
            ],
        )

    async def _cmd_dock(self, rest: str) -> None:
        target = rest or "toggle"
        if target == "tasks":
            self.state.workspace.tasks_expanded = not self.state.workspace.tasks_expanded
        elif target == "all":
            self.state.workspace.pane_visible = True
            self.state.workspace.tasks_expanded = True
        elif target == "none":
            self.state.workspace.pane_visible = False
        elif target == "toggle":
            self.state.workspace.pane_visible = not self.state.workspace.pane_visible
        else:
            await self._add_system("usage: /dock tasks|all|none|toggle")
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
            micro = self.store.list_microcompactions()
            lines = [f"- {item.compaction_id} {item.strategy} {item.before_tokens}->{item.after_tokens}" for item in records]
            lines.extend(f"- {item.get('compaction_id', 'microcompact')} legacy microcompact (audit) freed={item.get('tokens_freed', 0)}" for item in micro)
            await self._add_system("Compactions:\n" + "\n".join(lines))
            return
        if rest.startswith("show"):
            target = rest.partition(" ")[2] or "latest"
            record = self.store.latest_compaction() if target == "latest" else self.store.get_compaction(target)
            if record is None:
                await self._add_system("Compaction: none")
                return
            warnings = ", ".join(record.restore_warnings or record.quality_warnings) or "none"
            await self._add_system(
                "\n".join(
                    [
                        f"Compaction {record.compaction_id} ({record.strategy})",
                        f"initiation={record.initiation} cause={record.cause} direction={record.direction} phase={record.phase}",
                        f"tokens={record.before_tokens:,}->{record.after_tokens:,} freed={record.tokens_freed:,} summary={record.summary_tokens:,}",
                        f"messages={record.messages_summarized} source={len(record.source_message_ids)} prefix={len(record.preserved_prefix_message_ids)} suffix={len(record.preserved_suffix_message_ids)}",
                        f"projection={record.active_projection}",
                        f"summary_message_id={record.summary_message_id}",
                        f"restore_warning={warnings}",
                        "",
                        record.summary_markdown or record.summary,
                    ]
                )
            )
            return
        await self._launch_compaction(rest)

    async def _cmd_undo(self, rest: str) -> None:
        try:
            record = self.runtime.undo(rest or "latest")
        except Exception as exc:
            await self._add_system(f"undo failed: {_safe_error(exc)}")
            return
        await self._add_system(f"undone {record.transaction_id}")

    async def _cmd_recovery(self, _rest: str) -> None:
        records = self.runtime.recovery_required_transactions()
        if not records:
            await self._add_system("recovery: no blocked workspace transactions")
            return
        self._open_command_panel(
            "Workspace recovery",
            [
                CommandPanelItem(record.transaction_id, value=record.transaction_id, detail=record.error or "unknown mixed workspace state")
                for record in records
            ],
            self._select_recovery_transaction,
        )

    async def _select_recovery_transaction(self, transaction_id: str) -> None:
        self._open_command_panel(
            "Recovery action",
            [
                CommandPanelItem("Keep current workspace", value=transaction_id, detail="does not overwrite files; preserves the journal for audit"),
                CommandPanelItem("Cancel", value="cancel"),
            ],
            self._confirm_recovery_keep_workspace,
        )

    async def _confirm_recovery_keep_workspace(self, transaction_id: str) -> None:
        if transaction_id == "cancel":
            return
        try:
            transaction = self.runtime.resolve_recovery_keep_workspace(transaction_id)
        except Exception as exc:
            await self._add_system(f"recovery failed: {_safe_error(exc)}")
            return
        await self._add_system(f"recovery resolved: kept workspace and retained journal {transaction.transaction_id}")

    async def _cmd_rewind(self, rest: str) -> None:
        parts = rest.split()
        if len(parts) == 2 and parts[1] in {"both", "code", "conversation"}:
            target = self.store.checkpoints.get(parts[0]) or self.store.checkpoint_for_message(parts[0])
            if target is None:
                await self._add_system(f"rewind: checkpoint or message not found: {parts[0]}")
                return
            error = await self._run_rewind(target.checkpoint_id, parts[1])
            if error:
                await self._add_system(error)
            return
        if parts:
            target = self.store.checkpoints.get(parts[0]) or self.store.checkpoint_for_message(parts[0])
            if target is None:
                await self._add_system(f"rewind: checkpoint or message not found: {parts[0]}")
                return
            self._open_rewind_actions(target.checkpoint_id)
            return
        await self._open_rewind_candidates()

    async def _open_rewind_candidates(self) -> None:
        if self._rewind_in_progress:
            return
        try:
            # Claude Code shows the six latest historical user turns in
            # chronological order plus a selected virtual current prompt.
            candidates = list(reversed(self.runtime.list_rewind_candidates()[:6]))
        except Exception as exc:
            await self._add_system(f"rewind: could not list checkpoints: {_safe_error(exc)}")
            return
        candidates.append(RewindCandidate("", "", "", "", "", 0, 0, 0, 0, False))

        self._open_inline_overlay(
            OverlayRoute(
                "rewind",
                "Rewind",
                candidates=candidates,
                callback=self._open_rewind_actions,
                selected=len(candidates) - 1,
                data={"description": "Restore the code and/or conversation to the point before..."},
            ),
        )

    async def _select_rewind_checkpoint(self, checkpoint_id: str) -> None:
        self._open_rewind_actions(checkpoint_id)

    def _open_rewind_actions(self, checkpoint_id: str) -> None:
        try:
            candidate = next(item for item in self.runtime.list_rewind_candidates() if item.checkpoint_id == checkpoint_id)
        except Exception as exc:
            host = self.query_one(SecondaryOverlayHost)
            if host.current is not None:
                host.current.notice = f"Message not found: {_safe_error(exc)}"
                host.refresh_view()
            return
        items = [
            CommandPanelItem("Restore conversation", value="conversation"),
        ]
        if candidate.has_code_changes:
            items = [
                CommandPanelItem("Restore code and conversation", value="both"),
                *items,
                CommandPanelItem("Restore code", value="code"),
            ]
        items.extend(
            [
                CommandPanelItem("Summarize from here", value="summarize"),
                CommandPanelItem("Never mind", value="nevermind"),
            ]
        )
        self._open_inline_overlay(
            OverlayRoute(
                "rewind_confirm",
                "Rewind",
                items=items,
                callback=self._select_rewind_action,
                data={"candidate": candidate, "checkpoint_id": checkpoint_id},
            )
        )

    async def _select_rewind_action(self, mode: str) -> bool:
        host = self.query_one(SecondaryOverlayHost)
        route = host.current
        if route is None or route.kind != "rewind_confirm":
            return False
        checkpoint_id = str(route.data.get("checkpoint_id") or "")
        candidate = route.data.get("candidate")
        if not checkpoint_id or not isinstance(candidate, RewindCandidate):
            route.notice = "Message not found."
            host.refresh_view()
            return False
        if mode == "nevermind":
            host.dismiss_current()
            return False
        if mode == "summarize":
            self.query_one(SecondaryOverlayHost).close_all(cancelled=False)
            await self._launch_compaction(direction="from", pivot_message_id=candidate.message_id)
            return False
        error = await self._run_rewind(checkpoint_id, mode)
        if error:
            route.notice = error
            host.refresh_view()
            return False
        return True

    async def _run_rewind(self, target: str, mode: str) -> str | None:
        if self._rewind_in_progress:
            return "Rewind is already in progress."
        self._rewind_in_progress = True
        try:
            result = await self.runtime.rewind(target, mode=mode)
        except Exception as exc:
            return f"Failed to restore: {_safe_error(exc)}"
        else:
            if mode in {"both", "conversation"}:
                await self._reset_session_projection(announce_restore=False)
                replay_input = result.get("replay_input")
                if isinstance(replay_input, str):
                    editor = self.query_one(PromptEditor)
                    editor.load_text(replay_input)
                    editor.focus()
            return None
        finally:
            self._rewind_in_progress = False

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
        if parts and parts[0] == "merge" and len(parts) > 1:
            result = await self.runtime.merge_subagent(parts[1])
            await self._add_system(result.content)
            return
        if parts and parts[0] == "discard" and len(parts) > 1:
            ok = await self.runtime.discard_subagent(parts[1])
            await self._add_system(f"discarded subagent worktree {parts[1]}" if ok else f"unable to discard subagent worktree {parts[1]}")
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
            lines.extend(f"- [{item.status}] {item.agent_id} {item.task}" for item in records)
        team = self.store.current_team()
        if team is not None and team.enabled:
            lines.append(f"Team {team.team_id} [{team.team_status}] ({team.display_mode}):")
            lines.extend(f"- member {member_id} {team.member_names.get(member_id, '')}".rstrip() for member_id in team.member_ids)
        if profiles.errors:
            lines.append("Errors:")
            lines.extend(f"- {error}" for error in profiles.errors)
        if not rest and records:
            self._open_command_panel(
                "Subagents",
                [CommandPanelItem(item.task or item.agent_name, value=item.agent_id, detail=f"[{item.status}] {item.agent_name}") for item in records],
                self._select_agent,
            )
            return
        await self._add_system("\n".join(lines))

    async def _cmd_subtask(self, rest: str) -> None:
        from agentlab.core.models import AgentIsolation

        value = rest.strip()
        isolation = AgentIsolation.SHARED
        try:
            if value.startswith("--isolation="):
                raw, _, value = value.partition(" ")
                isolation = AgentIsolation(raw.split("=", 1)[1])
            elif value.startswith("--isolation "):
                _, _, remainder = value.partition(" ")
                raw, _, value = remainder.partition(" ")
                isolation = AgentIsolation(raw)
            elif value.startswith("isolation="):
                raw, _, value = value.partition(" ")
                isolation = AgentIsolation(raw.split("=", 1)[1])
            record = await self.runtime.start_fork_subtask(value, isolation=isolation)
        except (ValueError, KeyError) as exc:
            await self._add_system(str(exc))
            return
        await self._add_system(f"started fork subtask {record.agent_id}")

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
            if not statuses:
                await self._add_system("MCP: none")
                return
            if not rest:
                items: list[CommandPanelItem] = []
                for item in statuses:
                    name = str(item.get("name") or "")
                    status = str(item.get("status") or "unknown")
                    transport = str(item.get("transport") or "")
                    items.append(CommandPanelItem(f"{name} tools", value=f"tools:{name}", detail=f"{status} {transport}".strip()))
                    items.append(CommandPanelItem(f"{name} refresh", value=f"refresh:{name}", detail="refresh server metadata"))
                self._open_command_panel("MCP", items, self._select_mcp)
                return
            await self._add_system("MCP:\n" + "\n".join(f"- {item.get('name')}: {item.get('status', 'unknown')}" for item in statuses))
        except Exception as exc:
            await self._add_system(f"MCP failed: {_safe_error(exc)}")

    async def _cmd_doctor(self, _: str) -> None:
        key = self.runtime.credential_source
        parser = shell_parser_diagnostic()
        shell = shell_config_from_run_config(self.runtime.run_config)
        sandbox = shell_sandbox_backend(shell).status()
        permission_context = self.runtime.run_config.permission_context
        ignored_settings = list(getattr(permission_context, "ignored_untrusted_fields", ()) or ())
        violations = [
            violation
            for job in self.store.shell_jobs.list()
            for violation in job.sandbox_violations
        ]
        parser_status = (
            f"ready ({parser.backend})"
            if parser.available
            else f"unavailable ({parser.error_code or 'tree_sitter_failure'}); run uv sync"
        )
        await self._add_system(
            f"Doctor:\n- workspace: {self.cwd}\n- provider: {self.runtime.model_selection.provider_id}\n- model: {self.runtime.model}\n- effort: {self.runtime.effort}\n- API key source: {key}\n"
            f"- shell AST parser: {parser_status}\n- session schema: {self.store.schema_version}\n"
            f"- sandbox: {sandbox.backend} {'available' if sandbox.available else 'unavailable'} ({sandbox.reason})\n"
            f"- sandbox profile: {sandbox.profile_compilation}; capabilities: {', '.join(sandbox.capabilities) or 'none'}\n"
            f"- shell environment: {shell.environment}; fallback: {'on' if shell.allow_unsandboxed_fallback else 'off'}; interactive stall: {shell.interactive_stall_ms}ms; trusted bootstrap: {'on' if getattr(shell, 'trusted_bootstrap', False) else 'off'}\n"
            f"- sandbox network: ports {', '.join(str(port) for port in getattr(shell.network, 'allowed_ports', (80, 443)))}; "
            f"domains {len(shell.network.allowed_domains)} allow / {len(shell.network.denied_domains)} deny\n"
            f"- ignored untrusted sandbox settings: {', '.join(ignored_settings) or 'none'}\n"
            f"- sandbox violations in session: {len(violations)}\n"
            f"- MCP: {len(self.runtime.mcp_manager.server_statuses())} servers\n"
            f"- TUI keybindings: {', '.join(self.tui_config.diagnostics) or 'valid'}"
        )

    async def _cmd_theme(self, rest: str) -> None:
        if not rest:
            self._open_inline_overlay(
                OverlayRoute(
                    "theme",
                    "Theme",
                    items=[
                        CommandPanelItem(
                            ("* " if name == self.tui_config.theme else "  ") + THEME_DETAILS[name][0],
                            value=name.value,
                            detail=THEME_DETAILS[name][1],
                        )
                        for name in ThemeName
                    ],
                    data={
                        "original_theme": self.tui_config.theme,
                        "original_syntax_highlighting": self.state.theme.syntax_highlighting,
                    },
                    selected=list(ThemeName).index(self.tui_config.theme),
                )
            )
            return
        configured = parse_theme_name(rest)
        if configured is None:
            await self._add_system("usage: /theme absolutely|gippity|sesame|dracula|moonlit")
            return
        await self._apply_theme(configured, persist=True)

    async def _apply_theme(self, configured: ThemeName, *, persist: bool) -> None:
        if persist:
            self.tui_config.theme = configured
            self.tui_config.save()
        self.state.theme.name = configured
        self.state.theme.resolved = self._resolved_theme_mode(configured)
        self.theme = _theme_id(configured, self.state.theme.resolved)
        for entry in self.state.transcript.entries.values():
            entry.touch()
        self.state.footer.notice = f"Theme {THEME_DETAILS[configured][0]}" if persist else ""
        await self._refresh_regions(
            Region.TRANSCRIPT | Region.LIVE | Region.WORKSPACE | Region.QUEUE | Region.COMPOSER | Region.FOOTER | Region.AGENT_PANEL
        )

    async def _cmd_editor(self, rest: str) -> None:
        if not rest:
            await self._add_system(f"editor {configured_editor(self.tui_config) or 'not configured'}")
            return
        self.tui_config.editor = "" if rest in {"clear", "default"} else rest
        self.tui_config.save()
        await self._add_system(f"editor {configured_editor(self.tui_config) or 'environment default'}")

    async def _cmd_config_syntax(self, value: str) -> None:
        enabled = value.casefold().strip()
        if enabled not in {"on", "off"}:
            await self._add_system("usage: /config syntax on|off")
            return
        self.tui_config.syntax_highlighting = enabled == "on"
        self.tui_config.save()
        self.state.theme.syntax_highlighting = self.tui_config.syntax_highlighting
        for entry in self.state.transcript.entries.values():
            entry.touch()
        self.state.footer.notice = f"Syntax highlighting {enabled}"
        await self._refresh_regions(Region.TRANSCRIPT | Region.FOOTER)

    async def _cmd_config(self, rest: str) -> None:
        if not rest:
            self._open_command_panel(
                "Configuration",
                [
                    CommandPanelItem("Theme", value="theme", detail=THEME_DETAILS[self.tui_config.theme][0]),
                    CommandPanelItem("External editor", value="editor", detail=configured_editor(self.tui_config) or "environment default"),
                    CommandPanelItem("Syntax highlighting", value="syntax", detail="on" if self.tui_config.syntax_highlighting else "off"),
                ],
                self._select_config,
            )
            return
        key, _, value = rest.partition(" ")
        if key == "theme":
            await self._cmd_theme(value)
        elif key == "editor":
            await self._cmd_editor(value)
        elif key == "syntax":
            await self._cmd_config_syntax(value)
        else:
            await self._add_system("usage: /config theme VALUE | /config editor COMMAND | /config syntax on|off")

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


def _shell_job_notification(payload: dict[str, Any]) -> str:
    job_id = str(payload.get("job_id") or "shell job")
    status = str(payload.get("status") or "completed")
    return_code = payload.get("return_code")
    output_ref = str(payload.get("output_ref") or "")
    suffix = f"; output={output_ref}" if output_ref else ""
    return f"Shell job {job_id} {status}; exit={return_code}{suffix}"


def _mcp_summary(manager: McpManager) -> str:
    statuses = manager.server_statuses()
    if not statuses:
        return ""
    ready = sum(str(item.get("status") or "").lower() in {"ready", "connected", "ok"} for item in statuses)
    return f"{ready}/{len(statuses)} ready" if ready else f"{len(statuses)} configured"


def format_context_usage(active_tokens: int, context_window_tokens: int) -> str:
    if context_window_tokens <= 0:
        return "unknown"
    return f"{active_tokens:,}/{context_window_tokens:,} ({min(100, round(active_tokens / context_window_tokens * 100))}%)"
