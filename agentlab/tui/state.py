"""Pure data state for the TUI V2 projection."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from time import monotonic
from typing import Any
from uuid import uuid4

IDLE_AGENTS_ROW = "__idle_agents__"
COMPACTION_COMPLETION_SECONDS = 0.320
COMPACTION_COMPLETE_HOLD_SECONDS = 0.160


class TranscriptKind(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    THINKING = "thinking"
    TOOL = "tool"
    ACTIVITY_GROUP = "activity_group"
    STATUS = "status"
    TASKS = "tasks"
    SUBAGENT = "subagent"
    PLAN = "plan"
    COMPACTION = "compaction"
    STEP_SUMMARY = "step_summary"


class ComposerMode(StrEnum):
    PROMPT = "prompt"
    SHELL = "shell"
    APPROVAL = "approval"
    QUESTION = "question"
    PLAN_REVIEW = "plan_review"
    SANDBOX_REVIEW = "sandbox_review"
    PROJECT_TRUST = "project_trust"


class VimMode(StrEnum):
    INSERT = "insert"
    NORMAL = "normal"
    VISUAL = "visual"


class ThemeMode(StrEnum):
    AUTO = "auto"
    DARK = "dark"
    LIGHT = "light"


class ThemeName(StrEnum):
    """Named visual treatments available from the TUI theme picker."""

    CLAUDE = "absolutely"
    CODEX = "gippity"
    OPENCODE = "sesame"
    DRACULA = "dracula"
    KIMI = "moonlit"


@dataclass(slots=True)
class PromptSubmission:
    display_text: str
    model_text: str
    shell: bool = False
    message_metadata: dict[str, Any] = field(default_factory=dict)
    tool_allowlist: tuple[Any, ...] = ()
    submission_id: str = field(default_factory=lambda: f"prompt-{uuid4().hex[:12]}")


@dataclass(slots=True)
class QueueItem:
    submission: PromptSubmission
    created_at: float = field(default_factory=monotonic)
    status: str = "queued"


@dataclass(slots=True)
class ActivitySummary:
    """Compact, deterministic facts about a consecutive exploration segment."""

    thought_duration_ms: int | None = None
    read_targets: list[str] = field(default_factory=list)
    read_operation_count: int = 0
    search_count: int = 0
    list_count: int = 0
    web_search_count: int = 0
    web_fetch_count: int = 0
    shell_count: int = 0
    failed_count: int = 0
    cancelled_count: int = 0
    latest_hint: str = ""
    pending_hint: str = ""
    hint_visible_until: float = 0.0
    shell_started_at: float | None = None
    live_hint: str = ""

    def update_hint(self, hint: str, *, now: float, min_display_ms: int = 700) -> None:
        """Keep fast-changing tool hints readable instead of flashing them."""

        if not hint:
            return
        if not self.latest_hint or now >= self.hint_visible_until:
            self.latest_hint = hint
            self.pending_hint = ""
            self.hint_visible_until = now + min_display_ms / 1000
        elif hint != self.latest_hint:
            self.pending_hint = hint

    def advance_hint(self, *, now: float) -> None:
        if self.pending_hint and now >= self.hint_visible_until:
            self.latest_hint = self.pending_hint
            self.pending_hint = ""
            self.hint_visible_until = now + 0.7

    @property
    def read_count(self) -> int:
        """Prefer distinct file reads, with Bash reads as a no-path fallback."""

        return len(self.read_targets) or self.read_operation_count


@dataclass(slots=True)
class ToolPresentationBinding:
    """One tool call's immutable placement in the compact transcript."""

    disposition: str
    group_id: str = ""
    declared: bool = False
    terminal: bool = False


@dataclass(slots=True)
class ExecutionPresentationState:
    """Ephemeral projection metadata for the compact execution transcript."""

    hidden_entry_ids: set[str] = field(default_factory=set)
    active_activity_groups: dict[str, str] = field(default_factory=dict)
    activity_group_counts: dict[str, int] = field(default_factory=dict)
    # Presentation rows are ephemeral. Raw TranscriptEntry values remain the
    # replay/audit source; these fields only describe their compact projection.
    rows: dict[str, "PresentationRow"] = field(default_factory=dict)
    row_order: list[str] = field(default_factory=list)
    current_segment_by_run: dict[str, str] = field(default_factory=dict)
    segment_counts: dict[str, int] = field(default_factory=dict)
    segment_has_content: set[str] = field(default_factory=set)
    assistant_entry_by_run: dict[str, str] = field(default_factory=dict)
    tool_bindings: dict[str, str] = field(default_factory=dict)
    tool_binding_keys: dict[str, str] = field(default_factory=dict)
    tool_projections: dict[str, ToolPresentationBinding] = field(default_factory=dict)
    pending_progress: dict[str, dict[str, Any]] = field(default_factory=dict)

    def register_row(self, row: "PresentationRow") -> None:
        if row.id not in self.rows:
            self.rows[row.id] = row
            self.row_order.append(row.id)

    def bind_tool(self, key: str, entry_id: str) -> None:
        if key:
            self.tool_bindings[key] = entry_id
            self.tool_binding_keys[entry_id] = key

    def row_for(self, entry_id: str) -> "PresentationRow | None":
        return self.rows.get(entry_id)

    def replace_entry_id(self, old_id: str, new_id: str) -> None:
        if old_id in self.hidden_entry_ids:
            self.hidden_entry_ids.remove(old_id)
            self.hidden_entry_ids.add(new_id)
        binding = self.tool_projections.pop(old_id, None)
        if binding is not None:
            self.tool_projections[new_id] = binding

    def hide(self, entry_id: str) -> None:
        self.hidden_entry_ids.add(entry_id)

    def show(self, entry_id: str) -> None:
        self.hidden_entry_ids.discard(entry_id)

    def visible_ids(self, transcript: "TranscriptState") -> list[str]:
        mounted: set[str] | None = None
        if len(transcript.run_order) > transcript.mounted_rounds:
            mounted = set(transcript.run_order[-transcript.mounted_rounds :])
        return [
            entry_id
            for entry_id in transcript.order
            if entry_id not in self.hidden_entry_ids
            and (
                mounted is None
                or not transcript.entries[entry_id].run_id
                or transcript.entries[entry_id].run_id in mounted
            )
        ]


@dataclass(slots=True)
class PresentationRow:
    """Stable identity for a projected execution row."""

    id: str
    run_id: str
    segment_id: str
    group_seq: int = 0
    member_ids: list[str] = field(default_factory=list)
    expanded: bool = False
    status: str = "running"
    latest_hint: str = ""
    hint_visible_until: float = 0.0
    revision: int = 0

    def touch(self) -> None:
        self.revision += 1


@dataclass(slots=True)
class TranscriptEntry:
    id: str
    kind: TranscriptKind
    run_id: str = ""
    model_call: int = 0
    step_key: str = ""
    title: str = ""
    content: str = ""
    status: str = ""
    tool_call_id: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    arguments_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    member_ids: list[str] = field(default_factory=list)
    activity: ActivitySummary | None = None
    streaming: bool = False
    started_at: float | None = None
    duration_ms: int | None = None
    expanded: bool = False
    revision: int = 0

    def touch(self) -> None:
        self.revision += 1


@dataclass(slots=True)
class TranscriptState:
    entries: dict[str, TranscriptEntry] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    run_order: list[str] = field(default_factory=list)
    mounted_rounds: int = 15
    follow: bool = True
    all_steps_expanded: bool = False
    presentation: ExecutionPresentationState = field(default_factory=ExecutionPresentationState)
    model_durations_ms: dict[str, int] = field(default_factory=dict)

    def upsert(self, entry: TranscriptEntry) -> TranscriptEntry:
        current = self.entries.get(entry.id)
        if current is None:
            self.entries[entry.id] = entry
            self.order.append(entry.id)
            if entry.run_id and entry.kind == TranscriptKind.USER and entry.run_id not in self.run_order:
                self.run_order.append(entry.run_id)
            return entry
        return current

    def visible_ids(self) -> list[str]:
        return self.presentation.visible_ids(self)

    def load_older(self, rounds: int = 15) -> bool:
        before = self.mounted_rounds
        self.mounted_rounds = min(len(self.run_order), self.mounted_rounds + max(1, rounds))
        return self.mounted_rounds != before


@dataclass(slots=True)
class ActivityItem:
    id: str
    label: str
    detail: str = ""
    status: str = "running"
    revision: int = 0


@dataclass(slots=True)
class ActivityNarration:
    """Transient human-facing progress state; never persisted into the session."""

    source: str = "phase"
    thinking_started_at: float | None = None
    thinking_visible_until: float = 0.0
    thought_duration_ms: int | None = None
    thought_visible_until: float = 0.0


@dataclass(slots=True)
class CompactionProgressState:
    """Ephemeral Claude Code-style full-compaction progress.

    The transcript remains the durable source of truth. This state only gives
    the live pane enough information to render a time-based progress estimate
    while the summary model request is in flight.
    """

    run_id: str = ""
    compaction_id: str = ""
    started_at: float = 0.0
    phase: str = "summarizing"
    input_tokens: int = 0
    effective_context_window_tokens: int = 0
    completion_started_at: float = 0.0
    completion_from_percent: int = 0
    completion_visible_until: float = 0.0
    error: str = ""


@dataclass(slots=True)
class LivePaneState:
    run_id: str = ""
    items: dict[str, ActivityItem] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    visible: bool = False
    phase: str = "idle"
    label: str = ""
    narration: ActivityNarration = field(default_factory=ActivityNarration)
    compaction: CompactionProgressState | None = None
    # 本次 run 的流式字符累加：tokens 估算 = chars / 4（Claude Code 同款，非 API usage）。
    # last_stream_at 用于卡住检测；run_started_at 是活动行计时基准。三者均为 UI 瞬态，
    # 与 narration 一样不会被持久化到 session transcript。
    stream_chars: int = 0
    last_stream_at: float = 0.0
    run_started_at: float = 0.0


@dataclass(slots=True)
class ComposerState:
    mode: ComposerMode = ComposerMode.PROMPT
    draft: str = ""
    saved_draft: str = ""
    placeholder: str = "Ask AgentLab, type / for commands"
    decision_id: str = ""
    decision_payload: dict[str, Any] = field(default_factory=dict)
    completion_kind: str = ""
    completion_items: list[dict[str, str]] = field(default_factory=list)
    completion_index: int = 0
    decision_index: int = 0
    decision_feedback: bool = False
    cursor_offset: int = 0
    stashed_draft: str = ""
    stashed_cursor_offset: int = 0
    stashed_mode: ComposerMode = ComposerMode.PROMPT
    vim_enabled: bool = False
    vim_mode: VimMode = VimMode.INSERT
    kill_ring: str = ""
    overlay_stack: list[str] = field(default_factory=list)


@dataclass(slots=True)
class QueueState:
    items: list[QueueItem] = field(default_factory=list)


@dataclass(slots=True)
class AgentViewState:
    id: str
    name: str = "agent"
    task: str = ""
    task_id: str = ""
    model: str = ""
    effort: str = ""
    parent_tool_call_id: str = ""
    step_key: str = ""
    phase: str = "queued"
    outcome: str = ""
    termination_reason: str = ""
    background: bool = False
    tool_count: int = 0
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    started_at: float = 0.0
    finished_at: float = 0.0
    duration_ms: int = 0
    latest_activity: str = ""
    latest_text: str = ""
    active_tool: str = ""
    result: str = ""
    error: str = ""
    transcript_ref: str = ""
    result_ref: str = ""
    parent_agent_id: str = ""
    depth: int = 0
    attention: str = ""
    context_mode: str = "fresh"
    run_generation: int = 1
    resume_count: int = 0
    worktree_id: str = ""
    worktree_path: str = ""
    output_scan: str = "clean"
    scan_markers: list[str] = field(default_factory=list)
    pending_messages: list[str] = field(default_factory=list)
    tool_call_ids: list[str] = field(default_factory=list)
    revision: int = 0

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def touch(self) -> None:
        self.revision += 1

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "AgentViewState":
        agent_id = str(payload.get("agent_id") or payload.get("sub_run_id") or "")
        usage = dict(payload.get("usage") or {})
        result = payload.get("result")
        result_text = ""
        if isinstance(result, dict):
            result_text = str(result.get("headline") or result.get("summary") or "")
        elif result is not None:
            result_text = str(result)
        return cls(
            id=agent_id,
            name=str(payload.get("agent_name") or payload.get("agent") or "agent"),
            task=str(payload.get("task") or payload.get("description") or ""),
            task_id=str(payload.get("task_id") or payload.get("taskId") or ""),
            model=str(payload.get("model") or ""),
            effort=str(payload.get("effort") or ""),
            parent_tool_call_id=str(payload.get("parent_tool_call_id") or ""),
            phase=str(payload.get("status") or payload.get("phase") or "queued"),
            outcome=str((result.get("status") if isinstance(result, dict) else "") or ""),
            termination_reason=str(payload.get("termination_reason") or ""),
            background=bool(payload.get("background")),
            tool_count=int(payload.get("tool_steps") or payload.get("tool_count") or 0),
            model_calls=int(payload.get("model_calls") or 0),
            input_tokens=int(usage.get("input_tokens") or payload.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or payload.get("output_tokens") or 0),
            duration_ms=int(payload.get("duration_ms") or 0),
            latest_activity=str(payload.get("last_event") or ""),
            result=result_text or str(payload.get("summary") or payload.get("headline") or ""),
            error=str(payload.get("error") or ""),
            transcript_ref=str(payload.get("transcript_ref") or ""),
            result_ref=str(payload.get("result_ref") or payload.get("artifact_ref") or ""),
            parent_agent_id=str(payload.get("parent_agent_id") or ""),
            depth=int(payload.get("depth") or 0),
            context_mode=str(payload.get("context_mode") or payload.get("contextMode") or "fresh"),
            run_generation=int(payload.get("run_generation") or payload.get("runGeneration") or 1),
            resume_count=int(payload.get("resume_count") or payload.get("resumeCount") or 0),
            worktree_id=str(payload.get("worktree_id") or payload.get("worktreeId") or ""),
            worktree_path=str(payload.get("worktree_path") or payload.get("worktreePath") or ""),
            output_scan=str(payload.get("output_scan") or payload.get("outputScan") or "clean"),
            scan_markers=[str(item) for item in (payload.get("scan_markers") or payload.get("scanMarkers") or [])],
            pending_messages=[str(item) for item in (payload.get("pending_messages") or payload.get("pendingMessages") or [])],
        )


@dataclass(slots=True)
class WorkspaceState:
    tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    task_order: list[str] = field(default_factory=list)
    agents: dict[str, AgentViewState] = field(default_factory=dict)
    agent_order: list[str] = field(default_factory=list)
    agent_transcripts: dict[str, TranscriptState] = field(default_factory=dict)
    team: dict[str, Any] | None = None
    pane_visible: bool = True
    tasks_expanded: bool = True


@dataclass(slots=True)
class NavigationState:
    view: str = "main"
    selected_subagent_id: str = ""
    viewed_subagent_id: str = ""
    agent_panel_active: bool = False
    idle_agents_expanded: bool = False
    selected_diff: dict[str, Any] = field(default_factory=dict)
    interrupt_armed_at: float = 0.0


@dataclass(slots=True)
class FooterState:
    mode: str = "default"
    model: str = ""
    cwd: str = ""
    git_branch: str = "no-git"
    busy: bool = False
    active_tasks: int = 0
    active_agents: int = 0
    context_tokens: int = 0
    context_window: int = 0
    context_remaining: int = 0
    context_auto_threshold: int = 0
    context_last_compact: str = "none"
    main_model_calls: int = 0
    auxiliary_model_calls: int = 0
    budget_continuations: int = 0
    notice: str = ""
    thinking: str = ""
    session_id: str = ""
    version: str = ""
    mcp_summary: str = ""


@dataclass(slots=True)
class SubagentDetail:
    agent: AgentViewState
    transcript: TranscriptState = field(default_factory=TranscriptState)
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass(slots=True)
class ThemeState:
    name: ThemeName = ThemeName.CLAUDE
    configured: ThemeMode = ThemeMode.AUTO
    resolved: ThemeMode = ThemeMode.DARK
    syntax_highlighting: bool = True


@dataclass(slots=True)
class AppState:
    transcript: TranscriptState = field(default_factory=TranscriptState)
    live: LivePaneState = field(default_factory=LivePaneState)
    composer: ComposerState = field(default_factory=ComposerState)
    queue: QueueState = field(default_factory=QueueState)
    workspace: WorkspaceState = field(default_factory=WorkspaceState)
    navigation: NavigationState = field(default_factory=NavigationState)
    footer: FooterState = field(default_factory=FooterState)
    theme: ThemeState = field(default_factory=ThemeState)

    def active_background_agent_ids(self) -> list[str]:
        active = {"queued", "running", "waiting_permission"}
        return [
            agent_id
            for agent_id in self.workspace.agent_order
            if (agent := self.workspace.agents.get(agent_id)) is not None
            and agent.background
            and agent.phase in active
        ]

    def visible_background_agent_ids(self, *, now: float | None = None) -> list[str]:
        """Return panel rows without conflating hidden rows and destroyed tasks.

        Failed workers and the worker currently being viewed remain visible.
        Completed/idle rows stay visible while another worker is active and
        are hidden only after the panel has been idle for the grace period.
        """
        now = monotonic() if now is None else now
        active = set(self.active_background_agent_ids())
        terminal = {"completed", "failed", "blocked", "cancelled", "paused"}
        visible: list[str] = []
        for agent_id in self.workspace.agent_order:
            agent = self.workspace.agents.get(agent_id)
            if agent is None or not agent.background:
                continue
            if agent_id == self.navigation.viewed_subagent_id or agent.phase in {"queued", "running", "waiting_permission"}:
                visible.append(agent_id)
                continue
            if agent.phase == "idle" and (active or (agent.finished_at and now - agent.finished_at < 30)):
                visible.append(agent_id)
                continue
            if agent.phase in terminal and active:
                visible.append(agent_id)
                continue
            if agent.phase in terminal and agent.finished_at and now - agent.finished_at < 30:
                visible.append(agent_id)
        return visible

    def panel_background_agent_ids(self, *, now: float | None = None) -> list[str]:
        visible = self.visible_background_agent_ids(now=now)
        if self.navigation.idle_agents_expanded:
            return visible
        collapsible = [
            agent_id
            for agent_id in visible
            if self.workspace.agents[agent_id].phase in {"idle", "completed"}
            and agent_id != self.navigation.viewed_subagent_id
        ]
        if len(collapsible) <= 3:
            return visible
        retained_idle = set(collapsible[:3])
        rows = [agent_id for agent_id in visible if agent_id not in collapsible or agent_id in retained_idle]
        rows.append(IDLE_AGENTS_ROW)
        return rows

    def collapsed_idle_agent_count(self, *, now: float | None = None) -> int:
        if self.navigation.idle_agents_expanded:
            return 0
        visible = self.visible_background_agent_ids(now=now)
        collapsible = [
            agent_id
            for agent_id in visible
            if self.workspace.agents[agent_id].phase in {"idle", "completed"}
            and agent_id != self.navigation.viewed_subagent_id
        ]
        return max(0, len(collapsible) - 3)

    def displayed_transcript(self) -> TranscriptState:
        navigation = self.navigation
        if navigation.view == "agent" and navigation.viewed_subagent_id:
            return self.workspace.agent_transcripts.get(navigation.viewed_subagent_id, self.transcript)
        return self.transcript

    def assert_pure_data(self) -> None:
        """Fail fast if a widget or Future is accidentally stored in state."""

        import asyncio

        from textual.widget import Widget

        stack: list[Any] = [self]
        seen: set[int] = set()
        while stack:
            value = stack.pop()
            marker = id(value)
            if marker in seen:
                continue
            seen.add(marker)
            if isinstance(value, (Widget, asyncio.Future)):
                raise TypeError(f"AppState cannot contain {type(value).__name__}")
            if hasattr(value, "__dataclass_fields__"):
                stack.extend(getattr(value, name) for name in value.__dataclass_fields__)
            elif isinstance(value, dict):
                stack.extend(value.values())
            elif isinstance(value, (list, tuple, set)):
                stack.extend(value)
