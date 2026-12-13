"""Typed runtime models for AgentLab's agent loop."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

from agentlab.config.defaults import (
    AUTO_COMPACT_THRESHOLD,
    MAX_AUTO_BUDGET_CONTINUATIONS,
    MAX_AUXILIARY_MODEL_CALLS,
    MAX_MODEL_CALLS,
    MAX_NO_PROGRESS_WINDOWS,
    MAX_PARALLEL_READ_TOOLS,
    MAX_PARALLEL_SUBAGENTS,
    MAX_SUBAGENT_DEPTH,
    MAX_SUBAGENTS,
    MAX_TOOL_STEPS,
    MODEL_CALL_SEGMENT,
    MODEL_CONTEXT_WINDOW_TOKENS,
    PROGRESS_CHECK_INTERVAL_SECONDS,
    PROGRESS_CHECK_TOOL_STEPS,
    RESERVED_OUTPUT_TOKENS,
    RUN_BACKSTOP_SECONDS,
    SINGLE_ITEM_TOKEN_LIMIT,
    SUBAGENT_MODEL_TIMEOUT_SECONDS,
    SUBAGENT_TOOL_TIMEOUT_SECONDS,
    TOOL_OUTPUT_LIMIT,
    TOOL_RESULT_TOKEN_LIMIT,
)
from agentlab.web.config import WebConfig
from agentlab.web.trust import WebReadGrantStore


if TYPE_CHECKING:
    from agentlab.providers.connections import ModelSelection


class StopReason(StrEnum):
    SUCCESS = "success"
    PAUSED_MODEL_BUDGET = "paused_model_budget"
    PAUSED_TOOL_BUDGET = "paused_tool_budget"
    PAUSED_TOKEN_BUDGET = "paused_token_budget"
    PAUSED_COST_BUDGET = "paused_cost_budget"
    PAUSED_TIME_BUDGET = "paused_time_budget"
    PAUSED_RUN_BACKSTOP = "paused_run_backstop"
    PAUSED_NO_PROGRESS = "paused_no_progress"
    BUDGET_MEASUREMENT_UNAVAILABLE = "budget_measurement_unavailable"
    PROVIDER_RETRY_EXHAUSTED = "provider_retry_exhausted"
    NEEDS_INPUT = "needs_input"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    ERROR = "error"


class RunStatus(StrEnum):
    STARTED = "started"
    MODEL_STARTED = "model_started"
    TOOL_RUNNING = "tool_running"
    AWAITING_APPROVAL = "awaiting_approval"
    FINISHED = "finished"
    PAUSED = "paused"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AgentWorkerStatus(StrEnum):
    # The v10 lifecycle vocabulary uses ``working``, ``needs_input`` and
    # ``stopped``.  The older spellings remain as enum aliases so legacy
    # transcripts and existing integrations keep their durable values while
    # callers can use the Claude Code terminology in new code.
    QUEUED = "queued"
    RUNNING = "running"
    WORKING = "running"
    WAITING_PERMISSION = "waiting_permission"
    NEEDS_INPUT = "waiting_permission"
    IDLE = "idle"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"
    CANCELLED = "cancelled"
    STOPPED = "cancelled"
    PAUSED = "paused"
    INTERRUPTED = "interrupted"
    DISMISSED = "dismissed"

    @property
    def lifecycle_value(self) -> str:
        """Return the v10 UI/runtime label without changing legacy storage."""

        return {
            AgentWorkerStatus.RUNNING: "working",
            AgentWorkerStatus.WAITING_PERMISSION: "needs_input",
            AgentWorkerStatus.CANCELLED: "stopped",
        }.get(self, self.value)


class AgentWorkerMode(StrEnum):
    FOREGROUND = "foreground"
    BACKGROUND = "background"


class AgentIsolation(StrEnum):
    READONLY = "readonly"
    SHARED = "shared"
    SANDBOX = "sandbox"
    WORKTREE = "worktree"


class PlanDecision(StrEnum):
    APPROVE_DEFAULT = "approve_default"
    APPROVE_ACCEPT_EDITS = "approve_accept_edits"
    APPROVE_ASK = "approve_ask"
    APPROVE_AUTO = "approve_auto"
    CONTINUE_PLANNING = "continue_planning"
    CANCEL = "cancel"


class ApprovalAction(StrEnum):
    APPROVE = "approve"
    DENY = "deny"
    GUIDANCE = "guidance"


@dataclass(slots=True)
class UsageInfo:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    context_percent: float | None = None
    active_tokens: int | None = None
    context_window_tokens: int | None = None
    remaining_tokens: int | None = None
    compact_trigger_tokens: int | None = None
    compact_target_tokens: int | None = None
    main_model_calls: int | None = None
    auxiliary_model_calls: int | None = None
    total_provider_calls: int | None = None
    provider_attempts: int | None = None
    retry_attempts: int | None = None
    wall_time_ms: int | None = None
    usage_known: bool = True
    budget_segment: int | None = None
    budget_continuations: int | None = None

    def merge(self, other: "UsageInfo | None") -> None:
        if other is None:
            return
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.cache_hit_tokens += other.cache_hit_tokens
        self.cache_miss_tokens += other.cache_miss_tokens
        if other.context_percent is not None:
            self.context_percent = other.context_percent
        if other.active_tokens is not None:
            self.active_tokens = other.active_tokens
        if other.context_window_tokens is not None:
            self.context_window_tokens = other.context_window_tokens
        if other.remaining_tokens is not None:
            self.remaining_tokens = other.remaining_tokens
        if other.compact_trigger_tokens is not None:
            self.compact_trigger_tokens = other.compact_trigger_tokens
        if other.compact_target_tokens is not None:
            self.compact_target_tokens = other.compact_target_tokens
        if other.main_model_calls is not None:
            self.main_model_calls = other.main_model_calls
        if other.auxiliary_model_calls is not None:
            self.auxiliary_model_calls = other.auxiliary_model_calls
        if other.total_provider_calls is not None:
            self.total_provider_calls = other.total_provider_calls
        if other.provider_attempts is not None:
            self.provider_attempts = (self.provider_attempts or 0) + other.provider_attempts
        if other.retry_attempts is not None:
            self.retry_attempts = (self.retry_attempts or 0) + other.retry_attempts
        if other.wall_time_ms is not None:
            self.wall_time_ms = (self.wall_time_ms or 0) + other.wall_time_ms
        self.usage_known = self.usage_known and other.usage_known
        if other.budget_segment is not None:
            self.budget_segment = other.budget_segment
        if other.budget_continuations is not None:
            self.budget_continuations = other.budget_continuations

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ProviderUsage(UsageInfo):
    """Provider-reported usage kept as a named contract for new callers."""


@dataclass(frozen=True, slots=True)
class ContextBudgetSnapshot:
    """Per-request context state; it is not cumulative model usage."""

    active_tokens: int = 0
    context_window_tokens: int = 0
    remaining_tokens: int = 0
    compact_trigger_tokens: int = 0
    compact_target_tokens: int = 0
    context_percent: float | None = None

    def to_usage(self) -> UsageInfo:
        return UsageInfo(
            context_percent=self.context_percent,
            active_tokens=self.active_tokens,
            context_window_tokens=self.context_window_tokens,
            remaining_tokens=self.remaining_tokens,
            compact_trigger_tokens=self.compact_trigger_tokens,
            compact_target_tokens=self.compact_target_tokens,
        )


@dataclass(frozen=True, slots=True)
class RunBudgetPolicy:
    """Opt-in limits for one logical user turn.

    ``None`` means unlimited for that dimension.  Context-window limits are
    intentionally not represented here; they remain a separate hard guard.
    """

    max_total_tokens: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_cost_usd: float | None = None
    max_wall_seconds: int | None = None
    max_turns: int | None = None
    max_tool_steps: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "max_total_tokens",
            "max_input_tokens",
            "max_output_tokens",
            "max_wall_seconds",
            "max_turns",
            "max_tool_steps",
        ):
            value = getattr(self, name)
            if value is not None and int(value) < 1:
                raise ValueError(f"{name} must be positive when configured")
        if self.max_cost_usd is not None and float(self.max_cost_usd) <= 0:
            raise ValueError("max_cost_usd must be positive when configured")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_total_tokens": self.max_total_tokens,
            "max_input_tokens": self.max_input_tokens,
            "max_output_tokens": self.max_output_tokens,
            "max_cost_usd": self.max_cost_usd,
            "max_wall_seconds": self.max_wall_seconds,
            "max_turns": self.max_turns,
            "max_tool_steps": self.max_tool_steps,
        }


@dataclass(frozen=True, slots=True)
class RunBackstopPolicy:
    """Internal liveness guards; never exposed as a normal budget countdown."""

    max_wall_seconds: int = RUN_BACKSTOP_SECONDS
    progress_check_turns: int = MODEL_CALL_SEGMENT
    progress_check_tool_steps: int = PROGRESS_CHECK_TOOL_STEPS
    progress_check_interval_seconds: int = PROGRESS_CHECK_INTERVAL_SECONDS
    max_no_progress_windows: int = MAX_NO_PROGRESS_WINDOWS


@dataclass(slots=True)
class RunUsage:
    """Aggregated usage for a user turn, including auxiliary model calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    model_turns: int = 0
    provider_attempts: int = 0
    retry_attempts: int = 0
    tool_steps: int = 0
    auxiliary_calls: int = 0
    wall_time_ms: int = 0
    usage_known: bool = True

    def merge_usage(self, usage: UsageInfo | None) -> None:
        if usage is None:
            self.usage_known = False
            return
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.total_tokens += usage.input_tokens + usage.output_tokens
        self.cost_usd += usage.cost_usd
        self.provider_attempts += usage.provider_attempts or 0
        self.retry_attempts += usage.retry_attempts or 0
        self.wall_time_ms += usage.wall_time_ms or 0
        self.usage_known = self.usage_known and usage.usage_known

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AgentRunConfig:
    # ``None`` is the normal interactive behavior.  Explicit legacy values
    # are translated into ``budget_policy`` by CodingAgent.__init__.
    max_model_calls: int | None = MAX_MODEL_CALLS
    model_call_segment: int | None = MODEL_CALL_SEGMENT
    max_auto_budget_continuations: int = MAX_AUTO_BUDGET_CONTINUATIONS
    max_auxiliary_model_calls: int = MAX_AUXILIARY_MODEL_CALLS
    max_tool_steps: int | None = MAX_TOOL_STEPS
    budget_policy: RunBudgetPolicy | None = None
    backstop_policy: RunBackstopPolicy = field(default_factory=RunBackstopPolicy)
    # Canonical Goal continuation setting; the old name above remains a small
    # source-level compatibility alias.
    max_goal_continuations_per_turn: int = MAX_AUTO_BUDGET_CONTINUATIONS
    progress_check_tool_steps: int = PROGRESS_CHECK_TOOL_STEPS
    progress_check_interval_seconds: int = PROGRESS_CHECK_INTERVAL_SECONDS
    max_no_progress_windows: int = MAX_NO_PROGRESS_WINDOWS
    max_parallel_read_tools: int = MAX_PARALLEL_READ_TOOLS
    max_parallel_subagents: int = MAX_PARALLEL_SUBAGENTS
    max_subagent_depth: int = MAX_SUBAGENT_DEPTH
    max_subagents: int = MAX_SUBAGENTS
    subagent_model_timeout_seconds: int = SUBAGENT_MODEL_TIMEOUT_SECONDS
    subagent_tool_timeout_seconds: int = SUBAGENT_TOOL_TIMEOUT_SECONDS
    tool_output_limit: int = TOOL_OUTPUT_LIMIT
    auto_compact_threshold: float = AUTO_COMPACT_THRESHOLD
    context_window_chars: int | None = None
    model_context_window_tokens: int = MODEL_CONTEXT_WINDOW_TOKENS
    single_item_token_limit: int = SINGLE_ITEM_TOKEN_LIMIT
    tool_result_token_limit: int = TOOL_RESULT_TOKEN_LIMIT
    reserved_output_tokens: int = RESERVED_OUTPUT_TOKENS
    # Optional transport cap, separate from the cumulative run budget.
    request_max_output_tokens: int | None = None
    allow_stream_fallback: bool = True
    compact_summary_reserved_tokens: int = 20_000
    auto_compact_buffer_tokens: int = 13_000
    warning_buffer_tokens: int = 20_000
    manual_compact_buffer_tokens: int = 3_000
    max_compaction_failures: int = 3
    verification_mode: Literal["auto", "always", "off"] = "auto"
    max_verify_continuations: int = 8
    max_stop_guard_continuations: int = 8
    max_goal_continuations: int = 8
    teams_enabled: bool = False
    # Full compact is always an ordinary, tool-free model handoff summary.
    # ``local`` and provider-native values remain accepted configuration
    # aliases for old settings, but they do not select a second runtime path.
    compaction_strategy: Literal[
        "auto", "model_summary", "local", "openai_responses", "anthropic_context_editing", "off"
    ] = "model_summary"
    compact_trigger_ratio: float = 0.0
    # Full compaction inherits the main model unless explicitly narrowed for
    # summary quality/cost experiments. Fallbacks affect only the summary call.
    compact_model: str = ""
    compact_fallback_models: tuple[str, ...] = ()
    thinking_enabled: bool = False
    model_selection: ModelSelection | None = None
    effort: str = ""
    auto_compact_enabled: bool = True
    manual_compact_enabled: bool = True
    verification_commands: tuple[str, ...] = ()
    shell_config: Any | None = None
    shell_session_allowed_domains: set[str] = field(default_factory=set)
    shell_call_allowed_domains: dict[str, set[str]] = field(default_factory=dict)
    shell_session_allowed_local_ports: set[int] = field(default_factory=set)
    shell_call_allowed_local_ports: dict[str, set[int]] = field(default_factory=dict)
    # Web Fetch grants are deliberately separate from Shell egress grants.
    # They authorize only an unauthenticated public GET handled by web_fetch.
    web_fetch_session_allowed_domains: set[str] = field(default_factory=set)
    web_fetch_call_allowed_domains: dict[str, set[str]] = field(default_factory=dict)
    permission_rules: Any | None = None
    permission_context: Any | None = None
    auto_review_model: str = ""
    auto_review_timeout_seconds: int = 20
    auto_review_max_context_chars: int = 12_000
    auto_review_denial_limit: int = 3
    plan_write_path: str = ""
    web_config: WebConfig = field(default_factory=WebConfig)
    # Issued from search results and intentionally never restored from a session.
    web_read_grants: WebReadGrantStore = field(default_factory=WebReadGrantStore)
    web_fetch_allowed_domains: tuple[str, ...] = ()
    web_fetch_denied_domains: tuple[str, ...] = ()
    # A slash workflow can narrow the tools available for one run.  It never
    # replaces the normal permission rules or widens them.
    tool_allowlist: tuple[Any, ...] = ()
    # Profile-level tool visibility is separate from permission rules.  A
    # value of ``None`` means the normal registry; an explicit tuple limits
    # both provider schemas and execution to that profile's tool set.
    agent_tool_allowlist: tuple[str, ...] | None = None
    agent_tool_disallowlist: tuple[str, ...] = ()
    agent_mcp_servers: tuple[str, ...] | None = None
    agent_definition_paths: tuple[str, ...] = ()


@dataclass(slots=True)
class ApprovalDecision:
    approved: bool = False
    action: ApprovalAction | str | None = None
    feedback: str = ""
    remember: Literal[
        "none", "session", "user_web_host", "user_permission", "project_permission", "local_permission"
    ] = "none"

    def __post_init__(self) -> None:
        if self.action is None:
            self.action = ApprovalAction.APPROVE if self.approved else ApprovalAction.DENY
        if isinstance(self.action, str):
            self.action = ApprovalAction(self.action)
        if self.action == ApprovalAction.APPROVE:
            self.approved = True
        elif self.action in {ApprovalAction.DENY, ApprovalAction.GUIDANCE}:
            self.approved = False

    @classmethod
    def approve(
        cls,
        *,
        remember: Literal[
            "none", "session", "user_web_host", "user_permission", "project_permission", "local_permission"
        ] = "none",
    ) -> "ApprovalDecision":
        return cls(approved=True, action=ApprovalAction.APPROVE, remember=remember)

    @classmethod
    def deny(
        cls,
        *,
        remember: Literal[
            "none", "session", "user_web_host", "user_permission", "project_permission", "local_permission"
        ] = "none",
    ) -> "ApprovalDecision":
        return cls(approved=False, action=ApprovalAction.DENY, remember=remember)

    @classmethod
    def guidance(cls, feedback: str) -> "ApprovalDecision":
        return cls(approved=False, action=ApprovalAction.GUIDANCE, feedback=feedback, remember="none")


@dataclass(slots=True)
class SandboxReviewDecision:
    approved: bool


@dataclass(slots=True)
class PlanReviewResult:
    decision: PlanDecision
    feedback: str = ""
    next_permission_mode: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "feedback": self.feedback,
            "next_permission_mode": self.next_permission_mode,
        }


@dataclass(slots=True)
class AgentEvent:
    event: str
    run_id: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {"event": self.event, "run_id": self.run_id, **self.payload}


@dataclass(slots=True)
class AgentRunRecord:
    agent_id: str
    agent_name: str
    task: str
    schema_version: int = 2
    description: str = ""
    task_id: str = ""
    session_id: str = ""
    team_id: str = ""
    role: str = "subagent"
    model: str = ""
    effort: str = ""
    parent_run_id: str = ""
    parent_tool_call_id: str = ""
    parent_agent_id: str = ""
    depth: int = 0
    status: AgentWorkerStatus = AgentWorkerStatus.QUEUED
    mode: AgentWorkerMode = AgentWorkerMode.FOREGROUND
    permission_mode: str = ""
    isolation: AgentIsolation = AgentIsolation.READONLY
    transcript_ref: str = ""
    result_ref: str = ""
    task_output_ref: str = ""
    last_event: str = ""
    waiting_for: str = ""
    started_at: str = ""
    updated_at: str = ""
    completed_at: str = ""
    hidden_at: str = ""
    visibility: str = "visible"
    last_activity: str = ""
    error: str = ""
    attention: str = ""
    pending_messages: list[str] = field(default_factory=list)
    recent_activities: list[str] = field(default_factory=list)
    retry_state: dict[str, Any] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    tool_steps: int = 0
    model_calls: int = 0
    duration_ms: int = 0
    event_sequence: int = 0
    run_generation: int = 1
    context_mode: str = "fresh"
    requested_model: str = ""
    effective_model: str = ""
    profile_snapshot: dict[str, Any] = field(default_factory=dict)
    permission_snapshot: dict[str, Any] = field(default_factory=dict)
    worktree_id: str = ""
    worktree_path: str = ""
    worktree_baseline: dict[str, dict[str, Any]] = field(default_factory=dict)
    baseline_checkpoint: str = ""
    last_child_checkpoint: str = ""
    resume_count: int = 0
    output_scan: str = "clean"
    scan_markers: list[str] = field(default_factory=list)

    @property
    def lifecycle_status(self) -> str:
        """Claude-style status label for API/TUI consumers."""

        return self.status.lifecycle_value

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "task": self.task,
            "description": self.description,
            "task_id": self.task_id,
            "session_id": self.session_id,
            "team_id": self.team_id,
            "role": self.role,
            "model": self.model,
            "effort": self.effort,
            "parent_run_id": self.parent_run_id,
            "parent_tool_call_id": self.parent_tool_call_id,
            "parent_agent_id": self.parent_agent_id,
            "depth": self.depth,
            "status": self.status.value,
            "lifecycle_status": self.lifecycle_status,
            "mode": self.mode.value,
            "permission_mode": self.permission_mode,
            "isolation": self.isolation.value,
            "transcript_ref": self.transcript_ref,
            "result_ref": self.result_ref,
            "task_output_ref": self.task_output_ref,
            "last_event": self.last_event,
            "waiting_for": self.waiting_for,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
            "hidden_at": self.hidden_at,
            "visibility": self.visibility,
            "last_activity": self.last_activity,
            "error": self.error,
            "attention": self.attention,
            "pending_messages": list(self.pending_messages),
            "recent_activities": list(self.recent_activities),
            "retry_state": dict(self.retry_state),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "tool_steps": self.tool_steps,
            "model_calls": self.model_calls,
            "duration_ms": self.duration_ms,
            "event_sequence": self.event_sequence,
            "run_generation": self.run_generation,
            "context_mode": self.context_mode,
            "requested_model": self.requested_model,
            "effective_model": self.effective_model or self.model,
            "profile_snapshot": dict(self.profile_snapshot),
            "permission_snapshot": dict(self.permission_snapshot),
            "worktree_id": self.worktree_id,
            "worktree_path": self.worktree_path,
            "worktree_baseline": {str(path): dict(value) for path, value in self.worktree_baseline.items()},
            "baseline_checkpoint": self.baseline_checkpoint,
            "last_child_checkpoint": self.last_child_checkpoint,
            "resume_count": self.resume_count,
            "output_scan": self.output_scan,
            "scan_markers": list(self.scan_markers),
        }
        return payload

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "AgentRunRecord":
        status_value = str(payload.get("status") or payload.get("lifecycle_status") or AgentWorkerStatus.QUEUED.value)
        # Accept the v10 labels when reading records emitted by newer clients;
        # retain the legacy enum value in memory for compatibility with the
        # current transcript/TUI reducers.
        status_value = {
            "working": AgentWorkerStatus.RUNNING.value,
            "needs_input": AgentWorkerStatus.WAITING_PERMISSION.value,
            "stopped": AgentWorkerStatus.CANCELLED.value,
        }.get(status_value, status_value)
        try:
            status = AgentWorkerStatus(status_value)
        except ValueError:
            status = AgentWorkerStatus.QUEUED
        mode_value = str(payload.get("mode") or AgentWorkerMode.FOREGROUND.value)
        try:
            mode = AgentWorkerMode(mode_value)
        except ValueError:
            mode = AgentWorkerMode.FOREGROUND
        isolation_value = str(payload.get("isolation") or AgentIsolation.READONLY.value)
        try:
            isolation = AgentIsolation(isolation_value)
        except ValueError:
            isolation = AgentIsolation.READONLY
        return cls(
            schema_version=int(payload.get("schema_version") or 1),
            agent_id=str(
                payload.get("agent_id")
                or payload.get("agentId")
                or payload.get("sub_run_id")
                or payload.get("subRunId")
                or ""
            ),
            agent_name=str(payload.get("agent_name") or payload.get("agentName") or payload.get("agent") or "agent"),
            task=str(payload.get("task") or ""),
            description=str(payload.get("description") or payload.get("focus") or ""),
            task_id=str(payload.get("task_id") or payload.get("taskId") or ""),
            session_id=str(payload.get("session_id") or payload.get("sessionId") or ""),
            team_id=str(payload.get("team_id") or payload.get("teamId") or ""),
            role=str(payload.get("role") or "subagent"),
            model=str(payload.get("model") or ""),
            effort=str(payload.get("effort") or ""),
            parent_run_id=str(payload.get("parent_run_id") or payload.get("parentRunId") or ""),
            parent_tool_call_id=str(payload.get("parent_tool_call_id") or payload.get("parentToolCallId") or ""),
            parent_agent_id=str(payload.get("parent_agent_id") or payload.get("parentAgentId") or ""),
            depth=int(payload.get("depth") or 0),
            status=status,
            mode=mode,
            permission_mode=str(payload.get("permission_mode") or payload.get("permissionMode") or ""),
            isolation=isolation,
            transcript_ref=str(payload.get("transcript_ref") or payload.get("transcriptRef") or ""),
            result_ref=str(
                payload.get("result_ref")
                or payload.get("resultRef")
                or payload.get("handoff_ref")
                or payload.get("handoffRef")
                or ""
            ),
            task_output_ref=str(payload.get("task_output_ref") or payload.get("taskOutputRef") or ""),
            last_event=str(payload.get("last_event") or payload.get("lastEvent") or ""),
            waiting_for=str(payload.get("waiting_for") or payload.get("waitingFor") or ""),
            started_at=str(payload.get("started_at") or payload.get("startedAt") or ""),
            updated_at=str(payload.get("updated_at") or payload.get("updatedAt") or ""),
            completed_at=str(payload.get("completed_at") or payload.get("completedAt") or ""),
            hidden_at=str(payload.get("hidden_at") or payload.get("hiddenAt") or ""),
            visibility=str(payload.get("visibility") or "visible"),
            last_activity=str(payload.get("last_activity") or payload.get("lastActivity") or ""),
            error=str(payload.get("error") or ""),
            attention=str(payload.get("attention") or ""),
            pending_messages=[
                str(item) for item in (payload.get("pending_messages") or payload.get("pendingMessages") or [])
            ],
            recent_activities=[
                str(item) for item in (payload.get("recent_activities") or payload.get("recentActivities") or [])
            ],
            retry_state=dict(payload.get("retry_state") or payload.get("retryState") or {}),
            input_tokens=int(payload.get("input_tokens") or payload.get("inputTokens") or 0),
            output_tokens=int(payload.get("output_tokens") or payload.get("outputTokens") or 0),
            tool_steps=int(payload.get("tool_steps") or payload.get("toolSteps") or 0),
            model_calls=int(payload.get("model_calls") or payload.get("modelCalls") or 0),
            duration_ms=int(payload.get("duration_ms") or payload.get("durationMs") or 0),
            event_sequence=int(
                payload.get("event_sequence") or payload.get("eventSequence") or payload.get("sequence") or 0
            ),
            run_generation=int(payload.get("run_generation") or payload.get("runGeneration") or 1),
            context_mode=str(payload.get("context_mode") or payload.get("contextMode") or "fresh"),
            requested_model=str(payload.get("requested_model") or payload.get("requestedModel") or ""),
            effective_model=str(
                payload.get("effective_model") or payload.get("effectiveModel") or payload.get("model") or ""
            ),
            profile_snapshot=dict(payload.get("profile_snapshot") or payload.get("profileSnapshot") or {}),
            permission_snapshot=dict(payload.get("permission_snapshot") or payload.get("permissionSnapshot") or {}),
            worktree_id=str(payload.get("worktree_id") or payload.get("worktreeId") or ""),
            worktree_path=str(payload.get("worktree_path") or payload.get("worktreePath") or ""),
            worktree_baseline={
                str(path): dict(value)
                for path, value in (payload.get("worktree_baseline") or payload.get("worktreeBaseline") or {}).items()
                if isinstance(value, dict)
            },
            baseline_checkpoint=str(payload.get("baseline_checkpoint") or payload.get("baselineCheckpoint") or ""),
            last_child_checkpoint=str(payload.get("last_child_checkpoint") or payload.get("lastChildCheckpoint") or ""),
            resume_count=int(payload.get("resume_count") or payload.get("resumeCount") or 0),
            output_scan=str(payload.get("output_scan") or payload.get("outputScan") or "clean"),
            scan_markers=[str(item) for item in (payload.get("scan_markers") or payload.get("scanMarkers") or [])],
        )

    @property
    def sub_run_id(self) -> str:
        return self.agent_id

    @property
    def agent(self) -> str:
        return self.agent_name

    @property
    def focus(self) -> str:
        return self.description

    @property
    def handoff_ref(self) -> str:
        return self.result_ref


@dataclass(slots=True)
class ToolStepState:
    run_id: str
    tool_call_id: str
    name: str
    arguments: dict[str, Any]
    status: str = "requested"
    permission_decision: str = "unknown"
    result: str = ""
    duration_ms: int | None = None
    error_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TurnState:
    index: int
    assistant_content: str = ""
    tool_call_count: int = 0
    usage: UsageInfo = field(default_factory=UsageInfo)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RunState:
    run_id: str
    user_text: str
    status: RunStatus = RunStatus.STARTED
    model_calls: int = 0
    verifications: int = 0
    tool_steps: int = 0
    final_text: str = ""
    stop_reason: StopReason | None = None
    usage: UsageInfo = field(default_factory=UsageInfo)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "user_text": self.user_text,
            "status": self.status.value,
            "model_calls": self.model_calls,
            "verifications": self.verifications,
            "tool_steps": self.tool_steps,
            "final_text": self.final_text,
            "stop_reason": self.stop_reason.value if self.stop_reason else None,
            "usage": self.usage.to_dict(),
        }


@dataclass(slots=True)
class AgentRunResult:
    final_text: str
    tool_steps: int
    model_calls: int
    verifications: int
    stop_reason: StopReason
    usage: UsageInfo
    turn_id: str = ""
    run_ids: tuple[str, ...] = ()
    continuation_count: int = 0
