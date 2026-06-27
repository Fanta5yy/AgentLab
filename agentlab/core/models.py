"""Typed runtime models for AgentLab's agent loop."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Literal

from agentlab.config import (
    AUTO_COMPACT_THRESHOLD,
    COMPACT_TARGET_TOKENS,
    MAX_MODEL_CALLS,
    MAX_PARALLEL_READ_TOOLS,
    MAX_TOOL_STEPS,
    MODEL_CONTEXT_WINDOW_TOKENS,
    RECENT_TAIL_TOKENS,
    RESERVED_OUTPUT_TOKENS,
    SINGLE_ITEM_TOKEN_LIMIT,
    TOOL_OUTPUT_LIMIT,
    TOOL_RESULT_TOKEN_LIMIT,
)


class StopReason(StrEnum):
    SUCCESS = "success"
    PAUSED_MODEL_BUDGET = "paused_model_budget"
    PAUSED_TOOL_BUDGET = "paused_tool_budget"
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


class TaskStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class PlanStatus(StrEnum):
    PROPOSED = "proposed"
    APPROVED = "approved"
    FEEDBACK = "feedback"
    CANCELLED = "cancelled"


class PlanDecision(StrEnum):
    APPROVE_DEFAULT = "approve_default"
    APPROVE_ACCEPT_EDITS = "approve_acceptEdits"
    APPROVE_AUTO = "approve_auto"
    CONTINUE_PLANNING = "continue_planning"
    CANCEL = "cancel"


@dataclass(slots=True)
class UsageInfo:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    context_percent: float | None = None
    active_tokens: int | None = None
    context_window_tokens: int | None = None
    remaining_tokens: int | None = None
    compact_trigger_tokens: int | None = None
    compact_target_tokens: int | None = None

    def merge(self, other: "UsageInfo | None") -> None:
        if other is None:
            return
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AgentRunConfig:
    max_model_calls: int = MAX_MODEL_CALLS
    max_tool_steps: int = MAX_TOOL_STEPS
    max_parallel_read_tools: int = MAX_PARALLEL_READ_TOOLS
    tool_output_limit: int = TOOL_OUTPUT_LIMIT
    auto_compact_threshold: float = AUTO_COMPACT_THRESHOLD
    context_window_chars: int | None = None
    model_context_window_tokens: int = MODEL_CONTEXT_WINDOW_TOKENS
    compact_target_tokens: int = COMPACT_TARGET_TOKENS
    recent_tail_tokens: int = RECENT_TAIL_TOKENS
    single_item_token_limit: int = SINGLE_ITEM_TOKEN_LIMIT
    tool_result_token_limit: int = TOOL_RESULT_TOKEN_LIMIT
    reserved_output_tokens: int = RESERVED_OUTPUT_TOKENS
    verification_mode: Literal["auto", "always", "off"] = "auto"
    max_verify_continuations: int = 8
    max_stop_guard_continuations: int = 8
    explore_max_turns: int = 3
    explore_max_tool_steps: int = 8
    compaction_strategy: Literal["auto", "local", "openai_responses", "anthropic_context_editing", "off"] = "auto"
    compact_trigger_ratio: float = AUTO_COMPACT_THRESHOLD
    compact_target_ratio: float = 0.20
    recent_turns_to_keep: int = 6
    recent_tool_results_to_keep: int = 3
    sandbox_verify_commands: tuple[str, ...] = ()
    sandbox_worktree_base: Literal["head"] = "head"


@dataclass(slots=True)
class ApprovalDecision:
    approved: bool
    remember: Literal["none", "session"] = "none"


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
class TaskItem:
    id: str
    subject: str
    description: str = ""
    status: TaskStatus = TaskStatus.PENDING
    active_form: str = ""
    owner: str = "main"
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "subject": self.subject,
            "description": self.description,
            "status": self.status.value,
            "active_form": self.active_form,
            "owner": self.owner,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(slots=True)
class PlanArtifact:
    plan_id: str
    run_id: str
    prompt: str
    title: str
    markdown: str
    status: PlanStatus = PlanStatus.PROPOSED
    decision: PlanDecision | None = None
    feedback: str = ""
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "run_id": self.run_id,
            "prompt": self.prompt,
            "title": self.title,
            "markdown": self.markdown,
            "status": self.status.value,
            "decision": self.decision.value if self.decision else "",
            "feedback": self.feedback,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "PlanArtifact":
        status_value = str(payload.get("status") or PlanStatus.PROPOSED.value)
        try:
            status = PlanStatus(status_value)
        except ValueError:
            status = PlanStatus.PROPOSED
        decision_value = str(payload.get("decision") or "")
        try:
            decision = PlanDecision(decision_value) if decision_value else None
        except ValueError:
            decision = None
        return cls(
            plan_id=str(payload.get("plan_id") or payload.get("id") or ""),
            run_id=str(payload.get("run_id") or ""),
            prompt=str(payload.get("prompt") or ""),
            title=str(payload.get("title") or ""),
            markdown=str(payload.get("markdown") or ""),
            status=status,
            decision=decision,
            feedback=str(payload.get("feedback") or ""),
            created_at=str(payload.get("created_at") or ""),
            updated_at=str(payload.get("updated_at") or payload.get("created_at") or ""),
        )


@dataclass(slots=True)
class ToolStepState:
    run_id: str
    tool_call_id: str
    name: str
    arguments: dict[str, Any]
    status: str = "requested"
    permission_decision: str = "unknown"
    result: str = ""
    checkpoint_id: str | None = None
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
