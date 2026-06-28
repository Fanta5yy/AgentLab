"""View models for the AgentLab fullscreen TUI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from time import monotonic
from typing import Any, Literal


class ToolStepStatus(StrEnum):
    REQUESTED = "requested"
    AWAITING_APPROVAL = "awaiting_approval"
    RUNNING = "running"
    OK = "ok"
    ERROR = "error"
    DENIED = "denied"
    CANCELLED = "cancelled"


class TaskItemStatus(StrEnum):
    PENDING = "pending"
    READY = "ready"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    FAILED = "failed"


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    OK = "ok"
    PAUSED = "paused"
    ERROR = "error"
    CANCELLED = "cancelled"


class PlanCardStatus(StrEnum):
    PROPOSED = "proposed"
    APPROVED = "approved"
    FEEDBACK = "feedback"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    SUPERSEDED = "superseded"


class PlanCardDecision(StrEnum):
    APPROVE_ASK = "approve_ask"
    APPROVE_AUTO = "approve_auto"
    CONTINUE_PLANNING = "continue_planning"
    CANCEL = "cancel"


@dataclass(slots=True)
class UsagePlaceholder:
    """Reserved usage fields for later streaming/cost/context support."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    context_percent: float | None = None
    cost_usd: float | None = None
    rate_limit: str = "unknown"


@dataclass(slots=True)
class MessageViewModel:
    role: MessageRole
    content: str
    streaming: bool = False
    delta_buffer: str = ""
    created_at: float = field(default_factory=monotonic)
    usage: UsagePlaceholder = field(default_factory=UsagePlaceholder)


@dataclass(slots=True)
class ApprovalViewModel:
    run_id: str
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    risk: str = "approval required"
    decision: str = "ask"
    metadata: dict[str, Any] = field(default_factory=dict)
    resolved: bool = False
    approved: bool | None = None
    feedback: str = ""
    future: Any | None = None


@dataclass(slots=True)
class SandboxReviewViewModel:
    run_id: str
    sandbox_id: str
    sandbox_path: str
    diff: str
    changed_files: list[str]
    resolved: bool = False
    approved: bool | None = None
    future: Any | None = None


@dataclass(slots=True)
class PlanQuestionViewModel:
    run_id: str
    question: str
    options: list[str]
    allow_free_text: bool = True
    resolved: bool = False
    answer: str = ""
    selected: str = ""
    future: Any | None = None


@dataclass(slots=True)
class PlanReviewViewModel:
    plan_id: str
    run_id: str
    prompt: str
    title: str
    markdown: str
    status: PlanCardStatus = PlanCardStatus.PROPOSED
    decision: str = ""
    feedback: str = ""
    file_path: str = ""
    file_hash: str = ""
    source: str = ""
    created_at: str = ""
    updated_at: str = ""
    future: Any | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "PlanReviewViewModel":
        status_value = str(payload.get("status") or PlanCardStatus.PROPOSED.value)
        try:
            status = PlanCardStatus(status_value)
        except ValueError:
            status = PlanCardStatus.PROPOSED
        return cls(
            plan_id=str(payload.get("plan_id") or ""),
            run_id=str(payload.get("run_id") or ""),
            prompt=str(payload.get("prompt") or ""),
            title=str(payload.get("title") or ""),
            markdown=str(payload.get("markdown") or ""),
            status=status,
            decision=str(payload.get("decision") or ""),
            feedback=str(payload.get("feedback") or ""),
            file_path=str(payload.get("file_path") or payload.get("filePath") or ""),
            file_hash=str(payload.get("file_hash") or payload.get("fileHash") or ""),
            source=str(payload.get("source") or ""),
            created_at=str(payload.get("created_at") or ""),
            updated_at=str(payload.get("updated_at") or payload.get("created_at") or ""),
        )


@dataclass(slots=True)
class ToolStepViewModel:
    run_id: str
    tool_call_id: str
    name: str
    arguments: dict[str, Any]
    status: ToolStepStatus = ToolStepStatus.REQUESTED
    started_at: float | None = None
    ended_at: float | None = None
    result_excerpt: str = ""
    result: str = ""
    diff_preview: dict[str, Any] | None = None
    approval: ApprovalViewModel | None = None
    permission_decision: str = "unknown"
    progress: str = ""
    source: str = "model"
    collapsed: bool | None = None
    stdout: str = ""
    stderr: str = ""
    undo_id: str = "not available yet"
    undo_available: bool = False
    usage: UsagePlaceholder = field(default_factory=UsagePlaceholder)
    duration_ms: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def mark_requested(self) -> None:
        self.status = ToolStepStatus.REQUESTED
        self.started_at = None
        self.ended_at = None

    def mark_awaiting_approval(self, approval: ApprovalViewModel) -> None:
        self.status = ToolStepStatus.AWAITING_APPROVAL
        self.approval = approval

    def mark_running(self) -> None:
        self.status = ToolStepStatus.RUNNING
        self.started_at = monotonic()
        self.approval = None

    def mark_finished(self, status: str | ToolStepStatus, result: str) -> None:
        self.status = ToolStepStatus(status)
        self.result = result
        self.result_excerpt = excerpt(result)
        self.ended_at = monotonic()
        if self.started_at is not None:
            self.duration_ms = int((self.ended_at - self.started_at) * 1000)

    @property
    def should_expand(self) -> bool:
        if self.status in {
            ToolStepStatus.AWAITING_APPROVAL,
            ToolStepStatus.RUNNING,
            ToolStepStatus.ERROR,
            ToolStepStatus.DENIED,
            ToolStepStatus.CANCELLED,
        }:
            return True
        if self.diff_preview:
            return True
        return False


@dataclass(slots=True)
class TaskItemViewModel:
    id: str
    subject: str
    description: str = ""
    status: TaskItemStatus = TaskItemStatus.PENDING
    active_form: str = ""
    owner: str = "main"
    parent_id: str = ""
    depends_on: list[str] = field(default_factory=list)
    execution_hint: str = "auto"
    workspace_scope: list[str] = field(default_factory=list)
    parallel_group: str = ""
    acceptance_criteria: list[str] = field(default_factory=list)
    verify_commands: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    blocker_reason: str = ""
    next_action: str = ""
    created_at: str = ""
    updated_at: str = ""

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "TaskItemViewModel":
        status_value = str(payload.get("status", TaskItemStatus.PENDING.value))
        try:
            status = TaskItemStatus(status_value)
        except ValueError:
            status = TaskItemStatus.PENDING
        return cls(
            id=str(payload.get("id") or payload.get("task_id") or ""),
            subject=str(payload.get("subject", "")),
            description=str(payload.get("description", "")),
            status=status,
            active_form=str(payload.get("active_form") or payload.get("activeForm") or ""),
            owner=str(payload.get("owner") or "main"),
            parent_id=str(payload.get("parent_id") or payload.get("parentId") or ""),
            depends_on=[str(item) for item in payload.get("depends_on", payload.get("dependsOn", [])) or []],
            execution_hint=str(payload.get("execution_hint") or payload.get("executionHint") or "auto"),
            workspace_scope=[str(item) for item in payload.get("workspace_scope", payload.get("workspaceScope", [])) or []],
            parallel_group=str(payload.get("parallel_group") or payload.get("parallelGroup") or ""),
            acceptance_criteria=[str(item) for item in payload.get("acceptance_criteria", payload.get("acceptanceCriteria", [])) or []],
            verify_commands=[str(item) for item in payload.get("verify_commands", payload.get("verifyCommands", [])) or []],
            evidence=[dict(item) for item in payload.get("evidence", []) or [] if isinstance(item, dict)],
            blocker_reason=str(payload.get("blocker_reason") or payload.get("blockerReason") or ""),
            next_action=str(payload.get("next_action") or payload.get("nextAction") or ""),
            created_at=str(payload.get("created_at") or ""),
            updated_at=str(payload.get("updated_at") or ""),
        )


@dataclass(slots=True)
class RunViewModel:
    run_id: str
    user_text: str
    status: RunStatus = RunStatus.PENDING
    messages: list[MessageViewModel] = field(default_factory=list)
    tool_steps: dict[str, ToolStepViewModel] = field(default_factory=dict)
    tool_order: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=monotonic)
    ended_at: float | None = None
    final_text: str = ""
    error: str = ""
    pause_reason: str = ""
    next_action: str = ""
    verifications: int = 0
    todo_items: list[TaskItemViewModel] = field(default_factory=list)
    plan_questions: list[PlanQuestionViewModel] = field(default_factory=list)
    plans: list[PlanReviewViewModel] = field(default_factory=list)
    background_tasks: list[str] = field(default_factory=list)
    subagents: list[str] = field(default_factory=list)
    parallel_batches: list[str] = field(default_factory=list)
    hooks: list[str] = field(default_factory=list)
    mcp_sources: list[str] = field(default_factory=list)
    sandbox_review: SandboxReviewViewModel | None = None
    compact: bool = True
    usage: UsagePlaceholder = field(default_factory=UsagePlaceholder)

    @property
    def assistant_messages(self) -> list[str]:
        return [message.content for message in self.messages if message.role == MessageRole.ASSISTANT]

    def add_message(self, role: MessageRole | str, content: str, *, streaming: bool = False) -> None:
        self.messages.append(MessageViewModel(MessageRole(role), content, streaming=streaming))

    def append_assistant_delta(self, delta: str) -> None:
        if self.messages and self.messages[-1].role == MessageRole.ASSISTANT and self.messages[-1].streaming:
            self.messages[-1].content += delta
            self.messages[-1].delta_buffer += delta
            return
        self.messages.append(
            MessageViewModel(
                role=MessageRole.ASSISTANT,
                content=delta,
                streaming=True,
                delta_buffer=delta,
            )
        )

    def finalize_streaming_assistant(self, content: str = "") -> None:
        if self.messages and self.messages[-1].role == MessageRole.ASSISTANT and self.messages[-1].streaming:
            self.messages[-1].streaming = False
            if content:
                self.messages[-1].content = content
            return
        if content:
            self.add_message(MessageRole.ASSISTANT, content, streaming=False)

    def upsert_tool(self, step: ToolStepViewModel) -> ToolStepViewModel:
        existing = self.tool_steps.get(step.tool_call_id)
        if existing is None:
            self.tool_steps[step.tool_call_id] = step
            self.tool_order.append(step.tool_call_id)
            return step
        existing.name = step.name
        existing.arguments = step.arguments
        existing.diff_preview = step.diff_preview
        existing.permission_decision = step.permission_decision
        existing.metadata = dict(step.metadata)
        return existing

    def finish(self, status: RunStatus | str = RunStatus.OK, final_text: str = "") -> None:
        self.status = RunStatus(status)
        self.final_text = final_text
        self.ended_at = monotonic()


@dataclass(slots=True)
class StatusLineViewModel:
    cwd: str
    git_branch: str = "unknown"
    model: str = "unknown"
    permission_mode: str = "default"
    run_state: str = "idle"
    session_id: str = "unknown"
    context: str = "unknown"
    cost: str = "unknown"
    duration: str = "unknown"
    hooks: str = "pending"


@dataclass(slots=True)
class SlashCommandViewModel:
    name: str
    description: str
    argument_hint: str = ""
    implemented: bool = True
    category: str = "general"

    @property
    def display(self) -> str:
        suffix = f" {self.argument_hint}" if self.argument_hint else ""
        marker = "" if self.implemented else " (placeholder)"
        return f"/{self.name}{suffix} - {self.description}{marker}"


@dataclass(slots=True)
class AgentEvent:
    event: str
    run_id: str
    tool_call_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    source: Literal["agent", "tui", "session"] = "agent"


def excerpt(value: str, limit: int = 600) -> str:
    value = value.strip()
    if len(value) <= limit:
        return value
    return value[: limit - 15].rstrip() + "\n[truncated]"
