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


class ActivityItemKind(StrEnum):
    TOOL = "tool"
    TOOL_SUMMARY = "tool_summary"
    SUBAGENT = "subagent"
    SYSTEM = "system"
    BATCH = "batch"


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
    APPROVE_DEFAULT = "approve_default"
    APPROVE_ACCEPT_EDITS = "approve_accept_edits"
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

    @property
    def display_group(self) -> str:
        if is_subagent_artifact_poll(self):
            return "subagent_artifact_poll"
        if self.status in {
            ToolStepStatus.AWAITING_APPROVAL,
            ToolStepStatus.ERROR,
            ToolStepStatus.DENIED,
            ToolStepStatus.CANCELLED,
        }:
            return "visible_tool"
        if self.diff_preview:
            return "visible_tool"
        if self.name in {"write_file", "edit_file", "batch_replace", "run_shell", "sandbox_apply"}:
            return "visible_tool"
        if self.name == "Agent":
            return "subagent_dispatch"
        if self.name in {"read_file", "read_tool_result", "read_artifact", "list_dir", "search_text", "glob_files", "web_search", "web_fetch"}:
            return "minor_read"
        return "visible_tool"

    @property
    def is_minor_success(self) -> bool:
        return self.display_group in {"minor_read", "subagent_dispatch"} and self.status == ToolStepStatus.OK

    @property
    def should_show_inline(self) -> bool:
        return not self.is_minor_success and self.display_group != "subagent_artifact_poll"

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
            ToolStepStatus.ERROR,
            ToolStepStatus.DENIED,
            ToolStepStatus.CANCELLED,
        }:
            return True
        if self.diff_preview:
            return True
        return False


@dataclass(slots=True)
class ActivityItemViewModel:
    id: str
    kind: ActivityItemKind
    title: str
    detail: str = ""
    status: str = "ok"
    collapsed: bool = True
    user_toggled: bool = False
    lines: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=monotonic)


@dataclass(slots=True)
class SubagentRunViewModel:
    run_id: str
    sub_run_id: str
    agent: str
    task_id: str = ""
    task: str = ""
    focus: str = ""
    dispatch_id: str = ""
    status: str = "running"
    summary: str = ""
    mode: str = "foreground"
    transcript_ref: str = ""
    handoff_ref: str = ""
    last_event: str = ""
    waiting_for: str = ""
    previous_sub_run_id: str = ""
    parent_run_id: str = ""
    messages: list[MessageViewModel] = field(default_factory=list)
    tool_steps: dict[str, ToolStepViewModel] = field(default_factory=dict)
    tool_order: list[str] = field(default_factory=list)
    activity_lines: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    collapsed: bool = True
    user_toggled: bool = False
    transcript_loaded: bool = False
    transcript_missing: bool = False
    tool_count: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    phase: str = "initializing"
    current_tool: str = ""
    artifact_state: str = "pending"
    started_at: str = ""
    updated_at: str = ""
    completed_at: str = ""
    usage_unknown: bool = True

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "SubagentRunViewModel":
        return cls(
            run_id=str(payload.get("run_id") or payload.get("parent_run_id") or payload.get("parentRunId") or ""),
            sub_run_id=str(payload.get("agent_id") or payload.get("agentId") or payload.get("sub_run_id") or payload.get("subRunId") or ""),
            agent=str(payload.get("agent_name") or payload.get("agentName") or payload.get("agent") or "agent"),
            task_id=str(payload.get("task_id") or payload.get("taskId") or ""),
            task=str(payload.get("task") or ""),
            focus=str(payload.get("focus") or ""),
            dispatch_id=str(payload.get("dispatch_id") or payload.get("dispatchId") or ""),
            status=str(payload.get("status") or "running"),
            summary=str(payload.get("summary") or ""),
            mode=str(payload.get("mode") or "foreground"),
            transcript_ref=str(payload.get("transcript_ref") or payload.get("transcriptRef") or ""),
            handoff_ref=str(payload.get("result_ref") or payload.get("resultRef") or payload.get("handoff_ref") or payload.get("handoffRef") or ""),
            last_event=str(payload.get("last_event") or payload.get("lastEvent") or ""),
            waiting_for=str(payload.get("waiting_for") or payload.get("waitingFor") or ""),
            previous_sub_run_id=str(payload.get("previous_sub_run_id") or payload.get("previousSubRunId") or ""),
            parent_run_id=str(payload.get("parent_run_id") or payload.get("parentRunId") or payload.get("run_id") or ""),
            tools=[str(item) for item in payload.get("tools", []) or []],
            tool_count=int(payload.get("tool_count") or payload.get("toolCount") or 0),
            input_tokens=_optional_int(payload.get("input_tokens") or payload.get("inputTokens")),
            output_tokens=_optional_int(payload.get("output_tokens") or payload.get("outputTokens")),
            phase=str(payload.get("phase") or ""),
            current_tool=str(payload.get("current_tool") or payload.get("currentTool") or ""),
            artifact_state=str(payload.get("artifact_state") or payload.get("artifactState") or ""),
            started_at=str(payload.get("started_at") or payload.get("startedAt") or ""),
            updated_at=str(payload.get("updated_at") or payload.get("updatedAt") or ""),
            completed_at=str(payload.get("completed_at") or payload.get("completedAt") or ""),
        )

    @property
    def display_phase(self) -> str:
        if self.phase:
            return self.phase
        if self.status in {"queued"}:
            return "initializing"
        if self.status in {"waiting_permission"}:
            return "waiting_result"
        if self.status in {"completed", "ok"}:
            return "completed"
        if self.status in {"blocked", "failed", "error", "cancelled", "paused"}:
            return self.status
        if self.current_tool:
            return f"running {self.current_tool}"
        if self.last_event:
            event = self.last_event.lower()
            if "model call" in event:
                return "thinking"
            if "tool running" in event or "running tool" in event:
                return "running"
            if "tool finished" in event:
                return "waiting_result"
        return "running" if self.status == "running" else "initializing"

    @property
    def terminal(self) -> bool:
        return self.status in {"completed", "ok", "blocked", "failed", "error", "cancelled", "paused"}

    @property
    def waiting_for_handoff(self) -> bool:
        return self.status in {"running", "queued", "waiting_permission"} and self.artifact_state in {"pending", "missing", "waiting", ""}

    def add_line(self, line: str) -> None:
        if line:
            self.activity_lines.append(line)

    def add_message(self, role: MessageRole | str, content: str) -> None:
        if content:
            self.messages.append(MessageViewModel(MessageRole(role), content))

    def upsert_tool(self, step: ToolStepViewModel) -> ToolStepViewModel:
        existing = self.tool_steps.get(step.tool_call_id)
        if existing is None:
            self.tool_steps[step.tool_call_id] = step
            self.tool_order.append(step.tool_call_id)
            self.tool_count = max(self.tool_count, len(self.tool_steps))
            return step
        existing.name = step.name
        existing.arguments = step.arguments
        existing.diff_preview = step.diff_preview
        existing.permission_decision = step.permission_decision
        existing.metadata.update(step.metadata)
        self.tool_count = max(self.tool_count, len(self.tool_steps))
        return existing


@dataclass(slots=True)
class ToolStatsViewModel:
    read_files: int = 0
    read_results: int = 0
    listed_dirs: int = 0
    searched: int = 0
    web_searched: int = 0
    web_fetched: int = 0
    globbed: int = 0
    subagents_started: int = 0
    subagent_artifact_polls: int = 0
    other_minor: int = 0

    def record(self, step: ToolStepViewModel) -> None:
        if step.display_group == "subagent_artifact_poll":
            self.subagent_artifact_polls += 1
        elif step.name == "read_file":
            self.read_files += 1
        elif step.name in {"read_tool_result", "read_artifact"}:
            self.read_results += 1
        elif step.name == "list_dir":
            self.listed_dirs += 1
        elif step.name == "search_text":
            self.searched += 1
        elif step.name == "web_search":
            self.web_searched += 1
        elif step.name == "web_fetch":
            self.web_fetched += 1
        elif step.name == "glob_files":
            self.globbed += 1
        elif step.name == "Agent":
            self.subagents_started += 1
        else:
            self.other_minor += 1

    @property
    def total(self) -> int:
        return (
            self.read_files
            + self.read_results
            + self.listed_dirs
            + self.searched
            + self.web_searched
            + self.web_fetched
            + self.globbed
            + self.subagents_started
            + self.subagent_artifact_polls
            + self.other_minor
        )

    def summary(self) -> str:
        parts: list[str] = []
        if self.read_files:
            parts.append(f"Read {self.read_files} files")
        if self.read_results:
            parts.append(f"read {self.read_results} tool results")
        if self.listed_dirs:
            parts.append(f"listed {self.listed_dirs} dirs")
        if self.searched:
            parts.append(f"searched {self.searched} times")
        if self.web_searched:
            parts.append(f"web searched {self.web_searched} times")
        if self.web_fetched:
            parts.append(f"fetched {self.web_fetched} pages")
        if self.globbed:
            parts.append(f"globbed {self.globbed} patterns")
        if self.subagents_started:
            label = "agent" if self.subagents_started == 1 else "agents"
            parts.append(f"started {self.subagents_started} {label}")
        if self.subagent_artifact_polls:
            parts.append(f"waiting for {self.subagent_artifact_polls} agent results")
        if self.other_minor:
            parts.append(f"{self.other_minor} minor tools")
        return " · ".join(parts)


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
    agent_status: str = ""
    error: str = ""
    pause_reason: str = ""
    next_action: str = ""
    verifications: int = 0
    todo_items: list[TaskItemViewModel] = field(default_factory=list)
    activities: list[ActivityItemViewModel] = field(default_factory=list)
    plan_questions: list[PlanQuestionViewModel] = field(default_factory=list)
    plans: list[PlanReviewViewModel] = field(default_factory=list)
    background_tasks: list[str] = field(default_factory=list)
    subagents: list[str] = field(default_factory=list)
    subagent_runs: dict[str, SubagentRunViewModel] = field(default_factory=dict)
    subagent_order: list[str] = field(default_factory=list)
    parallel_batches: list[str] = field(default_factory=list)
    hooks: list[str] = field(default_factory=list)
    mcp_sources: list[str] = field(default_factory=list)
    sandbox_review: SandboxReviewViewModel | None = None
    compact: bool = True
    usage: UsagePlaceholder = field(default_factory=UsagePlaceholder)
    tool_stats: ToolStatsViewModel = field(default_factory=ToolStatsViewModel)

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
        existing.diff_preview = step.diff_preview or existing.diff_preview
        existing.permission_decision = step.permission_decision or existing.permission_decision
        existing.metadata.update(step.metadata)
        return existing

    def mark_tool_finished(self, tool_call_id: str, status: str, result: str) -> ToolStepViewModel | None:
        step = self.tool_steps.get(tool_call_id)
        if step is None:
            return None
        was_minor_success = step.is_minor_success
        was_finished = step.ended_at is not None
        step.mark_finished(status, result)
        if step.is_minor_success and not was_minor_success:
            self.tool_stats.record(step)
        if step.display_group == "subagent_artifact_poll" and not was_finished:
            self.tool_stats.record(step)
        return step

    def add_activity(
        self,
        kind: ActivityItemKind | str,
        title: str,
        *,
        detail: str = "",
        status: str = "ok",
        item_id: str = "",
        collapsed: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> ActivityItemViewModel:
        identifier = item_id or f"{kind}-{len(self.activities) + 1}"
        parsed_kind = kind if isinstance(kind, ActivityItemKind) else ActivityItemKind(str(kind))
        for item in self.activities:
            if item.id == identifier:
                item.title = title
                item.detail = detail
                item.status = status
                if not item.user_toggled:
                    item.collapsed = collapsed
                if metadata:
                    item.metadata.update(metadata)
                return item
        item = ActivityItemViewModel(
            id=identifier,
            kind=parsed_kind,
            title=title,
            detail=detail,
            status=status,
            collapsed=collapsed,
            metadata=dict(metadata or {}),
        )
        self.activities.append(item)
        return item

    def upsert_subagent(self, subagent: SubagentRunViewModel) -> SubagentRunViewModel:
        existing = self.subagent_runs.get(subagent.sub_run_id)
        if existing is None:
            self.subagent_runs[subagent.sub_run_id] = subagent
            self.subagent_order.append(subagent.sub_run_id)
            if subagent.agent not in self.subagents:
                self.subagents.append(subagent.agent)
            return subagent
        existing.agent = subagent.agent or existing.agent
        existing.task_id = subagent.task_id or existing.task_id
        existing.task = subagent.task or existing.task
        existing.focus = subagent.focus or existing.focus
        existing.dispatch_id = subagent.dispatch_id or existing.dispatch_id
        existing.status = subagent.status or existing.status
        existing.tools = subagent.tools or existing.tools
        existing.mode = subagent.mode or existing.mode
        existing.transcript_ref = subagent.transcript_ref or existing.transcript_ref
        existing.handoff_ref = subagent.handoff_ref or existing.handoff_ref
        existing.summary = subagent.summary or existing.summary
        existing.last_event = subagent.last_event or existing.last_event
        existing.waiting_for = subagent.waiting_for or existing.waiting_for
        existing.previous_sub_run_id = subagent.previous_sub_run_id or existing.previous_sub_run_id
        existing.parent_run_id = subagent.parent_run_id or existing.parent_run_id
        existing.tool_count = max(existing.tool_count, subagent.tool_count)
        existing.input_tokens = subagent.input_tokens if subagent.input_tokens is not None else existing.input_tokens
        existing.output_tokens = subagent.output_tokens if subagent.output_tokens is not None else existing.output_tokens
        existing.phase = subagent.phase or existing.phase
        existing.current_tool = subagent.current_tool or existing.current_tool
        existing.artifact_state = subagent.artifact_state or existing.artifact_state
        existing.started_at = subagent.started_at or existing.started_at
        existing.updated_at = subagent.updated_at or existing.updated_at
        existing.completed_at = subagent.completed_at or existing.completed_at
        if subagent.agent and subagent.agent not in self.subagents:
            self.subagents.append(subagent.agent)
        return existing

    @property
    def subagent_group_summary(self) -> dict[str, Any]:
        items = [self.subagent_runs[sub_run_id] for sub_run_id in self.subagent_order if sub_run_id in self.subagent_runs]
        if not items:
            return {}
        active = [item for item in items if item.status in {"queued", "running", "waiting_permission"}]
        completed = [item for item in items if item.status in {"completed", "ok"}]
        blocked = [item for item in items if item.status == "blocked"]
        failed = [item for item in items if item.status in {"failed", "error"}]
        paused = [item for item in items if item.status == "paused"]
        return {
            "total": len(items),
            "active": len(active),
            "completed": len(completed),
            "blocked": len(blocked),
            "failed": len(failed),
            "paused": len(paused),
            "items": items,
        }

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


def is_subagent_artifact_poll(step: ToolStepViewModel) -> bool:
    path_values = [
        str(step.arguments.get("path") or ""),
        str(step.arguments.get("file_path") or ""),
        str(step.arguments.get("target") or ""),
        str(step.arguments.get("command") or ""),
    ]
    text = " ".join(path_values)
    if "agents/" not in text and "agents" not in text:
        return False
    if step.name in {"read_file", "read_tool_result", "read_artifact"}:
        return "result" in text or "transcript" in text
    if step.name == "list_dir":
        return "agents" in text
    if step.name == "run_shell":
        lowered = text.lower()
        return ("result" in lowered or "transcript" in lowered or "agents" in lowered) and any(token in lowered for token in {"sleep", "find", "ls", "test", "cat"})
    return False


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
