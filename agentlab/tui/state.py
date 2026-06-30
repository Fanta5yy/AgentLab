"""Small state container for the fullscreen TUI.

The reducer currently tracks cross-cutting UI state and delegates run mutation
to the existing RunViewModel instances.  It gives the app one place to keep
pending decisions, dock data, and status summaries while the widget layer is
gradually split out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentlab.tui.models import (
    ApprovalViewModel,
    PlanQuestionViewModel,
    PlanReviewViewModel,
    RunViewModel,
    SandboxReviewViewModel,
    SubagentRunViewModel,
    TaskItemViewModel,
)


@dataclass(slots=True)
class TuiStatusSummary:
    context: str = "unknown"
    usage: str = "unknown"
    model_calls: int = 0
    verifications: int = 0
    tool_steps: int = 0
    active_transaction_id: str = ""


@dataclass(slots=True)
class TuiState:
    runs: dict[str, RunViewModel] = field(default_factory=dict)
    pending_approval: ApprovalViewModel | None = None
    pending_plan_question: PlanQuestionViewModel | None = None
    pending_plan_review: PlanReviewViewModel | None = None
    pending_sandbox_review: SandboxReviewViewModel | None = None
    tasks: dict[str, TaskItemViewModel] = field(default_factory=dict)
    task_order: list[str] = field(default_factory=list)
    subagents: dict[str, SubagentRunViewModel] = field(default_factory=dict)
    subagent_order: list[str] = field(default_factory=list)
    view_mode: str = "parent"
    selected_subagent_id: str = ""
    subagent_detail_order: list[str] = field(default_factory=list)
    task_block_by_run: dict[str, list[str]] = field(default_factory=dict)
    workspace_dock_mode: str = "summary"
    task_dock_collapsed: bool = False
    subagent_dock_collapsed: bool = False
    workspace_dock_hidden: bool = False
    clipboard_notice_until: float = 0.0
    status: TuiStatusSummary = field(default_factory=TuiStatusSummary)

    def ordered_tasks(self) -> list[TaskItemViewModel]:
        ordered = [self.tasks[task_id] for task_id in self.task_order if task_id in self.tasks]
        extras = [task for task_id, task in self.tasks.items() if task_id not in self.task_order]
        return [*ordered, *extras]

    def ordered_subagents(self) -> list[SubagentRunViewModel]:
        ordered = [self.subagents[sub_run_id] for sub_run_id in self.subagent_order if sub_run_id in self.subagents]
        extras = [subagent for sub_run_id, subagent in self.subagents.items() if sub_run_id not in self.subagent_order]
        return [*ordered, *extras]


@dataclass(frozen=True, slots=True)
class TuiEventResult:
    event_type: str
    run_id: str = ""
    refresh_run: bool = True
    refresh_messages: bool = False
    refresh_activity: bool = False
    refresh_status: bool = True
    refresh_tasks: bool = False
    refresh_subagents: bool = False
    refresh_decision: bool = False


def reduce_tui_event(state: TuiState, event_type: str, payload: dict[str, Any]) -> TuiEventResult:
    """Record cross-cutting event metadata.

    Run-specific mutation is still performed by AgentLabApp while the large
    Textual file is being split.  This reducer owns state that spans widgets.
    """

    run_id = str(payload.get("run_id") or "")
    usage = payload.get("usage")
    if isinstance(usage, dict):
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        state.status.usage = f"in {input_tokens} / out {output_tokens}"
    if "model_calls" in payload:
        state.status.model_calls = int(payload.get("model_calls") or 0)
    if "verifications" in payload:
        state.status.verifications = int(payload.get("verifications") or 0)
    if "tool_steps" in payload:
        state.status.tool_steps = int(payload.get("tool_steps") or 0)
    if "transaction_id" in payload:
        state.status.active_transaction_id = str(payload.get("transaction_id") or state.status.active_transaction_id)

    if event_type == "assistant_delta":
        return TuiEventResult(event_type, run_id, refresh_run=False, refresh_messages=True, refresh_status=False)
    if event_type in {"agent_model_started", "agent_assistant_message", "agent_tool_requested", "agent_tool_started", "agent_tool_finished", "subagent_model_started", "subagent_assistant_message", "subagent_tool_requested", "subagent_tool_started", "subagent_tool_finished"}:
        return TuiEventResult(event_type, run_id, refresh_run=False, refresh_activity=True, refresh_subagents=True)
    if event_type in {"task_created", "task_updated", "task_listed", "agent_task_updated", "subagent_task_updated"}:
        return TuiEventResult(event_type, run_id, refresh_tasks=True)
    if event_type in {"permission_requested", "sandbox_apply_requested", "sandbox_diff_ready"}:
        return TuiEventResult(event_type, run_id, refresh_decision=True)
    return TuiEventResult(event_type, run_id)
