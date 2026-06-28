"""Goal verification for ordinary AgentLab runs."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from agentlab.core.models import PlanStatus, TaskStatus, UsageInfo
from agentlab.core.context import ContextManager
from agentlab.providers.base import LLMProvider
from agentlab.session import SessionStore


VerificationStatus = Literal["complete", "continue", "needs_input", "blocked"]
VerificationMode = Literal["auto", "always", "off"]
VerificationGateAction = Literal["finish", "verify", "continue"]
_UNFINISHED_TASK_STATUSES = {
    TaskStatus.PENDING,
    TaskStatus.READY,
    TaskStatus.IN_PROGRESS,
    TaskStatus.BLOCKED,
    TaskStatus.FAILED,
}


class VerificationDecision(BaseModel):
    status: VerificationStatus
    reason: str = Field(default="")
    final_text: str = Field(default="")
    next_action: str = Field(default="")


class VerificationGateDecision(BaseModel):
    action: VerificationGateAction
    reason: str = Field(default="")
    next_action: str = Field(default="")


class VerificationGate:
    """Decide whether a candidate stop needs the heavier verifier."""

    def __init__(self, *, session: SessionStore) -> None:
        self.session = session

    def decide(
        self,
        *,
        mode: VerificationMode,
        run_id: str,
        has_run_task_activity: bool,
        has_verifier_continuation: bool,
    ) -> VerificationGateDecision:
        if self.has_in_progress_tasks():
            return VerificationGateDecision(
                action="continue",
                reason="task_guard_in_progress",
                next_action=(
                    "Continue the in-progress backend task, then complete it with curated evidence, "
                    "or explicitly block, fail, or replan it before moving to unrelated work."
                ),
            )
        if self.has_failed_tasks():
            return VerificationGateDecision(
                action="continue",
                reason="task_guard_failed",
                next_action="Fix the failed backend task or use task_replan before giving a final answer.",
            )
        if self.has_ready_tasks():
            return VerificationGateDecision(
                action="continue",
                reason="task_guard_ready",
                next_action=(
                    "Continue by calling task_next, then mark the selected backend task in_progress "
                    "and work it to completion, blockage, failure, or replan."
                ),
            )
        if self.has_blocked_tasks():
            return VerificationGateDecision(action="verify", reason="blocked_task")
        if mode == "off":
            return VerificationGateDecision(action="finish", reason="mode_off")
        if mode == "always":
            return VerificationGateDecision(action="verify", reason="mode_always")
        if has_verifier_continuation:
            return VerificationGateDecision(action="verify", reason="verifier_continuation")
        if has_run_task_activity:
            return VerificationGateDecision(action="verify", reason="task_activity_completed")
        if self.has_approved_plan_for_run(run_id):
            return VerificationGateDecision(action="verify", reason="approved_plan")
        return VerificationGateDecision(action="finish", reason="no_durable_objective")

    def has_unfinished_tasks(self) -> bool:
        return any(task.status in _UNFINISHED_TASK_STATUSES for task in self.session.latest_tasks())

    def has_actionable_tasks(self) -> bool:
        return any(task.status in {TaskStatus.READY, TaskStatus.IN_PROGRESS, TaskStatus.FAILED} for task in self.session.latest_tasks())

    def has_in_progress_tasks(self) -> bool:
        return any(task.status == TaskStatus.IN_PROGRESS for task in self.session.latest_tasks())

    def has_failed_tasks(self) -> bool:
        return any(task.status == TaskStatus.FAILED for task in self.session.latest_tasks())

    def has_ready_tasks(self) -> bool:
        return any(task.status == TaskStatus.READY for task in self.session.latest_tasks())

    def has_blocked_tasks(self) -> bool:
        return any(task.status in {TaskStatus.PENDING, TaskStatus.BLOCKED} for task in self.session.latest_tasks())

    def has_approved_plan_for_run(self, run_id: str) -> bool:
        return any(plan.run_id == run_id and plan.status == PlanStatus.APPROVED for plan in self.session.latest_plans())

    def continuation_message(self, decision: VerificationGateDecision) -> str:
        next_action = decision.next_action.strip() or "Continue the run until durable task state is complete."
        lines = [
            "The previous assistant message was a candidate final answer, but AgentLab's verification gate determined the run should continue.",
            f"Reason: {decision.reason}",
            f"Next action: {next_action}",
        ]
        unfinished = self.unfinished_task_summary()
        if unfinished:
            lines.append("Unfinished backend tasks:")
            lines.append(unfinished)
        lines.append("Continue from the current workspace state. Use tools as needed, and update backend tasks before giving a final answer.")
        return "\n".join(lines)

    def unfinished_task_summary(self) -> str:
        lines: list[str] = []
        for task in self.session.latest_tasks():
            if task.status not in _UNFINISHED_TASK_STATUSES:
                continue
            label = task.active_form if task.status.value == "in_progress" and task.active_form else task.subject
            suffix = ""
            if task.next_action:
                suffix = f" | next: {task.next_action}"
            elif task.blocker_reason:
                suffix = f" | blocked: {task.blocker_reason}"
            lines.append(f"- [{task.status.value}] {task.id}: {label}{suffix}")
        return "\n".join(lines)


class RunVerifier:
    """Ask the model whether a candidate final answer truly satisfies the run."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        model: str,
        session: SessionStore,
        context: ContextManager,
    ) -> None:
        self.provider = provider
        self.model = model
        self.session = session
        self.context = context

    async def verify(
        self,
        *,
        objective: str,
        candidate_final: str,
        model_calls: int,
        max_model_calls: int,
        tool_steps: int,
        max_tool_steps: int,
    ) -> tuple[VerificationDecision, UsageInfo | None, str | None]:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are AgentLab's verifier. Decide whether a coding-agent run is truly done. "
                    "Return only JSON with keys: status, reason, final_text, next_action. "
                    "status must be one of complete, continue, needs_input, blocked. "
                    "Use continue when concrete work remains and the agent can do it without asking the user. "
                    "Use needs_input when the next step requires a user decision. "
                    "Use blocked when the agent cannot make meaningful progress. "
                    "Do not call tools."
                ),
            },
            {"role": "user", "content": self._prompt(objective, candidate_final, model_calls, max_model_calls, tool_steps, max_tool_steps)},
        ]
        response = await self.provider.complete(messages=messages, tools=[], model=self.model)
        decision = self._parse_decision(response.content)
        return decision, response.usage, response.content

    def fallback(self, *, candidate_final: str, error: str = "") -> VerificationDecision:
        if self.has_unfinished_tasks():
            reason = error or "verifier unavailable while backend tasks are still unfinished"
            return VerificationDecision(
                status="continue",
                reason=reason,
                next_action=(
                    "Continue the current task graph. Call task_next, resolve ready/failed/blocked items, "
                    "and only provide a final answer after verification."
                ),
            )
        return VerificationDecision(status="complete", reason=error or "verifier unavailable; no unfinished tasks remain", final_text=candidate_final)

    def has_unfinished_tasks(self) -> bool:
        return any(task.status in _UNFINISHED_TASK_STATUSES for task in self.session.latest_tasks())

    def unfinished_task_summary(self) -> str:
        lines: list[str] = []
        for task in self.session.latest_tasks():
            if task.status not in _UNFINISHED_TASK_STATUSES:
                continue
            label = task.active_form if task.status.value == "in_progress" and task.active_form else task.subject
            lines.append(f"- [{task.status.value}] {task.id}: {label}")
        return "\n".join(lines)

    def continuation_message(self, decision: VerificationDecision) -> str:
        next_action = decision.next_action.strip() or "Continue the task until the requested work is complete."
        reason = decision.reason.strip()
        lines = [
            "The previous assistant message was a candidate final answer, but AgentLab's verification determined the run should continue.",
        ]
        if reason:
            lines.append(f"Reason: {reason}")
        lines.append(f"Next action: {next_action}")
        unfinished = self.unfinished_task_summary()
        if unfinished:
            lines.append("Unfinished backend tasks:")
            lines.append(unfinished)
        lines.append("Continue from the current workspace state. Use tools as needed, and do not repeat the candidate final answer unless it becomes true.")
        return "\n".join(lines)

    def pause_message(self, decision: VerificationDecision, *, reason: str) -> str:
        final_text = decision.final_text.strip() or decision.reason.strip() or reason
        next_action = decision.next_action.strip()
        lines = [final_text]
        if next_action:
            lines.append("")
            lines.append(f"Next step when resumed: {next_action}")
        unfinished = self.unfinished_task_summary()
        if unfinished:
            lines.append("")
            lines.append("Unfinished tasks:")
            lines.append(unfinished)
        return "\n".join(line for line in lines if line is not None).strip()

    def _prompt(
        self,
        objective: str,
        candidate_final: str,
        model_calls: int,
        max_model_calls: int,
        tool_steps: int,
        max_tool_steps: int,
    ) -> str:
        task_snapshot = self.context._format_task_snapshot()
        plan_snapshot = self.context._format_plan_snapshot()
        recent_tools = self._recent_tool_summary()
        compaction = self.session.latest_compaction()
        parts = [
            f"Objective:\n{objective}",
            f"Candidate final answer:\n{candidate_final}",
            f"Budget:\nmodel_calls={model_calls}/{max_model_calls}\ntool_steps={tool_steps}/{max_tool_steps}",
        ]
        if task_snapshot:
            parts.append(task_snapshot)
        if plan_snapshot:
            parts.append(plan_snapshot)
        if recent_tools:
            parts.append("Recent tool results:\n" + recent_tools)
        if compaction and compaction.summary:
            parts.append("Latest durable context summary:\n" + compaction.summary[:3000])
        parts.append(
            "Return JSON only. For complete, final_text should be the final user-facing answer. "
            "For continue, next_action must be a concrete instruction for the main agent. "
            "For needs_input or blocked, final_text should explain the pause clearly."
        )
        return "\n\n".join(parts)

    def _recent_tool_summary(self) -> str:
        lines: list[str] = []
        for message in reversed(self.session.active_messages_after_compaction()):
            if message.get("role") != "tool":
                continue
            name = message.get("name") or dict(message.get("metadata") or {}).get("tool_name") or "tool"
            content = " ".join(str(message.get("content", "")).strip().split())
            if content:
                lines.append(f"- {name}: {content[:500]}")
            if len(lines) >= 6:
                break
        lines.reverse()
        return "\n".join(lines)

    def _parse_decision(self, content: str) -> VerificationDecision:
        text = content.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()
            if text.lower().startswith("json"):
                text = text[4:].strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"verifier returned invalid JSON: {exc}") from exc
        try:
            return VerificationDecision.model_validate(data)
        except ValidationError as exc:
            raise ValueError(f"verifier returned invalid decision: {exc}") from exc
