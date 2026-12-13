"""Goal verification for ordinary AgentLab runs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from agentlab.context.manager import ContextManager
from agentlab.core.models import UsageInfo
from agentlab.providers.base import LLMProvider, complete_with_retry
from agentlab.session.session import SessionRuntime

VerificationStatus = Literal["complete", "continue", "needs_input", "blocked"]
VerificationMode = Literal["auto", "always", "off"]
VerificationGateAction = Literal["finish", "verify", "continue"]
_OPEN_TASK_STATUSES = {"pending", "in_progress"}


@dataclass(slots=True)
class SessionProjection:
    messages: list[dict[str, Any]] = field(default_factory=list)
    approved_plan: str = ""


@dataclass(slots=True)
class RunEvidence:
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    changed_files: list[str] = field(default_factory=list)
    web_failures: list[dict[str, str]] = field(default_factory=list)


def append_web_failure_disclosure(final_text: str, failures: list[dict[str, str]]) -> str:
    """Make unresolved web evidence gaps visible even when verification is skipped."""

    if not failures:
        return final_text
    disclosures: list[str] = []
    for failure in failures:
        source = failure.get("source") or "unknown source"
        category = failure.get("category") or "web_request_failed"
        tool = failure.get("tool") or "web tool"
        disclosure = f"- {tool} could not verify {source} ({category}). Claims depending on this source remain unverified."
        if disclosure not in final_text:
            disclosures.append(disclosure)
    if not disclosures:
        return final_text
    heading = "" if "## Web research limitations" in final_text else "\n\n## Web research limitations"
    return (final_text.rstrip() + heading + "\n" + "\n".join(disclosures)).strip()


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

    def __init__(self, *, session: SessionRuntime) -> None:
        self.session = session

    def decide(
        self,
        *,
        mode: VerificationMode,
        run_id: str,
        has_verifier_continuation: bool,
    ) -> VerificationGateDecision:
        if mode == "off":
            return VerificationGateDecision(action="finish", reason="mode_off")
        if mode == "always":
            return VerificationGateDecision(action="verify", reason="mode_always")
        if has_verifier_continuation:
            return VerificationGateDecision(action="verify", reason="verifier_continuation")
        if self.has_active_approved_plan():
            return VerificationGateDecision(action="verify", reason="active_approved_plan")
        return VerificationGateDecision(action="finish", reason="no_durable_objective")

    def has_unfinished_tasks(self) -> bool:
        return any(task.status in _OPEN_TASK_STATUSES for task in self.session.tasks.list())

    def has_actionable_tasks(self) -> bool:
        return any(task.status == "in_progress" for task in self.session.tasks.list())

    def has_in_progress_tasks(self) -> bool:
        return any(task.status == "in_progress" for task in self.session.tasks.list())

    def has_approved_plan_for_run(self, run_id: str) -> bool:
        plan = self.session.latest_approved_plan()
        return plan is not None

    def has_active_approved_plan(self) -> bool:
        return self.session.latest_approved_plan() is not None

    def continuation_message(self, decision: VerificationGateDecision) -> str:
        next_action = decision.next_action.strip() or "Continue the run until the verifier condition is satisfied."
        lines = [
            "The previous assistant message was a candidate final answer, but AgentLab's verification gate determined the run should continue.",
            f"Reason: {decision.reason}",
            f"Next action: {next_action}",
        ]
        lines.append("Continue from the current workspace state. Use tools as needed before giving a final answer.")
        return "\n".join(lines)

    def unfinished_task_summary(self) -> str:
        lines: list[str] = []
        for task in self.session.tasks.list():
            if task.status not in _OPEN_TASK_STATUSES:
                continue
            label = task.active_form if task.status == "in_progress" and task.active_form else task.subject
            blocked = f" | blockedBy={','.join(task.blocked_by)}" if task.blocked_by else ""
            lines.append(f"- [{task.status}] {task.id}: {label}{blocked}")
        return "\n".join(lines)


class RunVerifier:
    """Ask the model whether a candidate final answer truly satisfies the run."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        model: str,
        session: SessionRuntime,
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
        projection: SessionProjection | None = None,
        evidence: RunEvidence | None = None,
        attempt_callback=None,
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
            {"role": "user", "content": self._prompt(objective, candidate_final, model_calls, max_model_calls, tool_steps, max_tool_steps, projection=projection, evidence=evidence)},
        ]
        response = await complete_with_retry(
            lambda: self.provider.complete_with_config(
                messages=messages,
                tools=[],
                model=self.model,
                run_config=getattr(self, "run_config", None),
            ),
            on_attempt=attempt_callback,
        )
        decision = self._parse_decision(response.content)
        self.session.writer.append(
            "verification",
            {
                "objective": objective,
                "decision": decision.model_dump(),
                "tool_results": list((evidence or RunEvidence()).tool_results),
                "changed_files": list((evidence or RunEvidence()).changed_files),
                "web_failures": list((evidence or RunEvidence()).web_failures),
            },
        )
        return decision, response.usage, response.content

    def fallback(self, *, candidate_final: str, error: str = "") -> VerificationDecision:
        return VerificationDecision(status="complete", reason=error or "verifier unavailable; no unfinished tasks remain", final_text=candidate_final)

    def has_unfinished_tasks(self) -> bool:
        return any(task.status in _OPEN_TASK_STATUSES for task in self.session.tasks.list())

    def unfinished_task_summary(self) -> str:
        lines: list[str] = []
        for task in self.session.tasks.list():
            if task.status not in _OPEN_TASK_STATUSES:
                continue
            label = task.active_form if task.status == "in_progress" and task.active_form else task.subject
            lines.append(f"- [{task.status}] {task.id}: {label}")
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
        *,
        projection: SessionProjection | None = None,
        evidence: RunEvidence | None = None,
    ) -> str:
        projection = projection or SessionProjection(
            messages=self.session.active_messages_after_compaction(),
            approved_plan=(self.session.latest_approved_plan().markdown if self.session.latest_approved_plan() else ""),
        )
        evidence = evidence or RunEvidence(tool_results=self._recent_tool_results())
        task_snapshot = self._task_snapshot()
        plan_snapshot = projection.approved_plan
        recent_tools = self._recent_tool_summary()
        compaction = self.session.latest_compaction()
        parts = [
            f"Objective:\n{objective}",
            f"Candidate final answer:\n{candidate_final}",
            f"Budget:\nmodel_calls={model_calls}/{max_model_calls}\ntool_steps={tool_steps}/{max_tool_steps}",
            (
                "Verification policy:\n"
                "- If an approved plan is present, treat it as the execution contract.\n"
                "- Complete only when the candidate final is supported by recent evidence and satisfies the plan's Validation and Done When sections.\n"
                "- If the implementation deviated from the plan, complete only when the deviation is explicitly justified and still satisfies the user's objective.\n"
                "- If concrete work remains, return continue with the next action. If the next step requires a user decision, return needs_input."
            ),
        ]
        if task_snapshot:
            parts.append(task_snapshot)
        if plan_snapshot:
            parts.append("Approved plan:\n" + plan_snapshot)
        if recent_tools:
            parts.append("Recent tool results:\n" + recent_tools)
        if evidence.web_failures:
            failures = "\n".join(
                f"- {item.get('tool') or 'web tool'}: source={item.get('source') or 'unknown source'}; "
                f"category={item.get('category') or 'web_request_failed'}"
                for item in evidence.web_failures
            )
            parts.append(
                "Unrecovered web evidence failures from this run:\n"
                + failures
                + "\nA complete final_text must explicitly disclose each affected source and category, and say that dependent claims remain unverified."
            )
        if compaction and compaction.summary:
            parts.append("Latest durable context summary:\n" + compaction.summary[:3000])
        parts.append(
            "Return JSON only. For complete, final_text should be the final user-facing answer. "
            "For continue, next_action must be a concrete instruction for the main agent. "
            "For needs_input or blocked, final_text should explain the pause clearly."
        )
        return "\n\n".join(parts)

    def _task_snapshot(self) -> str:
        tasks = self.session.tasks.list()
        if not tasks:
            return ""
        return "Current tasks:\n" + "\n".join(
            f"- [{task.status}] {task.id}: {task.active_form if task.status == 'in_progress' and task.active_form else task.subject}"
            for task in tasks
            if task.status != "completed"
        )

    def _recent_tool_results(self) -> list[dict[str, Any]]:
        return [
            {"name": message.get("name") or "tool", "content": str(message.get("content") or "")[:1000]}
            for message in self.session.active_messages_after_compaction()
            if message.get("role") == "tool"
        ][-6:]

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
