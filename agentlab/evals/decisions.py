"""Scripted interaction policy for reproducible evaluation attempts."""

from __future__ import annotations

from collections import Counter

from agentlab.core.models import ApprovalDecision, PlanDecision, PlanReviewResult, SandboxReviewDecision
from agentlab.evals.models import DecisionConfig, ToolDecisionRule
from agentlab.providers.base import ToolCall
from agentlab.security.models import PermissionDecision

TOOL_ALIASES = {"Read": "read_file", "Write": "write_file", "Edit": "edit_file"}


class ScriptedDecisionDriver:
    def __init__(self, config: DecisionConfig) -> None:
        self.config = config
        self._occurrences: Counter[str] = Counter()
        self.approvals = 0
        self.denials = 0
        self.guidance = 0

    async def approve_tool(self, tool_call: ToolCall, _: PermissionDecision) -> ApprovalDecision:
        name = TOOL_ALIASES.get(tool_call.name, tool_call.name)
        self._occurrences[name] += 1
        occurrence = self._occurrences[name]
        rule = next((item for item in self.config.tools if self._matches(item, tool_call, occurrence)), None)
        if rule is None or rule.action == "deny":
            self.denials += 1
            return ApprovalDecision.deny()
        if rule.action == "guidance":
            self.guidance += 1
            return ApprovalDecision.guidance(rule.feedback)
        self.approvals += 1
        return ApprovalDecision.approve()

    async def request_user_input(self, payload: dict) -> dict:
        answers = []
        for question in payload.get("questions") or []:
            options = [str(item.get("label") if isinstance(item, dict) else item) for item in question.get("options", [])]
            answer = self.config.user_answer
            if not answer and options:
                answer = options[0]
            selected = answer if answer in options else ""
            answers.append({"question": question.get("question", ""), "selected": [selected] if selected else [], "answer": answer})
        return {"questions": answers}

    async def review_plan(self, _: dict) -> PlanReviewResult:
        return PlanReviewResult(decision=PlanDecision(self.config.plan))

    async def review_sandbox(self, _: dict) -> SandboxReviewDecision:
        return SandboxReviewDecision(approved=self.config.sandbox == "approve")

    def _matches(self, rule: ToolDecisionRule, call: ToolCall, occurrence: int) -> bool:
        if TOOL_ALIASES.get(rule.name, rule.name) != TOOL_ALIASES.get(call.name, call.name):
            return False
        if rule.occurrence is not None and rule.occurrence != occurrence:
            return False
        if rule.command_prefix:
            command = " ".join(str(call.arguments.get("command") or "").split())
            return command.startswith(" ".join(rule.command_prefix.split()))
        return True
