"""Plan-mode interaction tools."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from agentlab.core.models import PlanArtifact, PlanDecision, PlanStatus
from agentlab.permissions import ToolCapability
from agentlab.session import now_iso
from agentlab.tools.base import Tool, ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus


class AskUserQuestionArgs(BaseModel):
    question: str = Field(min_length=1)
    options: list[str] = Field(min_length=2, max_length=4)
    allow_free_text: bool = True

    @field_validator("options")
    @classmethod
    def options_must_not_be_empty(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if len(cleaned) < 2:
            raise ValueError("at least two non-empty options are required")
        return cleaned


class ProposePlanArgs(BaseModel):
    title: str = Field(min_length=1)
    markdown: str = Field(min_length=1)


class PlanningInteractionTool(Tool):
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,))

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()


class PlanOnlyTool(PlanningInteractionTool):
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), plan_only=True)
    plan_only = True


class AskUserQuestionTool(PlanningInteractionTool):
    name = "ask_user_question"
    description = "Ask the user a clarifying question with 2-4 concrete options when planning or an approved plan needs input."
    args_model = AskUserQuestionArgs

    async def run(self, args: AskUserQuestionArgs, ctx: ToolExecutionContext) -> ToolResult:
        response = await ctx.request_user_input(
            {
                "run_id": ctx.run_id,
                "question": args.question,
                "options": args.options,
                "allow_free_text": args.allow_free_text,
            }
        )
        answer = str(response.get("answer") or response.get("feedback") or "").strip()
        selected = str(response.get("selected") or "").strip()
        payload = {"question": args.question, "selected": selected, "answer": answer, "event": "plan_question_answered"}
        return ToolResult(ToolStatus.OK, json.dumps(payload, ensure_ascii=False), payload)


class ProposePlanTool(PlanOnlyTool):
    name = "propose_plan"
    description = (
        "Exit plan mode by submitting a complete approved-plan candidate for user review before editing. "
        "The markdown should include Goal, Constraints, Implementation Plan, Files, Validation, Done When, and Risks / Questions."
    )
    args_model = ProposePlanArgs

    async def run(self, args: ProposePlanArgs, ctx: ToolExecutionContext) -> ToolResult:
        timestamp = now_iso()
        plan = PlanArtifact(
            plan_id=f"plan-{uuid4().hex[:8]}",
            run_id=ctx.run_id,
            prompt="",
            title=args.title,
            markdown=args.markdown,
            status=PlanStatus.PROPOSED,
            created_at=timestamp,
            updated_at=timestamp,
        )
        response = await ctx.review_plan(plan.to_dict())
        decision_value = str(response.get("decision") or PlanDecision.CANCEL.value)
        try:
            decision = PlanDecision(decision_value)
        except ValueError:
            decision = PlanDecision.CANCEL
        feedback = str(response.get("feedback") or "")
        if decision == PlanDecision.CONTINUE_PLANNING:
            status = PlanStatus.FEEDBACK
        elif decision == PlanDecision.CANCEL:
            status = PlanStatus.CANCELLED
        else:
            status = PlanStatus.APPROVED
        updated = PlanArtifact(
            plan_id=plan.plan_id,
            run_id=plan.run_id,
            prompt=plan.prompt,
            title=plan.title,
            markdown=plan.markdown,
            status=status,
            decision=decision,
            feedback=feedback,
            created_at=plan.created_at,
            updated_at=now_iso(),
        )
        payload = updated.to_dict()
        payload["event"] = "plan_reviewed"
        payload["plan_exit"] = True
        payload["next_permission_mode"] = str(response.get("next_permission_mode") or "")
        return ToolResult(ToolStatus.OK, json.dumps(payload, ensure_ascii=False), payload)
