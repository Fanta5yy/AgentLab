"""Plan-mode interaction tools backed by global Markdown plan files."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentlab.core.models import PlanDecision
from agentlab.permissions import ToolCapability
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


class EnterPlanModeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExitPlanModeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlanningInteractionTool(Tool):
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,))

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()


class PlanOnlyTool(PlanningInteractionTool):
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SESSION_MUTATION,),
        plan_only=True,
        session_mutation=True,
    )
    plan_only = True


class AskUserQuestionTool(PlanningInteractionTool):
    name = "ask_user_question"
    description = "Ask the user a clarifying question with 2-4 concrete options when planning or execution needs input."
    prompt_guidance = "Use only for a material ambiguity or blocker. In plan mode, clarify requirements before requesting plan approval."
    args_model = AskUserQuestionArgs

    async def run(self, args: AskUserQuestionArgs, ctx: ToolExecutionContext) -> ToolResult:
        response = await ctx.request_user_input(
            {"run_id": ctx.run_id, "question": args.question, "options": args.options, "allow_free_text": args.allow_free_text}
        )
        answer = str(response.get("answer") or response.get("feedback") or "").strip()
        selected = str(response.get("selected") or "").strip()
        payload = {"question": args.question, "selected": selected, "answer": answer, "event": "plan_question_answered"}
        return ToolResult(ToolStatus.OK, json.dumps(payload, ensure_ascii=False), payload)


class EnterPlanModeTool(PlanningInteractionTool):
    name = "EnterPlanMode"
    description = "Enter durable plan mode and allocate a Markdown plan file outside the workspace."
    prompt_guidance = "Use for genuinely ambiguous, high-impact, or durable multi-step work. Do not use it for simple edits or pure exploration."
    args_model = EnterPlanModeArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SESSION_MUTATION,),
        session_mutation=True,
    )

    async def run(self, args: EnterPlanModeArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = ctx.session
        if session is None or not hasattr(session, "enter_plan_mode"):
            return ToolResult(ToolStatus.ERROR, "EnterPlanMode requires an active session.", {"error_type": "plan_error"})
        plan = session.enter_plan_mode()
        payload = {
            "event": "plan_entered",
            "state": plan.status,
            "slug": plan.slug,
            "planPath": str(session.plans.read(plan.slug).path),
        }
        return ToolResult(ToolStatus.OK, json.dumps(payload, ensure_ascii=False), payload)


class ExitPlanModeTool(PlanOnlyTool):
    name = "ExitPlanMode"
    description = "Read the current plan file and request approval to leave plan mode."
    prompt_guidance = "Call only after the plan file is complete and unresolved questions have been handled; this tool, not a normal reply, requests plan approval."
    args_model = ExitPlanModeArgs

    async def run(self, args: ExitPlanModeArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = ctx.session
        if session is None or not hasattr(session, "latest_plan"):
            return ToolResult(ToolStatus.ERROR, "ExitPlanMode requires an active session.", {"error_type": "plan_error"})
        current = session.latest_plan()
        if current is None or current.status not in {"entered", "rejected"}:
            return ToolResult(ToolStatus.ERROR, "Plan mode is not active.", {"error_type": "plan_error"})
        try:
            document = session.plans.read(current.slug)
        except FileNotFoundError as exc:
            return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "plan_missing", "slug": current.slug})
        if not document.markdown.strip():
            return ToolResult(ToolStatus.ERROR, "Plan file is empty.", {"error_type": "plan_empty", "slug": current.slug})
        review_payload = {
            "slug": current.slug,
            "title": current.title,
            "markdown": document.markdown,
            "file_path": str(document.path),
            "file_hash": document.sha256,
            "status": "proposed",
        }
        response = await ctx.review_plan(review_payload)
        decision_value = str(response.get("decision") or PlanDecision.CANCEL.value)
        approved = decision_value in {
            PlanDecision.APPROVE_DEFAULT.value,
            PlanDecision.APPROVE_ACCEPT_EDITS.value,
            PlanDecision.APPROVE_ASK.value,
            PlanDecision.APPROVE_AUTO.value,
        }
        feedback = str(response.get("feedback") or "")
        try:
            reviewed = session.review_plan(approved=approved, feedback=feedback)
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "plan_error", "slug": current.slug})
        payload = {
            "event": "plan_reviewed",
            "status": reviewed.status,
            "state": reviewed.status,
            "slug": reviewed.slug,
            "title": reviewed.title,
            "markdown": reviewed.markdown,
            "file_path": str(session.plans.read(reviewed.slug).path),
            "file_hash": reviewed.sha256,
            "feedback": reviewed.feedback,
            "plan_exit": approved,
            "next_permission_mode": str(response.get("next_permission_mode") or ""),
        }
        return ToolResult(ToolStatus.OK, json.dumps(payload, ensure_ascii=False), payload)
