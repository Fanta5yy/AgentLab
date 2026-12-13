"""Plan-mode interaction tools backed by global Markdown plan files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from agentlab.core.models import PlanDecision
from agentlab.security.models import ToolCapability
from agentlab.tools.base import Tool, ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus


class AskQuestionOption(BaseModel):
    """A single selectable choice, Claude Code compatible."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, description="Short display text (1-5 words).")
    description: str = Field(default="", description="What this option means or what happens if chosen.")
    preview: str | None = Field(default=None, description="Optional mockup/snippet shown when the option is focused.")


class AskQuestion(BaseModel):
    """One question in the AskUserQuestion payload, Claude Code compatible."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    question: str = Field(min_length=1)
    header: str = Field(default="", description="Very short chip/tag label, e.g. 'Auth method'.")
    options: list[AskQuestionOption] = Field(min_length=2, max_length=4)
    multi_select: bool = Field(default=False, validation_alias=AliasChoices("multiSelect", "multi_select"))


class AskUserQuestionArgs(BaseModel):
    """Ask one or more multi-choice questions; each question has 2-4 options."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    questions: list[AskQuestion] = Field(min_length=1, max_length=4)

    @field_validator("questions")
    @classmethod
    def questions_must_be_unique(cls, value: list[AskQuestion]) -> list[AskQuestion]:
        texts = [q.question.strip() for q in value]
        if len(texts) != len(set(texts)):
            raise ValueError("question texts must be unique")
        for q in value:
            labels = [o.label.strip() for o in q.options]
            if len(labels) != len(set(labels)):
                raise ValueError(f"option labels must be unique within each question: {q.question!r}")
        return value


def _normalize_question_answers(response: dict[str, Any], questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize a QUESTION decision response into per-question answers.

    Accepts the structured shape produced by the TUI ({questions: [...]}) and
    the legacy single-question shape ({answer, selected}) used by evals drivers
    and early tests that predate the questions array. A cancelled response
    yields an empty answers list so the model sees no selection was made.
    """
    if response.get("cancelled"):
        return []
    raw = response.get("questions")
    if isinstance(raw, list) and raw:
        answers = []
        for entry in raw:
            question = str(entry.get("question") or "")
            selected = entry.get("selected")
            if isinstance(selected, str):
                selected = [selected] if selected else []
            elif not isinstance(selected, list):
                selected = []
            selected = [str(item) for item in selected if str(item).strip()]
            answer = str(entry.get("answer") or ", ".join(selected))
            answers.append({"question": question, "selected": selected, "answer": answer})
        return answers
    first = questions[0] if questions else {"question": ""}
    answer = str(response.get("answer") or "")
    selected = str(response.get("selected") or "")
    return [
        {
            "question": first.get("question", ""),
            "selected": [selected] if selected else [],
            "answer": answer,
        }
    ]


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
    name = "AskUserQuestion"
    description = "Ask the user 1-4 multi-choice questions, each with 2-4 options, when planning or execution needs input. Each question supports multiSelect."
    prompt_guidance = "Use only for a material ambiguity or blocker. In plan mode, clarify requirements before requesting plan approval. Ask several dimensions in one call instead of one question per round."
    args_model = AskUserQuestionArgs

    async def run(self, args: AskUserQuestionArgs, ctx: ToolExecutionContext) -> ToolResult:
        questions = [
            {
                "question": q.question,
                "header": q.header,
                "options": [{"label": o.label, "description": o.description, "preview": o.preview} for o in q.options],
                "multiSelect": q.multi_select,
            }
            for q in args.questions
        ]
        response = await ctx.request_user_input({"run_id": ctx.run_id, "questions": questions})
        answers = _normalize_question_answers(response, questions)
        payload = {"questions": answers, "event": "plan_question_answered"}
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
            reviewed = session.review_plan(approved=approved, feedback=feedback, expected=document)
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
