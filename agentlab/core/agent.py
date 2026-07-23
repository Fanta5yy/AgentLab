"""Agentic loop orchestration."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable
from uuid import uuid4

from agentlab.config import MAX_MODEL_CALLS, MAX_TOOL_STEPS
from agentlab.core.verification import RunVerifier, VerificationDecision, VerificationGate, VerificationGateDecision
from agentlab.core.context import CompactedContext, ContextManager
from agentlab.core.diff_preview import build_diff_preview
from agentlab.core.models import (
    AgentEvent,
    AgentRunConfig,
    ApprovalAction,
    ApprovalDecision,
    PlanDecision,
    PlanReviewResult,
    PlanStatus,
    RunState,
    RunStatus,
    SandboxReviewDecision,
    StopReason,
    ToolStepState,
    UsageInfo,
)
from agentlab.core.auto_reviewer import AutoReviewAction
from agentlab.core.sandbox import GitWorktreeSandbox, SandboxDiff, SandboxError
from agentlab.core.subagent import AgentWorkerSupervisor
from agentlab.core.tool_failures import RepeatedToolFailureGuard
from agentlab.core.tool_executor import PlannedToolCall, ToolExecutor
from agentlab.permissions import PermissionDecision, PermissionMode, PermissionOutcome
from agentlab.providers.base import LLMProvider, ProviderEvent, ToolCall
from agentlab.session import SessionStore, now_iso
from agentlab.shell_config import shell_config_from_run_config, validate_shell_config
from agentlab.shell_errors import SHELL_READ_ONLY_ALTERNATIVES, SHELL_UNAVAILABLE_CODE
from agentlab.tools import ToolRegistry, ToolResult, ToolStatus

SYSTEM_PROMPT = """You are AgentLab, a terminal coding assistant inspired by public Claude Code behavior.
Work inside the current workspace. Prefer reading context before editing. Use tools when they help.
When permission mode is plan, investigate before proposing changes. You may use read-only tools and safe exploration shell commands.
In plan mode, do not modify files. If requirements are unclear, call ask_user_question with 2-4 meaningful options.
Only call propose_plan when the plan is specific enough to implement without further decisions. A good plan uses these Markdown sections: Goal, Constraints, Implementation Plan, Files, Validation, Done When, Risks / Questions.
In plan mode, end the planning turn only by asking a user question or calling propose_plan. Do not give a normal final answer as a substitute for plan approval.
When an approved plan is present, treat it as the durable execution contract. Continue until its Validation and Done When sections are satisfied, or pause with a clear blocker/user question.
If the approved plan becomes wrong, explain the mismatch and ask/replan instead of silently drifting.
During execution, call ask_user_question when a high-impact ambiguity or blocker requires user input before the approved plan can continue.
For complex multi-step tasks, user-provided task lists, or work spanning several turns, create backend tasks with task_create.
Use task_list/task_get to inspect existing task context when it matters. Mark exactly one active main-owned item in_progress when you are actively working on it.
Mark tasks completed when the work is done; add evidence when useful, but do not invent proof. Mark tasks cancelled when they are no longer needed.
Do not create or update tasks for simple questions, quick chats, or unrelated interruptions.
Subagent evidence is intermediate material for the parent agent to judge; do not mark tasks completed only because a subagent returned unless you have summarized and accepted that evidence.
If the plan is wrong or blocked, update the affected task back to pending with next_action/blocker_reason, cancel obsolete tasks, or create replacement tasks.
For isolated or parallel read-only subagent work, use the Agent tool. Built-in read-only explore/research/plan agents are safe to run without user confirmation. Agent calls are synchronous unless background=true or the selected custom profile explicitly defaults to background. Background workers notify you when they complete; do not poll them or duplicate their work. Use SendMessage(wait=true) only when a specific worker's result is required before you can proceed. Do not use spawn_subagent or spawn_parallel_subagents.
You may use MCP tools for non-web external context in any permission mode. Safe/read-only MCP tools can run automatically; MCP tools that may affect external services require approval and are denied in plan mode.
For quick web lookup, a single URL, or one current fact, use web_search/web_fetch directly and cite source URLs. For broader external research involving multiple sources, latest developments, competitors, framework docs, or cross-checking, delegate to Agent(agent="research"); do not duplicate the delegated work while waiting. The research agent returns one compact handoff message plus result_ref/transcript_ref; use that handoff directly, and use read_artifact only with exact artifact_ref/result_ref/transcript_ref values returned by tools. Never use read_file for tool-results or agents/<id>/result.json. If web backend quota or artifact-path errors block research, stop retrying the same tool/path and summarize existing evidence with clear limitations.
Web research must go through web_search/web_fetch or the research subagent; Tavily is an internal search backend, not a direct agent tool. If you already have a page snapshot, source URL, or text file, extract from existing evidence instead of writing Python, grep, sed, or shell web-scraping scripts. If shell is denied or unavailable, stop retrying shell and summarize from existing evidence or explain the gap.
Keep final answers concise and include verification steps when relevant."""


ApprovalCallback = Callable[[ToolCall, PermissionDecision], Awaitable[ApprovalDecision]]
EventCallback = Callable[[str, dict], Awaitable[None]]
UserInputCallback = Callable[[dict], Awaitable[dict]]
PlanReviewCallback = Callable[[dict], Awaitable[PlanReviewResult]]
SandboxReviewCallback = Callable[[dict], Awaitable[SandboxReviewDecision]]


def _contains_mutable_tool(registry: ToolRegistry, planned: list[PlannedToolCall]) -> bool:
    """Whether an already-approved segment must finish before a new preview."""

    for item in planned:
        tool = registry.get(item.tool_call.name)
        if tool is None or not tool.tool_annotations.read_only:
            return True
    return False


async def _default_user_input(_: dict) -> dict:
    return {"answer": ""}


async def _default_plan_review(_: dict) -> PlanReviewResult:
    return PlanReviewResult(decision=PlanDecision.CANCEL)


async def _default_sandbox_review(_: dict) -> SandboxReviewDecision:
    return SandboxReviewDecision(approved=False)


def _merge_web_summary_usage(usage: UsageInfo, result: ToolResult) -> None:
    raw = result.metadata.get("web_summary_usage")
    if not isinstance(raw, dict):
        return
    usage.merge(
        UsageInfo(
            input_tokens=int(raw.get("input_tokens") or 0),
            output_tokens=int(raw.get("output_tokens") or 0),
            cost_usd=float(raw.get("cost_usd") or 0.0),
        )
    )


@dataclass(slots=True)
class AgentRunResult:
    final_text: str
    tool_steps: int
    model_calls: int
    verifications: int
    stop_reason: StopReason
    usage: UsageInfo


class CodingAgent:
    def __init__(
        self,
        *,
        cwd: Path,
        model: str,
        provider: LLMProvider,
        registry: ToolRegistry,
        session: SessionStore,
        permission_mode: PermissionMode,
        approve: ApprovalCallback,
        emit: EventCallback,
        request_user_input: UserInputCallback | None = None,
        review_plan: PlanReviewCallback | None = None,
        review_sandbox: SandboxReviewCallback | None = None,
        debug: bool = False,
        max_tool_steps: int = MAX_TOOL_STEPS,
        max_model_calls: int = MAX_MODEL_CALLS,
        run_config: AgentRunConfig | None = None,
    ) -> None:
        self.cwd = cwd.resolve()
        self.model = model
        self.provider = provider
        self.registry = registry
        self.session = session
        permission_mode = PermissionMode.normalize(permission_mode)
        self.permission_mode = permission_mode
        self.approve = approve
        self.emit = emit
        self.request_user_input = request_user_input or _default_user_input
        self.review_plan = review_plan or _default_plan_review
        self.review_sandbox = review_sandbox or _default_sandbox_review
        self.debug = debug
        self.max_tool_steps = max_tool_steps
        self.max_model_calls = max_model_calls
        self.run_config = run_config or AgentRunConfig(max_model_calls=max_model_calls, max_tool_steps=max_tool_steps)
        validate_shell_config(shell_config_from_run_config(self.run_config), permission_mode)
        self.max_model_calls = self.run_config.max_model_calls
        self.max_tool_steps = self.run_config.max_tool_steps
        profile = self.provider.model_context_profile(self.model, self.run_config)
        if self.run_config.context_window_chars is None:
            self.run_config.model_context_window_tokens = profile.effective_context_window_tokens
        self.context = ContextManager(
            self.cwd,
            session,
            SYSTEM_PROMPT,
            context_window_tokens=profile.effective_context_window_tokens,
            auto_compact_threshold=self.run_config.auto_compact_threshold,
            run_config=self.run_config,
            mcp_snapshot=self._mcp_snapshot_text,
            permission_mode=permission_mode.value,
        )
        self.agent_supervisor = AgentWorkerSupervisor(session)
        self.subagent_supervisor = self.agent_supervisor
        self.executor = ToolExecutor(
            cwd=self.cwd,
            registry=registry,
            session=session,
            permission_mode=permission_mode,
            approve=approve,
            run_config=self.run_config,
            emit_progress=self._emit_tool_progress,
            is_cancelled=self._is_cancelled,
            request_user_input=self._request_user_input,
            review_plan=self._review_plan,
            review_sandbox=self.review_sandbox,
            provider=provider,
            model=model,
            agent_supervisor=self.agent_supervisor,
            subagent_supervisor=self.subagent_supervisor,
        )
        self.run_verifier = RunVerifier(
            provider=provider,
            model=model,
            session=session,
            context=self.context,
        )
        self.verification_gate = VerificationGate(session=session)
        self._cancel_requested = False
        self._active_user_text = ""
        self._active_run_id = ""
        self._active_sandbox: GitWorktreeSandbox | None = None
        self._active_auxiliary_model_calls = 0
        self._active_budget_continuations = 0
        self._active_progress_evidence: list[str] = []

    def request_cancel(self) -> None:
        """Ask the current run to stop at the next safe await/checkpoint."""

        self._cancel_requested = True

    @staticmethod
    def _is_resume_instruction(text: str) -> bool:
        return text.strip().lower() in {"continue", "resume", "继续"}

    @staticmethod
    def _resume_checkpoint_message(checkpoint) -> str:
        evidence = "\n".join(f"- {item}" for item in checkpoint.evidence[-6:]) or "- none recorded"
        return "\n".join(
            [
                "Resume checkpoint from a prior AgentLab run:",
                f"- objective: {checkpoint.objective}",
                f"- stop_reason: {checkpoint.stop_reason or 'cancelled'}",
                f"- main_model_calls: {checkpoint.main_model_calls}",
                f"- auxiliary_model_calls: {checkpoint.auxiliary_model_calls}",
                f"- tool_steps: {checkpoint.tool_steps}",
                f"- next_action: {checkpoint.next_action or 'Inspect the latest task and tool evidence before acting.'}",
                "Recent durable evidence:",
                evidence,
                "Continue the original objective from this state. Do not repeat completed work unless the evidence requires verification.",
            ]
        )

    def request_steer(self, display_text: str, model_text: str | None = None) -> bool:
        """Buffer user guidance for the next model-call boundary."""

        display = display_text.strip()
        model = (model_text if model_text is not None else display_text).strip()
        if not display or not model or not self._active_run_id:
            return False
        self.session.append_steer_event(
            {
                "run_id": self._active_run_id,
                "display_text": display,
                "model_text": model,
                "status": "queued",
            }
        )
        return True

    def set_permission_mode(self, mode: PermissionMode) -> None:
        normalized = PermissionMode.normalize(mode)
        self.permission_mode = normalized
        self.executor.set_permission_mode(normalized)
        self.context.permission_mode = normalized.value

    def set_model(self, model: str) -> None:
        self.model = model
        self.executor.model = model
        self.run_verifier.model = model
        profile = self.provider.model_context_profile(self.model, self.run_config)
        if self.run_config.context_window_chars is None:
            self.run_config.model_context_window_tokens = profile.effective_context_window_tokens
            self.context.context_window_tokens = profile.effective_context_window_tokens

    def _mcp_snapshot_text(self) -> str:
        manager = getattr(self.registry, "mcp_manager", None)
        snapshot = str(manager.snapshot_text()) if manager is not None and hasattr(manager, "snapshot_text") else ""
        search = self.registry.get("web_search")
        if search is not None and hasattr(search, "available") and not search.available():
            return "\n".join(part for part in (snapshot, "Web search is unavailable because no configured search provider is healthy. web_fetch remains available for approved known URLs.") if part)
        return snapshot

    async def _preload_mcp_always_load(self) -> None:
        manager = getattr(self.registry, "mcp_manager", None)
        preload = getattr(manager, "preload_always_load", None)
        if preload is None:
            return
        await preload()

    async def run(
        self,
        user_text: str,
        *,
        display_text: str | None = None,
        background_notification: dict[str, Any] | None = None,
    ) -> AgentRunResult:
        is_background_notification = background_notification is not None
        visible_user_text = "" if is_background_notification else (display_text if display_text is not None else user_text).strip()
        run_id = uuid4().hex
        run_state = RunState(run_id=run_id, user_text=visible_user_text, status=RunStatus.STARTED)
        sandbox = GitWorktreeSandbox(
            cwd=self.cwd,
            session=self.session,
            run_id=run_id,
            worktree_base=self.run_config.sandbox_worktree_base,
        )
        self._active_sandbox = sandbox
        self.executor.sandbox = sandbox
        self._cancel_requested = False
        self._active_user_text = user_text
        self._active_run_id = run_id
        self._active_auxiliary_model_calls = 0
        self._active_budget_continuations = 0
        self._active_progress_evidence = []
        await self._emit_event(
            "run_started",
            run_state,
            {"user_text": visible_user_text, "model": self.model, "internal_notification": is_background_notification},
        )
        resume_checkpoint = self.session.latest_run_checkpoint()
        if (
            not is_background_notification
            and self._is_resume_instruction(user_text)
            and resume_checkpoint is not None
            and resume_checkpoint.status in {"paused", "cancelled"}
        ):
            self.session.append_message(
                {
                    "role": "system",
                    "content": self._resume_checkpoint_message(resume_checkpoint),
                    "metadata": {"synthetic": True, "source": "run_checkpoint_resume", "checkpoint_id": resume_checkpoint.checkpoint_id},
                }
            )
        if is_background_notification:
            self.session.append_message(
                {
                    "role": "system",
                    "content": json.dumps(background_notification, ensure_ascii=False),
                    "metadata": {"synthetic": True, "source": "background_agent_notification"},
                }
            )
        else:
            self.session.append_message(
                {
                    "role": "user",
                    "content": user_text,
                    "metadata": {"display_text": visible_user_text} if visible_user_text != user_text else {},
                }
            )
        await self._preload_mcp_always_load()

        model_calls = 0
        verifications = 0
        verify_continuations = 0
        stop_guard_continuations = 0
        has_verifier_continuation = False
        tool_steps = 0
        usage = UsageInfo()
        shell_workspace_unavailable = False
        shell_denied_counts: dict[str, int] = {}
        research_error_counts: dict[str, int] = {}
        repeated_tool_failures = RepeatedToolFailureGuard()
        protocol_error_count = 0
        no_progress_segments = 0

        try:
            while model_calls < self.max_model_calls or protocol_error_count == 1:
                self._raise_if_cancelled()
                checkpoint = max(1, self.run_config.model_call_checkpoint)
                if model_calls and model_calls % checkpoint == 0:
                    if self._active_progress_evidence:
                        no_progress_segments = 0
                    else:
                        no_progress_segments += 1
                    if no_progress_segments >= 2:
                        blocked = VerificationDecision(
                            status="blocked",
                            reason="Two budget segments completed without successful tool or task evidence.",
                            final_text="Paused because two consecutive execution segments made no durable progress.",
                            next_action="Review the latest permission, provider, or tool failure and provide guidance before continuing.",
                        )
                        return await self._pause_run(run_state, blocked, StopReason.BLOCKED, tool_steps, usage)
                    if self._active_budget_continuations >= self.run_config.max_auto_budget_continuations:
                        paused = VerificationDecision(
                            status="continue",
                            reason="Automatic budget continuation limit reached.",
                            final_text="Paused after the configured automatic continuation limit.",
                            next_action="Resume the session with focused guidance or increase the run budget explicitly.",
                        )
                        return await self._pause_run(run_state, paused, StopReason.PAUSED_MODEL_BUDGET, tool_steps, usage, summarize_budget=True)
                    self._active_budget_continuations += 1
                    await self._record_run_checkpoint(
                        run_state,
                        status="continued",
                        stop_reason="",
                        next_action="Continue from the latest successful tool evidence.",
                        tool_steps=tool_steps,
                        usage=usage,
                    )
                    await self._emit_event(
                        "run_auto_continued",
                        run_state,
                        {
                            "model_calls": model_calls,
                            "tool_steps": tool_steps,
                            "checkpoint": checkpoint,
                            "budget_continuations": self._active_budget_continuations,
                            "progress_evidence": list(self._active_progress_evidence[-4:]),
                        },
                    )
                    self._active_progress_evidence.clear()
                model_calls += 1
                run_state.status = RunStatus.MODEL_STARTED
                run_state.model_calls = model_calls
                run_state.verifications = verifications
                self._refresh_budget_usage(usage, model_calls)
                await self._emit_event("model_started", run_state, {"user_text": visible_user_text, "model_call": model_calls, "model": self.model})
                messages = await self._messages_for_model(run_id, run_state, usage, trigger_reason="auto", phase="pre_model")
                if await self._drain_pending_steers(run_state):
                    messages = self.context.build_messages()
                protocol_retry_turn = protocol_error_count == 1
                final_budget_turn = model_calls >= self.max_model_calls and not protocol_retry_turn
                context_status = self._request_context_status(messages, tools_enabled=not final_budget_turn)
                await self._emit_event(
                    "model_context_prepared",
                    run_state,
                    {
                        "model_call": model_calls,
                        "estimated_input_tokens": context_status.active_tokens,
                        "context_window_tokens": context_status.context_window_tokens,
                        "remaining_tokens": context_status.remaining_tokens,
                        "compact_trigger_tokens": context_status.trigger_tokens,
                    },
                )
                if final_budget_turn:
                    messages = self._messages_with_budget_final_prompt(messages, StopReason.PAUSED_MODEL_BUDGET)
                self._raise_if_cancelled()
                try:
                    provider_event = await self._consume_with_context_retry(
                        run_id,
                        run_state,
                        messages,
                        usage,
                        tools_enabled=not final_budget_turn,
                    )
                except Exception:
                    raise
                self._raise_if_cancelled()
                usage.merge(provider_event.usage)
                usage.merge(self._request_context_status(messages, tools_enabled=not final_budget_turn).usage())
                if provider_event.protocol_error:
                    protocol_error_count += 1
                    self.session.append_message(
                        {
                            "role": "system",
                            "content": (
                                "The previous model response used an invalid tool-call protocol. Do not repeat its raw "
                                "protocol text. Retry the intended action with the provided tool schema."
                            ),
                            "metadata": {
                                "synthetic": True,
                                "source": "tool_protocol_error",
                                "attempt": protocol_error_count,
                            },
                        }
                    )
                    await self._emit_event(
                        "tool_protocol_error",
                        run_state,
                        {"attempt": protocol_error_count, "error": provider_event.protocol_error},
                    )
                    if protocol_error_count == 1:
                        continue
                    return await self._finish_run(
                        run_state,
                        "The model emitted invalid tool-call syntax twice, so no requested tool action was run.",
                        tool_steps,
                        usage,
                    )
                protocol_error_count = 0
                assistant_content = provider_event.content
                has_tool_calls = bool(provider_event.tool_calls)
                assistant_message = {"role": "assistant", "content": assistant_content}
                if has_tool_calls:
                    assistant_message["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                        }
                        for call in provider_event.tool_calls or []
                    ]
                self.session.append_message(assistant_message)

                if provider_event.thinking:
                    await self._emit_event(
                        "thinking_message",
                        run_state,
                        {"content": provider_event.thinking, "model_call": model_calls},
                    )

                if assistant_content:
                    event_name = "assistant_progress" if has_tool_calls else "assistant_message"
                    await self._emit_event(event_name, run_state, {"content": assistant_content, "model_call": model_calls})

                if final_budget_turn:
                    if has_tool_calls:
                        await self._cancel_tool_batch_for_budget(run_state, provider_event.tool_calls or [])
                    paused = VerificationDecision(
                        status="continue",
                        reason=f"Reached provider-turn budget ({self.max_model_calls}).",
                        final_text=self._normalize_budget_summary(assistant_content)
                        or self._fallback_budget_summary(
                            StopReason.PAUSED_MODEL_BUDGET,
                            VerificationDecision(
                                status="continue",
                                reason="Provider-turn budget reached before final verification.",
                                next_action="Resume the session and continue from the latest tool results and task list.",
                            ),
                        ),
                        next_action="Resume the session and continue from the latest tool results and task list.",
                    )
                    return await self._pause_run(run_state, paused, StopReason.PAUSED_MODEL_BUDGET, tool_steps, usage)

                if not has_tool_calls:
                    if self.session.pending_steers():
                        await self._emit_event(
                            "run_continued",
                            run_state,
                            {
                                "reason": "user_steer",
                                "next_action": "Respond to the user's additional guidance.",
                                "model_calls": model_calls,
                                "verifications": verifications,
                                "tool_steps": tool_steps,
                                "usage": usage.to_dict(),
                            },
                        )
                        continue
                    gate = self.verification_gate.decide(
                        mode=self.run_config.verification_mode,
                        run_id=run_id,
                        has_verifier_continuation=has_verifier_continuation,
                    )
                    if self.permission_mode == PermissionMode.PLAN and gate.action == "finish":
                        gate = VerificationGateDecision(
                            action="continue",
                            reason="plan_mode_requires_question_or_plan",
                            next_action="Continue read-only planning. Ask a clarifying question if needed, or call propose_plan with a complete plan for user approval.",
                        )
                    if gate.action == "finish":
                        await self._emit_verification_skipped(
                            run_state,
                            gate,
                            model_calls=model_calls,
                            verifications=verifications,
                            tool_steps=tool_steps,
                        )
                        return await self._finish_run(run_state, assistant_content, tool_steps, usage)
                    if gate.action == "continue":
                        await self._emit_verification_skipped(
                            run_state,
                            gate,
                            model_calls=model_calls,
                            verifications=verifications,
                            tool_steps=tool_steps,
                        )
                        stop_guard_continuations += 1
                        if stop_guard_continuations > self.run_config.max_stop_guard_continuations:
                            blocked = VerificationDecision(
                                status="blocked",
                                reason=f"Stop gate requested continuation more than {self.run_config.max_stop_guard_continuations} times.",
                                final_text="Paused because the model repeatedly tried to stop while durable task state was still unfinished.",
                                next_action=gate.next_action,
                            )
                            return await self._pause_run(run_state, blocked, StopReason.BLOCKED, tool_steps, usage)
                        if model_calls >= self.max_model_calls:
                            paused = VerificationDecision(
                                status="continue",
                                reason="Provider-turn budget reached before the stop gate continuation could run.",
                                final_text="Paused after reaching the provider-turn budget. The task state has been saved and can be resumed.",
                                next_action=gate.next_action,
                            )
                            return await self._pause_run(run_state, paused, StopReason.PAUSED_MODEL_BUDGET, tool_steps, usage, summarize_budget=True)
                        self.session.append_message(
                            {
                                "role": "system",
                                "content": self.verification_gate.continuation_message(gate),
                                "metadata": {"synthetic": True, "source": "verification_gate", "status": gate.action, "reason": gate.reason},
                            }
                        )
                        await self._emit_event(
                            "run_continued",
                            run_state,
                            {
                                "reason": gate.reason,
                                "next_action": gate.next_action,
                                "model_calls": model_calls,
                                "verifications": verifications,
                                "tool_steps": tool_steps,
                                "usage": usage.to_dict(),
                            },
                        )
                        continue
                    verifications += 1
                    run_state.verifications = verifications
                    decision = await self._verify_stop(
                        run_id=run_id,
                        run_state=run_state,
                        user_text=user_text,
                        candidate_final=assistant_content,
                        model_calls=model_calls,
                        verifications=verifications,
                        tool_steps=tool_steps,
                        usage=usage,
                    )
                    if decision.status == "complete":
                        final_text = decision.final_text.strip() or assistant_content
                        return await self._finish_run(run_state, final_text, tool_steps, usage)
                    if decision.status == "continue":
                        verify_continuations += 1
                        if verify_continuations > self.run_config.max_verify_continuations:
                            blocked = VerificationDecision(
                                status="blocked",
                                reason=f"Verifier requested continuation more than {self.run_config.max_verify_continuations} times.",
                                final_text="Paused because the model repeatedly tried to stop before the task was complete.",
                                next_action=decision.next_action,
                            )
                            return await self._pause_run(run_state, blocked, StopReason.BLOCKED, tool_steps, usage)
                        if model_calls >= self.max_model_calls:
                            paused = VerificationDecision(
                                status="continue",
                                reason="Provider-turn budget reached before the next continuation could run.",
                                final_text="Paused after reaching the provider-turn budget. The task state has been saved and can be resumed.",
                                next_action=decision.next_action,
                            )
                            return await self._pause_run(run_state, paused, StopReason.PAUSED_MODEL_BUDGET, tool_steps, usage, summarize_budget=True)
                        self.session.append_message(
                            {
                                "role": "system",
                                "content": self.run_verifier.continuation_message(decision),
                                "metadata": {"synthetic": True, "source": "verification", "status": decision.status},
                            }
                        )
                        has_verifier_continuation = True
                        await self._emit_event(
                            "run_continued",
                            run_state,
                            {
                                "reason": decision.reason,
                                "next_action": decision.next_action,
                                "model_calls": model_calls,
                                "verifications": verifications,
                                "tool_steps": tool_steps,
                                "usage": usage.to_dict(),
                            },
                        )
                        continue
                    stop_reason = StopReason.NEEDS_INPUT if decision.status == "needs_input" else StopReason.BLOCKED
                    return await self._pause_run(run_state, decision, stop_reason, tool_steps, usage)

                projected_steps = tool_steps + len(provider_event.tool_calls or [])
                if projected_steps > self.max_tool_steps:
                    await self._cancel_tool_batch_for_budget(run_state, provider_event.tool_calls or [])
                    paused = VerificationDecision(
                        status="continue",
                        reason=f"Tool batch would exceed max tool steps ({self.max_tool_steps}).",
                        final_text="",
                        next_action="Resume with a smaller next step, or increase the tool-step budget.",
                    )
                    if model_calls < self.max_model_calls:
                        summary, consumed_model_call = await self._run_budget_final_turn(
                            run_id,
                            run_state,
                            usage,
                            StopReason.PAUSED_TOOL_BUDGET,
                        )
                        if consumed_model_call:
                            model_calls = run_state.model_calls
                        if summary:
                            paused = paused.model_copy(update={"final_text": summary})
                    else:
                        paused = paused.model_copy(
                            update={"final_text": self._fallback_budget_summary(StopReason.PAUSED_TOOL_BUDGET, paused)}
                        )
                    return await self._pause_run(run_state, paused, StopReason.PAUSED_TOOL_BUDGET, tool_steps, usage)

                planned_steps: list[tuple[ToolCall, dict, object, PermissionDecision]] = []
                planned_calls: list[PlannedToolCall] = []
                outcomes: list[tuple[ToolStepState, ToolResult]] = []
                for tool_index, tool_call in enumerate(provider_event.tool_calls or []):
                    self._raise_if_cancelled()
                    # Write tools are serial. Flush an earlier mutable segment
                    # before previewing the next tool so its preview sees the
                    # current sandbox filesystem, not the original workspace.
                    if _contains_mutable_tool(self.registry, planned_calls):
                        outcomes.extend(await self.executor.execute_many(planned_calls))
                        planned_calls.clear()
                    preview_root = sandbox.tool_cwd(self.cwd)
                    diff_preview = build_diff_preview(preview_root, tool_call.name, tool_call.arguments)
                    preview_payload = diff_preview.to_payload() if diff_preview else None
                    step, decision, outcome = self.executor.plan(run_id, tool_call)
                    loop_result = self._shell_loop_breaker_result(
                        tool_call,
                        shell_workspace_unavailable=shell_workspace_unavailable,
                        shell_denied_counts=shell_denied_counts,
                    )
                    if loop_result is None:
                        loop_result = self._research_loop_breaker_result(tool_call, research_error_counts=research_error_counts)
                    if loop_result is None and repeated_tool_failures.should_block(tool_call.name, tool_call.arguments):
                        loop_result = self._repeated_failure_loop_breaker_result(tool_call)
                    if loop_result is not None:
                        decision = PermissionDecision.DENY
                        step.permission_decision = decision.value
                        step.status = ToolStatus.DENIED.value
                        step.error_type = str(loop_result.metadata.get("error_type") or "loop_breaker_denied")
                    payload = {
                        "tool_call_id": tool_call.id,
                        "name": tool_call.name,
                        "arguments": tool_call.arguments,
                        "decision": decision.value,
                        "diff_preview": preview_payload,
                        "metadata": step.metadata,
                        "model_call": model_calls,
                        "tool_index": tool_index,
                    }
                    await self._emit_event("tool_requested", run_state, payload)
                    if loop_result is not None:
                        planned_calls.append(PlannedToolCall(step=step, tool_call=tool_call, decision=decision, outcome=outcome, result=loop_result))
                        planned_steps.append((tool_call, payload, step, decision))
                        continue
                    if decision == PermissionDecision.ASK:
                        if self.permission_mode == PermissionMode.AUTO:
                            review, classifier_audit = await self.executor.auto_review(tool_call, outcome)
                            if classifier_audit is not None:
                                step.metadata.update(
                                    {
                                        "auto_classifier_action": classifier_audit.action.value,
                                        "auto_classifier_reason": classifier_audit.reason,
                                        "auto_classifier_model": classifier_audit.model,
                                        "auto_classifier_duration_ms": classifier_audit.duration_ms,
                                        "auto_classifier_fallback": classifier_audit.fallback,
                                    }
                                )
                            if review.action == AutoReviewAction.APPROVE:
                                decision = PermissionDecision.ALLOW
                                step.permission_decision = decision.value
                                step.metadata.update({"auto_review_action": review.action.value, "auto_review_reason": review.reason})
                                payload["decision"] = decision.value
                                payload["metadata"] = step.metadata
                                planned_steps.append((tool_call, payload, step, decision))
                                planned_calls.append(PlannedToolCall(step=step, tool_call=tool_call, decision=decision, outcome=outcome))
                                continue
                            if review.action == AutoReviewAction.REJECT_WITH_GUIDANCE:
                                step.status = ToolStatus.DENIED.value
                                step.error_type = "auto_review_guidance"
                                step.metadata.update({"auto_review_action": review.action.value, "auto_review_reason": review.reason})
                                payload["metadata"] = step.metadata
                                guidance = self._permission_guidance_result(tool_call, outcome, review.reason, review.safer_alternative)
                                planned_calls.append(PlannedToolCall(step=step, tool_call=tool_call, decision=PermissionDecision.DENY, outcome=outcome, result=guidance))
                                planned_steps.append((tool_call, payload, step, PermissionDecision.DENY))
                                continue
                            step.metadata.update({"auto_review_action": review.action.value, "auto_review_reason": review.reason})
                            payload["metadata"] = step.metadata
                        await self._emit_event("permission_requested", run_state, payload)
                        approval_call = ToolCall(
                            id=tool_call.id,
                            name=tool_call.name,
                            arguments={**tool_call.arguments, "_agentlab_permission": dict(step.metadata)},
                        )
                        approval = await self.approve(approval_call, decision)
                        if isinstance(approval, bool):
                            approval = ApprovalDecision.approve() if approval else ApprovalDecision.deny()
                        self.executor.remember_approval(tool_call, approval)
                        if approval.action == ApprovalAction.GUIDANCE:
                            step.status = ToolStatus.DENIED.value
                            step.error_type = "needs_user_guidance"
                            guidance = self._user_guidance_result(tool_call, approval.feedback, outcome)
                            planned_calls.append(PlannedToolCall(step=step, tool_call=tool_call, decision=PermissionDecision.DENY, outcome=outcome, result=guidance))
                            planned_steps.append((tool_call, payload, step, PermissionDecision.DENY))
                            continue
                        if not approval.approved:
                            step.status = ToolStatus.DENIED.value
                            step.error_type = "user_denied"
                            denied = ToolResult(ToolStatus.DENIED, f"User denied tool: {tool_call.name}", {"error_type": "user_denied", **outcome.metadata_dict()})
                            if tool_call.name == "run_shell":
                                command_key = self._shell_command_family(tool_call)
                                shell_denied_counts[command_key] = shell_denied_counts.get(command_key, 0) + 1
                            planned = PlannedToolCall(step=step, tool_call=tool_call, decision=PermissionDecision.DENY, outcome=outcome, result=denied)
                            planned_calls.append(planned)
                            planned_steps.append((tool_call, payload, step, PermissionDecision.DENY))
                            continue
                        decision = PermissionDecision.ALLOW
                        step.permission_decision = decision.value
                    elif decision == PermissionDecision.DENY:
                        step.status = ToolStatus.DENIED.value
                        step.error_type = str(outcome.action.value)
                        denied = self._permission_denied_result(tool_call, outcome)
                        planned_calls.append(PlannedToolCall(step=step, tool_call=tool_call, decision=decision, outcome=outcome, result=denied))
                        planned_steps.append((tool_call, payload, step, decision))
                        continue
                    planned_steps.append((tool_call, payload, step, decision))
                    planned_calls.append(PlannedToolCall(step=step, tool_call=tool_call, decision=decision, outcome=outcome))

                outcomes.extend(await self.executor.execute_many(planned_calls))
                for tool_call, payload, _, _ in planned_steps:
                    matching = next((item for item in outcomes if item[0].tool_call_id == tool_call.id), None)
                    if matching is None:
                        continue
                    step, result = matching
                    _merge_web_summary_usage(usage, result)
                    repeated_tool_failures.record(
                        tool_call.name,
                        tool_call.arguments,
                        failed=self._is_deterministic_tool_failure(result),
                    )
                    tool_steps += 1
                    run_state.tool_steps = tool_steps
                    if result.status not in {ToolStatus.DENIED, ToolStatus.CANCELLED}:
                        await self._emit_event("tool_started", run_state, payload)

                    finished_payload = {
                        **payload,
                        "result": result.content,
                        "status": result.status.value,
                        "metadata": result.metadata,
                        "duration_ms": step.duration_ms,
                        "checkpoint_id": step.checkpoint_id,
                        "error_type": step.error_type,
                    }
                    await self._emit_event("tool_finished", run_state, finished_payload)
                    await self._emit_task_event_if_needed(run_state, result)
                    await self._emit_plan_event_if_needed(run_state, result, visible_user_text)
                    if result.status == ToolStatus.OK:
                        self._active_progress_evidence.append(self._tool_progress_evidence(tool_call.name, result))
                    if tool_call.name == "run_shell" and result.metadata.get("error_code") == SHELL_UNAVAILABLE_CODE:
                        shell_workspace_unavailable = True
                    self._record_research_tool_error(tool_call.name, result, research_error_counts)
                    self.session.append_message(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "name": tool_call.name,
                            "content": result.to_model_content(),
                            "metadata": result.metadata,
                        }
                    )
                    if self._is_approved_plan_result(result):
                        self._append_approved_plan_execution_message(result)

                    if not self._cancel_requested and self._request_context_status(self.context.build_messages()).needs_compaction and self.context.has_compactable_messages():
                        compacted = await self._compact_context(
                            focus="",
                            trigger_reason="auto",
                            phase="post_tool",
                        )
                        usage.merge(self._request_context_status(compacted.messages).usage())
                        await self._record_compaction(run_id, run_state, compacted)

                self._raise_if_cancelled()
                verify_continuations = 0
                stop_guard_continuations = 0
            paused = VerificationDecision(
                status="continue",
                reason=f"Reached provider-turn budget ({self.max_model_calls}) before the run produced a verified final answer.",
                final_text="Paused after reaching the provider-turn budget. The current progress has been saved.",
                next_action="Resume the session and continue from the latest tool results and task list.",
            )
            return await self._pause_run(run_state, paused, StopReason.PAUSED_MODEL_BUDGET, tool_steps, usage, summarize_budget=True)
        except asyncio.CancelledError:
            self._cancel_requested = True
            run_state.status = RunStatus.CANCELLED
            run_state.stop_reason = StopReason.CANCELLED
            await self._record_run_checkpoint(
                run_state,
                status="cancelled",
                stop_reason=StopReason.CANCELLED.value,
                next_action="Resume the session when ready; the latest tool and task state are preserved.",
                tool_steps=tool_steps,
                usage=usage,
            )
            await self._emit_event(
                "run_cancelled",
                run_state,
                {
                    "model_calls": model_calls,
                    "verifications": verifications,
                    "tool_steps": tool_steps,
                    "stop_reason": StopReason.CANCELLED.value,
                    "usage": usage.to_dict(),
                },
            )
            if sandbox.active:
                await sandbox.discard()
            raise
        except Exception as exc:
            if self._is_context_overflow(exc):
                paused = VerificationDecision(
                    status="continue",
                    reason="Context recovery exhausted after an overflow response.",
                    final_text="Paused because the provider still rejected the compacted context.",
                    next_action="Resume with a narrower task or run /compact before continuing.",
                )
                return await self._pause_run(run_state, paused, StopReason.PAUSED_MODEL_BUDGET, tool_steps, usage)
            if sandbox.active:
                try:
                    await sandbox.discard()
                except Exception:
                    pass
            run_state.status = RunStatus.FAILED
            run_state.stop_reason = StopReason.ERROR
            await self._emit_event(
                "run_failed",
                run_state,
                {
                    "error": str(exc),
                    "model_calls": model_calls,
                    "verifications": verifications,
                    "tool_steps": tool_steps,
                    "stop_reason": StopReason.ERROR.value,
                    "usage": usage.to_dict(),
                },
            )
            return AgentRunResult(str(exc), tool_steps, model_calls, verifications, StopReason.ERROR, usage)
        finally:
            self._active_run_id = ""
            self.executor.sandbox = None
            self._active_sandbox = None

    async def _verify_stop(
        self,
        *,
        run_id: str,
        run_state: RunState,
        user_text: str,
        candidate_final: str,
        model_calls: int,
        verifications: int,
        tool_steps: int,
        usage: UsageInfo,
    ) -> VerificationDecision:
        payload = {
            "candidate_final": candidate_final,
            "model_calls": model_calls,
            "verifications": verifications,
            "tool_steps": tool_steps,
        }
        await self._emit_event("verification_started", run_state, payload)
        warning = ""
        if not self._reserve_auxiliary_model_call():
            decision = VerificationDecision(
                status="blocked",
                reason="Auxiliary model-call budget reached before verification.",
                final_text="Paused because verification budget was exhausted.",
                next_action="Resume with focused guidance or increase the auxiliary model-call budget.",
            )
            raw = ""
        else:
            try:
                decision, verification_usage, raw = await self.run_verifier.verify(
                    objective=user_text,
                    candidate_final=candidate_final,
                    model_calls=model_calls,
                    max_model_calls=self.max_model_calls,
                    tool_steps=tool_steps,
                    max_tool_steps=self.max_tool_steps,
                )
                usage.merge(verification_usage)
                self._refresh_budget_usage(usage, model_calls)
            except Exception as exc:
                warning = str(exc)
                decision = self.run_verifier.fallback(candidate_final=candidate_final, error=warning)
                raw = ""
        await self._emit_event(
            "verification_finished",
            run_state,
            {
                **payload,
                "status": decision.status,
                "reason": decision.reason,
                "final_text": decision.final_text,
                "next_action": decision.next_action,
                "warning": warning,
                "raw": raw,
                "usage": usage.to_dict(),
            },
        )
        return decision

    async def _emit_verification_skipped(
        self,
        run_state: RunState,
        gate: object,
        *,
        model_calls: int,
        verifications: int,
        tool_steps: int,
    ) -> None:
        await self._emit_event(
            "verification_skipped",
            run_state,
            {
                "reason": str(getattr(gate, "reason", "")),
                "action": str(getattr(gate, "action", "")),
                "next_action": str(getattr(gate, "next_action", "")),
                "mode": self.run_config.verification_mode,
                "model_calls": model_calls,
                "verifications": verifications,
                "tool_steps": tool_steps,
            },
        )

    async def _finish_run(self, run_state: RunState, final_text: str, tool_steps: int, usage: UsageInfo) -> AgentRunResult:
        final_text = await self._finalize_sandbox(run_state, final_text)
        self._refresh_budget_usage(usage, run_state.model_calls)
        self._complete_approved_plan_if_done(run_state)
        run_state.status = RunStatus.FINISHED
        run_state.final_text = final_text
        run_state.tool_steps = tool_steps
        run_state.stop_reason = StopReason.SUCCESS
        run_state.usage = usage
        await self._emit_event(
            "run_finished",
            run_state,
            {
                "final_text": final_text,
                "tool_steps": tool_steps,
                "model_calls": run_state.model_calls,
                "verifications": run_state.verifications,
                "stop_reason": StopReason.SUCCESS.value,
                "usage": usage.to_dict(),
            },
        )
        return AgentRunResult(final_text, tool_steps, run_state.model_calls, run_state.verifications, StopReason.SUCCESS, usage)

    def _complete_approved_plan_if_done(self, run_state: RunState) -> None:
        plan = self.session.latest_approved_plan()
        if plan is None:
            return
        unfinished = [
            task
            for task in self.session.latest_tasks()
            if task.plan_id == plan.plan_id
            and task.status.value in {"pending", "ready", "in_progress", "blocked", "failed"}
        ]
        if unfinished:
            return
        timestamp = now_iso()
        payload = plan.to_dict()
        payload.update(
            {
                "status": PlanStatus.COMPLETED.value,
                "updated_at": timestamp,
                "completed_at": timestamp,
                "source": "model",
            }
        )
        self.session.append_plan_event(payload)

    async def _pause_run(
        self,
        run_state: RunState,
        decision: VerificationDecision,
        stop_reason: StopReason,
        tool_steps: int,
        usage: UsageInfo,
        *,
        summarize_budget: bool = False,
    ) -> AgentRunResult:
        await self._finalize_sandbox(run_state, "")
        if summarize_budget:
            summary, summary_usage = await self._budget_summary(run_state, stop_reason, decision)
            usage.merge(summary_usage)
            if summary:
                decision = decision.model_copy(update={"final_text": summary})
        pause_text = self.run_verifier.pause_message(decision, reason=stop_reason.value)
        self.session.append_message(
            {
                "role": "system",
                "content": f"AgentLab paused this run. Stop reason: {stop_reason.value}\n\n{pause_text}",
                "metadata": {"synthetic": True, "source": "run_pause", "stop_reason": stop_reason.value},
            }
        )
        run_state.status = RunStatus.PAUSED
        run_state.final_text = pause_text
        run_state.tool_steps = tool_steps
        run_state.stop_reason = stop_reason
        self._refresh_budget_usage(usage, run_state.model_calls)
        run_state.usage = usage
        await self._record_run_checkpoint(
            run_state,
            status="paused",
            stop_reason=stop_reason.value,
            next_action=decision.next_action,
            tool_steps=tool_steps,
            usage=usage,
        )
        await self._emit_event(
            "run_paused",
            run_state,
            {
                "final_text": pause_text,
                "reason": decision.reason,
                "next_action": decision.next_action,
                "tool_steps": tool_steps,
                "model_calls": run_state.model_calls,
                "verifications": run_state.verifications,
                "stop_reason": stop_reason.value,
                "usage": usage.to_dict(),
            },
        )
        return AgentRunResult(pause_text, tool_steps, run_state.model_calls, run_state.verifications, stop_reason, usage)

    def _refresh_budget_usage(self, usage: UsageInfo, main_model_calls: int) -> None:
        usage.main_model_calls = main_model_calls
        usage.auxiliary_model_calls = self._active_auxiliary_model_calls
        usage.total_provider_calls = main_model_calls + self._active_auxiliary_model_calls
        usage.budget_checkpoint = max(1, self.run_config.model_call_checkpoint)
        usage.budget_continuations = self._active_budget_continuations

    def _reserve_auxiliary_model_call(self) -> bool:
        if self._active_auxiliary_model_calls >= self.run_config.max_auxiliary_model_calls:
            return False
        self._active_auxiliary_model_calls += 1
        return True

    async def _record_run_checkpoint(
        self,
        run_state: RunState,
        *,
        status: str,
        stop_reason: str,
        next_action: str,
        tool_steps: int,
        usage: UsageInfo,
    ) -> None:
        self._refresh_budget_usage(usage, run_state.model_calls)
        self.session.append_run_checkpoint(
            {
                "run_id": run_state.run_id,
                "objective": self._active_user_text or run_state.user_text,
                "status": status,
                "stop_reason": stop_reason,
                "next_action": next_action,
                "main_model_calls": run_state.model_calls,
                "auxiliary_model_calls": self._active_auxiliary_model_calls,
                "tool_steps": tool_steps,
                "budget_continuations": self._active_budget_continuations,
                "active_context_tokens": usage.active_tokens or 0,
                "evidence": list(self._active_progress_evidence[-8:]),
            }
        )
        await self._emit_event(
            "run_checkpointed",
            run_state,
            {
                "status": status,
                "stop_reason": stop_reason,
                "next_action": next_action,
                "main_model_calls": run_state.model_calls,
                "auxiliary_model_calls": self._active_auxiliary_model_calls,
                "tool_steps": tool_steps,
                "budget_continuations": self._active_budget_continuations,
                "active_context_tokens": usage.active_tokens or 0,
                "evidence": list(self._active_progress_evidence[-4:]),
            },
        )

    @staticmethod
    def _is_deterministic_tool_failure(result: ToolResult) -> bool:
        if result.status != ToolStatus.ERROR:
            return False
        error_type = str(result.metadata.get("error_type") or "")
        return error_type not in {
            "cancelled",
            "user_denied",
            "needs_user_guidance",
            "permission_denied",
            "blocked_by_mode",
            "blocked_by_sandbox",
            "tool_timeout",
            "web_provider_timeout",
        }

    @staticmethod
    def _tool_progress_evidence(tool_name: str, result: ToolResult) -> str:
        files = [str(path) for path in result.metadata.get("files_modified") or result.metadata.get("files_read") or []]
        suffix = f" ({', '.join(files[:3])})" if files else ""
        return f"{tool_name} succeeded{suffix}"

    async def _budget_summary(
        self,
        run_state: RunState,
        stop_reason: StopReason,
        decision: VerificationDecision,
    ) -> tuple[str, UsageInfo | None]:
        await self._emit_event(
            "budget_summary_started",
            run_state,
            {"stop_reason": stop_reason.value, "reason": decision.reason, "mode": "local_fallback"},
        )
        summary = self._fallback_budget_summary(stop_reason, decision)
        await self._emit_event(
            "budget_summary_finished",
            run_state,
            {"stop_reason": stop_reason.value, "status": "fallback", "summary": summary, "usage": {}},
        )
        return summary, None

    async def _run_budget_final_turn(
        self,
        run_id: str,
        run_state: RunState,
        usage: UsageInfo,
        stop_reason: StopReason,
    ) -> tuple[str, bool]:
        self._raise_if_cancelled()
        run_state.model_calls += 1
        await self._emit_event(
            "model_started",
            run_state,
            {"user_text": run_state.user_text, "model_call": run_state.model_calls, "model": self.model, "budget_final": True},
        )
        messages = await self._messages_for_model(run_id, run_state, usage, trigger_reason="auto", phase="pre_budget_summary")
        messages = self._messages_with_budget_final_prompt(messages, stop_reason)
        provider_event = await self._consume_with_context_retry(run_id, run_state, messages, usage, tools_enabled=False)
        usage.merge(provider_event.usage)
        usage.merge(self._request_context_status(messages, tools_enabled=False).usage())
        content = self._normalize_budget_summary(provider_event.content) or provider_event.content.strip()
        if content:
            self.session.append_message({"role": "assistant", "content": content, "metadata": {"synthetic": True, "source": "budget_final"}})
            await self._emit_event(
                "assistant_message",
                run_state,
                {"content": content, "model_call": run_state.model_calls, "budget_final": True},
            )
        if provider_event.tool_calls:
            await self._cancel_tool_batch_for_budget(run_state, provider_event.tool_calls)
        return content, True

    def _messages_with_budget_final_prompt(self, messages: list[dict], stop_reason: StopReason) -> list[dict]:
        return [
            *messages,
            {
                "role": "system",
                "content": (
                    "AgentLab has reached this run's provider-turn/tool budget. Tools are disabled for this final turn. "
                    "Do not call tools. Respond only with Markdown using exactly these headings in Chinese:\n"
                    "## 已完成\n## 已拿到\n## 未确认\n## 下一步\n\n"
                    f"Stop reason: {stop_reason.value}. Summarize only facts supported by the conversation, task state, plan state, and tool results. "
                    "Make clear that the run is paused, not completed, and give the next concrete action."
                ),
                "metadata": {"synthetic": True, "source": "budget_final_prompt", "stop_reason": stop_reason.value},
            },
        ]

    def _normalize_budget_summary(self, content: str) -> str:
        text = content.strip()
        if not text:
            return ""
        required = ["## 已完成", "## 已拿到", "## 未确认", "## 下一步"]
        if all(section in text for section in required):
            return text
        return "\n\n".join(
            [
                "## 已完成",
                "- 运行已经暂停，未能生成完整结构化总结。",
                "## 已拿到",
                text,
                "## 未确认",
                "- 预算耗尽前没有完成最终验收。",
                "## 下一步",
                "- 恢复会话后，从最近的工具结果继续，或基于已有证据给出结论。",
            ]
        )

    def _fallback_budget_summary(self, stop_reason: StopReason, decision: VerificationDecision, *, warning: str = "") -> str:
        tools = self._recent_tool_result_lines(limit=8)
        blocker = decision.reason or f"Run paused with {stop_reason.value}."
        next_action = decision.next_action or "恢复会话后，从最近的工具结果继续推进。"
        warning_line = f"- 预算总结模型调用失败：{warning}" if warning else "- 预算耗尽前没有完成最终验收。"
        return "\n".join(
            [
                "## 已完成",
                f"- AgentLab 已保存当前 run，并进入暂停状态：{stop_reason.value}。",
                "## 已拿到",
                *(tools or ["- 暂无可概括的工具结果。"]),
                "## 未确认",
                f"- {blocker}",
                warning_line,
                "## 下一步",
                f"- {next_action}",
            ]
        )

    def _recent_tool_result_lines(self, *, limit: int) -> list[str]:
        lines: list[str] = []
        for message in reversed(self.session.active_messages_after_compaction()):
            if message.get("role") != "tool":
                continue
            name = str(message.get("name") or "tool")
            content = " ".join(str(message.get("content", "")).strip().split())
            if content:
                lines.append(f"- {name}: {content[:240]}")
            if len(lines) >= limit:
                break
        lines.reverse()
        return lines

    def _permission_denied_result(self, tool_call: ToolCall, outcome: PermissionOutcome) -> ToolResult:
        content = "\n\n".join(
            part
            for part in (
                f"Permission blocked {tool_call.name}: {outcome.reason}",
                f"Agent instruction: {outcome.agent_instruction}" if outcome.agent_instruction else "",
                f"Safer alternative: {outcome.safer_alternative}" if outcome.safer_alternative else "",
            )
            if part
        )
        return ToolResult(
            ToolStatus.DENIED,
            content,
            {"error_type": outcome.action.value, **outcome.metadata_dict()},
        )

    def _permission_guidance_result(self, tool_call: ToolCall, outcome: PermissionOutcome, reason: str, safer_alternative: str = "") -> ToolResult:
        content = "\n\n".join(
            part
            for part in (
                f"Auto reviewer did not approve {tool_call.name}: {reason}",
                f"Agent instruction: {outcome.agent_instruction}" if outcome.agent_instruction else "",
                f"Safer alternative: {safer_alternative or outcome.safer_alternative}" if (safer_alternative or outcome.safer_alternative) else "",
            )
            if part
        )
        return ToolResult(
            ToolStatus.DENIED,
            content,
            {
                "error_type": "auto_review_guidance",
                "auto_review_reason": reason,
                **outcome.metadata_dict(),
            },
        )

    def _user_guidance_result(self, tool_call: ToolCall, feedback: str, outcome: PermissionOutcome) -> ToolResult:
        command = str(tool_call.arguments.get("command") or "")
        content = f"User provided guidance instead of approving {tool_call.name}: {feedback.strip()}"
        return ToolResult(
            ToolStatus.DENIED,
            content,
            {
                "error_type": "needs_user_guidance",
                "status": "needs_user_guidance",
                "feedback": feedback,
                "original_command": command,
                **outcome.metadata_dict(),
            },
        )

    def _shell_loop_breaker_result(
        self,
        tool_call: ToolCall,
        *,
        shell_workspace_unavailable: bool,
        shell_denied_counts: dict[str, int],
    ) -> ToolResult | None:
        if tool_call.name != "run_shell":
            return None
        command_key = self._shell_command_family(tool_call)
        if shell_workspace_unavailable:
            return self._shell_loop_breaker_tool_result(
                "shell workspace sandbox is unavailable in this run",
                global_block=True,
            )
        if shell_denied_counts.get(command_key, 0) >= 2:
            return self._shell_loop_breaker_tool_result(
                "user denied similar run_shell commands twice in this run",
                global_block=False,
            )
        return None

    def _shell_loop_breaker_tool_result(self, blocked_reason: str, *, global_block: bool) -> ToolResult:
        scope = "all run_shell calls" if global_block else "similar run_shell calls"
        content = (
            f"Loop breaker denied {scope}: {blocked_reason}.\n\n"
            "Do not retry run_shell for this path. Use read_file, search_text, glob_files, web_search/web_fetch, or read-only MCP/browser tools instead; "
            "if the existing evidence is enough, summarize it for the user."
        )
        return ToolResult(
            ToolStatus.DENIED,
            content,
            {
                "error_type": "loop_breaker_denied",
                "blocked_reason": blocked_reason,
                "suggested_alternatives": list(SHELL_READ_ONLY_ALTERNATIVES),
                "global_shell_block": global_block,
            },
        )

    def _shell_command_family(self, tool_call: ToolCall) -> str:
        command = str(tool_call.arguments.get("command", ""))
        try:
            from agentlab.permissions import shell_policy_report

            return shell_policy_report(command=command, mode=self.permission_mode, cwd=self.cwd, run_config=self.run_config).normalized_command
        except Exception:
            return " ".join(command.split())

    def _research_loop_breaker_result(self, tool_call: ToolCall, *, research_error_counts: dict[str, int]) -> ToolResult | None:
        name = tool_call.name
        if name in {"web_search", "web_fetch"} and research_error_counts.get("web_terminal", 0) >= 1:
            return self._research_loop_breaker_tool_result(
                "web research is already blocked by quota or backend availability in this run",
                blocked_tool=name,
            )
        if name in {"read_artifact", "read_tool_result", "read_file", "list_dir", "search_text", "glob_files"} and research_error_counts.get("artifact_path", 0) >= 2:
            return self._research_loop_breaker_tool_result(
                "similar path/artifact reads already failed repeatedly in this run",
                blocked_tool=name,
            )
        return None

    def _repeated_failure_loop_breaker_result(self, tool_call: ToolCall) -> ToolResult:
        content = (
            f"Loop breaker denied {tool_call.name}: this exact call already failed repeatedly in this run.\n\n"
            "Do not repeat the same tool arguments. Use an alternative source or approach, or summarize the evidence and limitation already available."
        )
        return ToolResult(
            ToolStatus.DENIED,
            content,
            {
                "error_type": "repeated_tool_failure",
                "blocked_tool": tool_call.name,
                "retryable": False,
                "recommended_next_action": "Use a different tool or arguments, or report the evidence gap instead of retrying this failed call.",
            },
        )

    def _record_research_tool_error(self, tool_name: str, result: ToolResult, research_error_counts: dict[str, int]) -> None:
        error_type = str(result.metadata.get("error_type") or "")
        if error_type in {
            "web_quota_exceeded",
            "web_backend_unavailable",
            "mcp_quota_exceeded",
            "web_provider_quota",
            "web_provider_unavailable",
            "web_provider_timeout",
            "web_provider_error",
        } or bool(result.metadata.get("quota_error")):
            research_error_counts["web_terminal"] = research_error_counts.get("web_terminal", 0) + 1
        if error_type in {"path_escape", "artifact_not_found", "artifact_path_invalid"} or "Tool result not found" in result.content:
            research_error_counts["artifact_path"] = research_error_counts.get("artifact_path", 0) + 1
        if tool_name == "read_tool_result" and result.status == ToolStatus.ERROR:
            research_error_counts["artifact_path"] = research_error_counts.get("artifact_path", 0) + 1

    def _research_loop_breaker_tool_result(self, blocked_reason: str, *, blocked_tool: str) -> ToolResult:
        content = (
            f"Research loop breaker denied {blocked_tool}: {blocked_reason}.\n\n"
            "Do not retry the same search, fetch, or guessed artifact path. Use existing sources and tool results to answer; "
            "if evidence is incomplete, state the limitation and cite the sources already available. "
            "Use read_artifact only with exact artifact_ref/result_ref/transcript_ref values returned by tools."
        )
        return ToolResult(
            ToolStatus.DENIED,
            content,
            {
                "error_type": "research_loop_breaker_denied",
                "blocked_reason": blocked_reason,
                "blocked_tool": blocked_tool,
                "retryable": False,
                "recommended_next_action": "Summarize existing evidence or explain the research limitation instead of retrying the same tool path.",
            },
        )

    async def _finalize_sandbox(self, run_state: RunState, final_text: str) -> str:
        sandbox = self._active_sandbox
        if sandbox is None or not sandbox.active:
            return final_text
        diff = await sandbox.diff()
        if diff is None or not diff.changed_files:
            await self._emit_event(
                "sandbox_discarded",
                run_state,
                {
                    "sandbox_id": sandbox.sandbox_id,
                    "sandbox_path": str(sandbox.path),
                    "reason": "no_changes",
                },
            )
            await sandbox.discard()
            return final_text
        payload = {
            "sandbox_id": diff.sandbox_id,
            "sandbox_path": diff.sandbox_path,
            "diff": diff.diff,
            "diff_review": (
                diff.review.to_payload()
                if diff.review
                else {"schema_version": 2, "source": "sandbox", "files": [], "error": None}
            ),
            "changed_files": diff.changed_files,
            "binary_files": diff.binary_files,
            "mode": self.permission_mode.value,
        }
        await self._emit_event("sandbox_diff_ready", run_state, payload)
        if diff.binary_files:
            await self._emit_event("sandbox_apply_failed", run_state, {**payload, "error": "binary files are not supported"})
            await sandbox.discard()
            return final_text + "\n\nSandbox changes were not applied because binary files are not supported."
        approved = self.permission_mode == PermissionMode.AUTO
        if self.permission_mode == PermissionMode.AUTO and self.run_config.sandbox_verify_commands:
            try:
                verify_output = await sandbox.verify(self.run_config.sandbox_verify_commands, run_config=self.run_config, permission_mode=self.permission_mode)
                await self._emit_event("sandbox_verification_finished", run_state, {**payload, "status": "ok", "output": verify_output})
            except SandboxError as exc:
                approved = False
                await self._emit_event("sandbox_verification_finished", run_state, {**payload, "status": "error", "error": str(exc)})
        if not approved:
            await self._emit_event("sandbox_apply_requested", run_state, payload)
            decision = await self.review_sandbox(payload)
            if isinstance(decision, bool):
                decision = SandboxReviewDecision(approved=decision)
            approved = decision.approved
        if not approved:
            await sandbox.discard()
            await self._emit_event("sandbox_discarded", run_state, {**payload, "reason": "user_denied"})
            return final_text + "\n\nSandbox changes were discarded."
        try:
            applied = await sandbox.apply(f"run:{run_state.run_id}")
        except SandboxError as exc:
            await self._emit_event("sandbox_apply_failed", run_state, {**payload, "error": str(exc)})
            await sandbox.discard()
            return final_text + f"\n\nSandbox changes were not applied: {exc}"
        await self._emit_event(
            "sandbox_applied",
            run_state,
            {
                **payload,
                "transaction_id": applied.transaction_id,
                "changed_files": applied.changed_files,
            },
        )
        await sandbox.discard()
        return final_text

    async def _cancel_tool_batch_for_budget(self, run_state: RunState, tool_calls: list[ToolCall]) -> None:
        for tool_call in tool_calls:
            payload = {
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "arguments": tool_call.arguments,
                "decision": PermissionDecision.DENY.value,
                "diff_preview": None,
            }
            await self._emit_event("tool_requested", run_state, payload)
            result = ToolResult(
                ToolStatus.CANCELLED,
                "Tool batch was not executed because it would exceed the tool-step budget.",
                {"error_type": "tool_budget_exceeded"},
            )
            finished_payload = {
                **payload,
                "result": result.content,
                "status": result.status.value,
                "metadata": result.metadata,
                "duration_ms": None,
                "checkpoint_id": None,
                "error_type": "tool_budget_exceeded",
            }
            await self._emit_event("tool_finished", run_state, finished_payload)
            self.session.append_message(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "content": result.to_model_content(),
                    "metadata": result.metadata,
                }
            )

    async def _consume_provider_stream(
        self,
        run_id: str,
        messages: list[dict],
        *,
        model_call: int = 0,
        tools_enabled: bool = True,
    ) -> ProviderEvent:
        tools = self.registry.schemas(self.permission_mode, run_config=self.run_config) if tools_enabled else []
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        usage = UsageInfo()
        emitted = False
        try:
            self._raise_if_cancelled()
            async for event in self.provider.stream(messages=messages, tools=tools, model=self.model, run_config=self.run_config):
                self._raise_if_cancelled()
                if event.type == "content_delta" and event.content:
                    emitted = True
                    content_parts.append(event.content)
                    await self._emit_event(
                        "assistant_delta",
                        None,
                        {"run_id": run_id, "delta": event.content, "final": False, "model_call": model_call},
                    )
                    continue
                if event.type == "thinking_delta" and event.content:
                    emitted = True
                    thinking_parts.append(event.content)
                    await self._emit_transient_event(
                        "thinking_delta",
                        None,
                        {"run_id": run_id, "delta": event.content, "model_call": model_call},
                    )
                    continue
                if event.type == "tool_call_delta":
                    emitted = True
                    await self._emit_transient_event(
                        "tool_call_delta",
                        None,
                        {
                            "run_id": run_id,
                            "model_call": model_call,
                            "tool_call_index": event.tool_call_index,
                            "tool_call_id": event.tool_call_id,
                            "name": event.tool_name,
                            "arguments_delta": event.arguments_delta,
                        },
                    )
                    continue
                if event.usage:
                    usage.merge(event.usage)
                if event.tool_calls:
                    emitted = True
                    tool_calls = event.tool_calls
                if event.type == "message_done":
                    return ProviderEvent(
                        type="message_done",
                        content=event.content or "".join(content_parts),
                        tool_calls=tool_calls or (event.tool_calls or []),
                        usage=usage if usage.input_tokens or usage.output_tokens or usage.cost_usd else event.usage,
                        raw=event.raw,
                        thinking=event.thinking or "".join(thinking_parts),
                        protocol_error=event.protocol_error,
                    )
        except Exception as exc:
            if self._is_context_overflow(exc):
                raise
            if emitted:
                raise
            self._raise_if_cancelled()
            response = await self.provider.complete(messages=messages, tools=tools, model=self.model)
            if response.content:
                await self._emit_event(
                    "assistant_delta",
                    None,
                    {"run_id": run_id, "delta": response.content, "final": False, "model_call": model_call},
                )
            return ProviderEvent(
                type="message_done",
                content=response.content,
                tool_calls=response.tool_calls,
                usage=response.usage,
                raw=response.raw,
                protocol_error=response.protocol_error,
            )
        return ProviderEvent(
            type="message_done",
            content="".join(content_parts),
            thinking="".join(thinking_parts),
            tool_calls=tool_calls,
            usage=usage,
        )

    async def _consume_with_context_retry(
        self,
        run_id: str,
        run_state: RunState,
        messages: list[dict],
        usage: UsageInfo,
        *,
        tools_enabled: bool = True,
    ) -> ProviderEvent:
        try:
            return await self._consume_provider_stream(
                run_id,
                messages,
                model_call=run_state.model_calls,
                tools_enabled=tools_enabled,
            )
        except Exception as exc:
            if not self._is_context_overflow(exc):
                raise
            self._raise_if_cancelled()
            compacted = await self._compact_context(
                focus="context overflow retry",
                messages=messages,
                trigger_reason="context_overflow",
                phase="on_context_overflow",
            )
            await self._record_compaction(run_id, run_state, compacted)
            usage.merge(self._request_context_status(compacted.messages, tools_enabled=tools_enabled).usage())
            return await self._consume_provider_stream(
                run_id,
                compacted.messages,
                model_call=run_state.model_calls,
                tools_enabled=tools_enabled,
            )

    async def _drain_pending_steers(self, run_state: RunState) -> bool:
        pending = self.session.pending_steers()
        if not pending:
            return False
        for item in pending:
            steer_id = str(item.get("steer_id") or "")
            display_text = str(item.get("display_text") or item.get("model_text") or "")
            model_text = str(item.get("model_text") or display_text)
            self.session.append_message(
                {
                    "role": "user",
                    "content": model_text,
                    "metadata": {"source": "steer", "steer_id": steer_id, "display_text": display_text},
                }
            )
            self.session.append_steer_event({**item, "status": "drained"})
            await self._emit_event(
                "steer_drained",
                run_state,
                {"steer_id": steer_id, "display_text": display_text},
            )
        return True

    async def _messages_for_model(
        self,
        run_id: str,
        run_state: RunState,
        usage: UsageInfo,
        *,
        trigger_reason: str,
        phase: str,
    ) -> list[dict]:
        messages = self.context.build_messages()
        status = self._request_context_status(messages)
        usage.merge(status.usage())
        if status.needs_compaction and self.context.has_compactable_messages():
            compacted = await self._compact_context(
                focus="",
                messages=messages,
                trigger_reason=trigger_reason,
                phase=phase,
            )
            await self._record_compaction(run_id, run_state, compacted)
            usage.merge(self._request_context_status(compacted.messages).usage())
            return compacted.messages
        return messages

    def _request_context_status(self, messages: list[dict], *, tools_enabled: bool = True):
        tools = self.registry.schemas(self.permission_mode, run_config=self.run_config) if tools_enabled else []
        extra = self.context.estimate_request_tokens([], tools)
        return self.context.window_status(messages=messages, extra_tokens=extra)

    async def _compact_context(
        self,
        *,
        focus: str,
        messages: list[dict] | None = None,
        trigger_reason: str = "manual",
        phase: str = "standalone",
    ) -> CompactedContext:
        if self.run_config.compaction_strategy in {"openai_responses", "anthropic_context_editing"}:
            if not self._reserve_auxiliary_model_call():
                return self.context.compact(focus, trigger_reason=trigger_reason, phase=phase)
            provider_compaction = await self.provider.compact_context(
                messages or self.context.build_messages(),
                model=self.model,
                focus=focus,
                run_config=self.run_config,
            )
            if provider_compaction is not None:
                local = self.context.compact(focus, trigger_reason=trigger_reason, phase=phase, usage=provider_compaction.usage)
                payload = {
                    **local.payload,
                    "strategy": self.run_config.compaction_strategy,
                    "summary": provider_compaction.summary or local.summary,
                    "summary_markdown": provider_compaction.summary or local.summary,
                    "provider_items": provider_compaction.provider_items or [],
                    "opaque_state": provider_compaction.opaque_state or {},
                }
                local.messages = provider_compaction.messages or local.messages
                local.summary = payload["summary"]
                local.payload = payload
                local.estimated_chars = self.context.estimate_chars(local.messages)
                local.estimated_tokens = self.context.estimate_tokens(local.messages)
                local.payload["after_chars"] = local.estimated_chars
                local.payload["after_tokens"] = local.estimated_tokens
                local.payload["active_tokens_after"] = local.estimated_tokens
                return local
        summary_override, compaction_usage = await self._model_generated_summary(focus=focus)
        return self.context.compact(
            focus,
            trigger_reason=trigger_reason,
            phase=phase,
            summary_override=summary_override,
            usage=compaction_usage,
        )

    async def _model_generated_summary(self, *, focus: str) -> tuple[str | None, UsageInfo | None]:
        if self.run_config.compaction_strategy != "auto":
            return None, None
        messages = self.session.active_messages_after_compaction()
        previous = self.session.latest_compaction()
        retained = self.context._retained_messages(messages)
        source = [message for message in messages if str(message.get("id", "")) not in {str(item.get("id", "")) for item in retained}]
        if not source and not (previous and previous.summary):
            return None, None
        prompt = self._compaction_prompt(source, previous.summary if previous else "", focus)
        request = [{"role": "system", "content": "You summarize coding-agent sessions into anchored Markdown context."}, {"role": "user", "content": prompt}]
        if self.context.estimate_tokens(request) > max(1, self.context.context_token_budget() - self.run_config.reserved_output_tokens):
            return None, None
        if not self._reserve_auxiliary_model_call():
            return None, None
        try:
            response = await self.provider.complete(messages=request, tools=[], model=self.model)
        except Exception:
            return None, None
        summary = response.content.strip()
        if not summary:
            return None, response.usage
        return summary, response.usage

    def _compaction_prompt(self, messages: list[dict], previous_summary: str, focus: str) -> str:
        parts = [
            "Create or update an anchored Markdown summary for a coding agent session.",
            "Keep this exact section order:",
            "## Goal\n## Active Approved Plan\n## Constraints & Preferences\n## Progress\n## Key Decisions\n## Relevant Files\n## Tests & Verification\n## Blockers\n## Next Steps",
            "Rules: preserve exact file paths, commands, identifiers, failures, active approved plan id/milestone/remaining validation, and user preferences; remove stale details; use terse bullets; do not mention compaction.",
        ]
        if focus:
            parts.append(f"Focus: {focus}")
        if previous_summary:
            parts.append(f"<previous-summary>\n{previous_summary}\n</previous-summary>")
        serialized = self.context._serialize_messages(messages)
        parts.append(f"<conversation>\n{serialized}\n</conversation>")
        return "\n\n".join(parts)

    async def _record_compaction(self, run_id: str, run_state: RunState, compacted: CompactedContext) -> None:
        payload = {"run_id": run_id, **compacted.payload}
        self.session.append_compaction(payload)
        await self._emit_event(
            "context_compacted",
            run_state,
            {
                "summary": compacted.summary,
                "summary_markdown": compacted.payload.get("summary_markdown", compacted.summary),
                "estimated_chars": compacted.estimated_chars,
                "estimated_tokens": compacted.estimated_tokens,
                "before_tokens": compacted.payload.get("before_tokens", 0),
                "after_tokens": compacted.payload.get("after_tokens", compacted.estimated_tokens),
                "strategy": compacted.payload.get("strategy", "local"),
                "trigger_reason": compacted.payload.get("trigger_reason", ""),
                "phase": compacted.payload.get("phase", ""),
                "quality_warnings": compacted.payload.get("quality_warnings", []),
            },
        )

    async def _request_user_input(self, payload: dict) -> dict:
        await self._emit_event("plan_question_requested", None, payload)
        response = await self.request_user_input(payload)
        await self._emit_event("plan_question_answered", None, {**payload, **response})
        return response

    async def _review_plan(self, payload: dict) -> dict:
        proposed = dict(payload)
        proposed.setdefault("run_id", str(proposed.get("run_id") or ""))
        if not proposed.get("prompt"):
            proposed["prompt"] = self._active_user_text
        self.session.append_plan_event(proposed)
        await self._emit_event("plan_proposed", None, proposed)
        result = await self.review_plan(proposed)
        if isinstance(result, dict):
            try:
                decision = PlanDecision(str(result.get("decision") or PlanDecision.CANCEL.value))
            except ValueError:
                decision = PlanDecision.CANCEL
            result = PlanReviewResult(
                decision=decision,
                feedback=str(result.get("feedback") or ""),
                next_permission_mode=str(result.get("next_permission_mode") or ""),
            )
        status = PlanStatus.APPROVED
        if result.decision == PlanDecision.CONTINUE_PLANNING:
            status = PlanStatus.FEEDBACK
        elif result.decision == PlanDecision.CANCEL:
            status = PlanStatus.CANCELLED
        reviewed = {
            **proposed,
            "status": status.value,
            "decision": result.decision.value,
            "feedback": result.feedback,
        }
        self.session.append_plan_event(reviewed)
        await self._emit_event("plan_reviewed", None, {**reviewed, "next_permission_mode": result.next_permission_mode})
        if result.decision in {PlanDecision.APPROVE_DEFAULT, PlanDecision.APPROVE_ACCEPT_EDITS, PlanDecision.APPROVE_ASK, PlanDecision.APPROVE_AUTO}:
            mode = self._mode_for_plan_decision(result.decision, result.next_permission_mode)
            self.set_permission_mode(mode)
        return result.to_dict()

    def _approved_plan_execution_message(self, plan: dict) -> str:
        lines = [
            "Plan approved. You are no longer in plan mode.",
            "Execute the approved plan as the durable contract for this session.",
            "Before giving a final answer, satisfy the plan's Validation and Done When sections or explain why a user decision/blocker prevents completion.",
            "If a high-impact ambiguity blocks execution, call ask_user_question and then continue the same approved plan after the user answers.",
        ]
        file_path = str(plan.get("file_path") or "")
        if file_path:
            lines.append(f"Plan file: {file_path}")
        plan_id = str(plan.get("plan_id") or "")
        title = str(plan.get("title") or "")
        if plan_id or title:
            lines.append(f"Approved plan: {plan_id} {title}".strip())
        return "\n".join(lines)

    def _mode_for_plan_decision(self, decision: PlanDecision, fallback: str = "") -> PermissionMode:
        if fallback:
            return PermissionMode.normalize(fallback)
        if decision == PlanDecision.APPROVE_AUTO:
            return PermissionMode.AUTO
        if decision == PlanDecision.APPROVE_ACCEPT_EDITS:
            return PermissionMode.ACCEPT_EDITS
        return PermissionMode.DEFAULT

    def _is_context_overflow(self, exc: Exception) -> bool:
        text = str(exc).lower()
        markers = (
            "context_length_exceeded",
            "context window",
            "maximum context",
            "too many tokens",
            "context overflow",
        )
        return any(marker in text for marker in markers)

    async def _emit_event(self, event: str, run_state: RunState | None, payload: dict) -> None:
        run_id = ""
        if run_state is not None:
            run_id = run_state.run_id
            payload = {"run_id": run_state.run_id, **payload}
        elif "run_id" in payload:
            run_id = str(payload["run_id"])
        if run_id:
            self.session.append_runtime_event(AgentEvent(event=event, run_id=run_id, payload={key: value for key, value in payload.items() if key != "run_id"}))
        await self.emit(event, payload)

    async def _emit_transient_event(self, event: str, run_state: RunState | None, payload: dict) -> None:
        if run_state is not None:
            payload = {"run_id": run_state.run_id, **payload}
        await self.emit(event, payload)

    async def _emit_tool_progress(self, step, payload: dict) -> None:
        event = str(payload.get("event") or "")
        transient_events = {
            "agent_model_started",
            "agent_assistant_message",
            "agent_user_message",
            "agent_tool_started",
            "agent_tool_finished",
            "subagent_model_started",
            "subagent_assistant_message",
            "subagent_tool_started",
            "subagent_tool_finished",
        }
        if event in {"agent_tool_requested", "subagent_tool_requested"} and str(payload.get("decision") or "") != PermissionDecision.ASK.value:
            await self._emit_transient_event(
                event,
                RunState(run_id=step.run_id, user_text=""),
                {"parent_tool_call_id": step.tool_call_id, **{key: value for key, value in payload.items() if key != "event"}},
            )
            return
        if event in transient_events:
            await self._emit_transient_event(
                event,
                RunState(run_id=step.run_id, user_text=""),
                {"parent_tool_call_id": step.tool_call_id, **{key: value for key, value in payload.items() if key != "event"}},
            )
            return
        direct_events = {
            "agent_started",
            "agent_finished",
            "agent_failed",
            "agent_blocked",
            "agent_paused",
            "agent_tool_requested",
            "agent_task_updated",
            "agent_permission_requested",
            "agent_permission_resolved",
            "subagent_started",
            "subagent_finished",
            "subagent_failed",
            "parallel_subagents_started",
            "parallel_subagents_finished",
            "sandbox_started",
            "subagent_tool_requested",
            "subagent_task_updated",
        }
        if event in direct_events:
            await self._emit_event(
                event,
                RunState(run_id=step.run_id, user_text=""),
                {"parent_tool_call_id": step.tool_call_id, **{key: value for key, value in payload.items() if key != "event"}},
            )
            return
        await self._emit_event(
            "tool_progress",
            RunState(run_id=step.run_id, user_text=""),
            {"tool_call_id": step.tool_call_id, "name": step.name, "progress": payload, "arguments": step.arguments},
        )

    async def _emit_task_event_if_needed(self, run_state: RunState, result: ToolResult) -> None:
        event = str(result.metadata.get("event") or "")
        if event == "task_created":
            await self._emit_event("task_created", run_state, {"task": result.metadata.get("task", {})})
        elif event == "task_list_created":
            await self._emit_event("task_created", run_state, {"task": result.metadata.get("task", {})})
            await self._emit_event("task_listed", run_state, {"tasks": result.metadata.get("tasks", [])})
        elif event == "task_updated":
            await self._emit_event("task_updated", run_state, {"task": result.metadata.get("task", {})})
        elif event == "task_listed":
            await self._emit_event("task_listed", run_state, {"tasks": result.metadata.get("tasks", [])})
        elif event == "parallel_subagents_finished":
            tasks = result.metadata.get("tasks", [])
            if tasks:
                await self._emit_event("task_listed", run_state, {"tasks": tasks})

    async def _emit_plan_event_if_needed(self, run_state: RunState, result: ToolResult, user_text: str) -> None:
        event = str(result.metadata.get("event") or "")
        if event != "plan_reviewed":
            return
        payload = dict(result.metadata)
        if not payload.get("prompt"):
            payload["prompt"] = user_text
        payload.setdefault("run_id", run_state.run_id)
        await self._emit_event("plan_tool_result", run_state, payload)

    def _is_approved_plan_result(self, result: ToolResult) -> bool:
        if str(result.metadata.get("event") or "") != "plan_reviewed":
            return False
        return str(result.metadata.get("status") or "") == PlanStatus.APPROVED.value

    def _append_approved_plan_execution_message(self, result: ToolResult) -> None:
        self.session.append_message(
            {
                "role": "system",
                "content": self._approved_plan_execution_message(dict(result.metadata)),
                "metadata": {"synthetic": True, "source": "plan_approval", "plan_id": result.metadata.get("plan_id", "")},
            }
        )

    def _is_cancelled(self) -> bool:
        return self._cancel_requested

    def _raise_if_cancelled(self) -> None:
        if self._cancel_requested:
            raise asyncio.CancelledError
