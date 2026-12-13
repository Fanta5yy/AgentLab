"""Agentic loop orchestration."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Awaitable, Callable
from uuid import uuid4

from agentlab.context.manager import ContextManager
from agentlab.core import context_control, loop
from agentlab.core.budget import BudgetDecision, RunUsageLedger
from agentlab.core.models import (
    AgentEvent,
    AgentRunConfig,
    AgentRunResult,
    ApprovalDecision,
    PlanDecision,
    PlanReviewResult,
    RunBudgetPolicy,
    RunState,
    RunStatus,
    SandboxReviewDecision,
    UsageInfo,
)
from agentlab.core.tool_executor import ToolExecutor
from agentlab.core.verification import (
    RunVerifier,
    VerificationGate,
)
from agentlab.extensions.hooks import AgentHook
from agentlab.providers.base import (
    LLMProvider,
    ProviderAttempt,
    ToolCall,
)
from agentlab.security.models import (
    PermissionDecision,
    PermissionMode,
)
from agentlab.session.models import SessionEvent, restored_shell_domains
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import shell_config_from_run_config, validate_shell_config
from agentlab.subagents import recovery
from agentlab.subagents.supervisor import AgentWorkerSupervisor
from agentlab.tools import ToolRegistry, ToolResult, ToolStatus

ApprovalCallback = Callable[[ToolCall, PermissionDecision], Awaitable[ApprovalDecision]]
EventCallback = Callable[[str, dict], Awaitable[None]]
UserInputCallback = Callable[[dict], Awaitable[dict]]
PlanReviewCallback = Callable[[dict], Awaitable[PlanReviewResult]]
SandboxReviewCallback = Callable[[dict], Awaitable[SandboxReviewDecision]]


async def _default_user_input(_: dict) -> dict:
    return {"answer": ""}


async def _default_plan_review(_: dict) -> PlanReviewResult:
    return PlanReviewResult(decision=PlanDecision.CANCEL)


async def _default_sandbox_review(_: dict) -> SandboxReviewDecision:
    return SandboxReviewDecision(approved=False)


class CodingAgent:
    def __init__(
        self,
        *,
        cwd: Path,
        model: str,
        provider: LLMProvider,
        registry: ToolRegistry,
        session: SessionRuntime,
        permission_mode: PermissionMode,
        approve: ApprovalCallback,
        emit: EventCallback,
        request_user_input: UserInputCallback | None = None,
        review_plan: PlanReviewCallback | None = None,
        review_sandbox: SandboxReviewCallback | None = None,
        hooks: list[AgentHook] | None = None,
        debug: bool = False,
        max_tool_steps: int | None = None,
        max_model_calls: int | None = None,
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
        self.hooks = list(hooks or [])
        self.debug = debug
        self.run_config = run_config or AgentRunConfig(max_model_calls=max_model_calls, max_tool_steps=max_tool_steps)
        # The two legacy fields remain accepted source-level aliases. They
        # describe an explicit v11 policy; they never re-enable the old
        # provider-turn final-summary call.
        if self.run_config.budget_policy is None and (
            self.run_config.max_model_calls is not None or self.run_config.max_tool_steps is not None
        ):
            self.run_config.budget_policy = RunBudgetPolicy(
                max_turns=self.run_config.max_model_calls,
                max_tool_steps=self.run_config.max_tool_steps,
            )
        self.run_config.shell_session_allowed_domains.update(restored_shell_domains(self.session.load()))
        current_plan = self.session.latest_plan()
        if current_plan is not None and current_plan.status in {"entered", "rejected"}:
            permission_mode = PermissionMode.PLAN
            self.permission_mode = permission_mode
        if permission_mode == PermissionMode.PLAN:
            current_plan = self.session.enter_plan_mode()
            self.run_config.plan_write_path = str(self.session.plans.read(current_plan.slug).path)
        validate_shell_config(shell_config_from_run_config(self.run_config), permission_mode)
        self.max_model_calls = self.run_config.budget_policy.max_turns if self.run_config.budget_policy else None
        self.max_tool_steps = self.run_config.budget_policy.max_tool_steps if self.run_config.budget_policy else None
        profile = self.provider.model_context_profile(self.model, self.run_config)
        if self.run_config.context_window_chars is None:
            self.run_config.model_context_window_tokens = profile.effective_context_window_tokens
        self.context = ContextManager(
            self.cwd,
            session,
            context_window_tokens=profile.effective_context_window_tokens,
            auto_compact_threshold=self.run_config.auto_compact_threshold,
            run_config=self.run_config,
            mcp_snapshot=self._mcp_snapshot_text,
            permission_mode=permission_mode.value,
            model_max_output_tokens=profile.max_output_tokens,
        )
        self.agent_supervisor = AgentWorkerSupervisor(session)
        self.subagent_supervisor = self.agent_supervisor
        self.agent_supervisor.configure_runner_factory(partial(recovery.rebuild_subagent_runner, self))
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
        self._active_turn_id = ""
        self._active_budget_ledger: RunUsageLedger | None = None
        self._active_sandbox = None
        self._active_auxiliary_model_calls = 0
        self._active_budget_continuations = 0
        self._active_progress_evidence: list[str] = []
        self._active_compaction_failures = 0
        self._active_compact_prompt_instructions = ""
        self._active_web_failures: dict[tuple[str, str], dict[str, str]] = {}

    def request_cancel(self) -> None:
        """Ask the current run to stop at the next safe await point."""

        self._cancel_requested = True

    async def compact_now(
        self,
        focus: str = "",
        *,
        direction: str = "full",
        pivot_message_id: str = "",
    ) -> SessionEvent:
        """Run an explicit Claude Code style manual compact."""

        if not self.run_config.manual_compact_enabled or self.run_config.compaction_strategy == "off":
            raise RuntimeError("manual compaction is disabled")
        run_state = RunState(run_id=f"compact-{uuid4().hex[:10]}", user_text=focus, status=RunStatus.MODEL_STARTED)
        previous_run_id = self._active_run_id
        self._active_run_id = run_state.run_id
        try:
            compacted = await context_control.compact_context(
                self,
                focus=focus,
                initiation="manual",
                cause="proactive",
                phase="pre_model",
                direction=direction,
                pivot_message_id=pivot_message_id,
            )
            return await context_control.record_compaction(self, run_state.run_id, run_state, compacted)
        finally:
            self._active_run_id = previous_run_id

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
        if normalized == PermissionMode.PLAN:
            plan = self.session.enter_plan_mode()
            self.run_config.plan_write_path = str(self.session.plans.read(plan.slug).path)
        else:
            self.session.suspend_plan_mode()
            self.run_config.plan_write_path = ""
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
            return "\n".join(
                part
                for part in (
                    snapshot,
                    "Web search is unavailable because no configured search provider is healthy. web_fetch remains available for approved known URLs.",
                )
                if part
            )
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
        message_metadata: dict[str, Any] | None = None,
        tool_allowlist: tuple[Any, ...] = (),
        budget_ledger: RunUsageLedger | None = None,
    ) -> AgentRunResult:
        """Keep per-run permissions and control state scoped even if startup fails."""
        previous_allowlist = self.run_config.tool_allowlist
        self.run_config.tool_allowlist = tuple(tool_allowlist)
        try:
            self.run_config.web_read_grants.clear()
            return await loop.run(
                self,
                user_text,
                display_text=display_text,
                background_notification=background_notification,
                message_metadata=message_metadata,
                budget_ledger=budget_ledger,
            )
        finally:
            self.run_config.tool_allowlist = previous_allowlist
            self._active_run_id = ""
            self._active_turn_id = ""
            self._active_budget_ledger = None
            self.executor.sandbox = None
            self._active_sandbox = None

    def _provider_attempt_callback(self, run_state: RunState | None, component: str):
        async def callback(attempt: ProviderAttempt) -> None:
            self._active_auxiliary_attempts = max(self._active_auxiliary_attempts, attempt.attempt)
            payload = {
                "attempt": attempt.attempt,
                "component": component,
                "retry": attempt.retry,
                "status": attempt.status,
                "duration_ms": attempt.duration_ms,
                "error_type": attempt.error_type,
                "retry_after_seconds": attempt.retry_after_seconds,
            }
            if run_state is None and self._active_run_id:
                payload["run_id"] = self._active_run_id
            await self._emit_event(
                "provider_attempt_started" if attempt.status == "started" else "provider_attempt_finished",
                run_state,
                payload,
            )

        return callback

    def _record_auxiliary_usage(
        self, aggregate: UsageInfo, usage: UsageInfo | None, *, duration_ms: int = 0
    ) -> BudgetDecision | None:
        attempts = max(1, self._active_auxiliary_attempts or 1)
        aggregate.provider_attempts = (aggregate.provider_attempts or 0) + attempts
        aggregate.retry_attempts = (aggregate.retry_attempts or 0) + max(0, attempts - 1)
        aggregate.wall_time_ms = (aggregate.wall_time_ms or 0) + max(0, duration_ms)
        if self._active_budget_ledger is not None:
            return self._active_budget_ledger.record_provider_usage(
                usage,
                model_turn=False,
                auxiliary=True,
                attempts=attempts,
                retries=max(0, attempts - 1),
                duration_ms=duration_ms,
            )
        return None

    def _merge_last_compaction_usage(self, aggregate: UsageInfo) -> None:
        """Charge a completed compact exactly once to the current turn."""

        compaction_usage = self._last_compaction_usage
        if compaction_usage is None:
            return
        aggregate.merge(compaction_usage)
        self._active_auxiliary_attempts = max(1, self._last_compaction_attempts)
        self._record_auxiliary_usage(
            aggregate,
            compaction_usage,
            duration_ms=self._last_compaction_duration_ms,
        )
        self._last_compaction_usage = None
        self._last_compaction_attempts = 0
        self._last_compaction_duration_ms = 0

    def _refresh_budget_usage(self, usage: UsageInfo, main_model_calls: int) -> None:
        usage.main_model_calls = main_model_calls
        usage.auxiliary_model_calls = self._active_auxiliary_model_calls
        usage.total_provider_calls = main_model_calls + self._active_auxiliary_model_calls
        usage.budget_segment = None
        usage.budget_continuations = None

    def _reserve_auxiliary_model_call(self) -> bool:
        if self._active_auxiliary_model_calls >= self.run_config.max_auxiliary_model_calls:
            return False
        self._active_auxiliary_model_calls += 1
        return True

    async def _cancel_tool_batch_for_budget(
        self, run_state: RunState, tool_calls: list[ToolCall], *, reason: str = ""
    ) -> None:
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
                reason or "Tool batch was not executed because it would exceed the tool-step budget.",
                {"error_type": "tool_budget_exceeded", "budget_reason": reason},
            )
            finished_payload = {
                **payload,
                "result": result.content,
                "status": result.status.value,
                "metadata": result.metadata,
                "duration_ms": None,
                "error_type": "tool_budget_exceeded",
            }
            await self._emit_event("tool_finished", run_state, finished_payload)
            await self._emit_event(
                "tool_step_finished",
                run_state,
                {
                    "tool_step_id": tool_call.id,
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "status": result.status.value,
                    "progress": False,
                    "duration_ms": None,
                    "error_type": "tool_budget_exceeded",
                },
            )
            self.session.append_message(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "content": result.to_model_content(),
                    "metadata": result.metadata,
                }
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

    async def _request_user_input(self, payload: dict) -> dict:
        await self._emit_event("plan_question_requested", None, payload)
        response = await self.request_user_input(payload)
        await self._emit_event("plan_question_answered", None, {**payload, **response})
        return response

    async def _review_plan(self, payload: dict) -> dict:
        proposed = dict(payload)
        proposed["run_id"] = str(proposed.get("run_id") or self._active_run_id)
        if not proposed.get("prompt"):
            proposed["prompt"] = self._active_user_text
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
        approved = result.decision in {
            PlanDecision.APPROVE_DEFAULT,
            PlanDecision.APPROVE_ACCEPT_EDITS,
            PlanDecision.APPROVE_ASK,
            PlanDecision.APPROVE_AUTO,
        }
        reviewed = {
            **proposed,
            "status": "approved" if approved else "rejected",
            "decision": result.decision.value,
            "feedback": result.feedback,
        }
        await self._emit_event("plan_reviewed", None, {**reviewed, "next_permission_mode": result.next_permission_mode})
        if approved:
            result = replace(
                result,
                next_permission_mode=self._mode_for_plan_decision(result.decision, result.next_permission_mode).value,
            )
        return result.to_dict()

    def _approved_plan_execution_message(self, plan: dict) -> str:
        lines = [
            "Plan approved. You are no longer in plan mode.",
            "Execute the approved plan as the durable contract for this session.",
            "Before giving a final answer, satisfy the plan's Validation and Done When sections or explain why a user decision/blocker prevents completion.",
            "If a high-impact ambiguity blocks execution, call AskUserQuestion and then continue the same approved plan after the user answers.",
        ]
        file_path = str(plan.get("file_path") or "")
        if file_path:
            lines.append(f"Plan file: {file_path}")
        slug = str(plan.get("slug") or "")
        title = str(plan.get("title") or "")
        if slug or title:
            lines.append(f"Approved plan: {slug} {title}".strip())
        return "\n".join(lines)

    def _mode_for_plan_decision(self, decision: PlanDecision, fallback: str = "") -> PermissionMode:
        if fallback:
            return PermissionMode.normalize(fallback)
        if decision == PlanDecision.APPROVE_AUTO:
            return PermissionMode.AUTO
        if decision == PlanDecision.APPROVE_ACCEPT_EDITS:
            return PermissionMode.ACCEPT_EDITS
        return PermissionMode.DEFAULT

    async def _emit_event(self, event: str, run_state: RunState | None, payload: dict) -> None:
        run_id = ""
        if run_state is not None:
            run_id = run_state.run_id
            payload = {"run_id": run_state.run_id, **payload}
        elif "run_id" in payload:
            run_id = str(payload["run_id"])
        if run_id and self._active_turn_id:
            payload = {"turn_id": self._active_turn_id, **payload}
        if run_id:
            event_payload = {key: value for key, value in payload.items() if key not in {"run_id", "turn_id"}}
            if event in self.session.RUN_LEDGER_EVENTS:
                self.session.append_run_ledger_event(
                    event,
                    {"run_id": run_id, "turn_id": self._active_turn_id, **event_payload},
                    force_fsync=event
                    in {"run_started", "run_paused", "run_finished", "provider_attempt_finished", "tool_step_finished"},
                )
            else:
                self.session.append_runtime_event(
                    AgentEvent(
                        event=event,
                        run_id=run_id,
                        payload={"turn_id": self._active_turn_id, **event_payload},
                    )
                )
        # Tool-step ledger facts are intentionally durable-only. The existing
        # TUI already consumes tool_started/tool_finished and showing both
        # vocabularies would duplicate every tool row.
        if event not in {"tool_step_started", "tool_step_finished"}:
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
        if (
            event in {"agent_tool_requested", "subagent_tool_requested"}
            and str(payload.get("decision") or "") != PermissionDecision.ASK.value
        ):
            await self._emit_transient_event(
                event,
                RunState(run_id=step.run_id, user_text=""),
                {
                    "parent_tool_call_id": step.tool_call_id,
                    **{key: value for key, value in payload.items() if key != "event"},
                },
            )
            return
        if event in transient_events:
            await self._emit_transient_event(
                event,
                RunState(run_id=step.run_id, user_text=""),
                {
                    "parent_tool_call_id": step.tool_call_id,
                    **{key: value for key, value in payload.items() if key != "event"},
                },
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
                {
                    "parent_tool_call_id": step.tool_call_id,
                    **{key: value for key, value in payload.items() if key != "event"},
                },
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
        return str(result.metadata.get("status") or "") == "approved"

    def _append_approved_plan_execution_message(self, result: ToolResult) -> None:
        self.session.append_message(
            {
                "role": "system",
                "content": self._approved_plan_execution_message(dict(result.metadata)),
                "metadata": {"synthetic": True, "source": "plan_approval", "slug": result.metadata.get("slug", "")},
            }
        )

    def _is_cancelled(self) -> bool:
        return self._cancel_requested

    def _raise_if_cancelled(self) -> None:
        if self._cancel_requested:
            raise asyncio.CancelledError
