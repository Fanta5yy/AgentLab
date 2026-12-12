"""Runtime facade between Textual controllers and AgentLab core services."""

from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import os
from dataclasses import dataclass, replace
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from agentlab.config import DEFAULT_MODEL, DEFAULT_PROVIDER
from agentlab.model_config import (
    CUSTOM_PROVIDER_ID,
    ModelSelection,
    OPENAI_PROVIDER_ID,
    all_models,
    create_provider,
    credential_status,
    model_catalog_updated_at,
    persist_model_catalog,
    persist_manual_model,
    persist_recent_selection,
    persist_default_selection,
    persist_effort,
    resolve_api_key,
    resolve_custom_base_url,
    resolve_model,
    selection_for_model,
    selection_from_preferences,
)
from agentlab.core.agent import (
    AgentRunResult,
    ApprovalCallback,
    CodingAgent,
    PlanReviewCallback,
    SandboxReviewCallback,
    UserInputCallback,
)
from agentlab.core.goal import GoalEvaluator, GoalStatus, GoalVerdict
from agentlab.core.verification import VerificationDecision
from agentlab.core.session_budget import RunUsageLedger, SessionBudgetController
from agentlab.core.task_scheduler import TaskScheduler
from agentlab.core.models import AgentEvent, AgentIsolation, AgentRunConfig, AgentWorkerMode, AgentWorkerStatus, ApprovalDecision, RunState, RunStatus, StopReason
from agentlab.core.shell_service import DirectShellResult, DirectShellService
from agentlab.core.subagent import SubagentProfile, SubagentRunner, effective_subagent_permission, load_subagent_registry
from agentlab.env import load_agentlab_env
from agentlab.mcp import McpManager
from agentlab.permission_settings import load_permission_settings, trust_project_settings
from agentlab.permissions import PermissionContext, PermissionMode, PermissionRule, PermissionRuleAction, effective_permission_policy, permission_context_from_run_config
from agentlab.providers import CustomResponsesProvider, LLMProvider, OpenAIProvider
from agentlab.session_runtime import RewindCandidate, SESSION_SCHEMA_VERSION, SessionEvent, SessionRuntime, SessionSummary
from agentlab.shell_config import (
    ShellSandboxBackend,
    apply_shell_config_overrides,
    validate_shell_config,
)
from agentlab.shell_runner import SeatbeltBackend
from agentlab.tools import create_default_registry
from agentlab.tools.base import ToolExecutionContext
from agentlab.core.sandbox import GitWorktreeSandbox
from agentlab.web.config import load_web_config


RuntimeEventSink = Callable[[str, dict[str, Any]], Awaitable[None]]


class RuntimeBusyError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class SideQuestionEvent:
    """An intentionally ephemeral update for the Composer's /btw overlay."""

    type: str
    content: str = ""
    error: str = ""


SIDE_QUESTION_SYSTEM = (
    "You are answering an ephemeral side question for the current coding session. "
    "Use the supplied context only to answer the question. Do not propose or call tools, "
    "do not claim that this answer was added to the main conversation, and be concise."
)


async def _noop_event(_: str, __: dict[str, Any]) -> None:
    return None


async def _deny_approval(*_: object) -> ApprovalDecision:
    return ApprovalDecision.deny()


class AgentLabRuntime:
    """Own all non-visual AgentLab objects used by the TUI."""

    def __init__(
        self,
        *,
        cwd: Path,
        model: str | None = None,
        permission_mode: PermissionMode | None = None,
        resume_session: str | None = None,
        debug: bool = False,
        provider: LLMProvider | None = None,
        mcp_manager: McpManager | None = None,
        shell_sandbox_backend: ShellSandboxBackend | None = None,
        dangerously_skip_permissions: bool = False,
        run_config: AgentRunConfig | None = None,
        approve_callback: ApprovalCallback | None = None,
        user_input_callback: UserInputCallback | None = None,
        plan_review_callback: PlanReviewCallback | None = None,
        sandbox_review_callback: SandboxReviewCallback | None = None,
        event_sink: RuntimeEventSink | None = None,
        startup_agent: str | None = None,
        agent_definitions: Sequence[Path] = (),
    ) -> None:
        self.cwd = cwd.resolve()
        self.startup_agent = (startup_agent or "").strip()
        self.agent_definitions = tuple(Path(item).resolve() for item in agent_definitions)
        load_agentlab_env(self.cwd)
        explicit_model = model is not None
        try:
            self.model_selection = selection_from_preferences(model_override=model, home=None)
        except ValueError:
            if provider is None:
                raise
            # Test and injected providers may intentionally use a synthetic model
            # outside the built-in catalog; interactive /model still validates.
            self.model_selection = ModelSelection(DEFAULT_PROVIDER, str(model), None)
        if not explicit_model and not self._selection_is_deleted() and not resolve_api_key(
            self.model_selection.provider_id,
            custom_profile_id=self.model_selection.custom_profile_id,
            cwd=self.cwd,
        ).api_key:
            for fallback in (
                ModelSelection(OPENAI_PROVIDER_ID, "gpt-5.6-terra"),
                ModelSelection("deepseek", "deepseek-v4-flash"),
            ):
                if resolve_api_key(fallback.provider_id, cwd=self.cwd).api_key:
                    self.model_selection = fallback
                    break
        self.model = self.model_selection.model_id
        self.permission_mode = PermissionMode.normalize(permission_mode) if permission_mode is not None else PermissionMode.AUTO
        self.dangerously_skip_permissions = dangerously_skip_permissions
        self.debug = debug
        self.provider = provider
        self._provider_injected = provider is not None
        self.mcp_manager = mcp_manager or McpManager(self.cwd)
        self.event_sink = event_sink or _noop_event
        self.approve_callback = approve_callback or _deny_approval
        self.user_input_callback = user_input_callback
        self.plan_review_callback = plan_review_callback
        self.sandbox_review_callback = sandbox_review_callback
        self.run_config = run_config or self._load_run_config(
            shell_sandbox_backend,
        )
        # A caller-supplied run config must not accidentally bypass the
        # documented Teams opt-in switch.  Environment/settings may enable
        # the feature, while an unset switch leaves the caller's default
        # unchanged.
        if self._teams_feature_flag_enabled():
            self.run_config.teams_enabled = True
        self.run_config.agent_definition_paths = tuple(str(item) for item in self.agent_definitions)
        self.startup_profile = None
        self.startup_warnings: list[str] = []
        if self.startup_agent:
            profile = load_subagent_registry(self.cwd, temporary=list(self.agent_definitions)).get(self.startup_agent)
            if profile is None:
                raise ValueError(f"Unknown startup agent profile: {self.startup_agent}")
            self.startup_profile = profile
            self.run_config.agent_tool_disallowlist = tuple(sorted(profile.disallowed_tools))
            if profile.effort and profile.effort.casefold() != "inherit":
                self.run_config.effort = profile.effort
            startup_tools = set(profile.tools) - set(profile.disallowed_tools)
            # ``tool_allowlist`` is a tuple of typed permission rules, not
            # raw tool names. A malformed string here would fail later inside
            # the centralized permission matcher.
            if "*" in startup_tools:
                self.run_config.tool_allowlist = ()
                self.run_config.agent_tool_allowlist = None
            else:
                self.run_config.tool_allowlist = tuple(
                    PermissionRule.parse(PermissionRuleAction.ALLOW, tool, source=f"startup-agent:{profile.name}")
                    for tool in sorted(startup_tools)
                )
                self.run_config.agent_tool_allowlist = tuple(sorted(startup_tools))
            self.run_config.agent_mcp_servers = tuple(profile.mcp_servers) if profile.mcp_servers else None
            self.permission_mode = effective_subagent_permission(self.permission_mode, profile.permission_mode)
            if profile.model and profile.model.casefold() != "inherit":
                try:
                    if "/" in profile.model:
                        provider_id, model_id = profile.model.split("/", 1)
                        self.model_selection = selection_for_model(model_id, provider_id=provider_id, home=None)
                    else:
                        self.model_selection = selection_for_model(profile.model, home=None)
                    # Provider-qualified profile values are routing syntax;
                    # the provider receives the catalog model id while the
                    # selection retains the provider id for auditing.
                    self.model = self.model_selection.model_id
                except ValueError:
                    # Keep the launch model and surface the fallback through
                    # the normal provider/model diagnostics.
                    warning = f"Startup agent profile model '{profile.model}' is unavailable; inherited parent model '{self.model}'."
                    self.startup_warnings.append(warning)
                    context = self.run_config.permission_context
                    if isinstance(context, PermissionContext):
                        self.run_config.permission_context = replace(
                            context,
                            diagnostics=(*context.diagnostics, warning),
                        )
        self.run_config.model_selection = self.model_selection
        context = self.run_config.permission_context
        if isinstance(context, PermissionContext):
            configured_mode = context.mode if permission_mode is None else self.permission_mode
            if configured_mode == PermissionMode.AUTO and context.disable_auto_mode:
                configured_mode = PermissionMode.DEFAULT
            if self.startup_profile is not None:
                configured_mode = effective_subagent_permission(configured_mode, self.startup_profile.permission_mode)
            if dangerously_skip_permissions and context.disable_dangerous_bypass:
                raise ValueError("dangerous permission bypass is disabled by AgentLab settings")
            self.permission_mode = configured_mode
            self.run_config.permission_context = replace(
                context,
                mode=configured_mode,
                dangerous_bypass=dangerously_skip_permissions,
            )
        provider_name = type(provider).__name__ if provider is not None else f"{self.model_selection.provider_id.title()}Provider"
        self.store = SessionRuntime(
            self.cwd,
            resume_session,
            provider=provider_name,
            model=self.model,
            model_connection_id=self.model_selection.native_connection_id,
        )
        if resume_session and permission_mode is not None and self.permission_mode != PermissionMode.PLAN:
            self.store.suspend_plan_mode()
            self.run_config.plan_write_path = ""
        # This object is retained as a compatibility projection for callers
        # that display cumulative diagnostics. It is never a dispatch gate.
        self.session_budget = SessionBudgetController()
        loaded_events = self.store.load()
        self._restore_session_budget(loaded_events)
        if resume_session and not explicit_model:
            for event in loaded_events:
                if event.type != "model_selection":
                    continue
                try:
                    from agentlab.model_config import ModelSelection as _ModelSelection
                    candidate = _ModelSelection(
                        str(event.payload.get("provider") or DEFAULT_PROVIDER),
                        str(event.payload.get("model") or ""),
                        event.payload.get("effort") or None,
                        str(event.payload.get("profile") or "") or None,
                    )
                    if candidate.provider_id == CUSTOM_PROVIDER_ID and candidate.custom_profile_id is None:
                        candidate = selection_for_model(candidate.model_id, provider_id=CUSTOM_PROVIDER_ID)
                    try:
                        resolve_model(
                            candidate.model_id,
                            candidate.provider_id,
                            custom_profile_id=candidate.custom_profile_id,
                        ).effort(candidate.effort)
                    except ValueError:
                        if candidate.provider_id != OPENAI_PROVIDER_ID:
                            raise
                    self.model_selection = candidate
                except (ValueError, TypeError):
                    continue
            self.model = self.model_selection.model_id
        self.run_config.model_selection = self.model_selection
        for event in loaded_events:
            if event.type == "shell_domain_decision" and event.payload.get("decision") == "session_allow":
                host = str(event.payload.get("host") or "").strip().lower().rstrip(".")
                if host:
                    self.run_config.shell_session_allowed_domains.add(host)
        self._record_effective_permission_policy()
        self.store.shell_jobs.notify = lambda event, payload: self.event_sink(event, payload)
        self.registry = create_default_registry(self.cwd, mcp_manager=self.mcp_manager, web_config=self.run_config.web_config)
        self.agent: CodingAgent | None = None
        self._run_lock = asyncio.Lock()
        self._closed = False
        self.task_scheduler = TaskScheduler(
            self.store.tasks,
            owner="main",
            dispatch=self._dispatch_scheduled_task,
            emit=self._on_scheduler_event,
        )

    async def _on_scheduler_event(self, event: str, payload: dict[str, Any]) -> None:
        try:
            self.store.append("task_scheduler_event", {"event": event, **payload}, force_fsync=True)
        except Exception:
            pass
        await self.event_sink(event, payload)

    async def _dispatch_scheduled_task(self, task: Any) -> bool:
        async with self._run_lock:
            agent = self.ensure_agent()
            ledger = RunUsageLedger(policy=self.run_config.budget_policy, backstop=self.run_config.backstop_policy)
            result = await agent.run(
                f"Complete task #{task.id}: {task.subject}\n\n{task.description}".strip(),
                display_text=f"Task #{task.id}: {task.subject}",
                message_metadata={"synthetic": True, "source": "task_scheduler", "task_id": task.id},
                budget_ledger=ledger,
            )
            result = await self._continue_active_goal(agent, result, budget_ledger=ledger)
            self._record_session_budget(result, progress=result.stop_reason == StopReason.SUCCESS)
            current = self.store.tasks.get(task.id)
            return bool(current is not None and current.status == "completed")

    def _record_session_budget(self, result: AgentRunResult, *, progress: bool) -> None:
        self.session_budget.record_usage(result.usage, provider_calls=result.model_calls, tool_steps=result.tool_steps, progress=progress)
        try:
            self.store.append_run_ledger_event(
                "run_ledger_checkpoint",
                {
                    "turn_id": result.turn_id,
                    "run_ids": list(result.run_ids),
                    "model_calls": result.model_calls,
                    "tool_steps": result.tool_steps,
                    "stop_reason": result.stop_reason.value,
                    "progress": progress,
                    "usage": result.usage.to_dict(),
                },
                force_fsync=True,
            )
        except Exception:
            pass

    def _restore_session_budget(self, events: Sequence[SessionEvent]) -> None:
        checkpoints = [event for event in events if event.type == "run_ledger_checkpoint"]
        if checkpoints:
            # Checkpoints are cumulative diagnostics only. They intentionally
            # do not re-enable the old session-wide hard budget.
            self.session_budget = SessionBudgetController()
            for checkpoint in checkpoints:
                usage = dict(checkpoint.payload.get("usage") or {})
                self.session_budget.record_usage(
                    type("Usage", (), usage)(),
                    provider_calls=int(checkpoint.payload.get("model_calls") or 0),
                    tool_steps=int(checkpoint.payload.get("tool_steps") or 0),
                    progress=bool(checkpoint.payload.get("progress")),
                )

    @property
    def busy(self) -> bool:
        return self._run_lock.locked()

    def scheduler_status(self) -> dict[str, Any]:
        """Return a serializable snapshot for TUI/statusline consumers."""
        return asdict(self.task_scheduler.snapshot())

    def pause_scheduler(self, reason: str = "paused by user") -> None:
        self.task_scheduler.pause(reason)

    def resume_scheduler(self) -> None:
        self.task_scheduler.resume()
        self.task_scheduler.start()

    def _record_effective_permission_policy(self) -> None:
        context = self.run_config.permission_context
        if not isinstance(context, PermissionContext):
            return
        policy = effective_permission_policy(context)
        try:
            self.store.append(
                "security_event",
                {
                    "event": "effective_permission_policy",
                    **policy.metadata(),
                    "settings_sources": list(context.settings_sources),
                    "project_trusted": context.project_trusted,
                    "project_settings_digest": context.project_settings_digest,
                    "sandbox_backend_status": context.sandbox_backend_status,
                    "auto_review_model": context.auto_review_model,
                },
                force_fsync=True,
            )
        except Exception:
            pass

    @property
    def session_id(self) -> str:
        return self.store.session_id

    @property
    def active_run_id(self) -> str:
        return self.agent._active_run_id if self.agent is not None else ""

    def set_event_sink(self, sink: RuntimeEventSink) -> None:
        self.event_sink = sink
        if self.agent is not None:
            self.agent.emit = sink

    def set_decision_handlers(
        self,
        *,
        approve: ApprovalCallback,
        request_user_input: UserInputCallback,
        review_plan: PlanReviewCallback,
        review_sandbox: SandboxReviewCallback,
    ) -> None:
        self.approve_callback = approve
        self.user_input_callback = request_user_input
        self.plan_review_callback = review_plan
        self.sandbox_review_callback = review_sandbox
        if self.agent is not None:
            self.agent.approve = approve
            self.agent.request_user_input = request_user_input
            self.agent.review_plan = review_plan
            self.agent.review_sandbox = review_sandbox
            self.agent.executor.approve = approve
            self.agent.executor.request_user_input = request_user_input
            self.agent.executor.review_plan = review_plan

    def ensure_agent(self) -> CodingAgent:
        if self._closed:
            raise RuntimeError("AgentLab runtime is closed.")
        if self.provider is None:
            if self._selection_is_deleted():
                raise RuntimeError("Selected custom connection was deleted. Use /model to choose an available model.")
            credential = resolve_api_key(
                self.model_selection.provider_id,
                custom_profile_id=self.model_selection.custom_profile_id,
                cwd=self.cwd,
            )
            if not credential.api_key:
                raise RuntimeError(f"Provider is not configured. Use /providers to configure the {self.model_selection.provider_id.title()} API key.")
            # Keep the provider class injectable for tests while passing the
            # resolved secret explicitly; the provider never reads .env.
            try:
                self.provider = create_provider(self.model_selection, cwd=self.cwd)
            except Exception as exc:
                raise RuntimeError(f"Provider is not configured ({self.model_selection.provider_id}): {exc}") from exc
        if self.agent is None:
            self.agent = CodingAgent(
                cwd=self.cwd,
                model=self.model,
                provider=self.provider,
                registry=self.registry,
                session=self.store,
                permission_mode=self.permission_mode,
                approve=self.approve_callback,
                emit=self.event_sink,
                request_user_input=self.user_input_callback,
                review_plan=self.plan_review_callback,
                review_sandbox=self.sandbox_review_callback,
                debug=self.debug,
                run_config=self.run_config,
            )
            self.permission_mode = self.agent.permission_mode
            context = self.run_config.permission_context
            if isinstance(context, PermissionContext):
                self.run_config.permission_context = replace(context, mode=self.permission_mode)
            if self.startup_profile is not None:
                from agentlab.core.prompting import PromptBuilder
                self.agent.context.prompt_builder = PromptBuilder(
                    agent_instructions=self.startup_profile.system_prompt,
                    agent_source=f"startup-agent:{self.startup_profile.name}",
                )
        return self.agent

    async def run_prompt(
        self,
        display_text: str,
        model_text: str | None = None,
        *,
        message_metadata: dict[str, Any] | None = None,
        tool_allowlist: tuple[Any, ...] = (),
    ) -> AgentRunResult:
        if self.busy:
            raise RuntimeBusyError("AgentLab is already running.")
        async with self._run_lock:
            agent = self.ensure_agent()
            ledger = RunUsageLedger(policy=self.run_config.budget_policy, backstop=self.run_config.backstop_policy)
            result = await agent.run(
                model_text if model_text is not None else display_text,
                display_text=display_text,
                message_metadata=message_metadata,
                tool_allowlist=tool_allowlist,
                budget_ledger=ledger,
            )
            final = await self._continue_active_goal(agent, result, budget_ledger=ledger)
            self._record_session_budget(final, progress=final.stop_reason == StopReason.SUCCESS)
            if not self.task_scheduler.running:
                self.task_scheduler.start()
            else:
                self.task_scheduler.wake("user_turn_finished")
            return final

    async def _continue_active_goal(
        self,
        agent: CodingAgent,
        result: AgentRunResult,
        *,
        budget_ledger: RunUsageLedger | None = None,
    ) -> AgentRunResult:
        """Evaluate a goal only after a normal turn and continue when needed."""
        goal = self.store.current_goal()
        if goal is None or not goal.active or self._active_background_workers():
            return result
        if result.stop_reason == StopReason.ERROR:
            self.store.clear_goal(error=True, reason="unrecoverable agent/provider error")
            return result
        if result.stop_reason != StopReason.SUCCESS:
            # A paused/cancelled run leaves the Goal active for a later user
            # turn; it must not consume automatic continuation quota while
            # the provider or budget is unavailable.
            return result
        evaluator = GoalEvaluator(self.provider, model=self.model)
        continuations = 0
        max_continuations = max(0, int(getattr(self.run_config, "max_goal_continuations_per_turn", self.run_config.max_goal_continuations)))
        turn_id = result.turn_id or f"turn-{os.urandom(6).hex()}"
        ledger = budget_ledger or RunUsageLedger(policy=self.run_config.budget_policy, backstop=self.run_config.backstop_policy)
        while goal.active:
            evaluation_run_id = result.run_ids[-1] if result.run_ids else f"goal-{os.urandom(6).hex()}"

            async def record_attempt(attempt) -> None:
                self.store.append_run_ledger_event(
                    "provider_attempt_started" if attempt.status == "started" else "provider_attempt_finished",
                    {
                        "turn_id": turn_id,
                        "run_id": evaluation_run_id,
                        "component": "goal_evaluator",
                        "attempt": attempt.attempt,
                        "retry": attempt.retry,
                        "status": attempt.status,
                        "duration_ms": attempt.duration_ms,
                        "error_type": attempt.error_type,
                        "retry_after_seconds": attempt.retry_after_seconds,
                    },
                    force_fsync=attempt.status != "started",
                )

            try:
                verdict, reason, tokens = await evaluator.evaluate(
                    goal.condition,
                    self.store.messages(),
                    attempt_callback=record_attempt,
                )
            except Exception as exc:
                self.store.append("goal_evaluation", {"goal_id": goal.goal_id, "verdict": "not_yet", "reason": f"evaluator unavailable: {exc}"}, force_fsync=True)
                return result
            evaluator_usage = getattr(evaluator, "last_usage", None)
            if evaluator_usage is None and tokens:
                from agentlab.core.models import UsageInfo
                evaluator_usage = UsageInfo(input_tokens=tokens, usage_known=True)
            evaluator_attempts = max(1, int(getattr(evaluator, "last_attempts", 0) or 1))
            evaluator_duration_ms = max(0, int(getattr(evaluator, "last_duration_ms", 0) or 0))
            result.usage.merge(evaluator_usage)
            result.usage.provider_attempts = (result.usage.provider_attempts or 0) + evaluator_attempts
            result.usage.retry_attempts = (result.usage.retry_attempts or 0) + max(0, evaluator_attempts - 1)
            result.usage.wall_time_ms = (result.usage.wall_time_ms or 0) + evaluator_duration_ms
            evaluator_decision = ledger.record_provider_usage(
                evaluator_usage,
                auxiliary=True,
                attempts=evaluator_attempts,
                retries=max(0, evaluator_attempts - 1),
                duration_ms=evaluator_duration_ms,
            )
            goal.evaluated_turns += 1
            goal.token_spend += tokens
            goal.last_verdict = verdict
            goal.last_reason = reason
            from agentlab.session_runtime import now_iso
            goal.last_evaluated_at = now_iso()
            if verdict == GoalVerdict.MET:
                goal.status = GoalStatus.ACHIEVED
            elif verdict == GoalVerdict.IMPOSSIBLE:
                goal.status = GoalStatus.IMPOSSIBLE
            self.store.record_goal_evaluation(
                goal,
                verdict,
                reason,
                usage=evaluator_usage.to_dict() if evaluator_usage else None,
                turn_id=turn_id,
                run_id=evaluation_run_id,
                goal_evaluation_id=f"goal-eval-{os.urandom(6).hex()}",
            )
            if not evaluator_decision.allowed:
                result.stop_reason = agent._stop_reason_for_budget(evaluator_decision)
                result.final_text = agent.run_verifier.pause_message(
                    VerificationDecision(
                        status="continue",
                        reason=evaluator_decision.reason,
                        next_action="Resume the session to continue the active Goal.",
                    ),
                    reason=result.stop_reason.value,
                )
                return result
            if verdict != GoalVerdict.NOT_YET:
                return result
            if continuations >= max_continuations:
                return result
            decision = ledger.check(next_model_turns=1)
            if not decision.allowed:
                result.stop_reason = agent._stop_reason_for_budget(decision)
                result.final_text = agent.run_verifier.pause_message(
                    VerificationDecision(
                        status="continue",
                        reason=decision.reason,
                        next_action="Resume the session to continue the active Goal.",
                    ),
                    reason=result.stop_reason.value,
                )
                return result
            continuations += 1
            directive = (
                "Continue working toward the active Goal using only durable progress and transcript evidence.\n"
                f"Goal: {goal.condition}\nEvaluator reason: {reason}"
            )
            self.store.append_message({"role": "system", "content": directive, "metadata": {"synthetic": True, "source": "goal_continuation"}}, force_fsync=True)
            self.store.append_run_ledger_event(
                "run_auto_continued",
                {
                    "turn_id": turn_id,
                    "parent_run_id": result.run_ids[-1] if result.run_ids else "",
                    "continuation_index": continuations,
                    "reason": reason,
                },
                force_fsync=True,
            )
            child = await agent.run(
                directive,
                display_text="Goal continuation",
                message_metadata={
                    "synthetic": True,
                    "source": "goal_continuation",
                    "turn_id": turn_id,
                    "parent_run_id": result.run_ids[-1] if result.run_ids else "",
                    "continuation_index": continuations,
                },
                budget_ledger=ledger,
            )
            result = self._merge_turn_results(result, child, continuation_count=continuations)
            if child.stop_reason != StopReason.SUCCESS:
                return result
            if self._active_background_workers():
                return result
            goal = self.store.current_goal()
            if goal is None:
                return result
        return result

    @staticmethod
    def _merge_turn_results(previous: AgentRunResult, current: AgentRunResult, *, continuation_count: int) -> AgentRunResult:
        previous.final_text = current.final_text
        previous.tool_steps += current.tool_steps
        previous.model_calls += current.model_calls
        previous.verifications += current.verifications
        previous.usage.merge(current.usage)
        previous.stop_reason = current.stop_reason
        previous.turn_id = previous.turn_id or current.turn_id
        previous.run_ids = tuple(dict.fromkeys((*previous.run_ids, *current.run_ids)))
        previous.continuation_count = max(previous.continuation_count, continuation_count, current.continuation_count)
        return previous

    def _active_background_workers(self) -> bool:
        supervisor = getattr(self.agent, "agent_supervisor", None) if self.agent is not None else None
        return bool(supervisor is not None and supervisor.active_ids())

    async def run_background_notification(self, notification: dict[str, Any]) -> AgentRunResult:
        """Process completed background workers without inventing user input."""

        if self.busy:
            raise RuntimeBusyError("AgentLab is already running.")
        async with self._run_lock:
            agent = self.ensure_agent()
            ledger = RunUsageLedger(policy=self.run_config.budget_policy, backstop=self.run_config.backstop_policy)
            result = await agent.run(
                "Process the completed background subagent notifications.",
                background_notification=notification,
                budget_ledger=ledger,
            )
            result = await self._continue_active_goal(agent, result, budget_ledger=ledger)
            self._record_session_budget(result, progress=result.stop_reason == StopReason.SUCCESS)
            return result

    async def run_shell(self, command: str) -> DirectShellResult:
        if self.busy:
            raise RuntimeBusyError("AgentLab is already running.")
        async with self._run_lock:
            return await DirectShellService(cwd=self.cwd, agent=self.ensure_agent()).run(command)

    async def stream_side_question(
        self,
        question: str,
        *,
        turns: Sequence[tuple[str, str]] = (),
    ) -> AsyncIterator[SideQuestionEvent]:
        """Stream a read-only side question without acquiring ``_run_lock``.

        The context snapshot is made synchronously before the first provider
        await, making it stable relative to the main agent's event-loop work.
        Nothing in this method calls ``SessionRuntime.append`` or emits a
        durable runtime event.
        """

        prompt = question.strip()
        if not prompt:
            yield SideQuestionEvent("error", error="A side question cannot be empty.")
            return
        agent = self.ensure_agent()
        snapshot = deepcopy(agent.context.build_messages())
        messages: list[dict[str, Any]] = [{"role": "system", "content": SIDE_QUESTION_SYSTEM}, *snapshot]
        for role, content in turns:
            if role in {"user", "assistant"} and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})
        emitted_content = False
        yield SideQuestionEvent("started")
        try:
            async for event in agent.provider.stream(messages, [], agent.model, run_config=self.run_config):
                if event.type == "content_delta" and event.content:
                    emitted_content = True
                    yield SideQuestionEvent("delta", content=event.content)
                elif event.type == "message_done":
                    if event.tool_calls:
                        yield SideQuestionEvent("error", error="Side questions cannot use tools.")
                        return
                    if event.content and not emitted_content:
                        yield SideQuestionEvent("delta", content=event.content)
                    if event.protocol_error:
                        yield SideQuestionEvent("error", error=event.protocol_error)
                    else:
                        yield SideQuestionEvent("completed")
                    return
            yield SideQuestionEvent("completed")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield SideQuestionEvent("error", error=str(exc) or exc.__class__.__name__)

    def request_steer(self, display_text: str, model_text: str | None = None) -> bool:
        return self.ensure_agent().request_steer(display_text, model_text)

    def request_cancel(self) -> None:
        if self.agent is not None:
            self.agent.request_cancel()

    def set_model(self, model: str | ModelSelection) -> None:
        if self.busy:
            raise RuntimeBusyError("Cannot change model while a run is active.")
        selection = model if isinstance(model, ModelSelection) else selection_from_preferences(model_override=model)
        if isinstance(model, str) and selection.provider_id == CUSTOM_PROVIDER_ID:
            selection = ModelSelection(
                persist_manual_model(selection.model_id, custom_profile_id=selection.custom_profile_id).provider_id,
                selection.model_id,
                selection.effort,
                selection.custom_profile_id,
            )
        previous_provider_id = self.model_selection.provider_id
        previous_connection_id = self.model_selection.custom_profile_id
        self.model_selection = selection
        self.model = selection.model_id
        self.run_config.model_selection = selection
        persist_default_selection(selection)
        if not self._provider_injected and (
            previous_provider_id != selection.provider_id or previous_connection_id != selection.custom_profile_id
        ):
            self.provider = None
        if self.provider is None and resolve_api_key(
            selection.provider_id,
            custom_profile_id=selection.custom_profile_id,
            cwd=self.cwd,
        ).api_key:
            self.provider = create_provider(selection, cwd=self.cwd)
        if self.agent is not None and self.provider is not None:
            self.agent.provider = self.provider
            self.agent.set_model(self.model)
            self.agent.run_config.model_selection = selection
            self.agent.context.run_config.model_selection = selection
            self.agent.context.model_max_output_tokens = resolve_model(
                self.model,
                selection.provider_id,
                custom_profile_id=selection.custom_profile_id,
            ).max_output_tokens
        elif self.provider is None:
            # Selecting a provider before entering its key is valid. The
            # previous agent is tied to the old provider, so recreate it only
            # after a credential can produce the selected provider.
            self.agent = None
        self.store.append_session_meta(
            {
                "kind": "model_selection",
                "provider": selection.provider_id,
                "model": selection.model_id,
                "profile": selection.custom_profile_id or "",
                "effort": selection.effort,
            },
            force_fsync=True,
        )
        persist_recent_selection(selection)

    def set_effort(self, effort: str | None) -> ModelSelection:
        if self.busy:
            raise RuntimeBusyError("Cannot change effort while a run is active.")
        selected = persist_effort(self.model_selection, effort)
        self.model_selection = ModelSelection(selected.provider_id, selected.model_id, effort, selected.custom_profile_id)
        self.run_config.model_selection = self.model_selection
        if self.agent is not None:
            self.agent.run_config.model_selection = self.model_selection
            self.agent.context.run_config.model_selection = self.model_selection
        self.store.append_session_meta(
            {
                "kind": "model_selection",
                "provider": selected.provider_id,
                "model": selected.model_id,
                "profile": selected.custom_profile_id or "",
                "effort": effort,
            },
            force_fsync=True,
        )
        return self.model_selection

    @property
    def effort(self) -> str:
        try:
            return resolve_model(
                self.model,
                self.model_selection.provider_id,
                custom_profile_id=self.model_selection.custom_profile_id,
            ).effort(self.model_selection.effort).id
        except ValueError:
            return self.model_selection.effort or "auto"

    @property
    def credential_source(self) -> str:
        return credential_status(
            self.model_selection.provider_id,
            custom_profile_id=self.model_selection.custom_profile_id,
            cwd=self.cwd,
        )

    async def refresh_models(
        self,
        provider_id: str | None = None,
        *,
        custom_profile_id: str | None = None,
    ) -> tuple[tuple[object, ...], str]:
        """Refresh a Responses provider model cache, preserving stale data on error."""

        selected_provider = provider_id or self.model_selection.provider_id
        selected_profile = custom_profile_id
        if selected_provider == CUSTOM_PROVIDER_ID and selected_profile is None:
            selected_profile = self.model_selection.custom_profile_id
        if selected_provider not in {OPENAI_PROVIDER_ID, CUSTOM_PROVIDER_ID}:
            return all_models(provider_id=selected_provider), ""
        credential = resolve_api_key(selected_provider, custom_profile_id=selected_profile, cwd=self.cwd)
        if not credential.api_key:
            return all_models(provider_id=selected_provider, custom_profile_id=selected_profile), f"{selected_provider.title()} API key is missing"
        base_url = resolve_custom_base_url(custom_profile_id=selected_profile, cwd=self.cwd) if selected_provider == CUSTOM_PROVIDER_ID else ""
        if selected_provider == CUSTOM_PROVIDER_ID and not base_url:
            return all_models(provider_id=selected_provider, custom_profile_id=selected_profile), "Custom base URL is missing"
        try:
            provider = (
                CustomResponsesProvider(api_key=credential.api_key, base_url=base_url, connection_id=selected_profile or "")
                if selected_provider == CUSTOM_PROVIDER_ID
                else OpenAIProvider(api_key=credential.api_key)
            )
            models = await asyncio.wait_for(provider.list_models(), timeout=5)
            persist_model_catalog(selected_provider, models, custom_profile_id=selected_profile)
            return all_models(provider_id=selected_provider, custom_profile_id=selected_profile), ""
        except Exception as exc:
            cached = all_models(provider_id=selected_provider, custom_profile_id=selected_profile)
            cached_at = model_catalog_updated_at(selected_provider, custom_profile_id=selected_profile)
            detail = f"Model refresh failed; showing cached models from {cached_at or 'an unknown time'} ({exc.__class__.__name__})" if cached else f"Model refresh failed ({exc.__class__.__name__})"
            return all_models(provider_id=selected_provider, custom_profile_id=selected_profile), detail

    def invalidate_deleted_custom_profile(self, profile_id: str) -> bool:
        """Leave a deleted active selection visibly invalid instead of switching it."""

        if self.model_selection.provider_id != CUSTOM_PROVIDER_ID or self.model_selection.custom_profile_id != profile_id:
            return False
        if self.busy:
            raise RuntimeBusyError("Cannot delete the active connection while a run is active.")
        if not self._provider_injected:
            self.provider = None
        self.agent = None
        return True

    def _selection_is_deleted(self) -> bool:
        if self.model_selection.provider_id != CUSTOM_PROVIDER_ID or not self.model_selection.custom_profile_id:
            return False
        try:
            resolve_model(
                self.model_selection.model_id,
                self.model_selection.provider_id,
                custom_profile_id=self.model_selection.custom_profile_id,
            )
        except ValueError:
            return True
        return False

    def set_permission_mode(self, mode: PermissionMode | str) -> PermissionMode:
        if isinstance(mode, str) and mode not in {item.value for item in PermissionMode}:
            raise ValueError(f"Unknown permission mode: {mode}")
        normalized = PermissionMode.normalize(mode)
        context = self.run_config.permission_context
        if normalized == PermissionMode.AUTO and isinstance(context, PermissionContext) and context.disable_auto_mode:
            raise ValueError("auto mode is disabled by AgentLab settings")
        self.permission_mode = normalized
        if self.permission_mode == PermissionMode.PLAN:
            plan = self.store.enter_plan_mode()
            self.run_config.plan_write_path = str(self.store.plans.read(plan.slug).path)
        else:
            self.store.suspend_plan_mode()
            self.run_config.plan_write_path = ""
        if isinstance(context, PermissionContext):
            self.run_config.permission_context = replace(context, mode=self.permission_mode)
        if self.agent is not None:
            self.agent.set_permission_mode(self.permission_mode)
        self._record_effective_permission_policy()
        return self.permission_mode

    def cycle_permission_mode(self) -> PermissionMode:
        context = self.run_config.permission_context
        auto_available = not (
            isinstance(context, PermissionContext) and context.disable_auto_mode
        )
        next_mode = self.permission_mode.next_interactive(
            auto_available=auto_available,
        )
        return self.set_permission_mode(next_mode)

    def reload_configuration(self) -> None:
        """Hot-reload AgentLab-owned permission, shell, and web settings."""

        if self.busy:
            raise RuntimeBusyError("Cannot reload configuration while a run is active.")
        current_mode = self.permission_mode
        self.run_config = self._load_run_config(None)
        self.run_config.model_selection = self.model_selection
        context = self.run_config.permission_context
        if isinstance(context, PermissionContext):
            self.run_config.permission_context = replace(
                context,
                mode=current_mode,
                dangerous_bypass=self.dangerously_skip_permissions,
            )
        self.registry = create_default_registry(self.cwd, mcp_manager=self.mcp_manager, web_config=self.run_config.web_config)
        if self.agent is not None:
            self.agent.registry = self.registry
            self.agent.run_config = self.run_config
            self.agent.context.run_config = self.run_config
            self.agent.context.auto_compact_threshold = self.run_config.auto_compact_threshold
            self.agent.executor.registry = self.registry
            self.agent.executor.run_config = self.run_config
            self.agent.set_permission_mode(current_mode)
        self._record_effective_permission_policy()

    @property
    def project_trust_pending(self) -> bool:
        """Whether workspace settings exist but are restricted for this run."""

        context = self.run_config.permission_context
        if not isinstance(context, PermissionContext) or context.project_trusted:
            return False
        return any(scope in {"project", "local"} for scope in context.settings_sources)

    def trust_current_workspace_settings(self) -> None:
        """Trust only the current settings digest, then construct a new snapshot."""

        if self.busy:
            raise RuntimeBusyError("Cannot trust workspace settings while a run is active.")
        state = trust_project_settings(self.cwd)
        self.store.append(
            "security_event",
            {
                "event": "project_trust_granted",
                "workspace": state.workspace,
                "git_root": state.git_root,
                "git_origin": state.git_origin,
                "settings_digest": state.settings_digest,
                "trusted_at": state.trusted_at,
            },
            force_fsync=True,
        )
        self.reload_configuration()

    def list_sessions(self) -> list[SessionSummary]:
        return SessionRuntime.list_session_summaries(self.cwd)

    def view_legacy_session(self, session_id: str) -> list[SessionEvent]:
        return SessionRuntime.view_legacy_session(self.cwd, session_id)

    async def switch_session(self, session_id: str) -> list[SessionEvent]:
        if self.busy:
            raise RuntimeBusyError("Cannot switch sessions while a run is active.")
        if session_id == self.store.session_id:
            return self.store.load()
        provider_name = type(self.provider).__name__ if self.provider is not None else f"{self.model_selection.provider_id.title()}Provider"
        store = SessionRuntime(
            self.cwd,
            session_id,
            provider=provider_name,
            model=self.model,
            model_connection_id=self.model_selection.native_connection_id,
        )
        try:
            if self.agent is not None:
                await self.agent.subagent_supervisor.pause_all()
        except BaseException:
            store.close()
            raise
        previous = self.store
        self.store = store
        self.agent = None
        self.task_scheduler.store = self.store.tasks
        self.session_budget = SessionBudgetController()
        previous.close()
        self.ensure_agent()
        events = self.store.load()
        self._restore_session_budget(events)
        return events

    async def start_new_session(self) -> list[SessionEvent]:
        """Start a fresh transcript without deleting resumable history."""

        if self.busy:
            raise RuntimeBusyError("Cannot start a new session while a run is active.")
        store = SessionRuntime(
            self.cwd,
            provider=type(self.provider).__name__ if self.provider is not None else f"{self.model_selection.provider_id.title()}Provider",
            model=self.model,
            model_connection_id=self.model_selection.native_connection_id,
        )
        try:
            if self.agent is not None:
                await self.agent.subagent_supervisor.pause_all()
        except BaseException:
            store.close()
            raise
        previous = self.store
        self.store = store
        self.agent = None
        self.task_scheduler.store = self.store.tasks
        self.session_budget = SessionBudgetController()
        previous.close()
        self.ensure_agent()
        return self.store.load()

    def rename_session(self, title: str) -> str:
        title = " ".join(title.split())
        if not title:
            raise ValueError("Session title cannot be empty.")
        self.store.set_title(title)
        return title

    async def compact(
        self,
        focus: str = "",
        *,
        direction: str = "full",
        pivot_message_id: str = "",
    ) -> SessionEvent:
        if self.busy:
            raise RuntimeBusyError("AgentLab is already running.")
        async with self._run_lock:
            return await self.ensure_agent().compact_now(
                focus,
                direction=direction,
                pivot_message_id=pivot_message_id,
            )

    def undo(self, target: str = "latest"):
        transaction = self.store.latest_apply_transaction() if target == "latest" else self.store.get_apply_transaction(target)
        if transaction is None:
            raise ValueError(f"Apply transaction not found: {target}")
        return self.store.undo_apply_transaction(transaction.transaction_id)

    def recovery_required_transactions(self):
        return self.store.recovery_required_transactions()

    def resolve_recovery_keep_workspace(self, transaction_id: str):
        return self.store.resolve_recovery_keep_workspace(transaction_id)

    async def rewind(self, target: str = "latest", *, mode: str = "both") -> dict[str, Any]:
        if self.busy:
            raise RuntimeBusyError("Cannot rewind while a run is active.")
        if mode not in {"both", "code", "conversation"}:
            raise ValueError(f"Unknown rewind mode: {mode}")
        async with self._run_lock:
            checkpoints = self.store.list_checkpoints()
            if not checkpoints:
                raise ValueError("No code checkpoints are available.")
            checkpoint = checkpoints[-1] if target == "latest" else self.store.checkpoints.get(target) or self.store.checkpoint_for_message(target)
            if checkpoint is None:
                raise ValueError(f"Checkpoint or message not found: {target}")
            event_payload = {"run_id": "rewind", "checkpoint_id": checkpoint.checkpoint_id, "mode": mode}
            self.store.append_runtime_event(AgentEvent(event="rewind_started", run_id="rewind", payload={"checkpoint_id": checkpoint.checkpoint_id, "mode": mode}))
            await self.event_sink("rewind_started", event_payload)
            try:
                if self.agent is not None:
                    await self.agent.subagent_supervisor.pause_all()
                self.store.mark_active_agents_interrupted()
                restore_code = mode in {"both", "code"}
                restore_conversation = mode in {"both", "conversation"}
                result = self.store.rewind_checkpoint(
                    checkpoint.checkpoint_id,
                    restore_code=restore_code,
                    restore_conversation=restore_conversation,
                )
                if restore_conversation:
                    self.permission_mode = PermissionMode.normalize(result["permission_mode"])
                    self.agent = None
            except Exception as exc:
                failed = {"run_id": "rewind", "checkpoint_id": checkpoint.checkpoint_id, "mode": mode, "error": str(exc)}
                self.store.append_runtime_event(AgentEvent(event="rewind_failed", run_id="rewind", payload={key: value for key, value in failed.items() if key != "run_id"}))
                await self.event_sink("rewind_failed", failed)
                raise
            completed = {"run_id": "rewind", **result, "mode": mode}
            durable_completed = {
                key: value
                for key, value in completed.items()
                if key not in {"run_id", "replay_input"}
            }
            self.store.append_runtime_event(
                AgentEvent(event="rewind_completed", run_id="rewind", payload=durable_completed)
            )
            await self.event_sink("rewind_completed", completed)
            return result

    def list_rewind_candidates(self) -> list[RewindCandidate]:
        return self.store.list_rewind_candidates()

    def rewind_preview(self, target: str) -> dict[str, Any]:
        checkpoint = self.store.checkpoints.get(target) or self.store.checkpoint_for_message(target)
        if checkpoint is None:
            raise ValueError(f"Checkpoint or message not found: {target}")
        return self.store.rewind_preview(checkpoint.checkpoint_id)

    def replay_events(self) -> list[SessionEvent]:
        return self.store.load()

    def load_subagent_detail(self, agent_id: str):
        """Project a child session into pure TUI data without exposing SessionRuntime."""

        from agentlab.tui.events import adapt_session_event, reduce_event
        from agentlab.tui.state import AgentViewState, AppState, SubagentDetail, TranscriptEntry, TranscriptKind

        record = self.store.get_agent(agent_id)
        if record is None:
            return None
        agent = AgentViewState.from_payload(record.to_dict())
        detail = SubagentDetail(agent=agent)
        transcript_path = self._subagent_reference_path(record.transcript_ref)
        if transcript_path is None or not transcript_path.exists():
            detail.error = "Child transcript is unavailable."
        else:
            state = AppState()
            model_call = 0
            user_messages = 0
            try:
                for index, line in enumerate(transcript_path.read_text(encoding="utf-8").splitlines()):
                    if not line.strip():
                        continue
                    raw = json.loads(line)
                    payload = dict(raw.get("payload") or {})
                    if raw.get("type") == "message":
                        metadata = dict(payload.get("metadata") or {})
                        if payload.get("role") == "user":
                            user_messages += 1
                            if user_messages > 1:
                                entry = state.transcript.upsert(
                                    TranscriptEntry(
                                        id=f"{agent_id}:user:{user_messages - 1}",
                                        kind=TranscriptKind.USER,
                                        run_id=agent_id,
                                        title="You",
                                        content=str(payload.get("content") or ""),
                                        status="ok",
                                    )
                                )
                                entry.touch()
                                continue
                        metadata["run_id"] = agent_id
                        if payload.get("role") == "assistant":
                            model_call += 1
                        metadata["model_call"] = model_call
                        payload["metadata"] = metadata
                    event = SessionEvent(str(raw.get("type") or ""), payload, str(raw.get("created_at") or ""))
                    adapted = adapt_session_event(event, fallback_index=index)
                    if adapted is not None:
                        reduce_event(state, adapted)
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                detail.error = f"Child transcript could not be fully read: {str(exc) or exc.__class__.__name__}"
            detail.transcript = state.transcript
        result_path = self._subagent_reference_path(record.result_ref)
        if result_path is not None and result_path.exists():
            try:
                loaded = json.loads(result_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    detail.result = loaded
                    usage = dict(loaded.get("usage") or {})
                    detail.agent.input_tokens = max(
                        detail.agent.input_tokens, int(usage.get("input_tokens") or 0)
                    )
                    detail.agent.output_tokens = max(
                        detail.agent.output_tokens, int(usage.get("output_tokens") or 0)
                    )
                    detail.agent.duration_ms = max(
                        detail.agent.duration_ms, int(loaded.get("duration_ms") or 0)
                    )
                    detail.agent.result = detail.agent.result or str(
                        loaded.get("headline") or loaded.get("summary") or ""
                    )
                    status = str(loaded.get("status") or "")
                    detail.agent.outcome = status or detail.agent.outcome
                    detail.agent.termination_reason = str(loaded.get("termination_reason") or detail.agent.termination_reason)
                    if status == "blocked":
                        detail.agent.phase = "blocked"
                    elif status == "error":
                        detail.agent.phase = "failed"
                    elif status == "paused":
                        detail.agent.phase = "paused"
                    elif status in {"ok", "partial"}:
                        detail.agent.phase = "completed"
            except (OSError, json.JSONDecodeError, TypeError):
                if not detail.error:
                    detail.error = "Subagent result is unavailable."
        return detail

    def _subagent_reference_path(self, reference: str) -> Path | None:
        if not reference:
            return None
        path = Path(reference)
        if len(path.parts) == 2 and path.parts[0] == "artifacts":
            try:
                return self.store.artifacts.path_for(path.parts[1])
            except ValueError:
                return None
        candidate = (self.store.session_dir / path).resolve()
        root = self.store.session_dir.resolve()
        if not candidate.is_relative_to(root):
            return None
        return candidate

    def agent_profiles(self):
        return load_subagent_registry(self.cwd, temporary=list(self.agent_definitions))

    async def start_subagent(self, agent_name: str, task: str, *, resume_agent_id: str = ""):
        registry = self.agent_profiles()
        focus = ""
        if resume_agent_id:
            previous = self.store.get_agent(resume_agent_id)
            if previous is None:
                raise ValueError(f"Subagent not found: {resume_agent_id}")
            if previous.status in {AgentWorkerStatus.CANCELLED, AgentWorkerStatus.DISMISSED}:
                raise ValueError(f"Subagent {resume_agent_id} is {previous.status.value} and cannot be resumed")
            agent_name = previous.agent_name
            task = previous.task
            focus = previous.description or "resume same subagent transcript"
        agent = self.ensure_agent()
        supervisor = agent.agent_supervisor
        # Resume from the durable snapshot before looking up the current
        # profile registry. A profile may have been removed or edited since
        # the worker ran; the snapshot is the execution contract for resume.
        if resume_agent_id and (
            resume_agent_id in getattr(supervisor, "_runners", {})
            or getattr(supervisor, "_runner_factory", None) is not None
        ):
            if not await supervisor.resume(resume_agent_id):
                raise ValueError(f"Subagent {resume_agent_id} could not be resumed")
            record = self.store.get_agent(resume_agent_id)
            if record is None:
                raise ValueError(f"Subagent {resume_agent_id} disappeared during resume")
            await agent._emit_event(
                "agent_started",
                RunState(run_id="local", user_text=""),
                {
                    "agent_name": record.agent_name,
                    "agent_id": record.agent_id,
                    "task": record.task,
                    "focus": record.description,
                    "background": True,
                    "status": record.status.value,
                    "transcript_ref": record.transcript_ref,
                    "result_ref": record.result_ref,
                    "resumed": True,
                },
            )
            return record
        profile = registry.get(agent_name)
        if profile is None:
            raise ValueError(f"Unknown subagent: {agent_name}")
        requested_model = profile.model.strip()
        effective_model = agent.model
        model_warning = ""
        if requested_model and requested_model.casefold() != "inherit":
            try:
                if "/" in requested_model:
                    provider_id, model_id = requested_model.split("/", 1)
                    selection_for_model(model_id, provider_id=provider_id, home=None)
                    effective_model = model_id
                else:
                    resolve_model(requested_model)
                    effective_model = requested_model
            except (TypeError, ValueError):
                # Keep the parent model when a profile points at an unavailable
                # alias; the durable profile snapshot still records the ask.
                effective_model = agent.model
                model_warning = f"Requested model '{requested_model}' is unavailable; inherited parent model '{agent.model}'."

        async def emit_progress(payload: dict[str, Any]) -> None:
            event = str(payload.get("event") or "")
            if not event:
                return
            await self.event_sink(
                event,
                {
                    "run_id": "local",
                    **{key: value for key, value in payload.items() if key != "event"},
                },
            )

        from uuid import uuid4
        child_agent_id = resume_agent_id or f"agent-{uuid4().hex[:10]}"
        runner = SubagentRunner(
            self.cwd,
            profile=profile,
            provider=agent.provider,
            model=effective_model,
            parent_session=self.store,
            run_config=(
                replace(
                    agent.run_config,
                    permission_context=permission_context_from_run_config(
                        agent.run_config,
                        mode=self.permission_mode,
                    ).for_subagent(
                        caller_id=child_agent_id,
                        background=True,
                        mode=effective_subagent_permission(self.permission_mode, profile.permission_mode),
                    ),
                    effort=profile.effort
                    if profile.effort and profile.effort.casefold() != "inherit"
                    else agent.run_config.effort,
                    model_selection=(
                        replace(agent.run_config.model_selection, effort=profile.effort)
                        if agent.run_config.model_selection is not None
                        and profile.effort
                        and profile.effort.casefold() != "inherit"
                        else agent.run_config.model_selection
                    ),
                    agent_tool_disallowlist=tuple(
                        sorted(
                            set(agent.run_config.agent_tool_disallowlist or ())
                            | set(profile.disallowed_tools)
                        )
                    ),
                    agent_mcp_servers=tuple(profile.mcp_servers) if profile.mcp_servers else agent.run_config.agent_mcp_servers,
                )
            ),
            permission_mode=effective_subagent_permission(self.permission_mode, profile.permission_mode),
            apply_permission_mode=self.permission_mode,
            approve=agent.approve,
            request_user_input=agent.request_user_input,
            review_plan=agent.review_plan,
            parent_run_id="local",
            depth=0,
            run_mode=AgentWorkerMode.BACKGROUND,
            sub_run_id=child_agent_id,
            requested_model=requested_model,
            isolation=profile.isolation,
            emit_progress=emit_progress,
        )
        if resume_agent_id:
            # Keep the original child runner/context and append a
            # run_resumed marker instead of replaying its task prompt.
            if not getattr(agent.agent_supervisor, "_runners", {}).get(resume_agent_id) and not getattr(agent.agent_supervisor, "_runner_factory", None):
                agent.agent_supervisor._runners[resume_agent_id] = runner
            if not await agent.agent_supervisor.resume(resume_agent_id):
                raise ValueError(f"Subagent {resume_agent_id} could not be resumed")
            record = self.store.get_agent(resume_agent_id)
            if record is None:
                raise ValueError(f"Subagent {resume_agent_id} disappeared during resume")
        else:
            record = agent.agent_supervisor.start(runner, task=task, focus=focus, parent_run_id="local")
        if model_warning:
            record = self.store.update_agent_record(record.agent_id, attention=model_warning) or record
        await agent._emit_event(
            "agent_started",
            RunState(run_id="local", user_text=""),
            {
                "agent_name": profile.name,
                "agent_id": record.agent_id,
                "task": task,
                "focus": focus,
                "background": True,
                "status": record.status.value,
                "transcript_ref": record.transcript_ref,
                "result_ref": record.result_ref,
                "model_warning": model_warning,
            },
        )
        return record

    async def start_fork_subtask(self, prompt: str, *, isolation: AgentIsolation = AgentIsolation.SHARED):
        """Start a background fork with a snapshot of the main active context."""
        if not prompt.strip():
            raise ValueError("/subtask requires a prompt")
        agent = self.ensure_agent()
        # Forks inherit the main run's effective system instructions, tool
        # surface, model, and permission mode. They are not a fresh
        # general-purpose profile with a coincidentally similar prompt.
        schema_names = {
            str(schema.get("function", {}).get("name") or "")
            for schema in agent.registry.schemas(self.permission_mode, run_config=agent.run_config)
        }
        schema_names.discard("")
        profile = SubagentProfile(
            name="subtask",
            description="Fork of the active main session context.",
            system_prompt=agent.context.prompt_builder.agent_instructions,
            tools=schema_names or {"*"},
            permission_mode=self.permission_mode,
            model=agent.model,
            isolation=isolation,
        )
        from uuid import uuid4
        agent_id = f"agent-{uuid4().hex[:10]}"
        active_context = self.store.reader.active_messages()

        async def emit_progress(payload: dict[str, Any]) -> None:
            event = str(payload.get("event") or "")
            if event:
                await self.event_sink(event, {"run_id": "local", **{k: v for k, v in payload.items() if k != "event"}})

        runner = SubagentRunner(
            self.cwd, profile=profile, provider=agent.provider, model=agent.model,
            parent_session=self.store, run_config=agent.run_config,
            permission_mode=effective_subagent_permission(self.permission_mode, profile.permission_mode), apply_permission_mode=self.permission_mode,
            approve=agent.approve, request_user_input=agent.request_user_input,
            review_plan=agent.review_plan, parent_run_id="local", depth=0,
            run_mode=AgentWorkerMode.BACKGROUND, sub_run_id=agent_id,
            requested_model=agent.model, isolation=isolation, fork=True,
            fork_context=active_context, emit_progress=emit_progress,
        )
        record = agent.agent_supervisor.start(runner, task=prompt, focus="fork of main session", parent_run_id="local", depth=0)
        self.store.append("fork_event", {"event": "started", "agent_id": agent_id, "context_messages": len(active_context), "isolation": isolation.value}, force_fsync=True)
        return record

    async def merge_subagent(self, agent_id: str):
        registry = create_default_registry(self.cwd, mcp_manager=self.mcp_manager, web_config=self.run_config.web_config)
        result = await registry.run_validated(
            "apply_agent_candidate", {"agent_id": agent_id},
            ToolExecutionContext(cwd=self.cwd, run_id="local", session=self.store,
                provider=self.ensure_agent().provider, model=self.model, run_config=self.run_config,
                permission_mode=PermissionMode.AUTO, review_sandbox=self.sandbox_review_callback,
                read_state=self.ensure_agent().read_state, mcp_manager=self.mcp_manager),
        )
        return result

    async def discard_subagent(self, agent_id: str) -> bool:
        record = self.store.get_agent(agent_id)
        if record is None or not record.task_output_ref:
            return False
        path = self._subagent_reference_path(record.task_output_ref)
        if path is None or not path.exists():
            return False
        try:
            candidate = json.loads(path.read_text(encoding="utf-8"))
            sandbox_path = Path(str(candidate.get("sandbox_path") or "")).resolve(strict=False)
            sandbox_path.relative_to((self.store.session_dir / "worktrees").resolve(strict=False))
            sandbox = GitWorktreeSandbox(cwd=self.cwd, session=self.store, run_id=agent_id)
            sandbox.path = sandbox_path
            sandbox.sandbox_id = str(candidate.get("sandbox_id") or sandbox.sandbox_id)
            sandbox.active = sandbox_path.exists()
            await sandbox.discard()
            self.store.update_agent_record(
                agent_id,
                last_event="worktree discarded",
                task_output_ref="",
                worktree_id="",
                worktree_path="",
                worktree_baseline={},
            )
            self.store.append("worktree_event", {"event": "discarded", "agent_id": agent_id}, force_fsync=True)
            return True
        except (OSError, ValueError, json.JSONDecodeError):
            return False

    async def stop_subagent(self, agent_id: str) -> bool:
        agent = self.ensure_agent()
        if agent_id == "all":
            await agent.agent_supervisor.stop_all()
            return True
        return await agent.agent_supervisor.stop(agent_id)

    async def send_subagent_message(self, agent_id: str, message: str) -> bool:
        """Send direct user guidance to one active background subagent."""

        return await self.ensure_agent().agent_supervisor.send_message(agent_id, message)

    def context_usage(self) -> tuple[int, int]:
        status = self.ensure_agent().context.window_status()
        return status.active_tokens, status.context_window_tokens

    def context_details(self) -> dict[str, Any]:
        agent = self.ensure_agent()
        status = agent.context.window_status()
        latest = self.store.latest_compaction()
        diagnostics = agent.context.prompt_diagnostics()
        until_auto_percent = max(0, round((status.trigger_tokens - status.active_tokens) / max(1, status.context_window_tokens) * 100))
        return {
            "active_tokens": status.active_tokens,
            "effective_window": status.context_window_tokens,
            "remaining_tokens": status.remaining_tokens,
            "auto_compact_threshold": status.trigger_tokens,
            "warning_threshold": agent.context.compaction_budget().warning_tokens,
            "blocking_threshold": agent.context.compaction_budget().blocking_tokens,
            "last_compact_type": "full" if latest is not None else "none",
            "last_compaction_id": latest.compaction_id if latest is not None else "",
            "until_auto_percent": until_auto_percent,
            "prompt_diagnostics": diagnostics,
            "media_degraded": list(latest.media_degraded) if latest is not None else [],
            "last_compact_direction": latest.direction if latest is not None else "",
            "last_reinjection_sources": [],
        }

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self.task_scheduler.stop()
        if self.agent is not None:
            await self.agent.subagent_supervisor.pause_all()
        await self.store.shell_jobs.stop_all()
        await self.mcp_manager.close()
        self.store.close()

    def _load_run_config(
        self,
        sandbox_backend: ShellSandboxBackend | None,
    ) -> AgentRunConfig:
        loaded = load_permission_settings(self.cwd)
        shell = apply_shell_config_overrides(
            _shell_config_from_permission_settings(loaded),
            sandbox_backend=sandbox_backend,
        )
        validate_shell_config(shell, self.permission_mode)
        teams_enabled = self._teams_feature_flag_enabled()
        return AgentRunConfig(
            shell_config=shell,
            permission_rules=loaded.rules,
            permission_context=PermissionContext(
                mode=loaded.default_mode or self.permission_mode,
                rules=loaded.rules,
                additional_read_directories=loaded.additional_directories,
                settings_sources=tuple(item.scope for item in loaded.sources),
                diagnostics=loaded.diagnostics,
                disable_dangerous_bypass=loaded.disable_dangerous_bypass,
                disable_auto_mode=loaded.disable_auto_mode,
                approval_policy=loaded.approval_policy,
                auto_review_model=loaded.auto_review_model,
                project_trusted=loaded.project_trusted,
                project_settings_digest=loaded.project_settings_digest,
                project_identity=loaded.project_identity,
                ignored_untrusted_fields=loaded.ignored_untrusted_fields,
                sandbox_backend_status=("available" if SeatbeltBackend().status().available else "unavailable"),
            ),
            auto_review_model=loaded.auto_review_model,
            web_config=load_web_config(self.cwd),
            teams_enabled=teams_enabled,
            web_fetch_allowed_domains=loaded.web_fetch_allowed_domains,
            web_fetch_denied_domains=loaded.web_fetch_denied_domains,
        )

    def _teams_feature_flag_enabled(self) -> bool:
        """Resolve the explicit Teams opt-in from env and settings."""

        enabled = os.getenv("AGENTLAB_ENABLE_TEAMS", "").strip().lower() in {"1", "true", "yes", "on"}
        # Match settings precedence: user defaults first, then project-local
        # settings win when both explicitly specify a value.
        for settings_path in (Path.home() / ".agentlab" / "settings.json", self.cwd / ".agentlab" / "settings.json"):
            try:
                raw_settings = json.loads(settings_path.read_text(encoding="utf-8"))
                teams_value = raw_settings.get("enableTeams")
                if teams_value is None and isinstance(raw_settings.get("teams"), dict):
                    teams_value = raw_settings["teams"].get("enabled")
                if isinstance(teams_value, bool):
                    enabled = teams_value
            except (OSError, ValueError, TypeError):
                continue
        return enabled


def _shell_config_from_permission_settings(settings):
    return settings.shell_config


def session_schema_version() -> int:
    return SESSION_SCHEMA_VERSION
