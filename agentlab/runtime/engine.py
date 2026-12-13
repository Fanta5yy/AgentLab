"""对外提供单会话的执行、控制与回放接口。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from agentlab.config.defaults import DEFAULT_PROVIDER
from agentlab.config.env import load_agentlab_env, read_agentlab_env
from agentlab.core.agent import (
    ApprovalCallback,
    CodingAgent,
    PlanReviewCallback,
    SandboxReviewCallback,
    UserInputCallback,
)
from agentlab.core.budget import SessionBudgetController
from agentlab.core.models import (
    AgentEvent,
    AgentIsolation,
    AgentRunConfig,
    AgentRunResult,
    ApprovalDecision,
    StopReason,
)
from agentlab.mcp import McpConfig, McpManager
from agentlab.providers.base import LLMProvider
from agentlab.providers.catalog import (
    all_models,
    model_catalog_updated_at,
    persist_manual_model,
    persist_model_catalog,
    resolve_model,
    selection_for_model,
)
from agentlab.providers.connections import (
    CUSTOM_PROVIDER_ID,
    OPENAI_PROVIDER_ID,
    ModelSelection,
    resolve_api_key,
    resolve_custom_base_url,
)
from agentlab.providers.factory import create_provider
from agentlab.providers.openai import CustomResponsesProvider, OpenAIProvider
from agentlab.providers.selection import (
    persist_default_selection,
    persist_effort,
    persist_recent_selection,
    selection_from_preferences,
)
from agentlab.runtime import workers
from agentlab.runtime.bootstrap import config_for_session, load_run_config, teams_feature_flag_enabled
from agentlab.runtime.direct_shell import DirectShellResult, DirectShellService
from agentlab.runtime.dispatch import PromptSubmission, QueueItem, TurnDispatcher
from agentlab.runtime.execution import execute_agent_turn
from agentlab.runtime.policy import RuntimeMode, RuntimePolicy
from agentlab.runtime.scheduler import TaskScheduler
from agentlab.security.models import (
    PermissionContext,
    PermissionMode,
    effective_permission_policy,
)
from agentlab.security.rules import PermissionRule, PermissionRuleAction
from agentlab.security.settings import trust_project_settings
from agentlab.session.history import SubagentHistory, read_history
from agentlab.session.models import SESSION_SCHEMA_VERSION, RewindCandidate, SessionEvent, restored_shell_domains
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import (
    ShellSandboxBackend,
)
from agentlab.storage import SessionSummary
from agentlab.subagents.profiles import effective_subagent_permission, load_subagent_registry
from agentlab.tools import create_default_registry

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
    """管理单个工作区中的一个活动会话及其执行资源。"""

    def __init__(
        self,
        *,
        cwd: Path,
        mode: RuntimeMode = RuntimeMode.STANDALONE,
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
        self.mode = RuntimeMode(mode)
        self.policy = RuntimePolicy.for_mode(self.mode)
        if self.mode == RuntimeMode.HOSTED:
            if dangerously_skip_permissions or startup_agent or mcp_manager is not None:
                raise ValueError("Unsupported hosted runtime override")
            if permission_mode not in (None, PermissionMode.DEFAULT, PermissionMode.PLAN):
                raise ValueError("Unsupported hosted permission mode")
            permission_mode = permission_mode or PermissionMode.DEFAULT
            mcp_manager = McpManager(self.cwd, config=McpConfig())
        self.startup_agent = (startup_agent or "").strip()
        self.agent_definitions = tuple(Path(item).resolve() for item in agent_definitions)
        self._env = read_agentlab_env(self.cwd) if self.mode == RuntimeMode.HOSTED else None
        if self._env is None:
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
        if (
            not explicit_model
            and not self._selection_is_deleted()
            and not resolve_api_key(
                self.model_selection.provider_id,
                custom_profile_id=self.model_selection.custom_profile_id,
                cwd=self.cwd, env=self._env,
            ).api_key
        ):
            for fallback in (
                ModelSelection(OPENAI_PROVIDER_ID, "gpt-5.6-terra"),
                ModelSelection("deepseek", "deepseek-v4-flash"),
            ):
                if resolve_api_key(fallback.provider_id, cwd=self.cwd, env=self._env).api_key:
                    self.model_selection = fallback
                    break
        self.model = self.model_selection.model_id
        self.permission_mode = (
            PermissionMode.normalize(permission_mode) if permission_mode is not None else PermissionMode.AUTO
        )
        self.dangerously_skip_permissions = dangerously_skip_permissions
        self.debug = debug
        self.provider = provider
        self._provider_injected = provider is not None
        self.mcp_manager = mcp_manager or McpManager(self.cwd)
        self._sink = event_sink or _noop_event
        self.approve_callback = approve_callback or _deny_approval
        self.user_input_callback = user_input_callback
        self.plan_review_callback = plan_review_callback
        self.sandbox_review_callback = sandbox_review_callback
        self.run_config = run_config or load_run_config(
            self.cwd,
            self.permission_mode,
            shell_sandbox_backend,
        )
        # A caller-supplied run config must not accidentally bypass the
        # documented Teams opt-in switch.  Environment/settings may enable
        # the feature, while an unset switch leaves the caller's default
        # unchanged.
        if teams_feature_flag_enabled(self.cwd):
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
        self.run_config = self.policy.restrict(self.run_config)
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
        provider_name = (
            type(provider).__name__ if provider is not None else f"{self.model_selection.provider_id.title()}Provider"
        )
        self.store = SessionRuntime(
            self.cwd,
            resume_session,
            hosted=self.mode == RuntimeMode.HOSTED,
            provider=provider_name,
            model=self.model,
            model_connection_id=self.model_selection.native_connection_id,
        )
        try:
            self._initialize_session(resume_session, explicit_model, permission_mode)
        except BaseException:
            self.store.close()
            raise

    def _initialize_session(
        self, resume_session: str | None, explicit_model: bool, permission_mode: PermissionMode | None
    ) -> None:
        if resume_session and self.mode == RuntimeMode.HOSTED:
            goal = self.store.current_goal()
            if goal and goal.active:
                raise ValueError("Cannot host a session with an active autonomous goal")
            plan = self.store.latest_plan()
            if plan and plan.status in {"entered", "rejected"}:
                self.permission_mode = PermissionMode.PLAN
                if isinstance(self.run_config.permission_context, PermissionContext):
                    self.run_config.permission_context = replace(self.run_config.permission_context, mode=self.permission_mode)
        elif resume_session and permission_mode is not None and self.permission_mode != PermissionMode.PLAN:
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
                    from agentlab.providers.connections import ModelSelection as _ModelSelection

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
        self.run_config.shell_session_allowed_domains.update(restored_shell_domains(loaded_events))
        self._record_effective_permission_policy()
        self.store.shell_jobs.notify = self.emit
        self.dispatch = TurnDispatcher(self)
        self.registry = create_default_registry(
            self.cwd, mcp_manager=self.mcp_manager, web_config=self.run_config.web_config
        )
        self.agent: CodingAgent | None = None
        self._run_lock = asyncio.Lock()
        self._active_task: asyncio.Task | None = None
        self._closed = False
        self._closing: asyncio.Task[None] | None = None
        self.task_scheduler = self._new_scheduler()

    def _new_scheduler(self) -> TaskScheduler:
        return TaskScheduler(
            self.store.tasks,
            owner="main",
            dispatch=self._dispatch_scheduled_task if self.policy.schedule_tasks else None,
            emit=self._on_scheduler_event,
        )

    async def _on_scheduler_event(self, event: str, payload: dict[str, Any]) -> None:
        try:
            self.store.append("task_scheduler_event", {"event": event, **payload}, force_fsync=True)
        except Exception:
            pass
        await self.emit(event, payload)

    async def _dispatch_scheduled_task(self, task: Any) -> bool:
        async with self.turn():
            await self._run_turn(
                PromptSubmission(
                    f"Task #{task.id}: {task.subject}",
                    f"Complete task #{task.id}: {task.subject}\n\n{task.description}".strip(),
                    message_metadata={"synthetic": True, "source": "task_scheduler", "task_id": task.id},
                ),
                scheduled=True,
            )
            current = self.store.tasks.get(task.id)
            return bool(current is not None and current.status == "completed")

    def _record_session_budget(self, result: AgentRunResult, *, progress: bool) -> None:
        self.session_budget.record_usage(
            result.usage, provider_calls=result.model_calls, tool_steps=result.tool_steps, progress=progress
        )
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
        if not self.policy.schedule_tasks:
            raise RuntimeError("Hosted execution is controlled by the server")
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

    @property
    def closed(self) -> bool:
        return self._closed

    def set_event_sink(self, sink: RuntimeEventSink) -> None:
        self._sink = sink

    async def emit(self, event: str, payload: dict[str, Any]) -> None:
        if self.closed:
            return
        if (
            event == "tool_finished"
            and payload.get("status") == "ok"
            and payload.get("metadata", {}).get("event") == "plan_entered"
        ):
            self.set_permission_mode(PermissionMode.PLAN)
        if event == "plan_tool_result" and payload.get("plan_exit"):
            self.set_permission_mode(PermissionMode.normalize(payload.get("next_permission_mode")))
        if event in {"agent_finished", "agent_failed", "agent_blocked", "agent_paused"} and payload.get("background"):
            if self.policy.wake_on_background_result:
                self.dispatch.notify(payload)
        await self._sink(event, payload)

    @asynccontextmanager
    async def turn(self):
        """所有主执行路径共用一把锁。释放后也要检查执行期间到达的输入。"""
        try:
            async with self._run_lock:
                if self.closed:
                    raise RuntimeError("AgentLab runtime is closed.")
                self._active_task = asyncio.current_task()
                try:
                    yield
                finally:
                    self._active_task = None
        finally:
            if self.mode == RuntimeMode.STANDALONE:
                self.dispatch.kick()

    def _require_standalone(self) -> None:
        if self.mode != RuntimeMode.STANDALONE:
            raise RuntimeError("This operation requires a standalone runtime")

    async def submit(self, submission: PromptSubmission) -> str:
        self._require_standalone()
        if self.closed:
            raise RuntimeError("AgentLab runtime is closed.")
        queued = self.busy or self.dispatch.task is not None
        self.dispatch.queue.items.append(QueueItem(submission))
        self.dispatch.kick()
        await asyncio.sleep(0)
        return "queued" if queued else "launched"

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
            # 提问和计划继续通过 CodingAgent 的包装方法记录事件并转换返回类型。
            self.agent.executor.review_sandbox = review_sandbox

    def ensure_agent(self) -> CodingAgent:
        if self._closed:
            raise RuntimeError("AgentLab runtime is closed.")
        if self.provider is None:
            if self._selection_is_deleted():
                raise RuntimeError("Selected custom connection was deleted. Use /model to choose an available model.")
            credential = resolve_api_key(
                self.model_selection.provider_id,
                custom_profile_id=self.model_selection.custom_profile_id,
                cwd=self.cwd, env=self._env,
            )
            if not credential.api_key:
                raise RuntimeError(
                    f"Provider is not configured. Use /providers to configure the {self.model_selection.provider_id.title()} API key."
                )
            # Keep the provider class injectable for tests while passing the
            # resolved secret explicitly; the provider never reads .env.
            try:
                self.provider = create_provider(self.model_selection, cwd=self.cwd, env=self._env)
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
                emit=self.emit,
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
                from agentlab.context.prompting import PromptBuilder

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
        async with self.turn():
            return await self._run_turn(
                PromptSubmission(
                    display_text,
                    display_text if model_text is None else model_text,
                    message_metadata=message_metadata or {},
                    tool_allowlist=tool_allowlist,
                )
            )

    async def _run_turn(
        self,
        submission: PromptSubmission | None = None,
        *,
        scheduled: bool = False,
        background_notification: dict[str, Any] | None = None,
    ) -> AgentRunResult:
        final = await execute_agent_turn(
            self.ensure_agent(), submission, self.policy, background_notification=background_notification
        )
        self._record_session_budget(final, progress=final.stop_reason == StopReason.SUCCESS)
        if self.policy.schedule_tasks and submission is not None and not scheduled:
            if not self.task_scheduler.running:
                self.task_scheduler.start()
            else:
                self.task_scheduler.wake("user_turn_finished")
        return final

    async def run_background_notification(self, notification: dict[str, Any]) -> AgentRunResult:
        self._require_standalone()
        if self.busy:
            raise RuntimeBusyError("AgentLab is already running.")
        async with self.turn():
            return await self._run_turn(background_notification=notification)

    async def _run_shell(self, command: str) -> DirectShellResult:
        return await DirectShellService(cwd=self.cwd, agent=self.ensure_agent()).run(command)

    async def run_shell(self, command: str) -> DirectShellResult:
        self._require_standalone()
        if self.busy:
            raise RuntimeBusyError("AgentLab is already running.")
        async with self.turn():
            return await self._run_shell(command)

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
        if self.mode == RuntimeMode.HOSTED and not self.busy:
            return False
        return self.ensure_agent().request_steer(display_text, model_text)

    def request_cancel(self) -> None:
        if self.agent is not None:
            self.agent.request_cancel()

    def set_model(self, model: str | ModelSelection) -> None:
        self._require_standalone()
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
        if (
            self.provider is None
            and resolve_api_key(
                selection.provider_id,
                custom_profile_id=selection.custom_profile_id,
                cwd=self.cwd,
            ).api_key
        ):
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

    def select_hosted_model(self, model: str, effort: str | None) -> None:
        """仅能使用当前连接目录内的模型，不改变终端默认值或重新解析连接。"""
        if self.mode != RuntimeMode.HOSTED or self.busy:
            raise RuntimeError("Requires an idle hosted runtime")
        current = self.model_selection
        choices = all_models(provider_id=current.provider_id, custom_profile_id=current.custom_profile_id)
        if model != current.model_id and model not in {spec.model_id for spec in choices}:
            raise ValueError("Model outside current catalog")
        spec = resolve_model(model, current.provider_id, custom_profile_id=current.custom_profile_id)
        spec.effort(effort)
        selection = replace(current, model_id=model, effort=effort)
        self.store.append_session_meta({
            "kind": "model_selection", "provider": selection.provider_id, "model": model,
            "profile": selection.custom_profile_id or "", "effort": effort,
        }, force_fsync=True)
        self.model_selection = self.run_config.model_selection = selection
        self.model = model
        if self.agent is not None:
            self.agent.run_config.model_selection = self.agent.context.run_config.model_selection = selection
            self.agent.set_model(model)
            self.agent.context.model_max_output_tokens = spec.max_output_tokens

    def set_effort(self, effort: str | None) -> ModelSelection:
        self._require_standalone()
        if self.busy:
            raise RuntimeBusyError("Cannot change effort while a run is active.")
        selected = persist_effort(self.model_selection, effort)
        self.model_selection = ModelSelection(
            selected.provider_id, selected.model_id, effort, selected.custom_profile_id
        )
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
            return (
                resolve_model(
                    self.model,
                    self.model_selection.provider_id,
                    custom_profile_id=self.model_selection.custom_profile_id,
                )
                .effort(self.model_selection.effort)
                .id
            )
        except ValueError:
            return self.model_selection.effort or "auto"

    @property
    def credential_source(self) -> str:
        return resolve_api_key(
            self.model_selection.provider_id,
            custom_profile_id=self.model_selection.custom_profile_id,
            cwd=self.cwd, env=self._env,
        ).source

    async def refresh_models(
        self,
        provider_id: str | None = None,
        *,
        custom_profile_id: str | None = None,
    ) -> tuple[tuple[object, ...], str]:
        """Refresh a Responses provider model cache, preserving stale data on error."""
        self._require_standalone()

        selected_provider = provider_id or self.model_selection.provider_id
        selected_profile = custom_profile_id
        if selected_provider == CUSTOM_PROVIDER_ID and selected_profile is None:
            selected_profile = self.model_selection.custom_profile_id
        if selected_provider not in {OPENAI_PROVIDER_ID, CUSTOM_PROVIDER_ID}:
            return all_models(provider_id=selected_provider), ""
        credential = resolve_api_key(selected_provider, custom_profile_id=selected_profile, cwd=self.cwd)
        if not credential.api_key:
            return all_models(
                provider_id=selected_provider, custom_profile_id=selected_profile
            ), f"{selected_provider.title()} API key is missing"
        base_url = (
            resolve_custom_base_url(custom_profile_id=selected_profile, cwd=self.cwd)
            if selected_provider == CUSTOM_PROVIDER_ID
            else ""
        )
        if selected_provider == CUSTOM_PROVIDER_ID and not base_url:
            return all_models(
                provider_id=selected_provider, custom_profile_id=selected_profile
            ), "Custom base URL is missing"
        try:
            provider = (
                CustomResponsesProvider(
                    api_key=credential.api_key, base_url=base_url, connection_id=selected_profile or ""
                )
                if selected_provider == CUSTOM_PROVIDER_ID
                else OpenAIProvider(api_key=credential.api_key)
            )
            models = await asyncio.wait_for(provider.list_models(), timeout=5)
            persist_model_catalog(selected_provider, models, custom_profile_id=selected_profile)
            return all_models(provider_id=selected_provider, custom_profile_id=selected_profile), ""
        except Exception as exc:
            cached = all_models(provider_id=selected_provider, custom_profile_id=selected_profile)
            cached_at = model_catalog_updated_at(selected_provider, custom_profile_id=selected_profile)
            detail = (
                f"Model refresh failed; showing cached models from {cached_at or 'an unknown time'} ({exc.__class__.__name__})"
                if cached
                else f"Model refresh failed ({exc.__class__.__name__})"
            )
            return all_models(provider_id=selected_provider, custom_profile_id=selected_profile), detail

    def invalidate_deleted_custom_profile(self, profile_id: str) -> bool:
        """Leave a deleted active selection visibly invalid instead of switching it."""

        if (
            self.model_selection.provider_id != CUSTOM_PROVIDER_ID
            or self.model_selection.custom_profile_id != profile_id
        ):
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
        if self.mode == RuntimeMode.HOSTED and normalized not in (PermissionMode.DEFAULT, PermissionMode.PLAN):
            raise ValueError("Unsupported hosted permission mode")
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
        auto_available = not (isinstance(context, PermissionContext) and context.disable_auto_mode)
        next_mode = self.permission_mode.next_interactive(
            auto_available=auto_available,
        )
        return self.set_permission_mode(next_mode)

    def reload_configuration(self) -> None:
        """Hot-reload AgentLab-owned permission, shell, and web settings."""
        self._require_standalone()

        if self.busy:
            raise RuntimeBusyError("Cannot reload configuration while a run is active.")
        current_mode = self.permission_mode
        self.run_config = load_run_config(self.cwd, self.permission_mode, None)
        self.run_config.model_selection = self.model_selection
        context = self.run_config.permission_context
        if isinstance(context, PermissionContext):
            self.run_config.permission_context = replace(
                context,
                mode=current_mode,
                dangerous_bypass=self.dangerously_skip_permissions,
            )
        self.registry = create_default_registry(
            self.cwd, mcp_manager=self.mcp_manager, web_config=self.run_config.web_config
        )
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

        self._require_standalone()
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
        return await self._change_session(session_id)

    async def start_new_session(self) -> list[SessionEvent]:
        return await self._change_session(None)

    async def _change_session(self, session_id: str | None) -> list[SessionEvent]:
        self._require_standalone()
        if self.busy or self.dispatch.task is not None:
            raise RuntimeBusyError("Cannot switch sessions while a run is active.")
        if session_id == self.store.session_id:
            return self.store.load()
        async with self.turn():
            store = SessionRuntime(
                self.cwd,
                session_id,
                provider=type(self.provider).__name__
                if self.provider
                else f"{self.model_selection.provider_id.title()}Provider",
                model=self.model,
                model_connection_id=self.model_selection.native_connection_id,
            )
            try:
                events = store.load()
                await self.task_scheduler.stop()
                if self.agent is not None:
                    await self.agent.subagent_supervisor.pause_all()
                await self.store.shell_jobs.stop_all()
            except BaseException:
                store.close()
                raise
            self.dispatch.reset()
            self.store.shell_jobs.notify = None
            self.store.close()
            self.agent = None
            self.store = store
            self.store.shell_jobs.notify = self.emit
            self.task_scheduler = self._new_scheduler()
            self.session_budget = SessionBudgetController()
            self._restore_session_budget(events)
            self.run_config = config_for_session(self.run_config, events)
            if self.provider is not None:
                self.ensure_agent()
            self._record_effective_permission_policy()
            return events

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
        async with self.turn():
            return await self.ensure_agent().compact_now(
                focus,
                direction=direction,
                pivot_message_id=pivot_message_id,
            )

    def undo(self, target: str = "latest"):
        transaction = (
            self.store.latest_apply_transaction() if target == "latest" else self.store.get_apply_transaction(target)
        )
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
        async with self.turn():
            checkpoints = self.store.list_checkpoints()
            if not checkpoints:
                raise ValueError("No code checkpoints are available.")
            checkpoint = (
                checkpoints[-1]
                if target == "latest"
                else self.store.checkpoints.get(target) or self.store.checkpoint_for_message(target)
            )
            if checkpoint is None:
                raise ValueError(f"Checkpoint or message not found: {target}")
            event_payload = {"run_id": "rewind", "checkpoint_id": checkpoint.checkpoint_id, "mode": mode}
            self.store.append_runtime_event(
                AgentEvent(
                    event="rewind_started",
                    run_id="rewind",
                    payload={"checkpoint_id": checkpoint.checkpoint_id, "mode": mode},
                )
            )
            await self.emit("rewind_started", event_payload)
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
                    self.dispatch.clear_notifications()
                    self.permission_mode = PermissionMode.normalize(result["permission_mode"])
                    self.agent = None
            except Exception as exc:
                failed = {
                    "run_id": "rewind",
                    "checkpoint_id": checkpoint.checkpoint_id,
                    "mode": mode,
                    "error": str(exc),
                }
                self.store.append_runtime_event(
                    AgentEvent(
                        event="rewind_failed",
                        run_id="rewind",
                        payload={key: value for key, value in failed.items() if key != "run_id"},
                    )
                )
                await self.emit("rewind_failed", failed)
                raise
            completed = {"run_id": "rewind", **result, "mode": mode}
            durable_completed = {
                key: value for key, value in completed.items() if key not in {"run_id", "replay_input"}
            }
            self.store.append_runtime_event(
                AgentEvent(event="rewind_completed", run_id="rewind", payload=durable_completed)
            )
            await self.emit("rewind_completed", completed)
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

    def load_subagent_detail(self, agent_id: str) -> SubagentHistory | None:
        return read_history(self.store, agent_id)

    def set_goal(self, condition: str):
        self._require_standalone()
        return self.store.set_goal(condition)

    def clear_goal(self):
        return self.store.clear_goal(reason="cleared by user")

    async def stop_shell_job(self, job_id: str):
        return await self.store.shell_jobs.stop(job_id)

    def agent_profiles(self):
        return load_subagent_registry(self.cwd, temporary=list(self.agent_definitions))

    async def start_subagent(self, agent_name: str, task: str, *, resume_agent_id: str = ""):
        self._require_standalone()
        return await workers.start_subagent(self, agent_name, task, resume_agent_id=resume_agent_id)

    async def start_fork_subtask(self, prompt: str, *, isolation: AgentIsolation = AgentIsolation.SHARED):
        self._require_standalone()
        return await workers.start_fork_subtask(self, prompt, isolation=isolation)

    async def merge_subagent(self, agent_id: str):
        return await workers.merge_subagent(self, agent_id)

    async def discard_subagent(self, agent_id: str) -> bool:
        return await workers.discard_subagent(self, agent_id)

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
        until_auto_percent = max(
            0, round((status.trigger_tokens - status.active_tokens) / max(1, status.context_window_tokens) * 100)
        )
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
        if self._active_task is asyncio.current_task():
            raise RuntimeBusyError("Cannot close the runtime from inside its own turn.")
        if self._closing is None:
            self._closed = True
            self._closing = asyncio.create_task(self._release_resources())
        await asyncio.shield(self._closing)

    async def _release_resources(self) -> None:
        # 后注册的资源先退出。即使某项清理抛错，也必须释放 transcript 写锁。
        async with AsyncExitStack() as stack:
            stack.callback(self.store.close)
            if self.provider is not None and not self._provider_injected:
                stack.push_async_callback(self.provider.aclose)
            stack.push_async_callback(self.mcp_manager.close)
            stack.push_async_callback(self.store.shell_jobs.stop_all)
            if self.agent is not None:
                stack.push_async_callback(self.agent.subagent_supervisor.pause_all)
            self.dispatch.reset()
            task = self.dispatch.task
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await self.task_scheduler.stop()
            if self._active_task is not None:
                self.request_cancel()
                self._active_task.cancel()
                async with self._run_lock:
                    pass


def session_schema_version() -> int:
    return SESSION_SCHEMA_VERSION
