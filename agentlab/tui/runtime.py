"""Runtime facade between Textual controllers and AgentLab core services."""

from __future__ import annotations

import asyncio
from copy import deepcopy
import json
from dataclasses import dataclass, replace
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from agentlab.config import DEFAULT_MODEL
from agentlab.model_config import (
    ModelSelection,
    create_provider,
    credential_status,
    persist_default_selection,
    persist_effort,
    resolve_api_key,
    resolve_model,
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
from agentlab.core.models import AgentEvent, AgentRunConfig, AgentWorkerMode, ApprovalDecision, RunState
from agentlab.core.shell_service import DirectShellResult, DirectShellService
from agentlab.core.subagent import SubagentRunner, effective_subagent_permission, load_subagent_registry
from agentlab.env import load_agentlab_env
from agentlab.mcp import McpManager
from agentlab.permission_settings import load_permission_settings, trust_project_settings
from agentlab.permissions import PermissionContext, PermissionMode, effective_permission_policy
from agentlab.providers import DeepSeekProvider, LLMProvider
from agentlab.session_runtime import RewindCandidate, SESSION_SCHEMA_VERSION, SessionEvent, SessionRuntime, SessionSummary
from agentlab.shell_config import (
    ShellSandboxBackend,
    apply_shell_config_overrides,
    validate_shell_config,
)
from agentlab.shell_runner import SeatbeltBackend
from agentlab.tools import create_default_registry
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
        permission_mode: PermissionMode = PermissionMode.DEFAULT,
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
    ) -> None:
        self.cwd = cwd.resolve()
        load_agentlab_env(self.cwd)
        explicit_model = model is not None
        try:
            self.model_selection = selection_from_preferences(model_override=model, home=None)
        except ValueError:
            if provider is None:
                raise
            # Test and injected providers may intentionally use a synthetic model
            # outside the built-in catalog; interactive /model still validates.
            self.model_selection = ModelSelection("deepseek", str(model), None)
        self.model = self.model_selection.model_id
        self.permission_mode = PermissionMode.normalize(permission_mode)
        self.dangerously_skip_permissions = dangerously_skip_permissions
        self.debug = debug
        self.provider = provider
        self.mcp_manager = mcp_manager or McpManager(self.cwd)
        self.event_sink = event_sink or _noop_event
        self.approve_callback = approve_callback or _deny_approval
        self.user_input_callback = user_input_callback
        self.plan_review_callback = plan_review_callback
        self.sandbox_review_callback = sandbox_review_callback
        self.run_config = run_config or self._load_run_config(
            shell_sandbox_backend,
        )
        self.run_config.model_selection = self.model_selection
        context = self.run_config.permission_context
        if isinstance(context, PermissionContext):
            configured_mode = context.mode if self.permission_mode == PermissionMode.DEFAULT else self.permission_mode
            if configured_mode == PermissionMode.AUTO and context.disable_auto_mode:
                configured_mode = PermissionMode.DEFAULT
            if dangerously_skip_permissions and context.disable_dangerous_bypass:
                raise ValueError("dangerous permission bypass is disabled by AgentLab settings")
            self.permission_mode = configured_mode
            self.run_config.permission_context = replace(
                context,
                mode=configured_mode,
                dangerous_bypass=dangerously_skip_permissions,
            )
        provider_name = type(provider).__name__ if provider is not None else "DeepSeekProvider"
        self.store = SessionRuntime(self.cwd, resume_session, provider=provider_name, model=self.model)
        loaded_events = self.store.load()
        if resume_session and not explicit_model:
            for event in loaded_events:
                if event.type != "model_selection":
                    continue
                try:
                    from agentlab.model_config import ModelSelection as _ModelSelection
                    candidate = _ModelSelection(str(event.payload.get("provider") or "deepseek"), str(event.payload.get("model") or ""), event.payload.get("effort") or None)
                    resolve_model(candidate.model_id, candidate.provider_id).effort(candidate.effort)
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

    @property
    def busy(self) -> bool:
        return self._run_lock.locked()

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
        if self.agent is None:
            if self.provider is None:
                credential = resolve_api_key(self.model_selection.provider_id, cwd=self.cwd)
                if not credential.api_key:
                    raise RuntimeError("Provider is not configured. Use /model to configure the DeepSeek API key.")
                # Keep the provider class injectable for tests while passing the
                # resolved secret explicitly; the provider never reads .env.
                try:
                    self.provider = DeepSeekProvider(api_key=credential.api_key)
                except Exception as exc:
                    raise RuntimeError(f"Provider is not configured (DEEPSEEK_API_KEY): {exc}") from exc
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
            return await self.ensure_agent().run(
                model_text if model_text is not None else display_text,
                display_text=display_text,
                message_metadata=message_metadata,
                tool_allowlist=tool_allowlist,
            )

    async def run_background_notification(self, notification: dict[str, Any]) -> AgentRunResult:
        """Process completed background workers without inventing user input."""

        if self.busy:
            raise RuntimeBusyError("AgentLab is already running.")
        async with self._run_lock:
            return await self.ensure_agent().run(
                "Process the completed background subagent notifications.",
                background_notification=notification,
            )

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

    def set_model(self, model: str) -> None:
        if self.busy:
            raise RuntimeBusyError("Cannot change model while a run is active.")
        selection = selection_from_preferences(model_override=model)
        self.model_selection = selection
        self.model = selection.model_id
        self.run_config.model_selection = selection
        persist_default_selection(selection)
        if self.provider is None and resolve_api_key(selection.provider_id, cwd=self.cwd).api_key:
            self.provider = create_provider(selection, cwd=self.cwd)
        if self.agent is not None:
            self.agent.provider = self.provider
            self.agent.set_model(self.model)
            self.agent.run_config.model_selection = selection
            self.agent.context.run_config.model_selection = selection
            self.agent.context.model_max_output_tokens = resolve_model(self.model).max_output_tokens
        self.store.append_session_meta(
            {"kind": "model_selection", "provider": selection.provider_id, "model": selection.model_id, "effort": selection.effort},
            force_fsync=True,
        )

    def set_effort(self, effort: str | None) -> ModelSelection:
        if self.busy:
            raise RuntimeBusyError("Cannot change effort while a run is active.")
        selected = persist_effort(self.model_selection, effort)
        self.model_selection = ModelSelection(selected.provider_id, selected.model_id, effort)
        self.run_config.model_selection = self.model_selection
        if self.agent is not None:
            self.agent.run_config.model_selection = self.model_selection
            self.agent.context.run_config.model_selection = self.model_selection
        self.store.append_session_meta(
            {"kind": "model_selection", "provider": selected.provider_id, "model": selected.model_id, "effort": effort},
            force_fsync=True,
        )
        return self.model_selection

    @property
    def effort(self) -> str:
        try:
            return resolve_model(self.model).effort(self.model_selection.effort).id
        except ValueError:
            return self.model_selection.effort or "auto"

    @property
    def credential_source(self) -> str:
        return credential_status(self.model_selection.provider_id, cwd=self.cwd)

    def set_permission_mode(self, mode: PermissionMode | str) -> PermissionMode:
        if isinstance(mode, str) and mode not in {item.value for item in PermissionMode}:
            raise ValueError(f"Unknown permission mode: {mode}")
        self.permission_mode = PermissionMode.normalize(mode)
        if self.permission_mode == PermissionMode.PLAN:
            plan = self.store.enter_plan_mode()
            self.run_config.plan_write_path = str(self.store.plans.read(plan.slug).path)
        else:
            plan = self.store.latest_plan()
            if plan is None or plan.status == "approved":
                self.run_config.plan_write_path = ""
        context = self.run_config.permission_context
        if isinstance(context, PermissionContext):
            if self.permission_mode == PermissionMode.AUTO and context.disable_auto_mode:
                raise ValueError("auto mode is disabled by AgentLab settings")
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
        store = SessionRuntime(self.cwd, session_id, provider=type(self.provider).__name__ if self.provider is not None else "DeepSeekProvider", model=self.model)
        try:
            if self.agent is not None:
                await self.agent.subagent_supervisor.pause_all()
        except BaseException:
            store.close()
            raise
        previous = self.store
        self.store = store
        self.agent = None
        previous.close()
        self.ensure_agent()
        return self.store.load()

    async def start_new_session(self) -> list[SessionEvent]:
        """Start a fresh transcript without deleting resumable history."""

        if self.busy:
            raise RuntimeBusyError("Cannot start a new session while a run is active.")
        store = SessionRuntime(
            self.cwd,
            provider=type(self.provider).__name__ if self.provider is not None else "DeepSeekProvider",
            model=self.model,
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
        return load_subagent_registry(self.cwd)

    async def start_subagent(self, agent_name: str, task: str, *, resume_agent_id: str = ""):
        registry = self.agent_profiles()
        focus = ""
        if resume_agent_id:
            previous = self.store.get_agent(resume_agent_id)
            if previous is None:
                raise ValueError(f"Subagent not found: {resume_agent_id}")
            agent_name = previous.agent_name
            task = previous.task
            focus = previous.description or "resume same subagent transcript"
        profile = registry.get(agent_name)
        if profile is None:
            raise ValueError(f"Unknown subagent: {agent_name}")
        agent = self.ensure_agent()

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

        runner = SubagentRunner(
            self.cwd,
            profile=profile,
            provider=agent.provider,
            model=agent.model,
            parent_session=self.store,
            run_config=agent.run_config,
            permission_mode=effective_subagent_permission(self.permission_mode, profile.permission_mode),
            apply_permission_mode=self.permission_mode,
            approve=agent.approve,
            request_user_input=agent.request_user_input,
            review_plan=agent.review_plan,
            parent_run_id="local",
            run_mode=AgentWorkerMode.BACKGROUND,
            sub_run_id=resume_agent_id or None,
            emit_progress=emit_progress,
        )
        record = agent.agent_supervisor.start(runner, task=task, focus=focus, parent_run_id="local")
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
            },
        )
        return record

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
            web_fetch_allowed_domains=loaded.web_fetch_allowed_domains,
            web_fetch_denied_domains=loaded.web_fetch_denied_domains,
        )


def _shell_config_from_permission_settings(settings):
    return settings.shell_config


def session_schema_version() -> int:
    return SESSION_SCHEMA_VERSION
