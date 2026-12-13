"""Launch, resume and manage user-directed background agents."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentlab.core.models import AgentIsolation, AgentWorkerMode, AgentWorkerStatus, RunState
from agentlab.providers.catalog import resolve_model, selection_for_model
from agentlab.security.models import PermissionMode, permission_context_from_run_config
from agentlab.subagents.profiles import SubagentProfile, effective_subagent_permission
from agentlab.subagents.runner import SubagentRunner
from agentlab.tools import create_default_registry
from agentlab.tools.base import ToolExecutionContext
from agentlab.workspace.worktree import GitWorktreeSandbox

if TYPE_CHECKING:
    from agentlab.runtime.engine import AgentLabRuntime


async def start_subagent(runtime: AgentLabRuntime, agent_name: str, task: str, *, resume_agent_id: str = ""):
    registry = runtime.agent_profiles()
    focus = ""
    if resume_agent_id:
        previous = runtime.store.get_agent(resume_agent_id)
        if previous is None:
            raise ValueError(f"Subagent not found: {resume_agent_id}")
        if previous.status in {AgentWorkerStatus.CANCELLED, AgentWorkerStatus.DISMISSED}:
            raise ValueError(f"Subagent {resume_agent_id} is {previous.status.value} and cannot be resumed")
        agent_name = previous.agent_name
        task = previous.task
        focus = previous.description or "resume same subagent transcript"
    agent = runtime.ensure_agent()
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
        record = runtime.store.get_agent(resume_agent_id)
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
            model_warning = (
                f"Requested model '{requested_model}' is unavailable; inherited parent model '{agent.model}'."
            )

    async def emit_progress(payload: dict[str, Any]) -> None:
        event = str(payload.get("event") or "")
        if not event:
            return
        await runtime.emit(
            event,
            {
                "run_id": "local",
                **{key: value for key, value in payload.items() if key != "event"},
            },
        )

    from uuid import uuid4

    child_agent_id = resume_agent_id or f"agent-{uuid4().hex[:10]}"
    runner = SubagentRunner(
        runtime.cwd,
        profile=profile,
        provider=agent.provider,
        model=effective_model,
        parent_session=runtime.store,
        run_config=(
            replace(
                agent.run_config,
                permission_context=permission_context_from_run_config(
                    agent.run_config,
                    mode=runtime.permission_mode,
                ).for_subagent(
                    caller_id=child_agent_id,
                    background=True,
                    mode=effective_subagent_permission(runtime.permission_mode, profile.permission_mode),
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
                    sorted(set(agent.run_config.agent_tool_disallowlist or ()) | set(profile.disallowed_tools))
                ),
                agent_mcp_servers=tuple(profile.mcp_servers)
                if profile.mcp_servers
                else agent.run_config.agent_mcp_servers,
            )
        ),
        permission_mode=effective_subagent_permission(runtime.permission_mode, profile.permission_mode),
        apply_permission_mode=runtime.permission_mode,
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
        if not getattr(agent.agent_supervisor, "_runners", {}).get(resume_agent_id) and not getattr(
            agent.agent_supervisor, "_runner_factory", None
        ):
            agent.agent_supervisor._runners[resume_agent_id] = runner
        if not await agent.agent_supervisor.resume(resume_agent_id):
            raise ValueError(f"Subagent {resume_agent_id} could not be resumed")
        record = runtime.store.get_agent(resume_agent_id)
        if record is None:
            raise ValueError(f"Subagent {resume_agent_id} disappeared during resume")
    else:
        record = agent.agent_supervisor.start(runner, task=task, focus=focus, parent_run_id="local")
    if model_warning:
        record = runtime.store.update_agent_record(record.agent_id, attention=model_warning) or record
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


async def start_fork_subtask(
    runtime: AgentLabRuntime, prompt: str, *, isolation: AgentIsolation = AgentIsolation.SHARED
):
    """Start a background fork with a snapshot of the main active context."""
    if not prompt.strip():
        raise ValueError("/subtask requires a prompt")
    agent = runtime.ensure_agent()
    # Forks inherit the main run's effective system instructions, tool
    # surface, model, and permission mode. They are not a fresh
    # general-purpose profile with a coincidentally similar prompt.
    schema_names = {
        str(schema.get("function", {}).get("name") or "")
        for schema in agent.registry.schemas(runtime.permission_mode, run_config=agent.run_config)
    }
    schema_names.discard("")
    profile = SubagentProfile(
        name="subtask",
        description="Fork of the active main session context.",
        system_prompt=agent.context.prompt_builder.agent_instructions,
        tools=schema_names or {"*"},
        permission_mode=runtime.permission_mode,
        model=agent.model,
        isolation=isolation,
    )
    from uuid import uuid4

    agent_id = f"agent-{uuid4().hex[:10]}"
    active_context = runtime.store.reader.active_messages()

    async def emit_progress(payload: dict[str, Any]) -> None:
        event = str(payload.get("event") or "")
        if event:
            await runtime.emit(event, {"run_id": "local", **{k: v for k, v in payload.items() if k != "event"}})

    runner = SubagentRunner(
        runtime.cwd,
        profile=profile,
        provider=agent.provider,
        model=agent.model,
        parent_session=runtime.store,
        run_config=agent.run_config,
        permission_mode=effective_subagent_permission(runtime.permission_mode, profile.permission_mode),
        apply_permission_mode=runtime.permission_mode,
        approve=agent.approve,
        request_user_input=agent.request_user_input,
        review_plan=agent.review_plan,
        parent_run_id="local",
        depth=0,
        run_mode=AgentWorkerMode.BACKGROUND,
        sub_run_id=agent_id,
        requested_model=agent.model,
        isolation=isolation,
        fork=True,
        fork_context=active_context,
        emit_progress=emit_progress,
    )
    record = agent.agent_supervisor.start(
        runner, task=prompt, focus="fork of main session", parent_run_id="local", depth=0
    )
    runtime.store.append(
        "fork_event",
        {
            "event": "started",
            "agent_id": agent_id,
            "context_messages": len(active_context),
            "isolation": isolation.value,
        },
        force_fsync=True,
    )
    return record


async def merge_subagent(runtime: AgentLabRuntime, agent_id: str):
    registry = create_default_registry(
        runtime.cwd, mcp_manager=runtime.mcp_manager, web_config=runtime.run_config.web_config
    )
    result = await registry.run_validated(
        "apply_agent_candidate",
        {"agent_id": agent_id},
        ToolExecutionContext(
            cwd=runtime.cwd,
            run_id="local",
            session=runtime.store,
            provider=runtime.ensure_agent().provider,
            model=runtime.model,
            run_config=runtime.run_config,
            permission_mode=PermissionMode.AUTO,
            review_sandbox=runtime.sandbox_review_callback,
            read_state=runtime.ensure_agent().read_state,
            mcp_manager=runtime.mcp_manager,
        ),
    )
    return result


async def discard_subagent(runtime: AgentLabRuntime, agent_id: str) -> bool:
    record = runtime.store.get_agent(agent_id)
    if record is None or not record.task_output_ref:
        return False
    path = runtime._subagent_reference_path(record.task_output_ref)
    if path is None or not path.exists():
        return False
    try:
        candidate = json.loads(path.read_text(encoding="utf-8"))
        sandbox_path = Path(str(candidate.get("sandbox_path") or "")).resolve(strict=False)
        sandbox_path.relative_to((runtime.store.session_dir / "worktrees").resolve(strict=False))
        sandbox = GitWorktreeSandbox(cwd=runtime.cwd, session=runtime.store, run_id=agent_id)
        sandbox.path = sandbox_path
        sandbox.sandbox_id = str(candidate.get("sandbox_id") or sandbox.sandbox_id)
        sandbox.active = sandbox_path.exists()
        await sandbox.discard()
        runtime.store.update_agent_record(
            agent_id,
            last_event="worktree discarded",
            task_output_ref="",
            worktree_id="",
            worktree_path="",
            worktree_baseline={},
        )
        runtime.store.append("worktree_event", {"event": "discarded", "agent_id": agent_id}, force_fsync=True)
        return True
    except (OSError, ValueError, json.JSONDecodeError):
        return False
