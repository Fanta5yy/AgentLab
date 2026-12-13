"""Rebuild a resumable worker from the parent session and current policy."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from agentlab.core.models import AgentRunRecord
from agentlab.security.models import PermissionMode
from agentlab.subagents.profiles import effective_subagent_permission
from agentlab.subagents.runner import SubagentRunner

if TYPE_CHECKING:
    from agentlab.core.agent import CodingAgent


def rebuild_subagent_runner(agent: CodingAgent, record: AgentRunRecord) -> SubagentRunner | None:
    """Rehydrate a retained child runner after a process restart."""
    from agentlab.core.models import AgentIsolation
    from agentlab.subagents.profiles import SubagentProfile, load_subagent_registry

    snapshot = dict(record.profile_snapshot or {})
    profile = None
    if snapshot:
        try:
            profile = SubagentProfile(
                name=str(snapshot.get("name") or record.agent_name),
                description=str(snapshot.get("description") or ""),
                system_prompt=str(snapshot.get("system_prompt") or ""),
                tools={str(item) for item in (snapshot.get("tools") or ["*"])},
                permission_mode=PermissionMode.normalize(
                    str(snapshot.get("permission_mode") or record.permission_mode or "plan")
                ),
                model=str(snapshot.get("model") or record.model or ""),
                max_turns=int(snapshot["max_turns"]) if snapshot.get("max_turns") is not None else None,
                max_tool_steps=int(snapshot["max_tool_steps"]) if snapshot.get("max_tool_steps") is not None else None,
                source="snapshot",
                disallowed_tools={str(item) for item in (snapshot.get("disallowed_tools") or [])},
                background=bool(snapshot.get("background")),
                isolation=AgentIsolation(str(snapshot.get("isolation") or record.isolation.value or "readonly")),
                mcp_servers=[str(item) for item in (snapshot.get("mcp_servers") or [])],
                skills=[str(item) for item in (snapshot.get("skills") or [])],
                hooks=(
                    dict(snapshot.get("hooks") or {})
                    if isinstance(snapshot.get("hooks"), dict)
                    else [str(item) for item in (snapshot.get("hooks") or [])]
                ),
                memory=str(snapshot.get("memory") or ""),
                effort=str(snapshot.get("effort") or ""),
                color=str(snapshot.get("color") or ""),
                initial_prompt=str(snapshot.get("initial_prompt") or ""),
                experimental_cache_ttl=(
                    int(
                        snapshot.get("experimental_cache_ttl")
                        if snapshot.get("experimental_cache_ttl") is not None
                        else dict(snapshot.get("experimental") or {}).get("cacheTtl")
                    )
                    if (
                        snapshot.get("experimental_cache_ttl") is not None
                        or dict(snapshot.get("experimental") or {}).get("cacheTtl") is not None
                    )
                    else None
                ),
            )
        except (TypeError, ValueError, KeyError):
            return None
    if profile is None:
        profile = load_subagent_registry(agent.cwd).get(record.agent_name)
    if profile is None:
        return None
    mode = PermissionMode.normalize(record.permission_mode or profile.permission_mode)
    context = getattr(agent.run_config, "permission_context", None)
    child_config = replace(agent.run_config)
    if context is not None and hasattr(context, "for_subagent"):
        child_config.permission_context = context.for_subagent(
            caller_id=record.agent_id,
            background=record.mode.value == "background",
            mode=mode,
        )
    allowed_tools = set(record.permission_snapshot.get("tools") or profile.tools)
    child_config.agent_tool_allowlist = None if "*" in allowed_tools else tuple(sorted(allowed_tools))
    child_config.agent_tool_disallowlist = tuple(
        sorted(set(getattr(child_config, "agent_tool_disallowlist", ()) or ()) | set(profile.disallowed_tools))
    )
    child_config.agent_mcp_servers = (
        tuple(profile.mcp_servers) if profile.mcp_servers else child_config.agent_mcp_servers
    )

    async def emit_progress(payload: dict) -> None:
        event = str(payload.get("event") or "")
        if event:
            await agent.emit(event, {key: value for key, value in payload.items() if key != "event"})

    runner = SubagentRunner(
        agent.cwd,
        profile=profile,
        provider=agent.provider,
        model=record.effective_model or record.model or agent.model,
        parent_session=agent.session,
        run_config=child_config,
        allowed_tools=allowed_tools,
        max_turns=profile.max_turns,
        max_tool_steps=profile.max_tool_steps,
        task_id=record.task_id,
        permission_mode=effective_subagent_permission(agent.permission_mode, mode),
        apply_permission_mode=agent.permission_mode,
        approve=agent.approve,
        request_user_input=agent.request_user_input,
        review_plan=agent.review_plan,
        parent_run_id=record.parent_run_id,
        parent_agent_id=record.parent_agent_id,
        depth=record.depth,
        parent_tool_call_id=record.parent_tool_call_id,
        run_mode=record.mode,
        sub_run_id=record.agent_id,
        requested_model=record.requested_model,
        isolation=record.isolation,
        fork=record.context_mode == "fork",
        emit_progress=emit_progress,
    )
    runner.context_mode = record.context_mode or "fresh"
    runner.delegated_task = record.task
    runner.focus = record.description
    if record.worktree_path:
        if runner.sandbox is None:
            # A corrupt or stale record must not turn into an arbitrary
            # workspace write when its profile no longer permits a
            # worktree. Refuse rehydration instead.
            runner.close_transcript()
            return None
        worktree_path = Path(record.worktree_path).resolve(strict=False)
        worktree_root = (agent.session.session_dir / "worktrees").resolve(strict=False)
        try:
            worktree_path.relative_to(worktree_root)
        except ValueError:
            runner.close_transcript()
            return None
        if worktree_path.exists():
            runner.sandbox.path = worktree_path
            runner.sandbox.sandbox_id = record.worktree_id or runner.sandbox.sandbox_id
            runner.sandbox._baseline_versions = {
                str(path): dict(value) for path, value in record.worktree_baseline.items()
            }
            runner.sandbox.active = True
    return runner
