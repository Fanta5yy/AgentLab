"""Launch an agent requested by the model."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from agentlab.security.models import ToolCapability
from agentlab.tools.base import ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.files.common import WorkspaceTool


class AgentToolArgs(BaseModel):
    """Primary Claude Code Agent invocation contract.

    The old names remain validation aliases so legacy transcripts can still be
    replayed, but all new metadata and prompts use the snake_case contract.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    prompt: str = Field(min_length=1, validation_alias=AliasChoices("prompt", "task"))
    description: str = ""
    subagent_type: str = Field(
        default="", validation_alias=AliasChoices("subagent_type", "subagentType", "agent", "name")
    )
    run_in_background: bool | None = Field(
        default=None, validation_alias=AliasChoices("run_in_background", "runInBackground", "background")
    )
    model: str = ""
    effort: str = ""
    max_turns: int | None = Field(default=None, ge=1, validation_alias=AliasChoices("max_turns", "maxTurns"))
    max_tool_steps: int | None = Field(
        default=None, ge=1, validation_alias=AliasChoices("max_tool_steps", "maxToolSteps")
    )
    isolation: str = ""
    resume_agent_id: str = Field(default="", validation_alias=AliasChoices("resume_agent_id", "resumeAgentId"))
    task_id: str = Field(default="", validation_alias=AliasChoices("task_id", "taskId"))
    allowed_tools: list[str] = Field(
        default_factory=list, validation_alias=AliasChoices("allowed_tools", "allowedTools")
    )
    # Composer/UI can supply a focus without changing the actual prompt.
    focus: str = ""

    @field_validator("isolation")
    @classmethod
    def validate_isolation(cls, value: str) -> str:
        if value and value not in {"readonly", "shared", "sandbox", "worktree"}:
            raise ValueError("isolation must be readonly, shared, sandbox, or worktree")
        return value

    @property
    def task(self) -> str:
        return self.prompt

    @property
    def agent(self) -> str:
        return self.subagent_type

    @property
    def background(self) -> bool | None:
        return self.run_in_background

    @property
    def name(self) -> str:
        return self.subagent_type


class AgentTool(WorkspaceTool):
    name = "Agent"
    description = "Start a Claude Code-style subagent. Calls wait for a result unless run_in_background=true or the selected profile defaults to background."
    prompt_guidance = (
        "Delegate only isolated work that benefits from a separate context. Do not duplicate the delegated "
        "investigation in the parent. Use run_in_background only when the parent does not need the result immediately."
    )
    args_model = AgentToolArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SUBAGENT, ToolCapability.SESSION_MUTATION),
        session_mutation=True,
    )

    async def run(self, args: AgentToolArgs, ctx: ToolExecutionContext) -> ToolResult:
        from agentlab.core.models import AgentIsolation, AgentRunConfig, AgentWorkerMode, AgentWorkerStatus
        from agentlab.security.models import PermissionMode
        from agentlab.subagents.profiles import (
            AgentInvocation,
            choose_subagent_profile,
            effective_subagent_permission,
            load_subagent_registry,
        )
        from agentlab.subagents.runner import SubagentRunner
        from agentlab.subagents.supervisor import AgentWorkerSupervisor

        parent_mode = PermissionMode.normalize(ctx.permission_mode)
        # A retained runner/snapshot is authoritative for resume. Resolve it
        # before loading the mutable profile registry so deleting or editing a
        # profile cannot strand an otherwise resumable child.
        resume_record = None
        if args.resume_agent_id:
            if ctx.session is None:
                return ToolResult(
                    ToolStatus.ERROR, "Resuming a subagent requires an active session.", {"error_type": "tool_error"}
                )
            resume_record = ctx.session.get_agent(args.resume_agent_id.strip())
            if resume_record is None:
                return ToolResult(
                    ToolStatus.ERROR,
                    f"Subagent not found: {args.resume_agent_id}",
                    {"error_type": "agent_not_found", "agent_id": args.resume_agent_id},
                )
            if resume_record.status in {AgentWorkerStatus.CANCELLED, AgentWorkerStatus.DISMISSED}:
                return ToolResult(
                    ToolStatus.ERROR,
                    f"Subagent {args.resume_agent_id} is {resume_record.status.value} and cannot be resumed.",
                    {"error_type": "agent_not_resumable", "agent_id": args.resume_agent_id},
                )
            supervisor = ctx.agent_supervisor or ctx.subagent_supervisor or AgentWorkerSupervisor(ctx.session)
            if (
                args.resume_agent_id in getattr(supervisor, "_runners", {})
                or getattr(supervisor, "_runner_factory", None) is not None
            ):
                accepted = await supervisor.resume(args.resume_agent_id.strip(), message=args.prompt)
                if not accepted:
                    return ToolResult(
                        ToolStatus.ERROR,
                        f"Subagent {args.resume_agent_id} could not be resumed.",
                        {"error_type": "agent_not_resumable", "agent_id": args.resume_agent_id},
                    )
                run_background = args.run_in_background is True or (
                    args.run_in_background is None and resume_record.mode == AgentWorkerMode.BACKGROUND
                )
                record = ctx.session.get_agent(args.resume_agent_id) or resume_record
                if run_background:
                    return ToolResult(
                        ToolStatus.OK,
                        f"Resumed background subagent {record.agent_id} ({record.agent_name}).",
                        {
                            "source": "agent",
                            "agent": record.agent_name,
                            "agent_name": record.agent_name,
                            "agent_id": record.agent_id,
                            "sub_run_id": record.agent_id,
                            "status": "running",
                            "agent_status": record.status.value,
                            "background": True,
                            "result_ref": record.result_ref,
                            "transcript_ref": record.transcript_ref,
                            "resumed": True,
                        },
                    )
                result = await supervisor.join(record.agent_id)
                if result is None:
                    return ToolResult(
                        ToolStatus.ERROR,
                        f"Resumed subagent {record.agent_id} did not produce a result.",
                        {"error_type": "agent_not_running", "agent_id": record.agent_id},
                    )
                return ToolResult(
                    ToolStatus.OK, result.summary, {**result.to_metadata(), "background": False, "resumed": True}
                )
        registry = load_subagent_registry(
            self.cwd, temporary=[Path(item) for item in getattr(ctx.run_config, "agent_definition_paths", ())]
        )
        requested_agent = args.subagent_type.strip()
        if args.resume_agent_id:
            # A resume always uses the retained profile contract. A caller may
            # still provide a new prompt as follow-up guidance, but cannot
            # silently switch the agent's permission boundary.
            requested_agent = resume_record.agent_name
        if _is_external_research_task(args.task, args.focus) and not requested_agent:
            requested_agent = "research"
        try:
            profile = choose_subagent_profile(
                requested=requested_agent,
                task=args.task,
                focus=args.focus,
                permission_mode=parent_mode,
                registry=registry,
            )
        except ValueError as exc:
            return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "tool_error", "agent_errors": registry.errors})
        run_background = args.run_in_background is True or (
            args.run_in_background is None
            and (resume_record.mode == AgentWorkerMode.BACKGROUND if resume_record is not None else profile.background)
        )
        requested_tools = set(args.allowed_tools) if args.allowed_tools else set(profile.tools)
        if "*" not in profile.tools and not requested_tools.issubset(profile.tools):
            return ToolResult(
                ToolStatus.ERROR,
                f"Subagent {profile.name} cannot be granted tools outside its profile.",
                {
                    "error_type": "agent_tool_escalation",
                    "agent": profile.name,
                    "isolation": profile.isolation.value,
                    "tools": sorted(requested_tools),
                },
            )
        effective_mode = effective_subagent_permission(parent_mode, profile.permission_mode)
        agent_id = args.resume_agent_id.strip() or f"agent-{uuid4().hex[:10]}"
        from dataclasses import replace

        from agentlab.security.models import permission_context_from_run_config

        base_run_config = ctx.run_config or AgentRunConfig()
        # A child cannot widen the parent's profile-level tool surface.  When
        # the parent is itself a startup profile, intersect a wildcard child
        # with that inherited surface before building provider schemas.
        parent_profile_tools = getattr(base_run_config, "agent_tool_allowlist", None)
        parent_profile_set = set(parent_profile_tools or ()) if parent_profile_tools is not None else None
        requested_model = (args.model or profile.model or "").strip()
        effective_model = requested_model or ctx.model
        model_warning = ""
        if requested_model.casefold() == "inherit":
            effective_model = ctx.model
        if requested_model and requested_model.casefold() != "inherit":
            try:
                from agentlab.providers.catalog import resolve_model, selection_for_model

                if "/" in requested_model:
                    provider_id, model_id = requested_model.split("/", 1)
                    selection_for_model(model_id, provider_id=provider_id)
                    effective_model = model_id
                else:
                    resolve_model(requested_model)
            except Exception:
                effective_model = ctx.model
                model_warning = (
                    f"Requested model '{requested_model}' is unavailable; inherited parent model '{ctx.model}'."
                )
        parent_context = permission_context_from_run_config(base_run_config, mode=parent_mode)
        requested_tools = set(args.allowed_tools) if args.allowed_tools else set(profile.tools)
        if parent_profile_set is not None and "*" not in parent_profile_set:
            if "*" not in requested_tools and not requested_tools.issubset(parent_profile_set):
                return ToolResult(
                    ToolStatus.ERROR,
                    f"Subagent {profile.name} cannot exceed the parent agent profile's tool set.",
                    {
                        "error_type": "agent_tool_escalation",
                        "agent": profile.name,
                        "tools": sorted(requested_tools - parent_profile_set),
                    },
                )
            requested_tools = parent_profile_set if "*" in requested_tools else requested_tools & parent_profile_set
        parent_profile_denied = set(getattr(base_run_config, "agent_tool_disallowlist", ()) or ())
        child_config = replace(
            base_run_config,
            permission_context=parent_context.for_subagent(
                caller_id=agent_id,
                background=run_background,
                mode=effective_mode,
            ),
            agent_tool_allowlist=None if "*" in requested_tools else tuple(sorted(requested_tools)),
            agent_tool_disallowlist=tuple(sorted(parent_profile_denied | set(profile.disallowed_tools))),
            agent_mcp_servers=tuple(profile.mcp_servers)
            if profile.mcp_servers
            else getattr(base_run_config, "agent_mcp_servers", None),
        )
        effort_override = args.effort or profile.effort
        if effort_override and effort_override.casefold() != "inherit":
            child_config.effort = effort_override
            selection = getattr(base_run_config, "model_selection", None)
            if selection is not None:
                child_config.model_selection = replace(selection, effort=effort_override)
        description = args.description or args.focus
        invocation = AgentInvocation(
            task=args.prompt,
            agent_name=profile.name,
            agent_id=agent_id,
            task_id=args.task_id,
            description=description,
            focus=args.focus,
            allowed_tools=set(requested_tools),
            max_turns=args.max_turns,
            max_tool_steps=args.max_tool_steps,
            mode=AgentWorkerMode.BACKGROUND if run_background else AgentWorkerMode.FOREGROUND,
            parent_run_id=ctx.run_id,
            parent_agent_id=(
                ctx.run_id
                if ctx.session is not None and ctx.run_id and ctx.session.get_agent(ctx.run_id) is not None
                else ""
            ),
            depth=(ctx.session.get_agent(ctx.run_id).depth + 1)
            if ctx.session is not None and ctx.run_id and ctx.session.get_agent(ctx.run_id) is not None
            else 0,
            requested_model=requested_model,
            effort=args.effort or profile.effort,
            isolation=(AgentIsolation(args.isolation) if args.isolation else None),
            resume_agent_id=args.resume_agent_id,
            context_mode="fresh",
        )
        configured_max_depth = getattr(base_run_config, "max_subagent_depth", 3)
        max_depth = 3 if configured_max_depth is None else int(configured_max_depth)
        if invocation.depth > max_depth:
            return ToolResult(
                ToolStatus.ERROR,
                f"Subagent nesting depth {invocation.depth} exceeds max_subagent_depth={max_depth}",
                {"error_type": "subagent_limit", "retryable": False},
            )
        if ctx.session is not None:
            configured_max_agents = getattr(base_run_config, "max_subagents", 20)
            max_agents = 20 if configured_max_agents is None else int(configured_max_agents)
            active_agents = sum(
                1
                for item in ctx.session.latest_agents()
                if item.status.value in {"queued", "running", "waiting_permission", "idle"}
            )
            # Resuming/sending guidance to an already retained worker does not
            # consume a new concurrency slot. Only fresh starts are rejected
            # when the session quota is full.
            if not args.resume_agent_id and active_agents >= max_agents:
                return ToolResult(
                    ToolStatus.ERROR,
                    f"Subagent concurrency limit reached: max_subagents={max_agents}",
                    {"error_type": "subagent_limit", "retryable": False},
                )
        supervisor = ctx.agent_supervisor or ctx.subagent_supervisor or AgentWorkerSupervisor(ctx.session)
        # A normal runtime supervisor can rehydrate a retained runner from
        # its profile snapshot. Avoid opening a second child transcript here;
        # doing so races the existing writer lock during same-process resume.
        if args.resume_agent_id and (
            agent_id in getattr(supervisor, "_runners", {}) or getattr(supervisor, "_runner_factory", None) is not None
        ):
            accepted = await supervisor.resume(agent_id, message=args.prompt)
            if not accepted:
                return ToolResult(
                    ToolStatus.ERROR,
                    f"Subagent {agent_id} could not be resumed.",
                    {"error_type": "agent_not_resumable", "agent_id": agent_id},
                )
            record = ctx.session.get_agent(agent_id) if ctx.session is not None else None
            if run_background:
                return ToolResult(
                    ToolStatus.OK,
                    f"Resumed background subagent {agent_id} ({profile.name}).",
                    {
                        "source": "agent",
                        "agent": profile.name,
                        "agent_name": profile.name,
                        "agent_id": agent_id,
                        "sub_run_id": agent_id,
                        "status": "running",
                        "agent_status": record.status.value if record is not None else "running",
                        "background": True,
                        "result_ref": record.result_ref if record is not None else "",
                        "transcript_ref": record.transcript_ref
                        if record is not None
                        else f"subagents/{agent_id}.jsonl",
                        "resumed": True,
                    },
                )
            result = await supervisor.join(agent_id)
            if result is None:
                return ToolResult(
                    ToolStatus.ERROR,
                    f"Resumed subagent {agent_id} did not produce a result.",
                    {"error_type": "agent_not_running", "agent_id": agent_id},
                )
            return ToolResult(
                ToolStatus.OK, result.summary, {**result.to_metadata(), "background": False, "resumed": True}
            )
        runner = SubagentRunner(
            self.cwd,
            profile=profile,
            provider=ctx.provider,
            model=effective_model,
            parent_session=ctx.session,
            run_config=child_config,
            allowed_tools=requested_tools,
            permission_mode=effective_mode,
            apply_permission_mode=parent_mode,
            approve=ctx.approve,
            request_user_input=ctx.request_user_input,
            review_plan=ctx.review_plan,
            mcp_manager=ctx.mcp_manager,
            mcp_lock=ctx.mcp_lock,
            allow_plan_safe_mcp=not bool(args.allowed_tools) and effective_mode == PermissionMode.PLAN,
            max_turns=invocation.max_turns,
            max_tool_steps=invocation.max_tool_steps,
            sub_run_id=invocation.agent_id,
            task_id=invocation.task_id,
            parent_run_id=invocation.parent_run_id,
            parent_agent_id=invocation.parent_agent_id,
            depth=invocation.depth,
            parent_tool_call_id=ctx.tool_call_id,
            run_mode=invocation.mode,
            requested_model=invocation.requested_model,
            isolation=invocation.isolation,
            record_lifecycle_events=False,
            parent_sandbox=ctx.sandbox
            if (invocation.isolation or profile.isolation) == AgentIsolation.READONLY
            else None,
            emit_progress=ctx.emit_progress,
        )
        runner.supervisor = ctx.agent_supervisor or ctx.subagent_supervisor
        if args.resume_agent_id:
            supervisor = ctx.agent_supervisor or ctx.subagent_supervisor or AgentWorkerSupervisor(ctx.session)
            # Test/embedding callers may provide a supervisor without a
            # factory. In that case make the freshly constructed runner the
            # retained instance; normal runtime instances use their factory
            # and the durable profile snapshot instead.
            if not getattr(supervisor, "_runners", {}).get(agent_id) and not getattr(
                supervisor, "_runner_factory", None
            ):
                supervisor._runners[agent_id] = runner
            accepted = await supervisor.resume(agent_id, message=args.prompt)
            if not accepted:
                return ToolResult(
                    ToolStatus.ERROR,
                    f"Subagent {agent_id} could not be resumed.",
                    {"error_type": "agent_not_resumable", "agent_id": agent_id},
                )
            record = ctx.session.get_agent(agent_id) if ctx.session is not None else None
            if run_background:
                return ToolResult(
                    ToolStatus.OK,
                    f"Resumed background subagent {agent_id} ({profile.name}).",
                    {
                        "source": "agent",
                        "agent": profile.name,
                        "agent_name": profile.name,
                        "agent_id": agent_id,
                        "sub_run_id": agent_id,
                        "status": "running",
                        "agent_status": record.status.value if record is not None else "running",
                        "background": True,
                        "result_ref": record.result_ref if record is not None else "",
                        "transcript_ref": record.transcript_ref
                        if record is not None
                        else f"subagents/{agent_id}.jsonl",
                        "resumed": True,
                    },
                )
            result = await supervisor.join(agent_id)
            if result is None:
                return ToolResult(
                    ToolStatus.ERROR,
                    f"Resumed subagent {agent_id} did not produce a result.",
                    {"error_type": "agent_not_running", "agent_id": agent_id},
                )
            return ToolResult(
                ToolStatus.OK, result.summary, {**result.to_metadata(), "background": False, "resumed": True}
            )
        if run_background:
            if ctx.session is None:
                return ToolResult(
                    ToolStatus.ERROR, "background subagents require an active session.", {"error_type": "tool_error"}
                )
            supervisor = ctx.agent_supervisor or ctx.subagent_supervisor or AgentWorkerSupervisor(ctx.session)
            try:
                record = supervisor.start(
                    runner, task=args.prompt, focus=description, parent_run_id=ctx.run_id, depth=invocation.depth
                )
            except ValueError as exc:
                return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "subagent_limit", "retryable": False})
            if model_warning and ctx.session is not None:
                record = ctx.session.update_agent_record(record.agent_id, attention=model_warning) or record
            if bool(getattr(ctx.run_config, "teams_enabled", False)) and ctx.session is not None:
                team = ctx.session.current_team()
                if team is None:
                    team = ctx.session.enable_team(ctx.run_id or "main")
                if record.agent_id not in team.member_ids:
                    ctx.session.update_team_members(team, [*team.member_ids, record.agent_id])
                await ctx.emit_progress({"event": "team_state", **team.to_dict()})
            await ctx.emit_progress(
                {
                    "event": "agent_started",
                    "agent": profile.name,
                    "agent_name": profile.name,
                    "sub_run_id": invocation.agent_id,
                    "agent_id": invocation.agent_id,
                    "task_id": invocation.task_id,
                    "task": invocation.task,
                    "description": invocation.description,
                    "focus": invocation.description,
                    "tools": sorted(set(args.allowed_tools) if args.allowed_tools else profile.tools),
                    "background": True,
                    "status": record.status.value,
                    "parent_tool_call_id": ctx.tool_call_id,
                }
            )
            metadata = {
                "source": "agent",
                "agent": profile.name,
                "agent_name": profile.name,
                "sub_run_id": invocation.agent_id,
                "agent_id": invocation.agent_id,
                "status": "running",
                "agent_status": record.status.value,
                "background": True,
                "task_id": invocation.task_id,
                "result_ref": record.result_ref,
                "task_output_ref": record.task_output_ref or record.result_ref,
                "handoff_ref": record.result_ref,
                "transcript_ref": record.transcript_ref,
                "agent_errors": registry.errors,
                "model_warning": model_warning,
                "isolation": profile.isolation.value,
                "parent_tool_call_id": ctx.tool_call_id,
            }
            content = "\n".join(
                [
                    f"Background subagent {profile.name} started: {invocation.task}",
                    f"Subagent id: {invocation.agent_id}",
                    f"Result: {record.result_ref or '[pending]'}",
                    f"Transcript: {record.transcript_ref}",
                    "The parent session will receive a completion notification. Do not poll or duplicate this work; use SendMessage with wait=true only when this specific result is required before proceeding.",
                ]
            )
            return ToolResult(ToolStatus.OK, content, metadata)
        await ctx.emit_progress(
            {
                "event": "agent_started",
                "agent": profile.name,
                "agent_name": profile.name,
                "sub_run_id": invocation.agent_id,
                "agent_id": invocation.agent_id,
                "task_id": invocation.task_id,
                "task": invocation.task,
                "description": invocation.description,
                "focus": invocation.description,
                "tools": sorted(set(args.allowed_tools) if args.allowed_tools else profile.tools),
                "background": False,
                "status": "running",
                "parent_tool_call_id": ctx.tool_call_id,
            }
        )
        try:
            result = await runner.run(task=invocation.task, focus=invocation.description)
        finally:
            # Foreground children are not owned by supervisor._tasks, so
            # release their transcript lock explicitly in the normal runtime.
            # A caller-provided supervisor without a factory may retain the
            # runner for embedding/tests and can close it itself.
            if getattr(supervisor, "_runner_factory", None) is not None or ctx.session is None:
                runner.close_transcript()
        if model_warning and ctx.session is not None:
            ctx.session.update_agent_record(invocation.agent_id, attention=model_warning)
        metadata = result.to_metadata()
        metadata["isolation"] = profile.isolation.value
        metadata["agent_errors"] = registry.errors
        metadata["background"] = False
        if model_warning:
            metadata["model_warning"] = model_warning
        await ctx.emit_progress(
            {
                "event": {"error": "agent_failed", "blocked": "agent_blocked", "paused": "agent_paused"}.get(
                    result.status, "agent_finished"
                ),
                **metadata,
            }
        )
        return ToolResult(
            ToolStatus.OK,
            result.summary,
            metadata,
        )


def _is_read_only_research_task(task: str, focus: str = "") -> bool:
    text = f"{task} {focus}".lower()
    research_markers = (
        "tavily",
        "latest",
        "news",
        "research",
        "web",
        "docs",
        "competitor",
        "调研",
        "搜索",
        "最新",
        "动向",
        "新闻",
        "竞品",
        "资料",
        "文档",
    )
    write_markers = (
        "修改",
        "实现",
        "修复",
        "写入",
        "编辑",
        "改文件",
        "fix",
        "write",
        "edit",
        "implement",
        "modify",
        "refactor",
        "test",
    )
    return any(marker in text for marker in research_markers) and not any(marker in text for marker in write_markers)


def _is_external_research_task(task: str, focus: str = "") -> bool:
    text = f"{task} {focus}".lower()
    external_markers = (
        "tavily",
        "latest",
        "news",
        "web",
        "docs",
        "competitor",
        "research",
        "最新",
        "动向",
        "新闻",
        "竞品",
        "资料",
        "文档",
        "调研",
    )
    local_markers = ("codebase", "workspace", "repo", "file", "readme", "本地", "代码", "文件", "仓库")
    return any(marker in text for marker in external_markers) and not any(marker in text for marker in local_markers)
