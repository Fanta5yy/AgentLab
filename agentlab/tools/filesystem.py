"""Filesystem and shell tools."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from contextlib import suppress
from pathlib import Path
from typing import Literal
from fnmatch import fnmatch
from uuid import uuid4

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from agentlab.permissions import PermissionDecision, PermissionMode, resolve_workspace_path, shell_policy_report
from agentlab.shell_errors import shell_unavailable_message, shell_unavailable_metadata
from agentlab.shell_runner import ShellRunRequest, ShellRunner
from agentlab.tools.base import Tool, ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus

MAX_READ_BYTES = 80_000
MAX_OUTPUT_BYTES = 80_000


class WorkspaceTool(Tool):
    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()

    def effective_cwd(self, ctx: ToolExecutionContext | None = None) -> Path:
        sandbox = getattr(ctx, "sandbox", None) if ctx is not None else None
        if sandbox is not None:
            return sandbox.tool_cwd(self.cwd).resolve()
        return self.cwd

    def display_cwd(self, ctx: ToolExecutionContext | None = None) -> Path:
        return self.effective_cwd(ctx)

    def resolve(self, path: str | Path) -> Path:
        return resolve_workspace_path(self.cwd, path)

    def resolve_for_context(self, path: str | Path, ctx: ToolExecutionContext | None = None) -> Path:
        return resolve_workspace_path(self.effective_cwd(ctx), path)


class ReadFileArgs(BaseModel):
    path: str
    max_bytes: int = Field(default=MAX_READ_BYTES, ge=1, le=500_000)


class ReadFileTool(WorkspaceTool):
    name = "read_file"
    description = "Read a UTF-8 text file within the current workspace."
    args_model = ReadFileArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False)

    async def run(self, args: ReadFileArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        path = self.resolve_for_context(args.path, ctx)
        if not path.exists() or not path.is_file():
            return ToolResult(ToolStatus.ERROR, f"File not found: {args.path}", {"error_type": "tool_error"})
        data = path.read_bytes()[: args.max_bytes]
        text = data.decode("utf-8", errors="replace")
        truncated = path.stat().st_size > args.max_bytes
        suffix = "\n[truncated]" if truncated else ""
        return ToolResult(ToolStatus.OK, text + suffix, {"files_read": [str(path.relative_to(cwd))], "truncated": truncated})


class ReadToolResultArgs(BaseModel):
    path: str
    max_bytes: int = Field(default=MAX_READ_BYTES, ge=1, le=500_000)


class ReadToolResultTool(WorkspaceTool):
    name = "read_tool_result"
    description = "Read a spilled tool result from the current AgentLab session tool-results directory."
    args_model = ReadToolResultArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False)

    async def run(self, args: ReadToolResultArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = ctx.artifact_session or ctx.session
        if session is None:
            return ToolResult(ToolStatus.ERROR, "read_tool_result requires an active session.", {"error_type": "tool_error"})
        raw_path = args.path.strip()
        path = Path(raw_path)
        if path.is_absolute() or ".." in path.parts:
            return ToolResult(ToolStatus.ERROR, f"Invalid tool result path: {args.path}", {"error_type": "tool_error"})
        if len(path.parts) != 2 or path.parts[0] != "tool-results" or path.suffix != ".txt":
            return ToolResult(ToolStatus.ERROR, "Tool result path must look like tool-results/<id>.txt", {"error_type": "tool_error"})
        root = session.tool_results_dir.resolve()
        target = (session.session_dir / path).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            return ToolResult(ToolStatus.ERROR, f"Invalid tool result path: {args.path}", {"error_type": "tool_error"})
        if not target.exists() or not target.is_file():
            return ToolResult(ToolStatus.ERROR, f"Tool result not found: {args.path} (looked in current run tool-results: {root})", {"error_type": "tool_error"})
        data = target.read_bytes()[: args.max_bytes]
        text = data.decode("utf-8", errors="replace")
        truncated = target.stat().st_size > args.max_bytes
        suffix = "\n[truncated]" if truncated else ""
        return ToolResult(
            ToolStatus.OK,
            text + suffix,
            {"files_read": [raw_path], "tool_result_path": raw_path, "truncated": truncated},
        )


class ListDirArgs(BaseModel):
    path: str = "."
    max_entries: int = Field(default=200, ge=1, le=1000)


class ListDirTool(WorkspaceTool):
    name = "list_dir"
    description = "List files and directories under a workspace path."
    args_model = ListDirArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False)

    async def run(self, args: ListDirArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        path = self.resolve_for_context(args.path, ctx)
        if not path.exists() or not path.is_dir():
            return ToolResult(ToolStatus.ERROR, f"Directory not found: {args.path}", {"error_type": "tool_error"})
        rows = []
        for child in sorted(path.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))[: args.max_entries]:
            marker = "/" if child.is_dir() else ""
            rows.append(f"{child.relative_to(cwd)}{marker}")
        files = [str(child.relative_to(cwd)) for child in sorted(path.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))[: args.max_entries]]
        return ToolResult(ToolStatus.OK, "\n".join(rows) or "[empty]", {"files_read": files, "path": str(path)})


class SearchTextArgs(BaseModel):
    pattern: str = Field(min_length=1)
    path: str = "."
    max_results: int = Field(default=100, ge=1, le=500)


class SearchTextTool(WorkspaceTool):
    name = "search_text"
    description = "Search workspace text files with ripgrep."
    args_model = SearchTextArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False)

    async def run(self, args: SearchTextArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        path = self.resolve_for_context(args.path, ctx)
        if not path.exists():
            return ToolResult(ToolStatus.ERROR, f"Path not found: {args.path}", {"error_type": "tool_error"})
        process = await asyncio.create_subprocess_exec(
            "rg",
            "--line-number",
            "--color",
            "never",
            "--max-count",
            str(args.max_results),
            args.pattern,
            str(path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
        )
        stdout, stderr = await process.communicate()
        if process.returncode not in {0, 1}:
            return ToolResult(ToolStatus.ERROR, stderr.decode("utf-8", errors="replace"), {"error_type": "tool_error"})
        content = stdout.decode("utf-8", errors="replace") or "[no matches]"
        limit = min(MAX_OUTPUT_BYTES, ctx.output_limit)
        return ToolResult(ToolStatus.OK, content[:limit], {"files_read": [str(path.relative_to(cwd))], "returncode": process.returncode, "truncated": len(content) > limit})


class WriteFileArgs(BaseModel):
    path: str
    content: str


class WriteFileTool(WorkspaceTool):
    name = "write_file"
    description = "Create or overwrite a UTF-8 text file in the workspace."
    args_model = WriteFileArgs
    annotations = ToolAnnotations(read_only=False, side_effects=True, needs_checkpoint=True)

    def checkpoint_targets(self, args: WriteFileArgs) -> list[str]:
        return [args.path]

    async def run(self, args: WriteFileArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        path = self.resolve_for_context(args.path, ctx)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args.content, encoding="utf-8")
        return ToolResult(ToolStatus.OK, f"Wrote {len(args.content)} characters to {path.relative_to(cwd)}", {"files_modified": [str(path.relative_to(cwd))]})


class EditFileArgs(BaseModel):
    path: str
    old: str = Field(description="Exact text to replace.")
    new: str = Field(description="Replacement text.")
    replace_all: bool = False

    @field_validator("old")
    @classmethod
    def old_must_not_be_empty(cls, value: str) -> str:
        if value == "":
            raise ValueError("old cannot be empty")
        return value


class EditFileTool(WorkspaceTool):
    name = "edit_file"
    description = "Replace exact text in a UTF-8 workspace file."
    args_model = EditFileArgs
    annotations = ToolAnnotations(read_only=False, side_effects=True, needs_checkpoint=True)

    def checkpoint_targets(self, args: EditFileArgs) -> list[str]:
        return [args.path]

    async def run(self, args: EditFileArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        path = self.resolve_for_context(args.path, ctx)
        if not path.exists() or not path.is_file():
            return ToolResult(ToolStatus.ERROR, f"File not found: {args.path}", {"error_type": "tool_error"})
        text = path.read_text(encoding="utf-8", errors="replace")
        count = text.count(args.old)
        if count == 0:
            return ToolResult(ToolStatus.ERROR, "old text not found", {"error_type": "tool_error"})
        if count > 1 and not args.replace_all:
            return ToolResult(ToolStatus.ERROR, f"old text matched {count} times; set replace_all=true", {"error_type": "tool_error"})
        updated = text.replace(args.old, args.new, -1 if args.replace_all else 1)
        path.write_text(updated, encoding="utf-8")
        return ToolResult(ToolStatus.OK, f"Edited {path.relative_to(cwd)}; replacements={count if args.replace_all else 1}", {"files_modified": [str(path.relative_to(cwd))]})


class RunShellArgs(BaseModel):
    command: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    expected_effect: str = Field(min_length=1)
    timeout_seconds: int = Field(default=30, ge=1, le=120)


class RunShellTool(WorkspaceTool):
    name = "run_shell"
    description = "Run a shell command inside the workspace and return stdout/stderr."
    args_model = RunShellArgs
    annotations = ToolAnnotations(read_only=False, side_effects=True, needs_checkpoint=False)

    async def run(self, args: RunShellArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        mode = ctx.permission_mode or PermissionMode.ASK
        policy = shell_policy_report(command=args.command, mode=mode, cwd=self.cwd, run_config=ctx.run_config)
        if policy.permission_decision == PermissionDecision.DENY:
            return ToolResult(ToolStatus.DENIED, f"Permission denied for command: {args.command}", {"error_type": "permission_denied", **policy.metadata()})
        if not policy.sandbox_available:
            return ToolResult(
                ToolStatus.ERROR,
                shell_unavailable_message("Shell sandbox backend is unavailable."),
                shell_unavailable_metadata(policy.metadata()),
            )
        return await ShellRunner().run(
            ShellRunRequest(
                command=args.command,
                cwd=cwd,
                workspace=self.cwd,
                timeout_seconds=args.timeout_seconds,
                policy=policy,
                permission_mode=mode,
            ),
            ctx,
        )


class GlobFilesArgs(BaseModel):
    pattern: str = Field(min_length=1)
    path: str = "."
    max_results: int = Field(default=200, ge=1, le=1000)


class GlobFilesTool(WorkspaceTool):
    name = "glob_files"
    description = "Find workspace files by glob pattern."
    args_model = GlobFilesArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False)

    async def run(self, args: GlobFilesArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        path = self.resolve_for_context(args.path, ctx)
        if not path.exists() or not path.is_dir():
            return ToolResult(ToolStatus.ERROR, f"Directory not found: {args.path}", {"error_type": "tool_error"})
        rows: list[str] = []
        for child in sorted(path.rglob("*")):
            if not child.is_file():
                continue
            rel = str(child.relative_to(cwd))
            if fnmatch(child.name, args.pattern) or fnmatch(rel, args.pattern):
                rows.append(rel)
            if len(rows) >= args.max_results:
                break
        return ToolResult(ToolStatus.OK, "\n".join(rows) or "[no matches]", {"path": str(path), "files_read": rows})


class BatchReplaceArgs(BaseModel):
    path: str
    replacements: list[dict[str, str]]


class BatchReplaceTool(WorkspaceTool):
    name = "batch_replace"
    description = "Apply multiple exact text replacements to a workspace file."
    args_model = BatchReplaceArgs
    annotations = ToolAnnotations(read_only=False, side_effects=True, needs_checkpoint=True)

    def checkpoint_targets(self, args: BatchReplaceArgs) -> list[str]:
        return [args.path]

    async def run(self, args: BatchReplaceArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        path = self.resolve_for_context(args.path, ctx)
        if not path.exists() or not path.is_file():
            return ToolResult(ToolStatus.ERROR, f"File not found: {args.path}", {"error_type": "tool_error"})
        text = path.read_text(encoding="utf-8", errors="replace")
        updated = text
        applied = 0
        for item in args.replacements:
            old = item.get("old", "")
            new = item.get("new", "")
            replace_all = str(item.get("replace_all", "false")).lower() == "true"
            if not old:
                return ToolResult(ToolStatus.ERROR, "replacement old text cannot be empty", {"error_type": "tool_error"})
            count = updated.count(old)
            if count == 0:
                continue
            if count > 1 and not replace_all:
                return ToolResult(ToolStatus.ERROR, f"old text matched {count} times; set replace_all=true", {"error_type": "tool_error"})
            updated = updated.replace(old, new, -1 if replace_all else 1)
            applied += 1
        if updated == text:
            return ToolResult(ToolStatus.ERROR, "no replacements applied", {"error_type": "tool_error"})
        path.write_text(updated, encoding="utf-8")
        return ToolResult(ToolStatus.OK, f"Edited {path.relative_to(cwd)}; replacements={applied}", {"files_modified": [str(path.relative_to(cwd))]})


class SpawnSubagentArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    task: str = Field(min_length=1)
    agent: str = ""
    task_id: str = Field(default="", validation_alias="taskId")
    focus: str = ""
    allowed_tools: list[str] = Field(default_factory=list)
    max_turns: int = Field(default=0, ge=0, le=12)
    max_tool_steps: int = Field(default=0, ge=0, le=40)
    background: bool = False


class SpawnParallelSubagentsArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    task_ids: list[str] = Field(default_factory=list, validation_alias=AliasChoices("task_ids", "taskIds"))
    mode: Literal["research"] = "research"
    agent: str = "explore"
    max_agents: int = Field(default=3, ge=1, le=12, validation_alias=AliasChoices("max_agents", "maxAgents"))
    focus: str = ""
    max_turns: int = Field(default=0, ge=0, le=12, validation_alias=AliasChoices("max_turns", "maxTurns"))
    max_tool_steps: int = Field(default=0, ge=0, le=40, validation_alias=AliasChoices("max_tool_steps", "maxToolSteps"))


class SpawnSubagentTool(WorkspaceTool):
    name = "spawn_subagent"
    description = "Spawn an isolated AgentLab subagent. Use agent=explore for Tavily/latest/news/research/调研/搜索 tasks; use general-purpose only for coding or workspace-changing tasks."
    args_model = SpawnSubagentArgs
    annotations = ToolAnnotations(read_only=True, side_effects=False)

    async def run(self, args: SpawnSubagentArgs, ctx: ToolExecutionContext) -> ToolResult:
        from agentlab.core.models import SubagentRunMode
        from agentlab.core.subagent import HANDOFF_FILE, SubagentRunner, SubagentSupervisor, choose_subagent_profile, effective_subagent_permission, load_subagent_registry
        from agentlab.permissions import PermissionMode

        parent_mode = ctx.permission_mode or PermissionMode.ASK
        registry = load_subagent_registry(self.cwd)
        if _is_read_only_research_task(args.task, args.focus) and (args.agent or "").strip() == "general-purpose":
            return ToolResult(
                ToolStatus.ERROR,
                "Research/Tavily/latest-news tasks should use agent=explore, not agent=general-purpose.",
                {"error_type": "validation_error", "recommended_agent": "explore"},
            )
        try:
            profile = choose_subagent_profile(
                requested=args.agent,
                task=args.task,
                focus=args.focus,
                permission_mode=parent_mode,
                registry=registry,
            )
        except ValueError as exc:
            return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "tool_error", "agent_errors": registry.errors})
        effective_mode = effective_subagent_permission(parent_mode, profile.permission_mode)
        sub_run_id = f"subrun-{uuid4().hex[:10]}"
        runner = SubagentRunner(
            self.cwd,
            profile=profile,
            provider=ctx.provider,
            model=ctx.model,
            parent_session=ctx.session,
            run_config=ctx.run_config,
            allowed_tools=set(args.allowed_tools) if args.allowed_tools else None,
            permission_mode=effective_mode,
            apply_permission_mode=parent_mode,
            approve=ctx.approve,
            request_user_input=ctx.request_user_input,
            review_plan=ctx.review_plan,
            mcp_manager=ctx.mcp_manager,
            mcp_lock=ctx.mcp_lock,
            allow_plan_safe_mcp=not bool(args.allowed_tools) and effective_mode == PermissionMode.PLAN,
            max_turns=args.max_turns or None,
            max_tool_steps=args.max_tool_steps or None,
            sub_run_id=sub_run_id,
            task_id=args.task_id,
            parent_run_id=ctx.run_id,
            run_mode=SubagentRunMode.BACKGROUND if args.background else SubagentRunMode.FOREGROUND,
            record_lifecycle_events=False,
            parent_sandbox=ctx.sandbox,
            emit_progress=ctx.emit_progress,
        )
        if args.background:
            if ctx.session is None:
                return ToolResult(ToolStatus.ERROR, "background subagents require an active session.", {"error_type": "tool_error"})
            supervisor = ctx.subagent_supervisor or SubagentSupervisor(ctx.session)
            record = supervisor.start(runner, task=args.task, focus=args.focus, parent_run_id=ctx.run_id)
            await ctx.emit_progress(
                {
                    "event": "subagent_started",
                    "agent": profile.name,
                    "sub_run_id": sub_run_id,
                    "task_id": args.task_id,
                    "task": args.task,
                    "focus": args.focus,
                    "tools": sorted(set(args.allowed_tools) if args.allowed_tools else profile.tools),
                    "background": True,
                    "status": record.status.value,
                }
            )
            metadata = {
                "source": "subagent",
                "agent": profile.name,
                "sub_run_id": sub_run_id,
                "status": "running",
                "subagent_status": record.status.value,
                "background": True,
                "task_id": args.task_id,
                "handoff_ref": record.handoff_ref,
                "transcript_ref": record.transcript_ref,
                "agent_errors": registry.errors,
            }
            content = "\n".join(
                [
                    f"Background subagent {profile.name} started: {args.task}",
                    f"Sub run: {sub_run_id}",
                    f"Handoff: {record.handoff_ref or f'subagents/{sub_run_id}/{HANDOFF_FILE}'}",
                    f"Transcript: {record.transcript_ref}",
                ]
            )
            return ToolResult(ToolStatus.OK, content, metadata)
        await ctx.emit_progress(
            {
                "event": "subagent_started",
                "agent": profile.name,
                "sub_run_id": sub_run_id,
                "task_id": args.task_id,
                "task": args.task,
                "focus": args.focus,
                "tools": sorted(set(args.allowed_tools) if args.allowed_tools else profile.tools),
                "background": False,
                "status": "running",
            }
        )
        result = await runner.run(task=args.task, focus=args.focus)
        metadata = result.to_metadata()
        metadata["agent_errors"] = registry.errors
        metadata["background"] = False
        await ctx.emit_progress({"event": "subagent_failed" if result.status == "error" else "subagent_finished", **metadata})
        return ToolResult(
            ToolStatus.OK,
            result.summary,
            metadata,
        )


class SpawnParallelSubagentsTool(WorkspaceTool):
    name = "spawn_parallel_subagents"
    description = "Deprecated compatibility: explicit synchronous parallel research subagents. Prefer multiple spawn_subagent(background=true) calls."
    args_model = SpawnParallelSubagentsArgs
    annotations = ToolAnnotations(read_only=True, side_effects=False)

    async def run(self, args: SpawnParallelSubagentsArgs, ctx: ToolExecutionContext) -> ToolResult:
        from agentlab.core.models import AgentRunConfig, TaskStatus
        from agentlab.core.subagent import SubagentRunner, effective_subagent_permission, load_subagent_registry
        from agentlab.permissions import PermissionMode

        session = ctx.session
        if session is None:
            return ToolResult(ToolStatus.ERROR, "spawn_parallel_subagents requires an active session.", {"error_type": "tool_error"})
        run_config = ctx.run_config or AgentRunConfig()
        parent_mode = ctx.permission_mode or PermissionMode.ASK
        registry = load_subagent_registry(self.cwd)
        profile = registry.get(args.agent or "explore")
        if profile is None:
            return ToolResult(ToolStatus.ERROR, f"Unknown subagent: {args.agent}", {"error_type": "tool_error", "agent_errors": registry.errors})
        if profile.permission_mode != PermissionMode.PLAN:
            return ToolResult(
                ToolStatus.ERROR,
                "spawn_parallel_subagents research mode requires agent=explore or another plan/read-only research agent.",
                {"error_type": "validation_error", "agent": profile.name},
            )
        allowed_tools = {"read_file", "read_tool_result", "list_dir", "search_text", "glob_files", "task_list", "task_get", "mcp_list_servers", "mcp_list_tools", "mcp_call_tool"}
        allowed_direct_mcp = self._parallel_research_mcp_tools(ctx.mcp_manager)
        if not set(profile.tools).issubset({"read_file", "read_tool_result", "list_dir", "search_text", "glob_files", "task_list", "task_get", "task_update", "task_replan", "task_next"}):
            return ToolResult(
                ToolStatus.ERROR,
                "spawn_parallel_subagents research mode requires agent=explore or another plan/read-only research agent.",
                {"error_type": "validation_error", "agent": profile.name},
            )
        limit = max(1, min(args.max_agents, run_config.max_parallel_subagents))
        selected, skipped = self._select_ready_tasks(args.task_ids, session.latest_tasks(), limit)
        dispatch_id = f"pdispatch-{uuid4().hex[:8]}"
        await ctx.emit_progress(
            {
                "event": "parallel_subagents_started",
                "dispatch_id": dispatch_id,
                "mode": args.mode,
                "agent": profile.name,
                "task_ids": [task.id for task in selected],
                "skipped": skipped,
            }
        )
        if not selected:
            metadata = {
                "event": "parallel_subagents_finished",
                "dispatch_id": dispatch_id,
                "mode": args.mode,
                "agent": profile.name,
                "results": [],
                "skipped": skipped,
                "no_ready_tasks": True,
                "agent_errors": registry.errors,
            }
            await ctx.emit_progress(metadata)
            return ToolResult(ToolStatus.OK, "No ready tasks available for parallel research subagents.", metadata)

        semaphore = asyncio.Semaphore(limit)
        mcp_lock = asyncio.Lock()
        effective_mode = effective_subagent_permission(parent_mode, profile.permission_mode)

        async def run_one(task) -> dict:
            async with semaphore:
                sub_run_id = f"subrun-{uuid4().hex[:10]}"

                async def emit_subagent_progress(payload: dict) -> None:
                    await ctx.emit_progress({"dispatch_id": dispatch_id, **payload})

                await ctx.emit_progress(
                    {
                        "event": "subagent_started",
                        "agent": profile.name,
                        "sub_run_id": sub_run_id,
                        "task_id": task.id,
                        "dispatch_id": dispatch_id,
                        "task": task.subject,
                        "focus": args.focus,
                        "tools": sorted(allowed_tools | allowed_direct_mcp),
                    }
                )
                try:
                    runner = SubagentRunner(
                        self.cwd,
                        profile=profile,
                        provider=ctx.provider,
                        model=ctx.model,
                        parent_session=session,
                        run_config=run_config,
                        allowed_tools=allowed_tools | allowed_direct_mcp,
                        permission_mode=effective_mode,
                        apply_permission_mode=parent_mode,
                        approve=ctx.approve,
                        request_user_input=ctx.request_user_input,
                        review_plan=ctx.review_plan,
                        mcp_manager=ctx.mcp_manager,
                        mcp_lock=mcp_lock,
                        allow_plan_safe_mcp=True,
                        max_turns=args.max_turns or None,
                        max_tool_steps=args.max_tool_steps or None,
                        sub_run_id=sub_run_id,
                        task_id=task.id,
                        task_owner=f"parallel:{profile.name}:{dispatch_id}:{sub_run_id}",
                        record_lifecycle_events=False,
                        parent_sandbox=ctx.sandbox,
                        emit_progress=emit_subagent_progress,
                    )
                    result = await runner.run(task=self._task_text(task), focus=args.focus)
                except Exception as exc:
                    result = self._failed_subagent_result(profile.name, sub_run_id, str(exc) or exc.__class__.__name__)
                metadata = result.to_metadata()
                metadata.update({"task_id": task.id, "dispatch_id": dispatch_id})
                await ctx.emit_progress({"event": "subagent_failed" if result.status == "error" else "subagent_finished", **metadata})
                return {
                    "task_id": task.id,
                    "sub_run_id": result.sub_run_id,
                    "status": result.status,
                    "summary": result.summary,
                    "handoff_ref": metadata.get("handoff_ref", ""),
                    "transcript_ref": metadata.get("transcript_ref", ""),
                    "handoff": metadata.get("handoff", {}),
                    "files_read": result.files_read,
                    "risks": result.risks,
                    "open_questions": result.open_questions,
                }

        results = await asyncio.gather(*(run_one(task) for task in selected))
        metadata = {
            "event": "parallel_subagents_finished",
            "dispatch_id": dispatch_id,
            "mode": args.mode,
            "agent": profile.name,
            "results": results,
            "skipped": skipped,
            "tasks": [task.to_dict() for task in session.latest_tasks() if task.id in {item["task_id"] for item in results}],
            "no_ready_tasks": False,
            "agent_errors": registry.errors,
        }
        await ctx.emit_progress(metadata)
        content = json.dumps({"dispatch_id": dispatch_id, "results": results, "skipped": skipped}, ensure_ascii=False)
        return ToolResult(ToolStatus.OK, content, metadata)

    def _select_ready_tasks(self, task_ids: list[str], tasks: list, limit: int) -> tuple[list, list[dict[str, str]]]:
        from agentlab.core.models import TaskStatus

        by_id = {task.id: task for task in tasks}
        selected = []
        skipped: list[dict[str, str]] = []
        if task_ids:
            for task_id in task_ids:
                task = by_id.get(task_id)
                if task is None:
                    skipped.append({"task_id": task_id, "reason": "not_found"})
                    continue
                can_take_over = task.status == TaskStatus.IN_PROGRESS and str(task.owner or "") == "main"
                if task.status != TaskStatus.READY and not can_take_over:
                    skipped.append({"task_id": task_id, "reason": f"status:{task.status.value}"})
                    continue
                if len(selected) >= limit:
                    skipped.append({"task_id": task_id, "reason": "max_agents_limit"})
                    continue
                selected.append(task)
            return selected, skipped
        ready = []
        for task in tasks:
            if task.status == TaskStatus.READY:
                ready.append(task)
                continue
            skipped.append({"task_id": task.id, "reason": f"status:{task.status.value}"})
        selected = ready[:limit]
        skipped.extend({"task_id": task.id, "reason": "max_agents_limit"} for task in ready[limit:])
        return selected, skipped

    def _task_text(self, task) -> str:
        parts = [task.subject]
        if task.description:
            parts.append(task.description)
        if task.acceptance_criteria:
            parts.append("Acceptance criteria: " + "; ".join(task.acceptance_criteria))
        return "\n".join(parts)

    def _parallel_research_mcp_tools(self, manager) -> set[str]:
        if manager is None:
            return set()
        return {
            tool.direct_name
            for tool in manager.cached_tools()
            if tool.plan_safe
            and not tool.destructive
            and tool.server == "tavily"
            and tool.name in {"tavily_search", "tavily_extract"}
        }

    def _failed_subagent_result(self, agent: str, sub_run_id: str, reason: str):
        from agentlab.core.subagent import SubagentResult

        message = reason or "unknown error"
        return SubagentResult(
            summary=f"Subagent {agent} failed before completion: {message}",
            agent=agent,
            sub_run_id=sub_run_id,
            model_calls=0,
            tool_steps=0,
            risks=[message],
            status="error",
        )


def _terminate_process(process: asyncio.subprocess.Process) -> None:
    with suppress(ProcessLookupError):
        if hasattr(os, "killpg") and process.pid is not None:
            os.killpg(process.pid, signal.SIGTERM)
            return
    with suppress(ProcessLookupError):
        process.kill()


def _is_read_only_research_task(task: str, focus: str = "") -> bool:
    text = f"{task} {focus}".lower()
    research_markers = ("tavily", "latest", "news", "research", "调研", "搜索", "最新", "动向", "新闻")
    write_markers = ("修改", "实现", "修复", "写入", "编辑", "改文件", "fix", "write", "edit", "implement", "modify", "refactor", "test")
    return any(marker in text for marker in research_markers) and not any(marker in text for marker in write_markers)
