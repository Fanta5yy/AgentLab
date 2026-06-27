"""Filesystem and shell tools."""

from __future__ import annotations

import asyncio
import os
import signal
from contextlib import suppress
from pathlib import Path
from fnmatch import fnmatch
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentlab.permissions import resolve_workspace_path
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
    timeout_seconds: int = Field(default=30, ge=1, le=120)


class RunShellTool(WorkspaceTool):
    name = "run_shell"
    description = "Run a shell command inside the workspace and return stdout/stderr."
    args_model = RunShellArgs
    annotations = ToolAnnotations(read_only=False, side_effects=True, needs_checkpoint=False)

    async def run(self, args: RunShellArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        process = await asyncio.create_subprocess_shell(
            args.command,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            preexec_fn=os.setsid if hasattr(os, "setsid") else None,
        )
        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []

        async def read_stream(stream: asyncio.StreamReader | None, channel: str, bucket: list[str]) -> None:
            if stream is None:
                return
            while True:
                chunk = await stream.readline()
                if not chunk:
                    return
                text = chunk.decode("utf-8", errors="replace")
                bucket.append(text)
                await ctx.emit_progress({"channel": channel, "chunk": text})

        try:
            stdout_task = asyncio.create_task(read_stream(process.stdout, "stdout", stdout_chunks))
            stderr_task = asyncio.create_task(read_stream(process.stderr, "stderr", stderr_chunks))
            await asyncio.wait_for(process.wait(), timeout=args.timeout_seconds)
            await asyncio.gather(stdout_task, stderr_task)
        except asyncio.TimeoutError:
            _terminate_process(process)
            await process.wait()
            return ToolResult(
                ToolStatus.ERROR,
                f"Command timed out after {args.timeout_seconds}s",
                {"timed_out": True, "stdout": "".join(stdout_chunks), "stderr": "".join(stderr_chunks), "error_type": "timeout"},
            )
        except asyncio.CancelledError:
            _terminate_process(process)
            await process.wait()
            return ToolResult(
                ToolStatus.CANCELLED,
                f"Command cancelled: {args.command}",
                {"stdout": "".join(stdout_chunks), "stderr": "".join(stderr_chunks), "error_type": "cancelled"},
            )
        if ctx.is_cancelled():
            _terminate_process(process)
            await process.wait()
            return ToolResult(
                ToolStatus.CANCELLED,
                f"Command cancelled: {args.command}",
                {"stdout": "".join(stdout_chunks), "stderr": "".join(stderr_chunks), "error_type": "cancelled"},
            )
        out = "".join(stdout_chunks)
        err = "".join(stderr_chunks)
        content = f"$ {args.command}\nexit={process.returncode}\n\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        limit = min(MAX_OUTPUT_BYTES, ctx.output_limit)
        return ToolResult(
            ToolStatus.OK if process.returncode == 0 else ToolStatus.ERROR,
            content[:limit],
            {
                "returncode": process.returncode,
                "stdout": out[:limit],
                "stderr": err[:limit],
                "truncated": len(content) > limit,
                "error_type": None if process.returncode == 0 else "tool_error",
            },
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


class DispatchSubagentArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    task: str = Field(min_length=1)
    agent: str = ""
    task_id: str = Field(default="", validation_alias="taskId")
    focus: str = ""
    allowed_tools: list[str] = Field(default_factory=list)
    max_turns: int = Field(default=0, ge=0, le=12)
    max_tool_steps: int = Field(default=0, ge=0, le=40)


class DispatchSubagentTool(WorkspaceTool):
    name = "dispatch_subagent"
    description = "Dispatch an isolated AgentLab subagent such as explore, plan, general-purpose, or a project custom agent."
    args_model = DispatchSubagentArgs
    annotations = ToolAnnotations(read_only=True, side_effects=False)

    async def run(self, args: DispatchSubagentArgs, ctx: ToolExecutionContext) -> ToolResult:
        from agentlab.core.subagent import SubagentRunner, choose_subagent_profile, effective_subagent_permission, load_subagent_registry
        from agentlab.permissions import PermissionMode

        parent_mode = ctx.permission_mode or PermissionMode.DEFAULT
        registry = load_subagent_registry(self.cwd)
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
        await ctx.emit_progress(
            {
                "event": "subagent_started",
                "agent": profile.name,
                "sub_run_id": sub_run_id,
                "task": args.task,
                "focus": args.focus,
                "tools": sorted(set(args.allowed_tools) if args.allowed_tools else profile.tools),
            }
        )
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
            max_turns=args.max_turns or None,
            max_tool_steps=args.max_tool_steps or None,
            sub_run_id=sub_run_id,
            task_id=args.task_id,
            record_lifecycle_events=False,
            parent_sandbox=ctx.sandbox,
        )
        result = await runner.run(task=args.task, focus=args.focus)
        metadata = result.to_metadata()
        metadata["agent_errors"] = registry.errors
        await ctx.emit_progress({"event": "subagent_failed" if result.status == "error" else "subagent_finished", **metadata})
        return ToolResult(
            ToolStatus.OK,
            result.summary,
            metadata,
        )


def _terminate_process(process: asyncio.subprocess.Process) -> None:
    with suppress(ProcessLookupError):
        if hasattr(os, "killpg") and process.pid is not None:
            os.killpg(process.pid, signal.SIGTERM)
            return
    with suppress(ProcessLookupError):
        process.kill()
