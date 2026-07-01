"""Filesystem and shell tools."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from contextlib import suppress
from pathlib import Path
from fnmatch import fnmatch
from uuid import uuid4

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from agentlab.permissions import PermissionDecision, PermissionMode, ToolCapability, resolve_workspace_path, shell_policy_report
from agentlab.shell_errors import shell_unavailable_message, shell_unavailable_metadata
from agentlab.shell_runner import ShellRunRequest, ShellRunner
from agentlab.tools.base import Tool, ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus

SMALL_FILE_READ_BYTES = 50 * 1024
MAX_READ_BYTES = 80_000
MAX_READ_LINES = 2000
MAX_LINE_CHARS = 2000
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

    def resolve_read_path(self, path: str | Path, ctx: ToolExecutionContext | None = None) -> tuple[Path | None, ToolResult | None]:
        try:
            return self.resolve_for_context(path, ctx), None
        except ValueError as exc:
            return None, ToolResult(
                ToolStatus.ERROR,
                str(exc),
                {
                    "error_type": "path_escape",
                    "model_content": f"{exc}. Use a workspace-relative path. Session artifacts are not workspace files; use read_artifact only with an exact artifact_ref/result_ref/transcript_ref returned by a tool.",
                },
            )


class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="ignore")

    path: str
    offset_line: int = Field(default=1, ge=1)
    limit_lines: int = Field(default=MAX_READ_LINES, ge=1, le=MAX_READ_LINES)
    max_line_chars: int = Field(default=MAX_LINE_CHARS, ge=80, le=20_000)
    max_bytes: int | None = Field(default=None, ge=1, le=500_000)


class ReadFileTool(WorkspaceTool):
    name = "read_file"
    description = "Read a UTF-8 text file within the current workspace."
    args_model = ReadFileArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), path_arg="path")

    async def run(self, args: ReadFileArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        path, error = self.resolve_read_path(args.path, ctx)
        if error is not None:
            return error
        assert path is not None
        if not path.exists() or not path.is_file():
            return ToolResult(ToolStatus.ERROR, f"File not found: {args.path}", {"error_type": "tool_error"})
        binary_error = _binary_file_error(path, args.path)
        if binary_error is not None:
            return binary_error
        rel = str(path.relative_to(cwd))
        if args.max_bytes is not None:
            data = path.read_bytes()[: args.max_bytes]
            text = data.decode("utf-8", errors="replace")
            truncated = path.stat().st_size > args.max_bytes
            suffix = "\n[truncated]" if truncated else ""
            return ToolResult(
                ToolStatus.OK,
                text + suffix,
                {"files_read": [rel], "truncated": truncated, "legacy_max_bytes": True, "max_bytes": args.max_bytes},
            )
        size = path.stat().st_size
        default_page = args.offset_line == 1 and args.limit_lines == MAX_READ_LINES and args.max_line_chars == MAX_LINE_CHARS
        if size <= SMALL_FILE_READ_BYTES and default_page:
            text = path.read_text(encoding="utf-8", errors="replace")
            total_lines = text.count("\n") + (1 if text else 0)
            return ToolResult(
                ToolStatus.OK,
                text,
                {
                    "files_read": [rel],
                    "truncated": False,
                    "offset_line": 1,
                    "limit_lines": args.limit_lines,
                    "next_offset_line": None,
                    "total_lines": total_lines,
                },
            )
        text, metadata = _read_file_page(path, offset_line=args.offset_line, limit_lines=args.limit_lines, max_line_chars=args.max_line_chars)
        metadata.update({"files_read": [rel], "path": rel})
        return ToolResult(ToolStatus.OK, text, metadata)


def _binary_file_error(path: Path, display_path: str) -> ToolResult | None:
    probe = path.read_bytes()[:4096]
    if b"\x00" in probe:
        return ToolResult(
            ToolStatus.ERROR,
            f"Cannot read binary file as text: {display_path}",
            {"error_type": "binary_file", "retryable": False},
        )
    try:
        probe.decode("utf-8")
    except UnicodeDecodeError:
        return ToolResult(
            ToolStatus.ERROR,
            f"Cannot read non-UTF-8 or binary file as text: {display_path}",
            {"error_type": "binary_file", "retryable": False},
        )
    return None


def _read_file_page(path: Path, *, offset_line: int, limit_lines: int, max_line_chars: int) -> tuple[str, dict]:
    selected: list[str] = []
    total_lines = 0
    line_truncated = False
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for total_lines, raw_line in enumerate(handle, start=1):
            if total_lines < offset_line:
                continue
            if len(selected) >= limit_lines:
                continue
            line = raw_line.rstrip("\n\r")
            if len(line) > max_line_chars:
                line = line[:max_line_chars] + " [line truncated]"
                line_truncated = True
            selected.append(line)
    next_offset_line = offset_line + len(selected) if offset_line + len(selected) <= total_lines else None
    truncated = next_offset_line is not None or line_truncated
    suffix = f"\n[truncated: next_offset_line={next_offset_line}]" if next_offset_line is not None else ""
    return "\n".join(selected) + suffix, {
        "truncated": truncated,
        "line_truncated": line_truncated,
        "offset_line": offset_line,
        "limit_lines": limit_lines,
        "max_line_chars": max_line_chars,
        "next_offset_line": next_offset_line,
        "total_lines": total_lines,
    }


class ReadToolResultArgs(BaseModel):
    path: str
    max_bytes: int = Field(default=MAX_READ_BYTES, ge=1, le=500_000)


class ReadArtifactArgs(BaseModel):
    path: str = ""
    ref: str = ""
    max_bytes: int = Field(default=MAX_READ_BYTES, ge=1, le=500_000)


class ReadToolResultTool(WorkspaceTool):
    name = "read_tool_result"
    description = "Read a spilled tool result from the current AgentLab session tool-results directory."
    args_model = ReadToolResultArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), path_arg="path")

    async def run(self, args: ReadToolResultArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = ctx.artifact_session or ctx.session
        if session is None:
            return ToolResult(ToolStatus.ERROR, "read_tool_result requires an active session.", {"error_type": "tool_error"})
        raw_path = args.path.strip()
        path = Path(raw_path)
        if path.is_absolute() or ".." in path.parts:
            return ToolResult(ToolStatus.ERROR, f"Invalid tool result path: {args.path}", {"error_type": "tool_error"})
        if len(path.parts) == 2 and path.parts[0] == "tool-results" and not path.suffix:
            path = path.with_suffix(".txt")
            raw_path = path.as_posix()
        if len(path.parts) != 2 or path.parts[0] != "tool-results" or path.suffix != ".txt":
            return ToolResult(
                ToolStatus.ERROR,
                "Tool result path must look like tool-results/<id>.txt",
                {
                    "error_type": "tool_error",
                    "model_content": _tool_result_path_help(session, "Tool result path must look like tool-results/<id>.txt"),
                },
            )
        root = session.tool_results_dir.resolve()
        target = (session.session_dir / path).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            return ToolResult(ToolStatus.ERROR, f"Invalid tool result path: {args.path}", {"error_type": "tool_error"})
        if not target.exists() or not target.is_file():
            return ToolResult(
                ToolStatus.ERROR,
                f"Tool result not found: {raw_path} (looked in current run tool-results: {root})",
                {
                    "error_type": "tool_error",
                    "model_content": _tool_result_path_help(session, f"Tool result not found: {raw_path}"),
                },
            )
        data = target.read_bytes()[: args.max_bytes]
        text = data.decode("utf-8", errors="replace")
        truncated = target.stat().st_size > args.max_bytes
        suffix = "\n[truncated]" if truncated else ""
        return ToolResult(
            ToolStatus.OK,
            text + suffix,
            {"files_read": [raw_path], "tool_result_path": raw_path, "truncated": truncated},
        )


class ReadArtifactTool(WorkspaceTool):
    name = "read_artifact"
    description = "Read a session artifact returned by a tool settlement, such as tool-results/<id>.txt or agents/<agent_id>/result.json."
    args_model = ReadArtifactArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), permission_subject="read_artifact", plan_safe=True)

    async def run(self, args: ReadArtifactArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = ctx.artifact_session or ctx.session
        if session is None:
            return ToolResult(ToolStatus.ERROR, "read_artifact requires an active session.", {"error_type": "tool_error", "retryable": False})
        raw_path = (args.ref or args.path).strip()
        if not raw_path:
            return ToolResult(ToolStatus.ERROR, "read_artifact requires path or ref.", {"error_type": "validation_error", "retryable": False})
        path = Path(raw_path)
        if path.is_absolute() or ".." in path.parts:
            return ToolResult(ToolStatus.ERROR, f"Invalid artifact path: {raw_path}", {"error_type": "artifact_path_invalid", "retryable": False})
        normalized = _normalize_artifact_path(path)
        if normalized is None:
            return ToolResult(
                ToolStatus.ERROR,
                "Artifact path must be tool-results/<id>.txt, agents/<agent_id>/result.json, or agents/<agent_id>/transcript.jsonl",
                {
                    "error_type": "artifact_path_invalid",
                    "model_content": _artifact_path_help(session, "Artifact path is not in the allowed session artifact set."),
                    "retryable": False,
                },
            )
        target = (session.session_dir / normalized).resolve()
        try:
            target.relative_to(session.session_dir.resolve())
        except ValueError:
            return ToolResult(ToolStatus.ERROR, f"Invalid artifact path: {raw_path}", {"error_type": "artifact_path_invalid", "retryable": False})
        if not target.exists() or not target.is_file():
            return ToolResult(
                ToolStatus.ERROR,
                f"Artifact not found: {normalized.as_posix()}",
                {
                    "error_type": "artifact_not_found",
                    "model_content": _artifact_path_help(session, f"Artifact not found: {normalized.as_posix()}"),
                    "retryable": False,
                },
            )
        data = target.read_bytes()[: args.max_bytes]
        text = data.decode("utf-8", errors="replace")
        truncated = target.stat().st_size > args.max_bytes
        suffix = "\n[truncated]" if truncated else ""
        artifact_ref = normalized.as_posix()
        return ToolResult(
            ToolStatus.OK,
            text + suffix,
            {
                "files_read": [artifact_ref],
                "artifact_ref": artifact_ref,
                "tool_result_path": artifact_ref if artifact_ref.startswith("tool-results/") else "",
                "truncated": truncated,
                "retryable": False,
            },
        )


def _tool_result_path_help(session: object, message: str) -> str:
    root = getattr(session, "tool_results_dir", None)
    paths: list[str] = []
    if isinstance(root, Path) and root.exists():
        paths = [f"tool-results/{item.name}" for item in sorted(root.glob("*.txt"))[:10] if item.is_file()]
    lines = [message, "Use read_tool_result with an exact path from the current run's tool-results directory."]
    if paths:
        lines.append("Available tool result paths:")
        lines.extend(f"- {path}" for path in paths)
    else:
        lines.append("No current-run tool result files are available.")
    return "\n".join(lines)


def _normalize_artifact_path(path: Path) -> Path | None:
    if len(path.parts) == 2 and path.parts[0] == "tool-results" and not path.suffix:
        path = path.with_suffix(".txt")
    if len(path.parts) == 2 and path.parts[0] == "tool-results" and path.suffix == ".txt":
        return path
    if len(path.parts) == 3 and path.parts[0] == "agents" and path.parts[2] in {"result.json", "transcript.jsonl"}:
        agent_id = path.parts[1]
        if agent_id and "/" not in agent_id and "\\" not in agent_id:
            return path
    return None


def _artifact_path_help(session: object, message: str) -> str:
    session_dir = getattr(session, "session_dir", None)
    lines = [message, "Use read_artifact with an exact path returned as artifact_ref/result_ref/transcript_ref by a tool."]
    if not isinstance(session_dir, Path) or not session_dir.exists():
        return "\n".join(lines)
    paths: list[str] = []
    tool_root = session_dir / "tool-results"
    if tool_root.exists():
        paths.extend(f"tool-results/{item.name}" for item in sorted(tool_root.glob("*.txt"))[:10] if item.is_file())
    agents_root = session_dir / "agents"
    if agents_root.exists():
        for agent_dir in sorted(item for item in agents_root.iterdir() if item.is_dir())[:10]:
            for name in ("result.json", "transcript.jsonl"):
                if (agent_dir / name).is_file():
                    paths.append(f"agents/{agent_dir.name}/{name}")
    if paths:
        lines.append("Available artifact paths:")
        lines.extend(f"- {path}" for path in paths[:20])
    else:
        lines.append("No current-session artifact files are available.")
    return "\n".join(lines)


class ListDirArgs(BaseModel):
    path: str = "."
    max_entries: int = Field(default=200, ge=1, le=1000)


class ListDirTool(WorkspaceTool):
    name = "list_dir"
    description = "List files and directories under a workspace path."
    args_model = ListDirArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), path_arg="path")

    async def run(self, args: ListDirArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        path, error = self.resolve_read_path(args.path, ctx)
        if error is not None:
            return error
        assert path is not None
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
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), path_arg="path")

    async def run(self, args: SearchTextArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        path, error = self.resolve_read_path(args.path, ctx)
        if error is not None:
            return error
        assert path is not None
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
    annotations = ToolAnnotations(read_only=False, side_effects=True, needs_checkpoint=True, capabilities=(ToolCapability.WRITE_WORKSPACE,), path_arg="path")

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
    annotations = ToolAnnotations(read_only=False, side_effects=True, needs_checkpoint=True, capabilities=(ToolCapability.WRITE_WORKSPACE,), path_arg="path")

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
    timeout_seconds: int = Field(default=120, ge=1, le=600)


class RunShellTool(WorkspaceTool):
    name = "run_shell"
    description = "Run a shell command inside the workspace and return stdout/stderr."
    args_model = RunShellArgs
    annotations = ToolAnnotations(read_only=False, side_effects=True, needs_checkpoint=False, capabilities=(ToolCapability.RUN_SHELL,))

    async def run(self, args: RunShellArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        mode = PermissionMode.normalize(ctx.permission_mode)
        policy = shell_policy_report(command=args.command, mode=mode, cwd=self.cwd, run_config=ctx.run_config)
        if policy.permission_decision == PermissionDecision.DENY:
            return ToolResult(ToolStatus.DENIED, f"Permission denied for command: {args.command}", {"error_type": "permission_denied", **policy.metadata()})
        if not policy.sandbox_available and (policy.workspace_write or policy.network):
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
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), path_arg="path")

    async def run(self, args: GlobFilesArgs, ctx: ToolExecutionContext) -> ToolResult:
        cwd = self.effective_cwd(ctx)
        path, error = self.resolve_read_path(args.path, ctx)
        if error is not None:
            return error
        assert path is not None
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
    annotations = ToolAnnotations(read_only=False, side_effects=True, needs_checkpoint=True, capabilities=(ToolCapability.WRITE_WORKSPACE,), path_arg="path")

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


class AgentToolArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    task: str = Field(min_length=1)
    agent: str = ""
    task_id: str = Field(default="", validation_alias="taskId")
    description: str = ""
    focus: str = ""
    allowed_tools: list[str] = Field(default_factory=list, validation_alias=AliasChoices("allowed_tools", "allowedTools"))
    max_turns: int = Field(default=0, ge=0, le=12, validation_alias=AliasChoices("max_turns", "maxTurns"))
    max_tool_steps: int = Field(default=0, ge=0, le=40, validation_alias=AliasChoices("max_tool_steps", "maxToolSteps"))
    background: bool = False


class SendMessageArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    agent_id: str = Field(min_length=1, validation_alias=AliasChoices("agent_id", "agentId"))
    message: str = ""
    wait: bool = True
    timeout_seconds: int = Field(default=0, ge=0, le=600, validation_alias=AliasChoices("timeout_seconds", "timeoutSeconds"))


class AgentTool(WorkspaceTool):
    name = "Agent"
    description = "Start a Claude Code-style subagent. Use read-only subagents such as explore or plan for isolated research. Use background=true for work that should be joined later with SendMessage."
    args_model = AgentToolArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SUBAGENT, ToolCapability.SESSION_MUTATION),
        session_mutation=True,
    )

    async def run(self, args: AgentToolArgs, ctx: ToolExecutionContext) -> ToolResult:
        from agentlab.core.models import AgentIsolation, AgentWorkerMode
        from agentlab.core.subagent import RESULT_FILE, AgentInvocation, AgentWorkerSupervisor, SubagentRunner, choose_subagent_profile, effective_subagent_permission, load_subagent_registry
        from agentlab.permissions import PermissionMode

        parent_mode = PermissionMode.normalize(ctx.permission_mode)
        registry = load_subagent_registry(self.cwd)
        requested_agent = (args.agent or "").strip()
        if _is_external_research_task(args.task, args.focus) and not requested_agent:
            args.agent = "research"
        if _is_read_only_research_task(args.task, args.focus) and (args.agent or "").strip() == "general-purpose":
            return ToolResult(
                ToolStatus.ERROR,
                "Read-only research/latest-news tasks should use agent=explore or agent=research, not agent=general-purpose.",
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
        readonly_tools = {"read_file", "read_tool_result", "read_artifact", "list_dir", "search_text", "glob_files", "web_search", "web_fetch", "task_list", "task_get", "ask_user_question", "propose_plan"}
        requested_tools = set(args.allowed_tools) if args.allowed_tools else set(profile.tools)
        if (
            profile.isolation != AgentIsolation.READONLY
            or profile.permission_mode != PermissionMode.PLAN
            or not requested_tools.issubset(readonly_tools | {"mcp_list_servers", "mcp_list_tools", "mcp_call_tool"})
        ):
            return ToolResult(
                ToolStatus.ERROR,
                f"Subagent {profile.name} is reserved for a later write-capable phase. v1 only runs readonly subagents.",
                {"error_type": "agent_reserved", "agent": profile.name, "isolation": profile.isolation.value, "tools": sorted(requested_tools)},
            )
        effective_mode = effective_subagent_permission(parent_mode, profile.permission_mode)
        agent_id = f"agent-{uuid4().hex[:10]}"
        description = args.description or args.focus
        invocation = AgentInvocation(
            task=args.task,
            agent_name=profile.name,
            agent_id=agent_id,
            task_id=args.task_id,
            description=description,
            focus=args.focus,
            allowed_tools=set(args.allowed_tools),
            max_turns=args.max_turns,
            max_tool_steps=args.max_tool_steps,
            mode=AgentWorkerMode.BACKGROUND if args.background else AgentWorkerMode.FOREGROUND,
            parent_run_id=ctx.run_id,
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
            mcp_manager=ctx.mcp_manager,
            mcp_lock=ctx.mcp_lock,
            allow_plan_safe_mcp=not bool(args.allowed_tools) and effective_mode == PermissionMode.PLAN,
            max_turns=invocation.max_turns or None,
            max_tool_steps=invocation.max_tool_steps or None,
            sub_run_id=invocation.agent_id,
            task_id=invocation.task_id,
            parent_run_id=invocation.parent_run_id,
            run_mode=invocation.mode,
            record_lifecycle_events=False,
            parent_sandbox=ctx.sandbox,
            emit_progress=ctx.emit_progress,
        )
        if args.background:
            if ctx.session is None:
                return ToolResult(ToolStatus.ERROR, "background subagents require an active session.", {"error_type": "tool_error"})
            supervisor = ctx.agent_supervisor or ctx.subagent_supervisor or AgentWorkerSupervisor(ctx.session)
            record = supervisor.start(runner, task=args.task, focus=description, parent_run_id=ctx.run_id)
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
                "handoff_ref": record.result_ref,
                "transcript_ref": record.transcript_ref,
                "agent_errors": registry.errors,
            }
            content = "\n".join(
                [
                    f"Background subagent {profile.name} started: {invocation.task}",
                    f"Subagent id: {invocation.agent_id}",
                    f"Result: {record.result_ref or f'agents/{invocation.agent_id}/{RESULT_FILE}'}",
                    f"Transcript: {record.transcript_ref}",
                    "Use SendMessage with wait=true to join this agent.",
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
        }
        )
        result = await runner.run(task=invocation.task, focus=invocation.description)
        metadata = result.to_metadata()
        metadata["agent_errors"] = registry.errors
        metadata["background"] = False
        await ctx.emit_progress({"event": "agent_failed" if result.status == "error" else "agent_finished", **metadata})
        return ToolResult(
            ToolStatus.OK,
            result.summary,
            metadata,
        )


class SendMessageTool(WorkspaceTool):
    name = "SendMessage"
    description = "Send a message to an existing background subagent, wait for it to finish, or read its terminal result."
    args_model = SendMessageArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SUBAGENT, ToolCapability.SESSION_MUTATION),
        session_mutation=True,
    )

    async def run(self, args: SendMessageArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = ctx.session
        if session is None:
            return ToolResult(ToolStatus.ERROR, "SendMessage requires an active session.", {"error_type": "tool_error"})
        record = session.get_agent(args.agent_id)
        if record is None:
            return ToolResult(ToolStatus.ERROR, f"Subagent not found: {args.agent_id}", {"error_type": "agent_not_found", "agent_id": args.agent_id})
        if args.message.strip():
            return ToolResult(
                ToolStatus.ERROR,
                "Continuing a subagent with a new message is reserved for a later phase; v1 supports wait/join and terminal result reads.",
                {"error_type": "agent_resume_not_implemented", "agent_id": args.agent_id},
            )
        supervisor = ctx.agent_supervisor or ctx.subagent_supervisor
        timeout = args.timeout_seconds or 0
        if args.wait and supervisor is not None:
            join = getattr(supervisor, "join", None)
            if join is not None:
                try:
                    await join(args.agent_id, timeout_seconds=timeout)
                except TimeoutError:
                    record = session.get_agent(args.agent_id) or record
                    return ToolResult(ToolStatus.OK, _agent_status_content(record), {"source": "agent", "agent_id": args.agent_id, "status": record.status.value, "result_ref": record.result_ref, "transcript_ref": record.transcript_ref})
        record = session.get_agent(args.agent_id) or record
        if record.status.value in {"completed", "blocked", "failed"} and record.result_ref:
            result_path = session.session_dir / record.result_ref
            if result_path.exists():
                text = result_path.read_text(encoding="utf-8", errors="replace")
                metadata = {"source": "agent", "agent_id": args.agent_id, "status": record.status.value, "result_ref": record.result_ref, "transcript_ref": record.transcript_ref}
                try:
                    metadata["result"] = json.loads(text)
                except json.JSONDecodeError:
                    pass
                return ToolResult(ToolStatus.OK, text, metadata)
        return ToolResult(ToolStatus.OK, _agent_status_content(record), {"source": "agent", "agent_id": args.agent_id, "status": record.status.value, "result_ref": record.result_ref, "transcript_ref": record.transcript_ref})


def _agent_status_content(record) -> str:
    lines = [
        f"Subagent {record.agent_id} [{record.status.value}] {record.agent_name}: {record.task}",
        f"Result: {record.result_ref or 'pending'}",
        f"Transcript: {record.transcript_ref or 'pending'}",
    ]
    if record.last_event:
        lines.append(f"Last: {record.last_event}")
    if record.waiting_for:
        lines.append(f"Waiting for: {record.waiting_for}")
    return "\n".join(lines)


def _terminate_process(process: asyncio.subprocess.Process) -> None:
    with suppress(ProcessLookupError):
        if hasattr(os, "killpg") and process.pid is not None:
            os.killpg(process.pid, signal.SIGTERM)
            return
    with suppress(ProcessLookupError):
        process.kill()


def _is_read_only_research_task(task: str, focus: str = "") -> bool:
    text = f"{task} {focus}".lower()
    research_markers = ("tavily", "latest", "news", "research", "web", "docs", "competitor", "调研", "搜索", "最新", "动向", "新闻", "竞品", "资料", "文档")
    write_markers = ("修改", "实现", "修复", "写入", "编辑", "改文件", "fix", "write", "edit", "implement", "modify", "refactor", "test")
    return any(marker in text for marker in research_markers) and not any(marker in text for marker in write_markers)


def _is_external_research_task(task: str, focus: str = "") -> bool:
    text = f"{task} {focus}".lower()
    external_markers = ("tavily", "latest", "news", "web", "docs", "competitor", "research", "最新", "动向", "新闻", "竞品", "资料", "文档", "调研")
    local_markers = ("codebase", "workspace", "repo", "file", "readme", "本地", "代码", "文件", "仓库")
    return any(marker in text for marker in external_markers) and not any(marker in text for marker in local_markers)
