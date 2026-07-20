"""Filesystem and shell tools."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from agentlab.permissions import PermissionDecision, PermissionMode, ToolCapability, permission_context_from_run_config, resolve_workspace_path, shell_policy_report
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
            context = permission_context_from_run_config(getattr(ctx, "run_config", None), mode=getattr(ctx, "permission_mode", PermissionMode.DEFAULT))
            candidate = Path(path).expanduser()
            if candidate.is_absolute():
                resolved = candidate.resolve()
                for root in context.additional_read_directories:
                    try:
                        resolved.relative_to(root.resolve())
                        return resolved, None
                    except ValueError:
                        continue
            return None, ToolResult(
                ToolStatus.ERROR,
                str(exc),
                {
                    "error_type": "path_escape",
                    "model_content": f"{exc}. Use a workspace-relative path. Session artifacts are not workspace files; use read_artifact only with an exact artifact_ref/result_ref/transcript_ref returned by a tool.",
                },
            )

    def display_path(self, path: Path, cwd: Path) -> str:
        try:
            return path.relative_to(cwd).as_posix()
        except ValueError:
            return path.as_posix()


class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="ignore")

    path: str
    offset_line: int = Field(default=1, ge=1)
    limit_lines: int = Field(default=MAX_READ_LINES, ge=1, le=MAX_READ_LINES)
    max_line_chars: int = Field(default=MAX_LINE_CHARS, ge=80, le=20_000)
    max_bytes: int | None = Field(default=None, ge=1, le=500_000)
    show_line_numbers: bool = False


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
        if path.exists() and path.is_dir():
            return ToolResult(ToolStatus.ERROR, f"Path is a directory: {args.path}. Use list_dir instead.", {"error_type": "path_kind", "retryable": False})
        if not path.exists() or not path.is_file():
            return ToolResult(ToolStatus.ERROR, f"File not found: {args.path}", {"error_type": "tool_error"})
        binary_error = _binary_file_error(path, args.path)
        if binary_error is not None:
            return binary_error
        rel = self.display_path(path, cwd)
        if args.max_bytes is not None:
            data = path.read_bytes()[: args.max_bytes]
            text = data.decode("utf-8", errors="ignore")
            truncated = path.stat().st_size > args.max_bytes
            suffix = "\n[truncated]" if truncated else ""
            return ToolResult(
                ToolStatus.OK,
                text + suffix,
                {"files_read": [rel], "truncated": truncated, "legacy_max_bytes": True, "max_bytes": args.max_bytes},
            )
        size = path.stat().st_size
        default_page = args.offset_line == 1 and args.limit_lines == MAX_READ_LINES and args.max_line_chars == MAX_LINE_CHARS and not args.show_line_numbers
        if size <= SMALL_FILE_READ_BYTES and default_page:
            text = path.read_text(encoding="utf-8")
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
        text, metadata = _read_file_page(path, offset_line=args.offset_line, limit_lines=args.limit_lines, max_line_chars=args.max_line_chars, show_line_numbers=args.show_line_numbers)
        metadata.update({"files_read": [rel], "path": rel})
        return ToolResult(ToolStatus.OK, text, metadata)


def _binary_file_error(path: Path, display_path: str) -> ToolResult | None:
    probe = path.read_bytes()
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
            {"error_type": "invalid_utf8", "retryable": False},
        )
    return None


def _read_file_page(path: Path, *, offset_line: int, limit_lines: int, max_line_chars: int, show_line_numbers: bool = False) -> tuple[str, dict]:
    selected: list[str] = []
    total_lines = 0
    line_truncated = False
    with path.open("r", encoding="utf-8") as handle:
        for total_lines, raw_line in enumerate(handle, start=1):
            if total_lines < offset_line:
                continue
            if len(selected) >= limit_lines:
                continue
            line = raw_line.rstrip("\n\r")
            if len(line) > max_line_chars:
                line = line[:max_line_chars] + " [line truncated]"
                line_truncated = True
            if show_line_numbers:
                line = f"{total_lines}: {line}"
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
    offset: int = Field(default=1, ge=1)
    max_entries: int = Field(default=200, ge=1, le=1000)
    include_metadata: bool = False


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
        children = sorted(path.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
        start = args.offset - 1
        selected = children[start : start + args.max_entries]
        entries = []
        rows = []
        for child in selected:
            kind = "symlink" if child.is_symlink() else "directory" if child.is_dir() else "file"
            rel = self.display_path(child, cwd)
            entry = {"path": rel, "name": child.name, "type": kind}
            if args.include_metadata:
                stat = child.lstat()
                entry.update({"size": stat.st_size, "mtime": stat.st_mtime})
            entries.append(entry)
            rows.append(rel + ("/" if kind == "directory" else ""))
        next_offset = args.offset + len(selected) if start + len(selected) < len(children) else None
        return ToolResult(ToolStatus.OK, "\n".join(rows) or "[empty]", {"entries": entries, "path": str(path), "offset": args.offset, "limit": args.max_entries, "next_offset": next_offset, "truncated": next_offset is not None})


class SearchTextArgs(BaseModel):
    pattern: str = Field(min_length=1)
    path: str = "."
    max_results: int = Field(default=100, ge=1, le=500)
    include: str | None = None
    literal: bool = False
    case_sensitive: bool = True
    hidden: bool = False
    no_ignore: bool = False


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
        command = ["rg", "--json", "--color", "never", "--no-require-git"]
        if args.literal:
            command.append("--fixed-strings")
        if not args.case_sensitive:
            command.append("--ignore-case")
        if args.hidden:
            command.append("--hidden")
        if args.no_ignore:
            command.append("--no-ignore")
        if args.include:
            command.extend(["--glob", args.include])
        command.extend([args.pattern, str(path)])
        process = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, cwd=cwd)
        matches: list[dict] = []
        assert process.stdout is not None
        while len(matches) <= args.max_results:
            line = await process.stdout.readline()
            if not line:
                break
            try:
                event = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if event.get("type") != "match":
                continue
            data = event.get("data") or {}
            file_path = str((data.get("path") or {}).get("text") or "")
            try:
                file_path = self.display_path(Path(file_path).resolve(), cwd)
            except ValueError:
                file_path = Path(file_path).as_posix()
            text = str((data.get("lines") or {}).get("text") or "").rstrip("\n")
            submatches = data.get("submatches") or []
            column = int(submatches[0].get("start", 0)) + 1 if submatches else None
            matches.append({"path": file_path, "line": data.get("line_number"), "column": column, "text": text})
        truncated = len(matches) > args.max_results
        if truncated and process.returncode is None:
            process.terminate()
        _, stderr = await process.communicate()
        if process.returncode not in {0, 1, -15, -2}:
            return ToolResult(ToolStatus.ERROR, stderr.decode("utf-8", errors="replace"), {"error_type": "tool_error"})
        matches = matches[: args.max_results]
        content = "\n".join(f"{item['path']}:{item['line']}:{item['column']}:{item['text']}" for item in matches) or "[no matches]"
        limit = min(MAX_OUTPUT_BYTES, ctx.output_limit)
        clipped = len(content) > limit
        return ToolResult(ToolStatus.OK, content[:limit], {"matches": matches, "match_count": len(matches), "returncode": process.returncode, "truncated": truncated or clipped, "path": self.display_path(path, cwd)})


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
        existing = b""
        has_bom = False
        line_ending = "\n"
        if path.exists():
            if not path.is_file():
                return ToolResult(ToolStatus.ERROR, f"Not a file: {args.path}", {"error_type": "path_kind"})
            existing = path.read_bytes()
            has_bom = existing.startswith(b"\xef\xbb\xbf")
            try:
                old_text = (existing[3:] if has_bom else existing).decode("utf-8")
            except UnicodeDecodeError:
                return ToolResult(ToolStatus.ERROR, f"File is not valid UTF-8: {args.path}", {"error_type": "invalid_utf8", "retryable": False})
            line_ending = "\r\n" if "\r\n" in old_text else "\n"
        content = args.content.replace("\r\n", "\n").replace("\r", "\n")
        if line_ending == "\r\n":
            content = content.replace("\n", "\r\n")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((b"\xef\xbb\xbf" if has_bom else b"") + content.encode("utf-8"))
        return ToolResult(ToolStatus.OK, f"Wrote {len(args.content)} characters to {path.relative_to(cwd)}", {"files_modified": [str(path.relative_to(cwd)),], "file_changes": [{"path": str(path.relative_to(cwd)), "operation": "update" if existing else "add"}], "diagnostics": {}})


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
        try:
            raw = path.read_bytes()
            bom = raw.startswith(b"\xef\xbb\xbf")
            text = (raw[3:] if bom else raw).decode("utf-8")
        except UnicodeDecodeError:
            return ToolResult(ToolStatus.ERROR, f"File is not valid UTF-8: {args.path}", {"error_type": "invalid_utf8", "retryable": False})
        count = text.count(args.old)
        if count == 0:
            return ToolResult(ToolStatus.ERROR, "old text not found", {"error_type": "tool_error"})
        if count > 1 and not args.replace_all:
            return ToolResult(ToolStatus.ERROR, f"old text matched {count} times; set replace_all=true", {"error_type": "tool_error"})
        updated = text.replace(args.old, args.new, -1 if args.replace_all else 1)
        ending = "\r\n" if "\r\n" in text else "\n"
        updated = updated.replace("\r\n", "\n").replace("\r", "\n")
        if ending == "\r\n":
            updated = updated.replace("\n", "\r\n")
        path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + updated.encode("utf-8"))
        return ToolResult(ToolStatus.OK, f"Edited {path.relative_to(cwd)}; replacements={count if args.replace_all else 1}", {"files_modified": [str(path.relative_to(cwd))], "file_changes": [{"path": str(path.relative_to(cwd)), "operation": "update"}], "diagnostics": {}})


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
    hidden: bool = False
    no_ignore: bool = False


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
        command = ["rg", "--files", "--color", "never", "--no-require-git"]
        if args.hidden:
            command.append("--hidden")
        if args.no_ignore:
            command.append("--no-ignore")
        command.extend(["--glob", args.pattern, str(path)])
        process = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, cwd=cwd)
        rows: list[str] = []
        assert process.stdout is not None
        while len(rows) <= args.max_results:
            raw = await process.stdout.readline()
            if not raw:
                break
            value = raw.decode("utf-8", errors="replace").strip()
            if not value:
                continue
            candidate = Path(value)
            try:
                value = candidate.resolve().relative_to(cwd).as_posix()
            except ValueError:
                value = candidate.as_posix()
            rows.append(value)
        truncated = len(rows) > args.max_results
        if truncated and process.returncode is None:
            process.terminate()
        _, stderr = await process.communicate()
        if process.returncode not in {0, 1, -15, -2}:
            return ToolResult(ToolStatus.ERROR, stderr.decode("utf-8", errors="replace"), {"error_type": "tool_error"})
        rows = rows[: args.max_results]
        return ToolResult(ToolStatus.OK, "\n".join(rows) or "[no matches]", {"path": self.display_path(path, cwd), "matches": rows, "match_count": len(rows), "truncated": truncated, "next_hint": "Use a narrower pattern or path." if truncated else ""})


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
    # Claude Code v2.1.198+ backgrounds subagents by default. Explicit false
    # keeps the synchronous foreground behavior for callers that need it.
    background: bool | None = None


class SendMessageArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    agent_id: str = Field(min_length=1, validation_alias=AliasChoices("agent_id", "agentId"))
    message: str = ""
    wait: bool = True
    timeout_seconds: int = Field(default=0, ge=0, le=600, validation_alias=AliasChoices("timeout_seconds", "timeoutSeconds"))


class ApplyAgentCandidateArgs(BaseModel):
    agent_id: str = Field(min_length=1, validation_alias=AliasChoices("agent_id", "agentId"))


class AgentTool(WorkspaceTool):
    name = "Agent"
    description = "Start a Claude Code-style subagent. Subagents run in the background by default when a session is available; use background=false for a blocking foreground result."
    args_model = AgentToolArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SUBAGENT, ToolCapability.SESSION_MUTATION),
        session_mutation=True,
    )

    async def run(self, args: AgentToolArgs, ctx: ToolExecutionContext) -> ToolResult:
        from agentlab.core.models import AgentIsolation, AgentRunConfig, AgentWorkerMode
        from agentlab.core.subagent import RESULT_FILE, AgentInvocation, AgentWorkerSupervisor, SubagentRunner, choose_subagent_profile, effective_subagent_permission, load_subagent_registry
        from agentlab.permissions import PermissionMode

        parent_mode = PermissionMode.normalize(ctx.permission_mode)
        # A detached background task needs a parent session to own its
        # transcript and lifecycle. Standalone tool calls keep foreground
        # behavior even though interactive sessions default to background.
        run_background = args.background is True or (
            args.background is None and ctx.session is not None and bool(ctx.run_id)
        )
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
        requested_tools = set(args.allowed_tools) if args.allowed_tools else set(profile.tools)
        if not requested_tools.issubset(profile.tools):
            return ToolResult(
                ToolStatus.ERROR,
                f"Subagent {profile.name} cannot be granted tools outside its profile.",
                {"error_type": "agent_tool_escalation", "agent": profile.name, "isolation": profile.isolation.value, "tools": sorted(requested_tools)},
            )
        effective_mode = effective_subagent_permission(parent_mode, profile.permission_mode)
        agent_id = f"agent-{uuid4().hex[:10]}"
        from dataclasses import replace
        from agentlab.permissions import permission_context_from_run_config

        base_run_config = ctx.run_config or AgentRunConfig()
        parent_context = permission_context_from_run_config(base_run_config, mode=parent_mode)
        child_config = replace(
            base_run_config,
            permission_context=parent_context.for_subagent(
                caller_id=agent_id,
                background=run_background,
                mode=effective_mode,
            ),
        )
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
            mode=AgentWorkerMode.BACKGROUND if run_background else AgentWorkerMode.FOREGROUND,
            parent_run_id=ctx.run_id,
        )
        runner = SubagentRunner(
            self.cwd,
            profile=profile,
            provider=ctx.provider,
            model=ctx.model,
            parent_session=ctx.session,
            run_config=child_config,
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
            parent_tool_call_id=ctx.tool_call_id,
            run_mode=invocation.mode,
            record_lifecycle_events=False,
            parent_sandbox=ctx.sandbox if profile.isolation == AgentIsolation.READONLY else None,
            emit_progress=ctx.emit_progress,
        )
        if run_background:
            if ctx.session is None:
                return ToolResult(ToolStatus.ERROR, "background subagents require an active session.", {"error_type": "tool_error"})
            supervisor = ctx.agent_supervisor or ctx.subagent_supervisor or AgentWorkerSupervisor(ctx.session)
            record = supervisor.start(runner, task=args.task, focus=description, parent_run_id=ctx.run_id)
            join_group_id = supervisor.register_member(invocation.agent_id, parent_run_id=ctx.run_id)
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
                "join_group_id": join_group_id,
                "parent_tool_call_id": ctx.tool_call_id,
                }
            )
            if join_group_id:
                await ctx.emit_progress(
                    {
                        "event": "agent_group_updated",
                        "join_group_id": join_group_id,
                        "parent_run_id": ctx.run_id,
                        "status": "running",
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
                "isolation": profile.isolation.value,
                "join_group_id": join_group_id,
                "parent_tool_call_id": ctx.tool_call_id,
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
            "parent_tool_call_id": ctx.tool_call_id,
        }
        )
        result = await runner.run(task=invocation.task, focus=invocation.description)
        metadata = result.to_metadata()
        metadata["isolation"] = profile.isolation.value
        metadata["agent_errors"] = registry.errors
        metadata["background"] = False
        await ctx.emit_progress({"event": "agent_failed" if result.status in {"error", "blocked"} else "agent_finished", **metadata})
        return ToolResult(
            ToolStatus.OK,
            result.summary,
            metadata,
        )


class SendMessageTool(WorkspaceTool):
    name = "SendMessage"
    description = "Send direction to an active background subagent, wait for it to finish, or read its terminal result."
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
        supervisor = ctx.agent_supervisor or ctx.subagent_supervisor
        if args.message.strip():
            send = getattr(supervisor, "send_message", None) if supervisor is not None else None
            accepted = await send(args.agent_id, args.message) if send is not None else False
            if not accepted:
                return ToolResult(
                    ToolStatus.ERROR,
                    f"Subagent is not running and cannot receive a new message: {args.agent_id}",
                    {"error_type": "agent_not_running", "agent_id": args.agent_id},
                )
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
                    payload = json.loads(text)
                    metadata["result"] = payload
                    text = _agent_handoff_content(payload, record)
                except json.JSONDecodeError:
                    pass
                return ToolResult(ToolStatus.OK, text, metadata)
        return ToolResult(ToolStatus.OK, _agent_status_content(record), {"source": "agent", "agent_id": args.agent_id, "status": record.status.value, "result_ref": record.result_ref, "transcript_ref": record.transcript_ref})


class ApplyAgentCandidateTool(WorkspaceTool):
    """Apply a finished child worktree only through the parent review flow."""

    name = "apply_agent_candidate"
    description = "Review and apply a completed write-capable subagent's isolated sandbox candidate."
    args_model = ApplyAgentCandidateArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SESSION_MUTATION,),
        permission_subject="AgentCandidate",
        session_mutation=True,
    )

    async def run(self, args: ApplyAgentCandidateArgs, ctx: ToolExecutionContext) -> ToolResult:
        from agentlab.core.models import SandboxReviewDecision
        from agentlab.core.sandbox import GitWorktreeSandbox, SandboxError
        from agentlab.core.subagent import CANDIDATE_FILE
        from agentlab.permissions import PermissionMode, is_sensitive_path

        if ctx.session is None:
            return ToolResult(ToolStatus.ERROR, "Applying a subagent candidate requires an active parent session.", {"error_type": "tool_error"})
        candidate_path = ctx.session.session_dir / "agents" / args.agent_id / CANDIDATE_FILE
        try:
            candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return ToolResult(ToolStatus.ERROR, f"Subagent sandbox candidate is unavailable: {exc}", {"error_type": "agent_candidate_missing", "agent_id": args.agent_id})
        sandbox = GitWorktreeSandbox(cwd=self.cwd, session=ctx.session, run_id=args.agent_id)
        if str(candidate.get("sandbox_path") or "") != str(sandbox.path) or not sandbox.path.exists():
            return ToolResult(ToolStatus.ERROR, "Subagent sandbox candidate is stale or no longer available.", {"error_type": "agent_candidate_stale", "agent_id": args.agent_id})
        sandbox.active = True
        try:
            diff = await sandbox.diff()
            if diff is None or not diff.changed_files:
                await sandbox.discard()
                return ToolResult(ToolStatus.ERROR, "Subagent sandbox candidate has no remaining changes.", {"error_type": "agent_candidate_empty", "agent_id": args.agent_id})
            if diff.binary_files:
                await sandbox.discard()
                return ToolResult(ToolStatus.ERROR, "Subagent sandbox candidate contains unsupported binary files.", {"error_type": "agent_candidate_binary", "agent_id": args.agent_id})
            protected = [path for path in diff.changed_files if is_sensitive_path(self.cwd / path, self.cwd)]
            if protected:
                await sandbox.discard()
                return ToolResult(ToolStatus.DENIED, "Subagent candidate touches protected paths: " + ", ".join(protected), {"error_type": "agent_candidate_protected_path", "agent_id": args.agent_id, "changed_files": diff.changed_files})
            payload = {
                "sandbox_id": diff.sandbox_id,
                "sandbox_path": diff.sandbox_path,
                "diff": diff.diff,
                "diff_review": diff.review.to_payload() if diff.review else {},
                "changed_files": diff.changed_files,
                "binary_files": diff.binary_files,
                "agent_id": args.agent_id,
                "agent_name": str(candidate.get("agent_name") or "subagent"),
                "source": "subagent_candidate",
            }
            approved = PermissionMode.normalize(ctx.permission_mode) == PermissionMode.AUTO
            if approved and getattr(ctx.run_config, "sandbox_verify_commands", ()):
                try:
                    await sandbox.verify(tuple(ctx.run_config.sandbox_verify_commands), run_config=ctx.run_config, permission_mode=ctx.permission_mode)
                except SandboxError:
                    approved = False
            if not approved:
                decision = await ctx.review_sandbox(payload)
                if isinstance(decision, bool):
                    decision = SandboxReviewDecision(approved=decision)
                approved = decision.approved
            if not approved:
                await sandbox.discard()
                return ToolResult(ToolStatus.DENIED, "Subagent sandbox candidate was discarded by parent review.", {"error_type": "agent_candidate_discarded", **payload})
            applied = await sandbox.apply(f"agent-candidate:{args.agent_id}")
            await sandbox.discard()
            return ToolResult(
                ToolStatus.OK,
                f"Applied subagent candidate {args.agent_id}: " + ", ".join(applied.changed_files),
                {"agent_id": args.agent_id, "agent_name": payload["agent_name"], "changed_files": applied.changed_files, "applied_transaction_id": applied.transaction_id, **payload},
            )
        except SandboxError as exc:
            await sandbox.discard()
            return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "agent_candidate_apply_failed", "agent_id": args.agent_id})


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


def _agent_handoff_content(payload: dict[str, Any], record) -> str:
    lines = [
        f"Subagent {record.agent_id} [{payload.get('status') or record.status.value}] {record.agent_name}",
        str(payload.get("headline") or record.last_event or "Finished"),
    ]
    for title, key in (("Findings", "findings"), ("Evidence", "evidence_refs"), ("Risks", "risks"), ("Failed sources", "failed_sources")):
        values = [str(item) for item in (payload.get(key) or []) if str(item).strip()]
        if values:
            lines.append(f"{title}:")
            lines.extend(f"- {item}" for item in values[:8])
    if payload.get("recommended_next_action"):
        lines.append(f"Next: {payload['recommended_next_action']}")
    lines.append(f"Result: {record.result_ref}")
    lines.append(f"Transcript: {record.transcript_ref}")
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
