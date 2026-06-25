"""Filesystem and shell tools."""

from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from agentlab.permissions import resolve_workspace_path
from agentlab.tools.base import Tool, ToolResult, ToolStatus

MAX_READ_BYTES = 80_000
MAX_OUTPUT_BYTES = 80_000


class WorkspaceTool(Tool):
    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()

    def resolve(self, path: str | Path) -> Path:
        return resolve_workspace_path(self.cwd, path)


class ReadFileArgs(BaseModel):
    path: str
    max_bytes: int = Field(default=MAX_READ_BYTES, ge=1, le=500_000)


class ReadFileTool(WorkspaceTool):
    name = "read_file"
    description = "Read a UTF-8 text file within the current workspace."
    args_model = ReadFileArgs
    read_only = True

    async def run(self, args: ReadFileArgs) -> ToolResult:
        path = self.resolve(args.path)
        if not path.exists() or not path.is_file():
            return ToolResult(ToolStatus.ERROR, f"File not found: {args.path}")
        data = path.read_bytes()[: args.max_bytes]
        text = data.decode("utf-8", errors="replace")
        truncated = path.stat().st_size > args.max_bytes
        suffix = "\n[truncated]" if truncated else ""
        return ToolResult(ToolStatus.OK, text + suffix, {"path": str(path)})


class ListDirArgs(BaseModel):
    path: str = "."
    max_entries: int = Field(default=200, ge=1, le=1000)


class ListDirTool(WorkspaceTool):
    name = "list_dir"
    description = "List files and directories under a workspace path."
    args_model = ListDirArgs
    read_only = True

    async def run(self, args: ListDirArgs) -> ToolResult:
        path = self.resolve(args.path)
        if not path.exists() or not path.is_dir():
            return ToolResult(ToolStatus.ERROR, f"Directory not found: {args.path}")
        rows = []
        for child in sorted(path.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))[: args.max_entries]:
            marker = "/" if child.is_dir() else ""
            rows.append(f"{child.relative_to(self.cwd)}{marker}")
        return ToolResult(ToolStatus.OK, "\n".join(rows) or "[empty]", {"path": str(path)})


class SearchTextArgs(BaseModel):
    pattern: str = Field(min_length=1)
    path: str = "."
    max_results: int = Field(default=100, ge=1, le=500)


class SearchTextTool(WorkspaceTool):
    name = "search_text"
    description = "Search workspace text files with ripgrep."
    args_model = SearchTextArgs
    read_only = True

    async def run(self, args: SearchTextArgs) -> ToolResult:
        path = self.resolve(args.path)
        if not path.exists():
            return ToolResult(ToolStatus.ERROR, f"Path not found: {args.path}")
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
            cwd=self.cwd,
        )
        stdout, stderr = await process.communicate()
        if process.returncode not in {0, 1}:
            return ToolResult(ToolStatus.ERROR, stderr.decode("utf-8", errors="replace"))
        content = stdout.decode("utf-8", errors="replace") or "[no matches]"
        return ToolResult(ToolStatus.OK, content[:MAX_OUTPUT_BYTES], {"returncode": process.returncode})


class WriteFileArgs(BaseModel):
    path: str
    content: str


class WriteFileTool(WorkspaceTool):
    name = "write_file"
    description = "Create or overwrite a UTF-8 text file in the workspace."
    args_model = WriteFileArgs

    async def run(self, args: WriteFileArgs) -> ToolResult:
        path = self.resolve(args.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args.content, encoding="utf-8")
        return ToolResult(ToolStatus.OK, f"Wrote {len(args.content)} characters to {path.relative_to(self.cwd)}")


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

    async def run(self, args: EditFileArgs) -> ToolResult:
        path = self.resolve(args.path)
        if not path.exists() or not path.is_file():
            return ToolResult(ToolStatus.ERROR, f"File not found: {args.path}")
        text = path.read_text(encoding="utf-8", errors="replace")
        count = text.count(args.old)
        if count == 0:
            return ToolResult(ToolStatus.ERROR, "old text not found")
        if count > 1 and not args.replace_all:
            return ToolResult(ToolStatus.ERROR, f"old text matched {count} times; set replace_all=true")
        updated = text.replace(args.old, args.new, -1 if args.replace_all else 1)
        path.write_text(updated, encoding="utf-8")
        return ToolResult(ToolStatus.OK, f"Edited {path.relative_to(self.cwd)}; replacements={count if args.replace_all else 1}")


class RunShellArgs(BaseModel):
    command: str = Field(min_length=1)
    timeout_seconds: int = Field(default=30, ge=1, le=120)


class RunShellTool(WorkspaceTool):
    name = "run_shell"
    description = "Run a shell command inside the workspace and return stdout/stderr."
    args_model = RunShellArgs

    async def run(self, args: RunShellArgs) -> ToolResult:
        process = await asyncio.create_subprocess_shell(
            args.command,
            cwd=self.cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=args.timeout_seconds)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            return ToolResult(ToolStatus.ERROR, f"Command timed out after {args.timeout_seconds}s")
        out = stdout.decode("utf-8", errors="replace")
        err = stderr.decode("utf-8", errors="replace")
        content = f"$ {args.command}\nexit={process.returncode}\n\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        return ToolResult(ToolStatus.OK if process.returncode == 0 else ToolStatus.ERROR, content[:MAX_OUTPUT_BYTES])

