"""目录、Glob 和 Grep 搜索工具。"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from agentlab.security.models import ToolCapability
from agentlab.tools.base import ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.files.common import (
    MAX_OUTPUT_BYTES,
    WorkspaceTool,
    _missing_dir_message,
    _missing_file_message,
    _target_or_error,
)
from agentlab.workspace.files import WorkspaceFileService

# Default cap on Grep results when head_limit is unspecified. Unbounded
# content-mode greps can blow up the context; 250 is generous for exploratory
# searches while keeping large result sets pageable via offset. Mirrors Claude
# Code's DEFAULT_HEAD_LIMIT.
DEFAULT_GREP_HEAD_LIMIT = 250


def _split_absolute_glob(pattern: str) -> tuple[str, str]:
    """Split an absolute glob pattern into a search directory and relative pattern.

    Ports Claude Code's extractGlobBaseDirectory: everything before the first
    glob special character (* ? [ {) is the static base; the remainder is the
    relative pattern ripgrep's --glob flag can consume.
    """
    import re

    match = re.search(r"[*?[{]", pattern)
    if match is None:
        return os.path.dirname(pattern), os.path.basename(pattern)
    static = pattern[: match.start()]
    last_sep = static.rfind("/")
    if last_sep == -1:
        return "", pattern
    return static[:last_sep], pattern[last_sep + 1 :]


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


class GlobFilesArgs(BaseModel):
    pattern: str = Field(min_length=1)
    path: str = "."
    max_results: int = Field(default=200, ge=1, le=1000)
    hidden: bool = False
    no_ignore: bool = False


class GlobFilesTool(WorkspaceTool):
    name = "glob_files"
    description = "Find workspace files by glob pattern."
    prompt_guidance = "Use this for file discovery before falling back to shell find or ls commands."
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


class GlobArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(
        min_length=1,
        description=(
            "The glob pattern to match files against. Supports ** recursion and "
            "brace expansion such as **/*.{js,ts}. May be an absolute pattern "
            "such as /workspace/src/**/*.py."
        ),
    )
    path: str | None = Field(
        default=None,
        description="The directory to search in. Omit to search the current working directory. Must be an absolute path when provided.",
    )


class GlobTool(WorkspaceTool):
    name = "Glob"
    description = "Find files by glob pattern and return absolute paths, newest first."
    prompt_guidance = "Use Glob for filename discovery (not find or recursive ls). path, when provided, must be absolute. .gitignore is not applied."
    args_model = GlobArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), path_arg="path")

    async def run(self, args: GlobArgs, ctx: ToolExecutionContext) -> ToolResult:
        root_value = args.path or str(self.effective_cwd(ctx))
        target, error = _target_or_error(self, root_value, ctx)
        if error is not None:
            return error
        assert target is not None
        root = target.absolute_path
        if not root.exists() or not root.is_dir():
            return ToolResult(
                ToolStatus.ERROR,
                _missing_dir_message(str(root), root, self.effective_cwd(ctx)),
                {"error_type": "path_kind", "retryable": False},
            )
        search_root = root
        search_pattern = args.pattern
        if os.path.isabs(args.pattern):
            base, relative = _split_absolute_glob(args.pattern)
            if base:
                base_path = Path(base)
                if not base_path.exists() or not base_path.is_dir():
                    return ToolResult(
                        ToolStatus.ERROR,
                        _missing_dir_message(base, base_path, self.effective_cwd(ctx)),
                        {"error_type": "path_kind", "retryable": False},
                    )
                search_root = base_path
            search_pattern = relative
        if not search_pattern:
            return ToolResult(ToolStatus.ERROR, f"Invalid glob pattern: {args.pattern}", {"error_type": "glob_invalid", "retryable": True})
        # ripgrep backs Glob (like Claude Code) so brace expansion such as
        # **/*.{js,ts} and absolute patterns work; --sort=modified keeps the
        # newest-first contract cheap instead of stat-ing every file in Python.
        command = [
            "rg",
            "--files",
            "--color",
            "never",
            "--no-require-git",
            "--glob",
            search_pattern,
            "--sort=modified",
            "--no-ignore",
            "--hidden",
            str(search_root),
        ]
        process = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        stdout, stderr = await process.communicate()
        if process.returncode not in {0, 1, 2}:
            return ToolResult(ToolStatus.ERROR, stderr.decode("utf-8", errors="replace"), {"error_type": "glob_error", "retryable": False})
        matches: list[Path] = []
        for raw in stdout.decode("utf-8", errors="replace").splitlines():
            if not raw:
                continue
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = search_root / candidate
            resolved = candidate.resolve()
            if resolved.is_file() and not _glob_sensitive(resolved, self.effective_cwd(ctx)):
                matches.append(resolved)
        # rg --sort=modified lists oldest first; flip to newest first.
        matches.reverse()
        truncated = len(matches) > 100
        selected = matches[:100]
        values = [str(item) for item in selected]
        return ToolResult(ToolStatus.OK, "\n".join(values) or "[no matches]", {"path": str(root), "matches": values, "match_count": len(values), "truncated": truncated, "resource_id": target.resource_id})


def _glob_sensitive(path: Path, workspace: Path) -> bool:
    try:
        WorkspaceFileService(workspace).resolve(path, require_absolute=True)
    except (PermissionError, ValueError):
        return True
    return False


class GrepArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    pattern: str = Field(min_length=1, description="The ripgrep regex pattern to search for, e.g. 'log.*Error' or 'function\\s+\\w+'.")
    path: str | None = Field(
        default=None,
        description="The directory or file to search. Omit to search the current working directory. Must be an absolute path when provided.",
    )
    glob: str | None = Field(default=None, description="Filter files with a glob such as '*.js' or '**/*.tsx'.")
    type: str | None = Field(default=None, description="Filter by file type, e.g. 'js', 'py', 'rust'.")
    output_mode: str = Field(
        default="files_with_matches",
        validation_alias=AliasChoices("output_mode", "outputMode"),
        description="files_with_matches returns only file paths (default), content returns matching lines, count returns per-file match counts.",
    )
    case_insensitive: bool = Field(default=False, validation_alias=AliasChoices("case_insensitive", "caseInsensitive"), description="Search case-insensitively.")
    context: int = Field(default=0, ge=0, le=20, description="Lines of context around each match when output_mode is content.")
    head_limit: int | None = Field(
        default=None,
        ge=0,
        le=1000,
        validation_alias=AliasChoices("head_limit", "headLimit"),
        description="Limit results to the first N lines/entries, equivalent to '| head -N'. Works across all output modes. Defaults to 250 when unspecified. Pass 0 for unlimited.",
    )
    offset: int = Field(default=0, ge=0, description="Skip the first N results before applying head_limit, equivalent to '| tail -n +N | head -N'. Works across all output modes.")


class GrepTool(WorkspaceTool):
    name = "Grep"
    description = "Search file contents with ripgrep and return absolute paths or matching content."
    prompt_guidance = "Use Grep for content search (not grep or rg in Bash). It follows .gitignore; use Glob for filename search."
    args_model = GrepArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), path_arg="path")

    async def run(self, args: GrepArgs, ctx: ToolExecutionContext) -> ToolResult:
        if args.output_mode not in {"files_with_matches", "content", "count"}:
            return ToolResult(ToolStatus.ERROR, "output_mode must be files_with_matches, content, or count.", {"error_type": "validation_error", "retryable": True})
        root_value = args.path or str(self.effective_cwd(ctx))
        target, error = _target_or_error(self, root_value, ctx)
        if error is not None:
            return error
        assert target is not None
        if not target.absolute_path.exists():
            return ToolResult(
                ToolStatus.ERROR,
                _missing_file_message(str(target.absolute_path), target.absolute_path, self.effective_cwd(ctx)),
                {"error_type": "path_kind", "retryable": False},
            )
        # Stable file order is required for offset paging across invocations;
        # ripgrep's parallel traversal otherwise repeats/skips page entries.
        command = ["rg", "--sort", "path", "--color", "never", "--no-require-git", "--hidden", "--max-columns", "500"]
        # --hidden would surface VCS metadata and the AgentLab control directory
        # as noise; exclude them explicitly (ripgrep's --glob ! negation).
        for ignored_dir in (".git", ".svn", ".hg", ".bzr", ".jj", ".sl", ".agentlab"):
            command.extend(["--glob", f"!{ignored_dir}"])
        if args.case_insensitive:
            command.append("--ignore-case")
        if args.glob:
            command.extend(["--glob", args.glob])
        if args.type:
            command.extend(["--type", args.type])
        if args.output_mode == "files_with_matches":
            command.append("--files-with-matches")
        elif args.output_mode == "count":
            command.append("--count")
        else:
            command.extend(["--line-number", "--with-filename"])
            if args.context:
                command.extend(["--context", str(args.context)])
        # -e forces the pattern to be treated as a pattern even when it starts
        # with a dash (e.g. "-w"), instead of rg misreading it as a flag.
        command.extend(["-e", args.pattern, str(target.absolute_path)])
        process = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        stdout, stderr = await process.communicate()
        if process.returncode not in {0, 1}:
            return ToolResult(ToolStatus.ERROR, stderr.decode("utf-8", errors="replace"), {"error_type": "grep_error", "retryable": False})
        values = [line for line in stdout.decode("utf-8", errors="replace").splitlines() if line]
        if args.output_mode == "files_with_matches":
            values = [str(Path(item).resolve()) for item in values]
        effective_limit = args.head_limit if args.head_limit is not None else DEFAULT_GREP_HEAD_LIMIT
        if effective_limit > 0:
            paged = values[args.offset : args.offset + effective_limit]
            was_truncated = len(values) - args.offset > effective_limit
            applied_limit = effective_limit if was_truncated else None
        else:
            paged = values[args.offset :]
            applied_limit = None
        content = "\n".join(paged)
        clipped = len(content) > ctx.output_limit
        metadata = {
            "path": str(target.absolute_path),
            "matches": paged[:1000],
            "match_count": len(paged),
            "output_mode": args.output_mode,
            "truncated": clipped or applied_limit is not None,
            "resource_id": target.resource_id,
        }
        if applied_limit is not None:
            metadata["applied_limit"] = applied_limit
        if args.offset > 0:
            metadata["applied_offset"] = args.offset
        return ToolResult(ToolStatus.OK, content[: ctx.output_limit] or "[no matches]", metadata)
