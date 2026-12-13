"""文件读取、分页和读取版本检查。"""

from __future__ import annotations

import io
import json
import stat
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from agentlab.security.models import ToolCapability
from agentlab.tools.base import ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.files.common import (
    BLOCKED_DEVICE_PATHS,
    WorkspaceTool,
    _missing_file_message,
    _snapshot_target,
    _target_or_error,
)
from agentlab.tools.files.edit import _mutation_error_result
from agentlab.workspace.files import FileTarget
from agentlab.workspace.mutations import FileMutationError, FileVersion, ReadReceipt, ReadStateCache

SMALL_FILE_READ_BYTES = 50 * 1024
MAX_READ_BYTES = 80_000
MAX_READ_LINES = 2000
MAX_LINE_CHARS = 2000


# Claude Code's dedup stub: return it when the same range was already read and
# the file is unchanged, so the model refers to the earlier tool_result instead
# of paying for a duplicate read.
FILE_UNCHANGED_STUB = "File unchanged since last read. The content from the earlier Read tool_result in this conversation is still current — refer to that instead of re-reading."

_EMPTY_FILE_WARNING = "<system-reminder>Warning: the file exists but the contents are empty.</system-reminder>"
_SHORTER_THAN_OFFSET_WARNING = "<system-reminder>Warning: the file exists but is shorter than the provided offset ({offset}). The file has {total} lines.</system-reminder>"


class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_path: str
    offset: int = Field(default=0, ge=0)
    limit: int | None = Field(default=None, ge=1, le=MAX_READ_LINES)

    def requests_implicit_full_read(self) -> bool:
        return not (self.model_fields_set & {"offset", "limit"})


class ReadFileTool(WorkspaceTool):
    name = "read_file"
    description = "Read a text file within the current workspace with line numbers."
    prompt_guidance = (
        "Use this before editing a file. A write to an existing file requires one complete, current read. "
        "The default response is limited to 2000 lines; paged or truncated reads do not authorize edits."
    )
    args_model = ReadFileArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), path_arg="file_path")

    async def run(self, args: ReadFileArgs, ctx: ToolExecutionContext) -> ToolResult:
        cache = ctx.read_state if isinstance(ctx.read_state, ReadStateCache) else ReadStateCache()
        ctx.read_state = cache
        target, error = _target_or_error(self, args.file_path, ctx, require_absolute=False)
        if error is not None:
            return error
        assert target is not None
        blocked = _blocked_device_error(target)
        if blocked is not None:
            return blocked
        try:
            snapshot = _snapshot_target(target, allow_binary=False)
        except FileMutationError as exc:
            return _mutation_error_result(exc)
        if not snapshot.version.exists:
            return ToolResult(ToolStatus.ERROR, f"File not found: {args.file_path}", {"error_type": "path_kind", "retryable": False})
        lines = snapshot.text.splitlines()
        if snapshot.text.endswith("\n"):
            # splitlines intentionally omits the synthetic line after a terminal newline.
            total_lines = len(lines)
        else:
            total_lines = len(lines)
        page_limit = args.limit if args.limit is not None else MAX_READ_LINES
        selected = lines[args.offset : args.offset + page_limit]
        rendered = "\n".join(f"{args.offset + index + 1:6d}\u2192{line}" for index, line in enumerate(selected))
        has_more = args.offset + len(selected) < total_lines
        result_truncated = len(rendered) > ctx.output_limit
        if result_truncated:
            rendered = rendered[: ctx.output_limit].rstrip() + "\n[truncated_for_model]"
        complete = args.requests_implicit_full_read() and not has_more and not result_truncated
        cache.register(ReadReceipt(snapshot.version, complete, ctx.tool_call_id))
        next_offset = args.offset + len(selected) if has_more else None
        if has_more:
            rendered += f"\n[truncated: next_offset={next_offset}]"
        display_path = target.relative_path or str(target.absolute_path)
        return ToolResult(
            ToolStatus.OK,
            rendered,
            {
                "files_read": [display_path],
                "path": display_path,
                "resource_id": target.resource_id,
                "offset": args.offset,
                "limit": args.limit,
                "next_offset": next_offset,
                "total_lines": total_lines,
                "truncated": has_more or result_truncated,
                "complete_read": complete,
                "version": snapshot.version.summary(),
                "content_version": snapshot.version.sha256,
            },
        )


class ReadArgs(BaseModel):
    """Claude Code compatible, absolute-path read contract."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    file_path: str = Field(
        description=(
            "The absolute path to the file to read. Prefer a path returned by "
            "Glob or Grep over guessing; the file must exist before Read can return content."
        )
    )
    offset: int = Field(default=1, ge=1, description="1-indexed line to start reading from; use the previous result's next_offset to continue.")
    limit: int = Field(default=MAX_READ_LINES, ge=1, le=MAX_READ_LINES, description="Maximum lines to return in one call.")
    pages: str | None = Field(default=None, description="PDF page range to read, e.g. '1-3' or '2,4'.")


class ReadTool(WorkspaceTool):
    name = "Read"
    description = "Read an absolute workspace file with line numbers. Supports text, images, PDFs, and Jupyter notebooks."
    prompt_guidance = "Use Read for file contents (not cat, head, or tail). file_path must be absolute. Use offset/limit to continue a truncated text read."
    args_model = ReadArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), path_arg="file_path")

    async def run(self, args: ReadArgs, ctx: ToolExecutionContext) -> ToolResult:
        target, error = _target_or_error(self, args.file_path, ctx)
        if error is not None:
            return error
        assert target is not None
        if not target.absolute_path.exists():
            return ToolResult(
                ToolStatus.ERROR,
                _missing_file_message(str(target.absolute_path), target.absolute_path, self.effective_cwd(ctx)),
                {"error_type": "path_kind", "retryable": False, "path": str(target.absolute_path)},
            )
        if target.absolute_path.is_dir():
            return ToolResult(ToolStatus.ERROR, f"Read requires a file, not a directory: {target.absolute_path}", {"error_type": "path_kind", "retryable": False, "recommended_next_action": "Use Bash with ls for directory contents, or Glob for recursive discovery."})
        suffix = target.absolute_path.suffix.lower()
        if suffix == ".ipynb":
            return self._read_notebook(target, ctx)
        if suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff"}:
            return self._read_media(target, ctx, "image")
        if suffix == ".pdf":
            return self._read_pdf(target, args.pages, ctx)
        blocked = _blocked_device_error(target)
        if blocked is not None:
            return blocked
        cache = ctx.read_state if isinstance(ctx.read_state, ReadStateCache) else ReadStateCache()
        ctx.read_state = cache
        explicit_offset = "offset" in args.model_fields_set
        try:
            snapshot = _snapshot_target(target, allow_binary=False)
        except FileMutationError as exc:
            if exc.error_type == "file_too_large":
                if not explicit_offset:
                    return ToolResult(
                        ToolStatus.ERROR,
                        f"{exc} Use offset and limit to page through this file instead of reading it whole.",
                        {
                            "error_type": "file_too_large",
                            "retryable": True,
                            "recommended_next_action": "Read with an explicit offset and limit to page through the large file.",
                        },
                    )
                return self._read_large_text_page(target, args, ctx, cache)
            return _mutation_error_result(exc)
        if not snapshot.version.exists:
            return ToolResult(
                ToolStatus.ERROR,
                _missing_file_message(str(target.absolute_path), target.absolute_path, self.effective_cwd(ctx)),
                {"error_type": "path_kind", "retryable": False},
            )
        binary = _binary_file_error(target.absolute_path, str(target.absolute_path))
        if binary is not None:
            binary.metadata["recommended_next_action"] = "Use Read for a supported image or PDF, or choose a text file."
            return binary
        lines = snapshot.text.splitlines()
        start = args.offset - 1
        page = lines[start : start + args.limit]
        display_path = str(target.absolute_path)
        return _text_read_result(
            cache,
            snapshot.version,
            page,
            len(lines),
            args,
            ctx,
            display_path=display_path,
            resource_id=target.resource_id,
            explicit_offset=explicit_offset,
        )

    def _read_large_text_page(
        self,
        target: FileTarget,
        args: ReadArgs,
        ctx: ToolExecutionContext,
        cache: ReadStateCache,
    ) -> ToolResult:
        display_path = str(target.absolute_path)
        version_path = target.relative_path or display_path
        version, page, total = _stream_text_page(
            target.absolute_path,
            offset=args.offset,
            limit=args.limit,
            version_path=version_path,
        )
        return _text_read_result(
            cache,
            version,
            page,
            total,
            args,
            ctx,
            display_path=display_path,
            resource_id=target.resource_id,
            explicit_offset=True,
        )

    def _read_notebook(self, target: FileTarget, ctx: ToolExecutionContext) -> ToolResult:
        try:
            notebook = json.loads(target.absolute_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return ToolResult(ToolStatus.ERROR, f"Cannot parse notebook: {exc}", {"error_type": "notebook_parse", "retryable": False})
        rows: list[str] = []
        for index, cell in enumerate(notebook.get("cells") or []):
            cell_id = str(cell.get("id") or index)
            source = "".join(cell.get("source") or [])
            rows.append(f"Cell {index + 1} ({cell.get('cell_type', 'unknown')}, id={cell_id}):\n{source}")
        content = "\n\n".join(rows)
        clipped = len(content) > ctx.output_limit
        return ToolResult(ToolStatus.OK, content[: ctx.output_limit] + ("\n[truncated_for_model]" if clipped else ""), {"files_read": [str(target.absolute_path)], "path": str(target.absolute_path), "resource_id": target.resource_id, "notebook": True, "content_version": _sha256_file(target.absolute_path), "truncated": clipped})

    def _read_media(self, target: FileTarget, ctx: ToolExecutionContext, kind: str) -> ToolResult:
        data = target.absolute_path.read_bytes()
        artifact_ref = ""
        if ctx.session is not None:
            artifact = ctx.session.artifacts.put(data, media_type=f"image/{target.absolute_path.suffix.lstrip('.')}", display_name=target.absolute_path.name)
            artifact_ref = f"artifacts/{artifact.sha256}"
        return ToolResult(ToolStatus.OK, f"[{kind}: {target.absolute_path.name}]", {"files_read": [str(target.absolute_path)], "path": str(target.absolute_path), "resource_id": target.resource_id, "content_version": _sha256_file(target.absolute_path), "artifact_ref": artifact_ref, "content_blocks": [{"type": "image", "artifact_ref": artifact_ref, "path": str(target.absolute_path)}]})

    def _read_pdf(self, target: FileTarget, pages: str | None, ctx: ToolExecutionContext) -> ToolResult:
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(target.absolute_path))
            wanted = _parse_pdf_pages(pages, len(reader.pages))
            content = "\n\n".join(f"Page {index + 1}:\n{reader.pages[index].extract_text() or ''}" for index in wanted)
        except Exception as exc:
            return ToolResult(ToolStatus.ERROR, f"Cannot extract PDF text: {exc}", {"error_type": "pdf_parse", "retryable": False})
        clipped = len(content) > ctx.output_limit
        return ToolResult(ToolStatus.OK, content[: ctx.output_limit] + ("\n[truncated_for_model]" if clipped else ""), {"files_read": [str(target.absolute_path)], "path": str(target.absolute_path), "resource_id": target.resource_id, "content_version": _sha256_file(target.absolute_path), "pdf_pages": pages or "all", "truncated": clipped})


def _parse_pdf_pages(value: str | None, count: int) -> list[int]:
    if not value:
        return list(range(count))
    pages: set[int] = set()
    for part in value.split(","):
        start_text, _, end_text = part.strip().partition("-")
        start = max(1, int(start_text))
        end = max(start, int(end_text)) if end_text else start
        pages.update(range(start - 1, min(count, end)))
    return sorted(pages)


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _blocked_device_error(target: FileTarget) -> ToolResult | None:
    """Reject device paths that would hang the process if read as text.

    Path-only check (no I/O), mirroring Claude Code. Devices outside this
    blocklist (e.g. /dev/disk0) fall through to the regular-file guard in
    snapshot_file, which rejects them as path_kind.
    """
    if str(target.absolute_path) in BLOCKED_DEVICE_PATHS:
        return ToolResult(
            ToolStatus.ERROR,
            f"Cannot read device file: {target.absolute_path}",
            {"error_type": "device_file", "retryable": False},
        )
    return None


def _same_read_version(expected: FileVersion, actual: FileVersion) -> bool:
    """Version equality for Read dedup.

    Unlike same_version (which only compares sha256), this also handles weak
    versions from the large-file streaming path, where hashing the whole file
    would cost a second full read. Weak versions carry an empty sha256 and fall
    back to (size, mtime_ns, inode).
    """
    if expected.sha256 and actual.sha256:
        return expected.sha256 == actual.sha256
    return (expected.size, expected.mtime_ns, expected.inode) == (
        actual.size,
        actual.mtime_ns,
        actual.inode,
    )


def _stream_text_page(
    path: Path,
    *,
    offset: int,
    limit: int,
    version_path: str,
) -> tuple[FileVersion, list[str], int]:
    """Stream one line page from a large file without buffering the whole file.

    Only reached when explicit offset/limit paging is requested for a file beyond
    the buffered-read byte cap. Returns a weak FileVersion (empty sha256 — hashing
    would cost a second full read) plus the selected lines and total line count.

    utf-16 is deliberately unsupported here: its 2-byte newlines fragment line
    splitting, so such files fail closed with a friendly error. Binary is
    detected inline (NUL probe on each line, zero extra I/O).
    """
    try:
        info = path.stat()
    except OSError as exc:
        raise FileMutationError(f"Cannot stat file: {path}", error_type="path_kind", path=str(path)) from exc
    if not stat.S_ISREG(info.st_mode):
        raise FileMutationError(f"Path is not a regular file: {path}", error_type="path_kind", path=str(path))
    try:
        raw_prefix = path.open("rb").read(4)
    except OSError as exc:
        raise FileMutationError(f"Cannot read file: {path}", error_type="path_kind", path=str(path)) from exc
    encoding = "utf-8"
    if raw_prefix.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
    elif raw_prefix.startswith(b"\xff\xfe") or raw_prefix.startswith(b"\xfe\xff"):
        raise FileMutationError(
            f"UTF-16 files larger than the read limit cannot be paged: {path}",
            error_type="unsupported_encoding",
            path=str(path),
        )
    selected: list[str] = []
    total = 0
    line_ending = "\n"
    try:
        with io.open(path, "r", encoding=encoding, newline="") as handle:
            for raw_line in handle:
                total += 1
                if total == 1 and "\r\n" in raw_line:
                    line_ending = "\r\n"
                if total < offset:
                    continue
                if len(selected) >= limit:
                    continue
                line = raw_line.rstrip("\n\r")
                if "\x00" in line:
                    raise FileMutationError(f"Cannot read binary file as text: {path}", error_type="binary_file", path=str(path))
                selected.append(line)
    except FileMutationError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise FileMutationError(f"Cannot read file: {path}", error_type="path_kind", path=str(path)) from exc
    version = FileVersion(version_path, True, "", info.st_size, info.st_mtime_ns, info.st_ino, encoding, line_ending)
    return version, selected, total


def _text_read_result(
    cache: ReadStateCache,
    version: FileVersion,
    page_lines: list[str],
    total_lines: int,
    args: ReadArgs,
    ctx: ToolExecutionContext,
    *,
    display_path: str,
    resource_id: str,
    explicit_offset: bool,
) -> ToolResult:
    """Render one text read result and stamp the read receipt.

    Shared by the buffered path (<=32MiB) and the streaming large-file path.
    Centralizes the empty-file / out-of-bounds warnings, the dedup stub, and the
    complete_read semantics so both paths behave identically.
    """
    # Empty file: the whole (empty) content was seen; still a complete read so
    # a subsequent Write that overwrites the empty file stays authorized.
    if total_lines == 0:
        cache.register(ReadReceipt(version, True, ctx.tool_call_id, args.offset, args.limit))
        return ToolResult(
            ToolStatus.OK,
            _EMPTY_FILE_WARNING,
            {
                "files_read": [display_path],
                "path": display_path,
                "resource_id": resource_id,
                "offset": args.offset,
                "limit": args.limit,
                "next_offset": None,
                "total_lines": 0,
                "truncated": False,
                "complete_read": True,
                "version": version.summary(),
                "content_version": version.sha256,
            },
        )
    # Explicit offset past EOF: nothing was read, so this is NOT a complete read
    # and must not authorize an edit.
    if explicit_offset and args.offset > total_lines:
        cache.register(ReadReceipt(version, False, ctx.tool_call_id, args.offset, args.limit))
        return ToolResult(
            ToolStatus.OK,
            _SHORTER_THAN_OFFSET_WARNING.format(offset=args.offset, total=total_lines),
            {
                "files_read": [display_path],
                "path": display_path,
                "resource_id": resource_id,
                "offset": args.offset,
                "limit": args.limit,
                "next_offset": None,
                "total_lines": total_lines,
                "truncated": False,
                "complete_read": False,
                "version": version.summary(),
                "content_version": version.sha256,
            },
        )
    # Dedup: same explicit range, same epoch, file unchanged -> point the model
    # at the earlier tool_result instead of paying for a duplicate read. Only
    # paged reads participate (prior.offset is None for Edit/Write receipts).
    prior = cache.get(version.path)
    if (
        explicit_offset
        and prior is not None
        and prior.offset is not None
        and prior.offset == args.offset
        and prior.limit == args.limit
        and prior.epoch == cache.epoch
        and _same_read_version(prior.version, version)
    ):
        cache.register(ReadReceipt(version, prior.complete, ctx.tool_call_id, args.offset, args.limit))
        return ToolResult(
            ToolStatus.OK,
            FILE_UNCHANGED_STUB,
            {
                "files_read": [display_path],
                "path": display_path,
                "resource_id": resource_id,
                "deduplicated": True,
                "complete_read": prior.complete,
                "total_lines": total_lines,
                "truncated": False,
                "version": version.summary(),
                "content_version": version.sha256,
            },
        )
    start = args.offset - 1
    rendered = "\n".join(f"{start + index + 1:6d}→{line[:MAX_LINE_CHARS]}" for index, line in enumerate(page_lines))
    next_offset = args.offset + len(page_lines) if start + len(page_lines) < total_lines else None
    clipped = len(rendered) > ctx.output_limit
    if clipped:
        rendered = rendered[: ctx.output_limit].rstrip() + "\n[truncated_for_model]"
    if next_offset is not None:
        rendered += f"\n[truncated: use offset={next_offset}]"
    complete = next_offset is None and not clipped
    cache.register(ReadReceipt(version, complete, ctx.tool_call_id, args.offset, args.limit))
    return ToolResult(
        ToolStatus.OK,
        rendered,
        {
            "files_read": [display_path],
            "path": display_path,
            "resource_id": resource_id,
            "offset": args.offset,
            "limit": args.limit,
            "next_offset": next_offset,
            "total_lines": total_lines,
            "truncated": next_offset is not None or clipped,
            "complete_read": complete,
            "version": version.summary(),
            "content_version": version.sha256,
        },
    )
