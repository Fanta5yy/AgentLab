"""Transactional file editing tools and shared file-change helpers."""

from __future__ import annotations

import difflib
import hashlib
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from agentlab.permissions import ToolCapability
from agentlab.tools.base import ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.filesystem import WorkspaceTool
from agentlab.tools.patch_format import PatchFormatError, PatchOperation, apply_operations, parse_patch


@dataclass(slots=True)
class FileSnapshot:
    path: str
    exists: bool
    is_file: bool
    encoding: str = "utf-8"
    has_bom: bool = False
    line_ending: str = "\n"
    content: str = ""
    sha256: str = ""
    raw_bytes: bytes = b""


@dataclass(slots=True)
class FileChange:
    path: str
    operation: str
    old_content: str
    new_content: str
    additions: int
    deletions: int
    diff: str
    move_path: str = ""


class ApplyPatchArgs(BaseModel):
    patch: str = Field(min_length=1, description="AgentLab file patch enclosed by Begin Patch and End Patch markers.")


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _read_text(path: Path, display_path: str) -> FileSnapshot:
    if not path.exists():
        return FileSnapshot(display_path, False, False)
    if not path.is_file():
        return FileSnapshot(display_path, True, False)
    raw = path.read_bytes()
    if b"\0" in raw[:4096]:
        raise PatchFormatError(f"Cannot edit binary file: {display_path}", error_type="binary_file", path=display_path)
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    try:
        text = raw[3:].decode("utf-8") if has_bom else raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PatchFormatError(f"File is not valid UTF-8: {display_path}", error_type="invalid_utf8", path=display_path) from exc
    line_ending = "\r\n" if "\r\n" in text else "\n"
    return FileSnapshot(display_path, True, True, has_bom=has_bom, line_ending=line_ending, content=text, sha256=_hash_text(text), raw_bytes=raw)


def _normalize_for_write(text: str, snapshot: FileSnapshot) -> str:
    if snapshot.line_ending == "\r\n":
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
    return text


def _diff(path: str, old: str, new: str) -> tuple[str, int, int]:
    rows = list(difflib.ndiff(old.splitlines(), new.splitlines()))
    additions = sum(1 for row in rows if row.startswith("+ "))
    deletions = sum(1 for row in rows if row.startswith("- "))
    diff = "\n".join(difflib.unified_diff(old.splitlines(), new.splitlines(), fromfile=f"a/{path}", tofile=f"b/{path}", lineterm=""))
    return diff or f"No changes for {path}", additions, deletions


def _operation_changes(operations: list[PatchOperation], before: dict[str, FileSnapshot], after: dict[str, str | None]) -> list[FileChange]:
    changes: list[FileChange] = []
    for operation in operations:
        old = before[operation.path].content if before[operation.path].exists else ""
        value = after.get(operation.path)
        if operation.operation == "move":
            value = after.get(operation.move_path)
        new = value or ""
        diff, additions, deletions = _diff(operation.path, old, new)
        changes.append(FileChange(operation.path, operation.operation, old, new, additions, deletions, diff, operation.move_path))
    return changes


def plan_patch(cwd: Path, patch: str) -> list[FileChange]:
    """Parse and validate a patch without mutating the filesystem."""
    operations = parse_patch(patch)
    before: dict[str, FileSnapshot] = {}
    contents: dict[str, str] = {}
    exists: set[str] = set()
    for operation in operations:
        for relative in filter(None, (operation.path, operation.move_path)):
            if relative in before:
                continue
            target = (cwd / relative).resolve()
            try:
                target.relative_to(cwd.resolve())
            except ValueError as exc:
                raise PatchFormatError(f"path escapes workspace: {relative}", error_type="patch_path_invalid", path=relative) from exc
            snapshot = _read_text(target, relative)
            before[relative] = snapshot
            if snapshot.exists:
                exists.add(relative)
            if snapshot.is_file:
                contents[relative] = snapshot.content
    for operation in operations:
        if operation.operation != "add" and not before[operation.path].is_file:
            raise PatchFormatError(f"Path is not a regular file: {operation.path}", error_type="path_kind", path=operation.path)
    after = apply_operations(operations, contents, exists)
    return _operation_changes(operations, before, after)


class ApplyPatchTool(WorkspaceTool):
    name = "apply_patch"
    description = "Apply an atomic multi-file AgentLab patch after validating every operation and hunk."
    args_model = ApplyPatchArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        needs_checkpoint=True,
        capabilities=(ToolCapability.WRITE_WORKSPACE,),
        permission_subject="Edit",
        destructive=False,
    )

    def checkpoint_targets(self, args: ApplyPatchArgs) -> list[str]:
        try:
            operations = parse_patch(args.patch)
        except PatchFormatError:
            return []
        targets: list[str] = []
        for operation in operations:
            targets.append(operation.path)
            if operation.move_path:
                targets.append(operation.move_path)
        return targets

    async def run(self, args: ApplyPatchArgs, ctx: ToolExecutionContext) -> ToolResult:
        try:
            operations = parse_patch(args.patch)
            cwd = self.effective_cwd(ctx)
            before: dict[str, FileSnapshot] = {}
            contents: dict[str, str] = {}
            exists: set[str] = set()
            for operation in operations:
                for relative in filter(None, (operation.path, operation.move_path)):
                    if relative in before:
                        continue
                    target = self.resolve_for_context(relative, ctx)
                    snapshot = _read_text(target, relative)
                    before[relative] = snapshot
                    if snapshot.exists:
                        exists.add(relative)
                    if snapshot.is_file:
                        contents[relative] = snapshot.content
            for operation in operations:
                if operation.operation != "add" and not before[operation.path].is_file:
                    raise PatchFormatError(f"Path is not a regular file: {operation.path}", error_type="path_kind", path=operation.path)
            after = apply_operations(operations, contents, exists)
            changes = _operation_changes(operations, before, after)
            try:
                for operation in operations:
                    if operation.operation == "move":
                        source = self.resolve_for_context(operation.path, ctx)
                        target = self.resolve_for_context(operation.move_path, ctx)
                        if source.exists():
                            source.unlink()
                        value = after.get(operation.move_path)
                    else:
                        target = self.resolve_for_context(operation.path, ctx)
                        value = after.get(operation.path)
                    if value is None:
                        if target.exists():
                            target.unlink()
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    snapshot = before.get(operation.path, FileSnapshot(operation.path, False, False))
                    target.write_text(_normalize_for_write(value, snapshot), encoding="utf-8", newline="")
                    if snapshot.has_bom:
                        raw = target.read_bytes()
                        target.write_bytes(b"\xef\xbb\xbf" + raw)
            except OSError as exc:
                for relative, snapshot in before.items():
                    target = self.resolve_for_context(relative, ctx)
                    if snapshot.exists and snapshot.is_file:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(snapshot.raw_bytes)
                    elif target.exists() and target.is_file():
                        target.unlink()
                raise PatchFormatError(f"patch write failed and was rolled back: {exc}", error_type="patch_write_failed") from exc
            summary = [f"{change.operation[0].upper()} {change.move_path or change.path}" for change in changes]
            metadata = {
                "files_modified": [change.move_path or change.path for change in changes],
                "file_changes": [
                    {
                        "path": change.path,
                        "operation": change.operation,
                        "move_path": change.move_path,
                        "additions": change.additions,
                        "deletions": change.deletions,
                        "sha256_before": _hash_text(change.old_content) if change.old_content else "",
                        "sha256_after": _hash_text(change.new_content) if change.new_content else "",
                    }
                    for change in changes
                ],
                "diff": "\n".join(change.diff for change in changes),
                "patch_id": _hash_text(args.patch),
                "diagnostics": {},
            }
            return ToolResult(ToolStatus.OK, "Applied patch successfully.\n\n" + "\n".join(summary), metadata)
        except PatchFormatError as exc:
            metadata = {
                "error_type": exc.error_type,
                "retryable": exc.error_type not in {"patch_path_invalid", "binary_file", "invalid_utf8"},
                "path": exc.path,
                "hunk_index": exc.hunk_index,
                "recommended_next_action": "Read the file again and regenerate the patch." if exc.path else "Regenerate the patch using AgentLab format.",
            }
            return ToolResult(ToolStatus.ERROR, str(exc), metadata)
        except ValueError as exc:
            return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "path_escape", "retryable": False})
