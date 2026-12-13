"""Parser and in-memory application engine for AgentLab patches."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


class PatchFormatError(ValueError):
    def __init__(self, message: str, *, error_type: str = "patch_invalid", path: str = "", hunk_index: int | None = None) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.path = path
        self.hunk_index = hunk_index


@dataclass(slots=True)
class PatchHunk:
    lines: list[str]
    index: int


@dataclass(slots=True)
class PatchOperation:
    operation: str
    path: str
    hunks: list[PatchHunk] = field(default_factory=list)
    move_path: str = ""


def _validate_relative_path(raw: str) -> str:
    value = raw.strip().replace("\\", "/")
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts or value.startswith("/"):
        raise PatchFormatError(f"patch path must be workspace-relative: {raw}", error_type="patch_path_invalid", path=raw)
    return "/".join(part for part in path.parts if part not in {"."})


def parse_patch(text: str) -> list[PatchOperation]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.splitlines()
    if not lines or lines[0].strip() != "*** Begin Patch" or lines[-1].strip() != "*** End Patch":
        raise PatchFormatError("patch must start with *** Begin Patch and end with *** End Patch")

    operations: list[PatchOperation] = []
    current: PatchOperation | None = None
    hunk_lines: list[str] = []
    hunk_index = 0

    def finish_hunk() -> None:
        nonlocal hunk_lines, hunk_index
        if current is not None and hunk_lines:
            current.hunks.append(PatchHunk(hunk_lines, hunk_index))
            hunk_lines = []
            hunk_index += 1

    def finish_operation() -> None:
        nonlocal current, hunk_index
        finish_hunk()
        if current is not None:
            if current.operation in {"update", "move"} and not current.hunks:
                raise PatchFormatError(f"{current.operation} operation has no hunks", path=current.path)
            operations.append(current)
        current = None
        hunk_index = 0

    for raw in lines[1:-1]:
        line = raw.rstrip("\n")
        if line.startswith("*** Add File: "):
            finish_operation()
            current = PatchOperation("add", _validate_relative_path(line.removeprefix("*** Add File: ")))
            continue
        if line.startswith("*** Delete File: "):
            finish_operation()
            current = PatchOperation("delete", _validate_relative_path(line.removeprefix("*** Delete File: ")))
            continue
        if line.startswith("*** Update File: "):
            finish_operation()
            current = PatchOperation("update", _validate_relative_path(line.removeprefix("*** Update File: ")))
            continue
        if line.startswith("*** Move to: "):
            if current is None or current.operation != "update":
                raise PatchFormatError("*** Move to must follow an update file header")
            current.operation = "move"
            current.move_path = _validate_relative_path(line.removeprefix("*** Move to: "))
            continue
        if line.startswith("@@"):
            finish_hunk()
            if current is None or current.operation not in {"update", "move"}:
                raise PatchFormatError("hunk must follow an update or move header")
            continue
        if current is None:
            if line.strip():
                raise PatchFormatError(f"unexpected patch content: {line}")
            continue
        if line == "" and hunk_lines:
            continue
        if current.operation == "add":
            if not line.startswith("+"):
                raise PatchFormatError("added file content must start with +", path=current.path)
            hunk_lines.append(line)
        elif current.operation in {"update", "move"}:
            if not line or line[0] not in {" ", "+", "-"}:
                raise PatchFormatError("hunk lines must start with space, +, or -", path=current.path)
            hunk_lines.append(line)

    finish_operation()
    if not operations:
        raise PatchFormatError("patch contains no file operations", error_type="patch_empty")
    seen: set[str] = set()
    for operation in operations:
        targets = [operation.path]
        if operation.move_path:
            targets.append(operation.move_path)
        for target in targets:
            if target in seen:
                raise PatchFormatError(f"patch contains duplicate path: {target}", error_type="patch_duplicate_path", path=target)
            seen.add(target)
    return operations


def _apply_hunks(content: str, hunks: list[PatchHunk], path: str) -> str:
    current = content
    for hunk in hunks:
        before = []
        for line in hunk.lines:
            if line.startswith(" ") or line.startswith("-"):
                before.append(line[1:])
        old_block = "\n".join(before)
        new_block = "\n".join([line[1:] for line in hunk.lines if line.startswith(" ") or line.startswith("+")])
        if old_block and old_block not in current:
            raise PatchFormatError(f"patch context does not match {path}", error_type="patch_context_mismatch", path=path, hunk_index=hunk.index)
        if old_block:
            count = current.count(old_block)
            if count != 1:
                raise PatchFormatError(f"patch context is ambiguous in {path}", error_type="patch_context_ambiguous", path=path, hunk_index=hunk.index)
            current = current.replace(old_block, new_block, 1)
        elif hunk.lines:
            raise PatchFormatError(f"patch hunk has no context in {path}", error_type="patch_context_mismatch", path=path, hunk_index=hunk.index)
    return current


def apply_operations(operations: list[PatchOperation], contents: dict[str, str], exists: set[str]) -> dict[str, str | None]:
    """Validate and apply all operations in memory. No filesystem mutation occurs."""
    result = dict(contents)
    present = set(exists)
    for operation in operations:
        path = operation.path
        if operation.operation == "add":
            if path in present:
                raise PatchFormatError(f"file already exists: {path}", error_type="patch_target_exists", path=path)
            lines = [line[1:] for hunk in operation.hunks for line in hunk.lines]
            result[path] = "\n".join(lines)
            present.add(path)
            continue
        if path not in present:
            raise PatchFormatError(f"file not found: {path}", error_type="patch_target_missing", path=path)
        old = result.get(path, "")
        if operation.operation == "delete":
            result[path] = None
            present.remove(path)
            continue
        updated = _apply_hunks(old, operation.hunks, path)
        if operation.operation == "move":
            target = operation.move_path
            if target in present:
                raise PatchFormatError(f"move target already exists: {target}", error_type="patch_target_exists", path=target)
            result[path] = None
            result[target] = updated
            present.remove(path)
            present.add(target)
        else:
            result[path] = updated
    return result
