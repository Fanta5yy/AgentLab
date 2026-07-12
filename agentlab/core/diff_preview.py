"""Read-only previews for file-writing tool calls."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentlab.permissions import resolve_workspace_path
from agentlab.tools.file_edits import plan_patch
from agentlab.tools.patch_format import PatchFormatError


@dataclass(slots=True)
class DiffPreview:
    """Best-effort unified diff for a pending file edit."""

    path: str
    diff: str
    error: str | None = None


def build_diff_preview(cwd: Path, tool_name: str, arguments: dict[str, Any]) -> DiffPreview | None:
    """Return a unified diff for write/edit tools without mutating files."""

    if tool_name == "apply_patch":
        try:
            changes = plan_patch(cwd.resolve(), str(arguments.get("patch") or ""))
        except PatchFormatError as exc:
            return DiffPreview(path=exc.path, diff="", error=str(exc))
        diff = "\n".join(change.diff for change in changes)
        return DiffPreview(path="(multiple files)", diff=diff or "No changes", error=None)

    if tool_name not in {"write_file", "edit_file"}:
        return None

    path_value = str(arguments.get("path") or "")
    if not path_value:
        return DiffPreview(path="", diff="", error="missing path")

    try:
        path = resolve_workspace_path(cwd, path_value)
    except ValueError as exc:
        return DiffPreview(path=path_value, diff="", error=str(exc))

    old_text = ""
    if path.exists():
        if not path.is_file():
            return DiffPreview(path=path_value, diff="", error=f"not a file: {path_value}")
        try:
            old_text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return DiffPreview(path=path_value, diff="", error="file is not valid UTF-8")

    if tool_name == "write_file":
        new_text = str(arguments.get("content", ""))
    else:
        old = str(arguments.get("old", ""))
        new = str(arguments.get("new", ""))
        replace_all = bool(arguments.get("replace_all", False))
        if old == "":
            return DiffPreview(path=path_value, diff="", error="old cannot be empty")
        count = old_text.count(old)
        if count == 0:
            return DiffPreview(path=path_value, diff="", error="old text not found")
        if count > 1 and not replace_all:
            return DiffPreview(path=path_value, diff="", error=f"old text matched {count} times")
        new_text = old_text.replace(old, new, -1 if replace_all else 1)

    diff_lines = difflib.unified_diff(
        old_text.splitlines(),
        new_text.splitlines(),
        fromfile=f"a/{path_value}",
        tofile=f"b/{path_value}",
        lineterm="",
    )
    diff = "\n".join(diff_lines)
    if not diff:
        diff = f"No changes for {path_value}"
    return DiffPreview(path=path_value, diff=diff)
