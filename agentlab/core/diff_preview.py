"""Read-only previews for file-writing tool calls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentlab.core.diff import DiffSet, build_diff_set, build_file_diff
from agentlab.permissions import resolve_workspace_path
from agentlab.tools.file_edits import plan_patch
from agentlab.tools.patch_format import PatchFormatError


@dataclass(slots=True)
class DiffPreview:
    """Best-effort structured preview for a pending file edit."""

    path: str
    review: DiffSet
    error: str | None = None

    @property
    def diff(self) -> str:
        return self.review.unified() or ("" if self.error else f"No changes for {self.path}")

    def to_payload(self) -> dict[str, object]:
        # Keep the old fields for existing session readers while new renderers
        # consume the versioned, structured representation.
        return {
            "path": self.path,
            "diff": self.diff,
            **self.review.to_payload(),
        }


def build_diff_preview(cwd: Path, tool_name: str, arguments: dict[str, Any]) -> DiffPreview | None:
    """Return a unified diff for write/edit tools without mutating files."""

    if tool_name == "apply_patch":
        try:
            changes = plan_patch(cwd.resolve(), str(arguments.get("patch") or ""))
        except PatchFormatError as exc:
            review = build_diff_set(source="tool_preview", files=[], error=str(exc))
            return DiffPreview(path=exc.path, review=review, error=str(exc))
        files = [
            build_file_diff(
                path=change.move_path or change.path,
                old_path=change.path if change.operation == "move" else None,
                before=change.old_content,
                after=change.new_content,
                before_exists=change.operation != "add",
                after_exists=change.operation != "delete",
                status="moved" if change.operation == "move" else None,
            )
            for change in changes
        ]
        return DiffPreview(path="(multiple files)", review=build_diff_set(source="tool_preview", files=files))

    if tool_name not in {"Write", "Edit", "NotebookEdit", "write_file", "edit_file"}:
        return None

    path_value = str(arguments.get("file_path") or "")
    if not path_value:
        review = build_diff_set(source="tool_preview", files=[], error="missing path")
        return DiffPreview(path="", review=review, error="missing path")

    try:
        path = resolve_workspace_path(cwd, path_value)
    except ValueError as exc:
        review = build_diff_set(source="tool_preview", files=[], error=str(exc))
        return DiffPreview(path=path_value, review=review, error=str(exc))

    old_text = ""
    before_exists = False
    if path.exists():
        if not path.is_file():
            error = f"not a file: {path_value}"
            return DiffPreview(path=path_value, review=build_diff_set(source="tool_preview", files=[], error=error), error=error)
        try:
            old_text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            error = "file is not valid UTF-8"
            return DiffPreview(path=path_value, review=build_diff_set(source="tool_preview", files=[], error=error), error=error)
        before_exists = True

    if tool_name in {"Write", "write_file"}:
        new_text = str(arguments.get("content", ""))
    else:
        old = str(arguments.get("old_string", ""))
        new = str(arguments.get("new_string", ""))
        replace_all = bool(arguments.get("replace_all", False))
        if old == "":
            error = "old cannot be empty"
            return DiffPreview(path=path_value, review=build_diff_set(source="tool_preview", files=[], error=error), error=error)
        count = old_text.count(old)
        if count == 0:
            error = "old text not found"
            return DiffPreview(path=path_value, review=build_diff_set(source="tool_preview", files=[], error=error), error=error)
        if count > 1 and not replace_all:
            error = f"old text matched {count} times"
            return DiffPreview(path=path_value, review=build_diff_set(source="tool_preview", files=[], error=error), error=error)
        new_text = old_text.replace(old, new, -1 if replace_all else 1)

    file = build_file_diff(
        path=path_value,
        before=old_text,
        after=new_text,
        before_exists=before_exists,
        after_exists=True,
    )
    return DiffPreview(path=path_value, review=build_diff_set(source="tool_preview", files=[file]))
