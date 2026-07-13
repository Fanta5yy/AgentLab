"""Structured, renderer-agnostic text diffs for AgentLab runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal


DiffLineKind = Literal["context", "added", "deleted"]
DiffStatus = Literal["added", "deleted", "modified", "moved"]


@dataclass(slots=True, frozen=True)
class DiffLine:
    """One displayed source line with coordinates on each side of a diff."""

    kind: DiffLineKind
    text: str
    old_line: int | None = None
    new_line: int | None = None
    no_newline: bool = False

    def to_payload(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "text": self.text,
            "old_line": self.old_line,
            "new_line": self.new_line,
            "no_newline": self.no_newline,
        }


@dataclass(slots=True, frozen=True)
class DiffHunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[DiffLine, ...]

    def to_payload(self) -> dict[str, object]:
        return {
            "old_start": self.old_start,
            "old_count": self.old_count,
            "new_start": self.new_start,
            "new_count": self.new_count,
            "lines": [line.to_payload() for line in self.lines],
        }


@dataclass(slots=True, frozen=True)
class DiffFile:
    path: str
    status: DiffStatus
    additions: int
    deletions: int
    hunks: tuple[DiffHunk, ...]
    old_path: str | None = None

    def to_payload(self) -> dict[str, object]:
        return {
            "path": self.path,
            "old_path": self.old_path,
            "status": self.status,
            "additions": self.additions,
            "deletions": self.deletions,
            "hunks": [hunk.to_payload() for hunk in self.hunks],
        }


@dataclass(slots=True, frozen=True)
class DiffSet:
    """A stable event payload for one tool preview or sandbox review."""

    source: Literal["tool_preview", "sandbox"]
    files: tuple[DiffFile, ...] = ()
    error: str | None = None
    schema_version: int = 2

    @property
    def additions(self) -> int:
        return sum(item.additions for item in self.files)

    @property
    def deletions(self) -> int:
        return sum(item.deletions for item in self.files)

    @property
    def is_empty(self) -> bool:
        return not self.files

    def to_payload(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "files": [item.to_payload() for item in self.files],
            "error": self.error,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "DiffSet | None":
        """Decode the versioned event payload; legacy raw patches stay in TUI."""

        if int(payload.get("schema_version") or 0) != 2:
            return None
        source = str(payload.get("source") or "tool_preview")
        if source not in {"tool_preview", "sandbox"}:
            return None
        files: list[DiffFile] = []
        for item in payload.get("files") or []:
            if not isinstance(item, dict):
                continue
            status = str(item.get("status") or "modified")
            if status not in {"added", "deleted", "modified", "moved"}:
                status = "modified"
            hunks: list[DiffHunk] = []
            for hunk in item.get("hunks") or []:
                if not isinstance(hunk, dict):
                    continue
                lines: list[DiffLine] = []
                for line in hunk.get("lines") or []:
                    if not isinstance(line, dict):
                        continue
                    kind = str(line.get("kind") or "context")
                    if kind not in {"context", "added", "deleted"}:
                        kind = "context"
                    lines.append(
                        DiffLine(
                            kind,  # type: ignore[arg-type]
                            str(line.get("text") or ""),
                            _optional_int(line.get("old_line")),
                            _optional_int(line.get("new_line")),
                            bool(line.get("no_newline", False)),
                        )
                    )
                hunks.append(
                    DiffHunk(
                        int(hunk.get("old_start") or 0),
                        int(hunk.get("old_count") or 0),
                        int(hunk.get("new_start") or 0),
                        int(hunk.get("new_count") or 0),
                        tuple(lines),
                    )
                )
            files.append(
                DiffFile(
                    str(item.get("path") or "(unknown file)"),
                    status,  # type: ignore[arg-type]
                    int(item.get("additions") or 0),
                    int(item.get("deletions") or 0),
                    tuple(hunks),
                    str(item["old_path"]) if item.get("old_path") else None,
                )
            )
        return cls(source, tuple(files), str(payload["error"]) if payload.get("error") else None)

    def unified(self) -> str:
        return "\n".join(part for item in self.files if (part := unified_file(item)))


@dataclass(slots=True, frozen=True)
class _SourceLine:
    text: str
    no_newline: bool


def build_file_diff(
    *,
    path: str,
    before: str,
    after: str,
    before_exists: bool = True,
    after_exists: bool = True,
    old_path: str | None = None,
    status: DiffStatus | None = None,
    context_lines: int = 3,
) -> DiffFile | None:
    """Build a line-addressable diff without relying on a rendered patch parser."""

    old_lines = _split_source_lines(before)
    new_lines = _split_source_lines(after)
    if before_exists == after_exists and before == after and old_path in {None, path}:
        return None

    resolved_status = status or _status_for(before_exists, after_exists, old_path, path)
    matcher = SequenceMatcher(None, [line.text for line in old_lines], [line.text for line in new_lines], autojunk=False)
    hunks: list[DiffHunk] = []
    additions = 0
    deletions = 0
    for group in matcher.get_grouped_opcodes(context_lines):
        old_start = group[0][1] + 1
        new_start = group[0][3] + 1
        old_end = group[-1][2]
        new_end = group[-1][4]
        rows: list[DiffLine] = []
        for tag, old_from, old_to, new_from, new_to in group:
            if tag == "equal":
                for offset, source in enumerate(old_lines[old_from:old_to]):
                    rows.append(DiffLine("context", source.text, old_from + offset + 1, new_from + offset + 1, source.no_newline))
                continue
            if tag in {"replace", "delete"}:
                for offset, source in enumerate(old_lines[old_from:old_to]):
                    rows.append(DiffLine("deleted", source.text, old_from + offset + 1, None, source.no_newline))
                    deletions += 1
            if tag in {"replace", "insert"}:
                for offset, source in enumerate(new_lines[new_from:new_to]):
                    rows.append(DiffLine("added", source.text, None, new_from + offset + 1, source.no_newline))
                    additions += 1
        hunks.append(DiffHunk(old_start, old_end - group[0][1], new_start, new_end - group[0][3], tuple(rows)))

    return DiffFile(path, resolved_status, additions, deletions, tuple(hunks), old_path)


def build_diff_set(
    *,
    source: Literal["tool_preview", "sandbox"],
    files: list[DiffFile | None],
    error: str | None = None,
) -> DiffSet:
    return DiffSet(source=source, files=tuple(item for item in files if item is not None), error=error)


def unified_file(diff: DiffFile) -> str:
    old_path = diff.old_path or diff.path
    lines = [f"--- a/{old_path}", f"+++ b/{diff.path}"]
    for hunk in diff.hunks:
        lines.append(f"@@ -{_range(hunk.old_start, hunk.old_count)} +{_range(hunk.new_start, hunk.new_count)} @@")
        for line in hunk.lines:
            prefix = {"context": " ", "added": "+", "deleted": "-"}[line.kind]
            lines.append(prefix + line.text)
            if line.no_newline:
                lines.append("\\ No newline at end of file")
    return "\n".join(lines)


def _range(start: int, count: int) -> str:
    if count == 1:
        return str(start)
    if count == 0:
        return f"{max(start - 1, 0)},0"
    return f"{start},{count}"


def _status_for(before_exists: bool, after_exists: bool, old_path: str | None, path: str) -> DiffStatus:
    if old_path and old_path != path:
        return "moved"
    if not before_exists and after_exists:
        return "added"
    if before_exists and not after_exists:
        return "deleted"
    return "modified"


def _split_source_lines(value: str) -> list[_SourceLine]:
    if not value:
        return []
    lines = value.splitlines()
    has_terminal_newline = value.endswith(("\n", "\r"))
    return [_SourceLine(line, index == len(lines) - 1 and not has_terminal_newline) for index, line in enumerate(lines)]


def _optional_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
