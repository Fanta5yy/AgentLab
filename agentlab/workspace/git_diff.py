"""Read-only Git diff snapshots for the TUI review surface.

The service deliberately uses parameterized Git subprocesses instead of the
agent shell.  It never stages, restores, or otherwise mutates repository state.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from agentlab.workspace.diff import DiffFile, DiffHunk, DiffLine

GIT_TIMEOUT_SECONDS = 5
MAX_FILES_FOR_DETAILS = 500
MAX_VISIBLE_FILES = 50
MAX_FILE_PATCH_BYTES = 1_000_000
MAX_LINES_PER_FILE = 400


@dataclass(frozen=True, slots=True)
class GitDiffFile:
    path: str
    additions: int
    deletions: int
    status: str = "modified"
    old_path: str | None = None
    is_binary: bool = False
    is_untracked: bool = False
    is_large: bool = False
    is_truncated: bool = False


@dataclass(frozen=True, slots=True)
class GitDiffSnapshot:
    files: tuple[GitDiffFile, ...] = ()
    additions: int = 0
    deletions: int = 0
    total_files: int = 0
    error: str = ""
    too_many_files: bool = False

    @property
    def is_available(self) -> bool:
        return not self.error


class GitDiffService:
    """Build a Claude Code-style ``git diff HEAD`` projection for one workspace."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()

    def snapshot(self) -> GitDiffSnapshot:
        inside = self._run("rev-parse", "--is-inside-work-tree")
        if inside.returncode != 0 or inside.stdout.strip() != b"true":
            return GitDiffSnapshot(error="Not a Git repository")
        head = self._run("rev-parse", "--verify", "HEAD")
        if head.returncode != 0:
            return GitDiffSnapshot(error="Repository has no HEAD commit")
        if self._is_transient_state():
            return GitDiffSnapshot(error="Git operation in progress; diff is temporarily unavailable")

        numstat = self._run("diff", "--no-ext-diff", "--find-renames", "--numstat", "-z", "HEAD")
        if numstat.returncode != 0:
            return GitDiffSnapshot(error=_git_error(numstat))
        name_status = self._run("diff", "--no-ext-diff", "--find-renames", "--name-status", "-z", "HEAD")
        if name_status.returncode != 0:
            return GitDiffSnapshot(error=_git_error(name_status))
        files = _parse_numstat(numstat.stdout, _parse_name_status(name_status.stdout))
        untracked = self._run("ls-files", "--others", "--exclude-standard", "-z")
        if untracked.returncode == 0:
            files.extend(GitDiffFile(path, 0, 0, status="added", is_untracked=True) for path in _nul_items(untracked.stdout))

        additions = sum(item.additions for item in files)
        deletions = sum(item.deletions for item in files)
        total_files = len(files)
        if total_files > MAX_FILES_FOR_DETAILS:
            return GitDiffSnapshot(additions=additions, deletions=deletions, total_files=total_files, too_many_files=True)
        return GitDiffSnapshot(
            files=tuple(sorted(files, key=lambda item: item.path)[:MAX_VISIBLE_FILES]),
            additions=additions,
            deletions=deletions,
            total_files=total_files,
        )

    def file_diff(self, item: GitDiffFile) -> tuple[GitDiffFile, DiffFile | None, str]:
        """Load one textual file diff lazily after the user enters detail view."""

        if item.is_untracked:
            return item, None, "Untracked file - Git has no HEAD diff to display"
        if item.is_binary:
            return item, None, "Binary file - cannot display diff"
        result = self._run("diff", "--no-ext-diff", "--no-color", "--unified=3", "HEAD", "--", item.path)
        if result.returncode != 0:
            return item, None, _git_error(result)
        if len(result.stdout) > MAX_FILE_PATCH_BYTES:
            return replace(item, is_large=True), None, "Large file - diff exceeds 1 MB limit"
        parsed = parse_unified_file(result.stdout.decode("utf-8", errors="replace"), item)
        if parsed is None:
            return item, None, "No diff content"
        line_count = sum(len(hunk.lines) for hunk in parsed.hunks)
        if line_count > MAX_LINES_PER_FILE:
            parsed = _truncate_file(parsed, MAX_LINES_PER_FILE)
            item = replace(item, is_truncated=True)
        return item, parsed, ""

    def _run(self, *args: str) -> subprocess.CompletedProcess[bytes]:
        try:
            return subprocess.run(
                ["git", "--no-optional-locks", *args],
                cwd=self.cwd,
                capture_output=True,
                timeout=GIT_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return subprocess.CompletedProcess(["git", *args], 1, b"", str(exc).encode("utf-8", errors="replace"))

    def _is_transient_state(self) -> bool:
        git_dir = self._run("rev-parse", "--git-dir")
        if git_dir.returncode != 0:
            return False
        root = Path(git_dir.stdout.decode("utf-8", errors="replace").strip())
        if not root.is_absolute():
            root = self.cwd / root
        return any(
            (root / marker).exists()
            for marker in ("MERGE_HEAD", "REBASE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-apply", "rebase-merge")
        )


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_unified_file(value: str, item: GitDiffFile) -> DiffFile | None:
    """Parse one Git patch into the existing renderer-agnostic diff model."""

    hunks: list[DiffHunk] = []
    current: list[DiffLine] = []
    old_start = old_count = new_start = new_count = 0
    old_line = new_line = 0
    in_hunk = False

    def finish() -> None:
        nonlocal current
        if current:
            hunks.append(DiffHunk(old_start, old_count, new_start, new_count, tuple(current)))
        current = []

    for raw in value.splitlines():
        match = _HUNK.match(raw)
        if match is not None:
            finish()
            in_hunk = True
            old_start = int(match.group(1))
            old_count = int(match.group(2) or "1")
            new_start = int(match.group(3))
            new_count = int(match.group(4) or "1")
            old_line, new_line = old_start, new_start
            continue
        if not in_hunk:
            continue
        if raw.startswith("\\ No newline"):
            if current:
                current[-1] = replace(current[-1], no_newline=True)
            continue
        if raw.startswith(" "):
            current.append(DiffLine("context", raw[1:], old_line, new_line))
            old_line += 1
            new_line += 1
        elif raw.startswith("-") and not raw.startswith("---"):
            current.append(DiffLine("deleted", raw[1:], old_line, None))
            old_line += 1
        elif raw.startswith("+") and not raw.startswith("+++"):
            current.append(DiffLine("added", raw[1:], None, new_line))
            new_line += 1
    finish()
    if not hunks:
        return None
    additions = sum(1 for hunk in hunks for line in hunk.lines if line.kind == "added")
    deletions = sum(1 for hunk in hunks for line in hunk.lines if line.kind == "deleted")
    status = item.status if item.status in {"added", "deleted", "modified", "moved"} else "modified"
    return DiffFile(item.path, status, additions, deletions, tuple(hunks), item.old_path)


def _parse_numstat(value: bytes, statuses: dict[str, tuple[str, str | None]]) -> list[GitDiffFile]:
    result: list[GitDiffFile] = []
    fields = _nul_items(value)
    index = 0
    while index < len(fields):
        header = fields[index]
        index += 1
        parts = header.split("\t", 2)
        if len(parts) != 3:
            continue
        added, removed, path = parts
        old_path: str | None = None
        if not path and index + 1 < len(fields):
            old_path, path = fields[index : index + 2]
            index += 2
        if not path:
            continue
        binary = added == "-" or removed == "-"
        raw_status, status_old_path = statuses.get(path, ("M", old_path))
        result.append(
            GitDiffFile(
                path,
                0 if binary else int(added or "0"),
                0 if binary else int(removed or "0"),
                status=_diff_status(raw_status),
                old_path=status_old_path or old_path,
                is_binary=binary,
            )
        )
    return result


def _parse_name_status(value: bytes) -> dict[str, tuple[str, str | None]]:
    fields = _nul_items(value)
    result: dict[str, tuple[str, str | None]] = {}
    index = 0
    while index < len(fields):
        raw_status = fields[index]
        index += 1
        if not raw_status or index >= len(fields):
            continue
        code = raw_status[:1]
        if code in {"R", "C"} and index + 1 < len(fields):
            old_path, path = fields[index : index + 2]
            index += 2
            result[path] = (raw_status, old_path)
            continue
        path = fields[index]
        index += 1
        result[path] = (raw_status, None)
    return result


def _diff_status(raw_status: str) -> str:
    code = raw_status[:1]
    if code == "A":
        return "added"
    if code == "D":
        return "deleted"
    if code in {"R", "C"}:
        return "moved"
    return "modified"


def _nul_items(value: bytes) -> list[str]:
    return [item.decode("utf-8", errors="replace") for item in value.split(b"\0") if item]


def _truncate_file(file: DiffFile, maximum: int) -> DiffFile:
    remaining = maximum
    hunks: list[DiffHunk] = []
    for hunk in file.hunks:
        if remaining <= 0:
            break
        lines = hunk.lines[:remaining]
        hunks.append(DiffHunk(hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count, lines))
        remaining -= len(lines)
    return replace(file, hunks=tuple(hunks))


def _git_error(result: subprocess.CompletedProcess[bytes]) -> str:
    detail = result.stderr.decode("utf-8", errors="replace").strip()
    return detail or "git diff failed"
