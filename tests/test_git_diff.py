from __future__ import annotations

import subprocess
from pathlib import Path

import agentlab.workspace.git_diff as git_diff
from agentlab.workspace.git_diff import GitDiffService
from tests.conftest import init_git_repo


def _git(path: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=path, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def test_snapshot_combines_staged_unstaged_and_marks_untracked(tmp_path: Path) -> None:
    target = tmp_path / "tracked.py"
    target.write_text("value = 1\n", encoding="utf-8")
    init_git_repo(tmp_path)
    target.write_text("value = 2\n", encoding="utf-8")
    _git(tmp_path, "add", "tracked.py")
    target.write_text("value = 3\n", encoding="utf-8")
    (tmp_path / "new.txt").write_text("new\n", encoding="utf-8")

    service = GitDiffService(tmp_path)
    snapshot = service.snapshot()

    tracked = next(item for item in snapshot.files if item.path == "tracked.py")
    untracked = next(item for item in snapshot.files if item.path == "new.txt")
    assert snapshot.total_files == 2
    assert tracked.additions == tracked.deletions == 1
    assert untracked.is_untracked
    _, parsed, message = service.file_diff(tracked)
    assert not message
    assert parsed is not None
    assert any(line.text == "value = 3" for hunk in parsed.hunks for line in hunk.lines)


def test_snapshot_handles_binary_no_head_and_transient_states(tmp_path: Path) -> None:
    no_head = tmp_path / "no-head"
    no_head.mkdir()
    _git(no_head, "init")
    assert GitDiffService(no_head).snapshot().error == "Repository has no HEAD commit"

    binary = tmp_path / "binary"
    binary.mkdir()
    target = binary / "image.bin"
    target.write_bytes(b"\0first")
    init_git_repo(binary)
    target.write_bytes(b"\0second")
    service = GitDiffService(binary)
    item = next(item for item in service.snapshot().files if item.path == "image.bin")
    assert item.is_binary
    assert service.file_diff(item)[2] == "Binary file - cannot display diff"

    (binary / ".git" / "MERGE_HEAD").write_text("deadbeef\n", encoding="utf-8")
    assert "operation in progress" in GitDiffService(binary).snapshot().error


def test_snapshot_respects_file_patch_and_line_limits(tmp_path: Path, monkeypatch) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("a\n", encoding="utf-8")
    second.write_text("b\n", encoding="utf-8")
    init_git_repo(tmp_path)
    first.write_text("x\n", encoding="utf-8")
    second.write_text("y\n", encoding="utf-8")

    monkeypatch.setattr(git_diff, "MAX_FILES_FOR_DETAILS", 1)
    snapshot = GitDiffService(tmp_path).snapshot()
    assert snapshot.too_many_files
    assert snapshot.files == ()

    monkeypatch.setattr(git_diff, "MAX_FILES_FOR_DETAILS", 500)
    monkeypatch.setattr(git_diff, "MAX_FILE_PATCH_BYTES", 8)
    service = GitDiffService(tmp_path)
    item = next(item for item in service.snapshot().files if item.path == "first.txt")
    resolved, parsed, message = service.file_diff(item)
    assert resolved.is_large
    assert parsed is None
    assert "1 MB limit" in message

    monkeypatch.setattr(git_diff, "MAX_FILE_PATCH_BYTES", 1_000_000)
    monkeypatch.setattr(git_diff, "MAX_LINES_PER_FILE", 2)
    first.write_text("".join(f"changed {index}\n" for index in range(8)), encoding="utf-8")
    item = next(item for item in service.snapshot().files if item.path == "first.txt")
    resolved, parsed, message = service.file_diff(item)
    assert not message
    assert resolved.is_truncated
    assert parsed is not None
    assert sum(len(hunk.lines) for hunk in parsed.hunks) <= 2
