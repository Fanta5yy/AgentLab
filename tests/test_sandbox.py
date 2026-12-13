from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.session.session import SessionRuntime
from agentlab.workspace.worktree import GitWorktreeSandbox, SandboxError
from tests.conftest import init_git_repo


@pytest.mark.asyncio
async def test_worktree_sandbox_create_diff_apply_and_discard(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("old\n", encoding="utf-8")
    init_git_repo(tmp_path)
    session = SessionRuntime(tmp_path)
    sandbox = GitWorktreeSandbox(cwd=tmp_path, session=session, run_id="run-test")

    await sandbox.ensure_started()
    assert sandbox.active
    assert sandbox.path.exists()

    (sandbox.path / "app.py").write_text("new\n", encoding="utf-8")
    diff = await sandbox.diff()
    assert diff is not None
    assert diff.changed_files == ["app.py"]
    assert "-old" in diff.diff
    assert "+new" in diff.diff

    applied = await sandbox.apply("test")
    assert applied.changed_files == ["app.py"]
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "new\n"
    assert session.latest_apply_transaction() is not None

    await sandbox.discard()
    assert not sandbox.active
    assert not sandbox.path.exists()


@pytest.mark.asyncio
async def test_worktree_sandbox_rejects_unsupported_base(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    session = SessionRuntime(tmp_path)
    sandbox = GitWorktreeSandbox(cwd=tmp_path, session=session, run_id="run-test", worktree_base="origin")

    with pytest.raises(SandboxError, match="unsupported sandbox worktree base"):
        await sandbox.ensure_started()


@pytest.mark.asyncio
async def test_worktree_sandbox_requires_valid_head(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("old\n", encoding="utf-8")
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    session = SessionRuntime(tmp_path)
    sandbox = GitWorktreeSandbox(cwd=tmp_path, session=session, run_id="run-test")

    with pytest.raises(SandboxError, match="valid HEAD commit"):
        await sandbox.ensure_started()


@pytest.mark.asyncio
async def test_worktree_sandbox_reports_and_applies_pure_move(tmp_path: Path) -> None:
    (tmp_path / "old.txt").write_text("same\n", encoding="utf-8")
    init_git_repo(tmp_path)
    sandbox = GitWorktreeSandbox(cwd=tmp_path, session=SessionRuntime(tmp_path), run_id="run-move")

    await sandbox.ensure_started()
    (sandbox.path / "old.txt").rename(sandbox.path / "new.txt")
    diff = await sandbox.diff()

    assert diff is not None
    assert diff.review is not None
    assert diff.changed_files == ["new.txt", "old.txt"]
    assert [(item.status, item.old_path, item.path) for item in diff.review.files] == [("moved", "old.txt", "new.txt")]

    await sandbox.apply("move")
    assert not (tmp_path / "old.txt").exists()
    assert (tmp_path / "new.txt").read_text(encoding="utf-8") == "same\n"


@pytest.mark.asyncio
async def test_worktree_candidate_is_user_session_owned_preserves_mode_and_detects_drift(tmp_path: Path) -> None:
    import os

    script = tmp_path / "script.sh"
    script.write_text("echo old\n", encoding="utf-8")
    script.chmod(0o755)
    init_git_repo(tmp_path)
    session = SessionRuntime(tmp_path)
    sandbox = GitWorktreeSandbox(cwd=tmp_path, session=session, run_id="run-mode")

    await sandbox.ensure_started()
    assert sandbox.path.is_relative_to(session.session_dir)
    candidate = sandbox.path / "script.sh"
    candidate.write_text("echo new\n", encoding="utf-8")
    candidate.chmod(0o755)
    applied = await sandbox.apply("preserve mode")

    assert applied.changed_files == ["script.sh"]
    assert script.read_text(encoding="utf-8") == "echo new\n"
    assert os.stat(script).st_mode & 0o777 == 0o755

    await sandbox.discard()
    sandbox = GitWorktreeSandbox(cwd=tmp_path, session=session, run_id="run-drift")
    await sandbox.ensure_started()
    (sandbox.path / "script.sh").write_text("echo candidate\n", encoding="utf-8")
    script.write_text("echo external\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="workspace changed before apply"):
        await sandbox.apply("must not overwrite drift")
    await sandbox.discard()
