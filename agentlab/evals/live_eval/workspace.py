"""Fresh detached worktrees from reproducible, evaluator-owned fixture repos."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess

from agentlab.evals.live_eval.catalog import LiveCase


def git(cwd: Path, *args: str, input: str | None = None) -> str:
    # Do not inherit caller indexes, hooks, global filters, or signing settings.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_AUTHOR_NAME="AgentLab Fixture", GIT_COMMITTER_NAME="AgentLab Fixture",
               GIT_AUTHOR_EMAIL="fixture@agentlab.local", GIT_COMMITTER_EMAIL="fixture@agentlab.local",
               GIT_AUTHOR_DATE="2000-01-01T00:00:00+00:00", GIT_COMMITTER_DATE="2000-01-01T00:00:00+00:00")
    return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false", *args],
                          cwd=cwd, input=input, check=True, capture_output=True, text=True,
                          errors="replace", env=env, timeout=30).stdout


def fixture_digest(case: LiveCase) -> str:
    digest = hashlib.sha256()
    for path in sorted((case.root / "fixture").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(str(path.relative_to(case.root / "fixture")).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def prepare(case: LiveCase, repo: Path, workspace: Path) -> str:
    # Both paths are newly allocated per attempt; never reset a user's checkout.
    shutil.copytree(case.root / "fixture", repo, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    tree = git(repo, "write-tree").strip()
    baseline = git(repo, "commit-tree", tree, input="live_eval fixture baseline\n").strip()
    git(repo, "update-ref", "refs/heads/fixture", baseline)
    workspace.parent.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "add", "-q", "--detach", str(workspace), baseline)
    return baseline


def changes(workspace: Path, baseline: str) -> tuple[str, list[str]]:
    tracked = git(workspace, "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", baseline)
    untracked = git(workspace, "ls-files", "--others", "-z")  # Includes ignored files.
    def generated(path: str) -> bool:
        return "__pycache__" in Path(path).parts and path.endswith(".pyc")
    new = sorted(path for path in untracked.split("\0") if path and not generated(path))
    paths = sorted({path for path in tracked.split("\0") if path} | set(new))
    diff = git(workspace, "diff", "--no-ext-diff", "--no-color", "--binary", baseline)
    for path in new:
        proc = subprocess.run(["git", "diff", "--no-ext-diff", "--no-color", "--binary", "--no-index", "--", os.devnull, path],
                              cwd=workspace, capture_output=True, text=True, errors="replace", timeout=30)
        if proc.returncode not in (0, 1):
            raise RuntimeError("无法导出新增文件 diff")
        diff += proc.stdout
    return diff, paths


def snapshot(workspace: Path, destination: Path) -> None:
    for path in workspace.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"验收拒绝符号链接：{path.relative_to(workspace)}")
    shutil.copytree(workspace, destination, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
