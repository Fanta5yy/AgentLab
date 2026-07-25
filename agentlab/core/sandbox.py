"""Git worktree sandbox for isolated file edits."""

from __future__ import annotations

import asyncio
import hashlib
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from agentlab.core.diff import DiffSet, build_diff_set, build_file_diff
from agentlab.permissions import resolve_workspace_path, shell_policy_report
from agentlab.session_runtime import SessionRuntime


WRITE_TOOLS = {"write_file", "edit_file", "apply_patch"}


class SandboxError(RuntimeError):
    """Raised when sandbox setup, diff, apply, or cleanup fails."""


@dataclass(slots=True)
class SandboxDiff:
    sandbox_id: str
    sandbox_path: str
    diff: str
    changed_files: list[str]
    binary_files: list[str] = field(default_factory=list)
    review: DiffSet | None = None


@dataclass(slots=True)
class SandboxApplyResult:
    transaction_id: str
    changed_files: list[str]


@dataclass(slots=True, frozen=True)
class _SandboxChange:
    path: str
    status: str
    old_path: str | None = None


def _candidate_differs(change: _SandboxChange, workspace: Path, candidate: Path) -> bool:
    before = workspace / (change.old_path or change.path)
    after = candidate / change.path
    before_exists = before.exists() and before.is_file()
    after_exists = after.exists() and after.is_file()
    if before_exists != after_exists:
        return True
    if not before_exists:
        return False
    return before.read_bytes() != after.read_bytes() or (change.old_path is not None and change.old_path != change.path)


def tool_targets(tool_name: str, arguments: dict) -> list[str]:
    if tool_name in WRITE_TOOLS:
        if tool_name == "apply_patch":
            from agentlab.tools.patch_format import PatchFormatError, parse_patch

            try:
                operations = parse_patch(str(arguments.get("patch") or ""))
            except PatchFormatError:
                return []
            targets: list[str] = []
            for operation in operations:
                targets.append(operation.path)
                if operation.move_path:
                    targets.append(operation.move_path)
            return targets
        path = str(arguments.get("file_path") or "")
        return [path] if path else []
    return []


def should_use_sandbox(tool_name: str, arguments: dict | None = None, *, permission_mode=None, run_config=None, cwd: Path | None = None) -> bool:
    if tool_name in WRITE_TOOLS:
        return True
    if tool_name == "run_shell":
        command = str((arguments or {}).get("command", ""))
        if permission_mode is None or cwd is None:
            return False
        return shell_policy_report(command=command, mode=permission_mode, cwd=cwd, run_config=run_config).workspace_write
    return False


class GitWorktreeSandbox:
    def __init__(self, *, cwd: Path, session: SessionRuntime, run_id: str, worktree_base: str = "head") -> None:
        self.cwd = cwd.resolve()
        self.session = session
        self.run_id = run_id
        self.worktree_base = worktree_base
        self.sandbox_id = f"wts-{run_id[:12]}"
        # A worktree contains executable repository files.  Keep it in the
        # user-owned session store rather than under a project-controlled
        # .agentlab directory, where symlinks/config changes could influence
        # cleanup or candidate validation.
        self.path = (session.session_dir / "worktrees" / self.sandbox_id).resolve()
        self.active = False
        self._locked = False
        self._baseline_versions: dict[str, dict[str, object]] = {}

    async def ensure_started(self) -> None:
        if self.active:
            return
        if self.worktree_base != "head":
            raise SandboxError(f"unsupported sandbox worktree base: {self.worktree_base}")
        self._assert_git_repository()
        await self._assert_valid_head()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            shutil.rmtree(self.path)
        await self._git(self.cwd, "worktree", "add", "--detach", str(self.path), "HEAD")
        await self._overlay_workspace_baseline()
        try:
            await self._git(self.cwd, "worktree", "lock", "--reason", "AgentLab active sandbox", str(self.path))
            self._locked = True
        except SandboxError:
            self._locked = False
        self.active = True

    async def prepare_tool(self, tool_name: str, arguments: dict, *, permission_mode=None, run_config=None) -> None:
        if should_use_sandbox(tool_name, arguments, permission_mode=permission_mode, run_config=run_config, cwd=self.cwd):
            self._assert_git_repository()
            await self.ensure_started()

    async def _overlay_workspace_baseline(self) -> None:
        """Seed the candidate from the current workspace, including dirty files."""

        tracked = await self._git(self.cwd, "ls-files", "-z")
        untracked = await self._git(self.cwd, "ls-files", "--others", "--exclude-standard", "-z")
        for relative in {item for item in (tracked + untracked).split("\0") if item}:
            source = self.cwd / relative
            target = self.path / relative
            if any(part in {".git", ".agentlab", ".venv", "node_modules", "__pycache__"} for part in Path(relative).parts):
                continue
            if source.exists() and source.is_file():
                info = source.stat()
                self._baseline_versions[relative] = {
                    "exists": True,
                    "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "mode": info.st_mode & 0o777,
                }
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            else:
                self._baseline_versions[relative] = {"exists": False, "sha256": "", "mode": 0o600}
                target.unlink(missing_ok=True)

    def baseline_for(self, paths: list[str]) -> dict[str, dict[str, object]]:
        """Return the start-of-sandbox CAS records needed for candidate apply."""

        return {
            path: dict(self._baseline_versions.get(path, {"exists": False, "sha256": "", "mode": 0o600}))
            for path in paths
        }

    def tool_cwd(self, default: Path) -> Path:
        return self.path if self.active else default

    def _assert_clean_target(self, target: str) -> None:
        if not target:
            return
        path = resolve_workspace_path(self.cwd, target)
        relative = str(path.relative_to(self.cwd))
        dirty = _dirty_paths(self.cwd)
        if relative in dirty:
            raise SandboxError(f"workspace file has uncommitted changes: {relative}")

    def _assert_git_repository(self) -> None:
        if not (self.cwd / ".git").exists():
            raise SandboxError("git worktree sandbox requires a git repository")

    async def _assert_valid_head(self) -> None:
        try:
            await self._git(self.cwd, "rev-parse", "--verify", "HEAD")
        except SandboxError as exc:
            raise SandboxError("git worktree sandbox requires a valid HEAD commit") from exc

    async def diff(self) -> SandboxDiff | None:
        if not self.active:
            return None
        changes = [change for change in await self._changes() if _candidate_differs(change, self.cwd, self.path)]
        changed = _apply_paths(changes)
        if not changes:
            review = build_diff_set(source="sandbox", files=[])
            return SandboxDiff(self.sandbox_id, str(self.path), "", [], [], review)
        binary: list[str] = []
        files = []
        for change in changes:
            before_rel = change.old_path or change.path
            main_path = self.cwd / before_rel
            sandbox_path = self.path / change.path
            before_exists = main_path.exists() and main_path.is_file()
            after_exists = sandbox_path.exists() and sandbox_path.is_file()
            if (before_exists and _is_binary(main_path)) or (after_exists and _is_binary(sandbox_path)):
                binary.extend(_apply_paths([change]))
                continue
            before = main_path.read_text(encoding="utf-8", errors="replace") if before_exists else ""
            after = sandbox_path.read_text(encoding="utf-8", errors="replace") if after_exists else ""
            files.append(
                build_file_diff(
                    path=change.path,
                    old_path=change.old_path,
                    before=before,
                    after=after,
                    before_exists=before_exists,
                    after_exists=after_exists,
                    status=change.status if change.status in {"added", "deleted", "modified", "moved"} else None,
                )
            )
        review = build_diff_set(source="sandbox", files=files)
        return SandboxDiff(self.sandbox_id, str(self.path), review.unified(), changed, sorted(set(binary)), review)

    async def changed_files(self) -> list[str]:
        diff = await self.diff()
        return diff.changed_files if diff is not None else []

    async def _changes(self) -> list[_SandboxChange]:
        """List workspace changes without Git's human-oriented porcelain parsing."""

        tracked = await self._git(self.path, "diff", "--name-status", "--no-renames", "HEAD")
        changes: list[_SandboxChange] = []
        for line in tracked.splitlines():
            status, separator, path = line.partition("\t")
            if not separator or not path:
                continue
            normalized = {"A": "added", "D": "deleted", "M": "modified"}.get(status[:1])
            if normalized:
                changes.append(_SandboxChange(path, normalized))
        untracked = await self._git(self.path, "ls-files", "--others", "--exclude-standard")
        known = {item.path for item in changes}
        for path in untracked.splitlines():
            if path and path not in known:
                changes.append(_SandboxChange(path, "added"))
        return _pair_moves(changes, self.cwd, self.path)

    async def verify(self, commands: tuple[str, ...], *, run_config=None, permission_mode=None) -> str:
        if not commands:
            return ""
        from agentlab.tools.base import ToolExecutionContext
        from agentlab.tools.base import ToolStatus
        from agentlab.tools.filesystem import RunShellArgs, RunShellTool

        await self.ensure_started()
        outputs: list[str] = []
        ctx = ToolExecutionContext(
            run_id=self.run_id,
            session_id=self.session.session_id,
            session=self.session,
            run_config=run_config,
            permission_mode=permission_mode,
            sandbox=self,
        )
        shell = RunShellTool(self.cwd)
        for command in commands:
            result = await shell.run(
                RunShellArgs(
                    command=command,
                    purpose="Verify sandbox changes before applying them",
                    expected_effect="Run the configured verification command inside the sandbox worktree",
                ),
                ctx,
            )
            text = result.content
            outputs.append(text)
            if result.status != ToolStatus.OK:
                raise SandboxError("sandbox verification failed\n" + "\n\n".join(outputs))
        return "\n\n".join(outputs)

    async def apply(self, label: str) -> SandboxApplyResult:
        """Apply through the same byte-preserving CAS transaction as main edits."""

        from agentlab.core.file_mutations import (
            FileMutationError,
            MutationFile,
            PreparedMutation,
            ReadStateCache,
            commit_prepared,
            snapshot_file,
        )

        diff = await self.diff()
        if diff is None or not diff.changed_files:
            return SandboxApplyResult("", [])
        files: list[MutationFile] = []
        for relative in diff.changed_files:
            before = snapshot_file(self.cwd, relative, allow_binary=True)
            expected = self.baseline_for([relative])[relative]
            if bool(expected.get("exists")) != before.version.exists or (
                before.version.exists and str(expected.get("sha256") or "") != before.version.sha256
            ):
                raise SandboxError(f"workspace changed before apply: {relative}")
            after = snapshot_file(self.path, relative, allow_binary=True)
            files.append(
                MutationFile(
                    relative,
                    self.cwd / relative,
                    before,
                    after.raw_bytes if after.version.exists else None,
                    after.text,
                    "update" if before.version.exists and after.version.exists else "add" if after.version.exists else "delete",
                    after_mode=after.mode if after.version.exists else None,
                )
            )
        plan = PreparedMutation(
            f"candidate-{self.sandbox_id}",
            "apply_agent_candidate",
            tuple(files),
            diff.review or build_diff_set(source="sandbox", files=[]),
            self.cwd,
        )
        try:
            tx_id = commit_prepared(plan, session=self.session, read_cache=ReadStateCache())
        except FileMutationError as exc:
            raise SandboxError(str(exc)) from exc
        return SandboxApplyResult(tx_id, diff.changed_files)

    async def discard(self) -> None:
        if not self.active:
            return
        if self._locked:
            try:
                await self._git(self.cwd, "worktree", "unlock", str(self.path))
            except SandboxError:
                pass
            self._locked = False
        try:
            await self._git(self.cwd, "worktree", "remove", "--force", str(self.path))
        except SandboxError:
            if self.path.exists():
                shutil.rmtree(self.path, ignore_errors=True)
        self.active = False

    async def _git(self, cwd: Path, *args: str) -> str:
        process = await asyncio.create_subprocess_exec(
            "git",
            *args,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        if process.returncode != 0:
            message = stderr.decode("utf-8", errors="replace").strip() or stdout.decode("utf-8", errors="replace").strip()
            raise SandboxError(message or f"git {' '.join(args)} failed")
        return stdout.decode("utf-8", errors="replace")


def _dirty_paths(cwd: Path) -> set[str]:
    process = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if process.returncode != 0:
        raise SandboxError(process.stderr.strip() or "git status failed")
    dirty: set[str] = set()
    for line in process.stdout.splitlines():
        if not line.strip() or len(line) < 4:
            continue
        rel = line[3:].strip()
        if " -> " in rel:
            old, new = rel.split(" -> ", 1)
            dirty.add(old.strip())
            dirty.add(new.strip())
        else:
            dirty.add(rel)
    return dirty


def _is_binary(path: Path) -> bool:
    try:
        return b"\0" in path.read_bytes()[:4096]
    except OSError:
        return False


def _apply_paths(changes: list[_SandboxChange]) -> list[str]:
    paths: list[str] = []
    for change in changes:
        if change.old_path:
            paths.append(change.old_path)
        paths.append(change.path)
    return sorted(dict.fromkeys(paths))


def _pair_moves(changes: list[_SandboxChange], cwd: Path, sandbox_path: Path) -> list[_SandboxChange]:
    """Recognize pure delete/add moves so the review keeps source-path context.

    Git cannot classify an untracked destination as a rename. Pair only exact
    text matches; everything else remains an explicit delete plus add.
    """

    additions = [item for item in changes if item.status == "added"]
    deletions = [item for item in changes if item.status == "deleted"]
    consumed: set[str] = set()
    moves: dict[str, _SandboxChange] = {}
    for deleted in deletions:
        source = cwd / deleted.path
        if not source.is_file() or _is_binary(source):
            continue
        try:
            before = source.read_bytes()
        except OSError:
            continue
        for added in additions:
            if added.path in consumed:
                continue
            target = sandbox_path / added.path
            try:
                if target.is_file() and not _is_binary(target) and target.read_bytes() == before:
                    moves[deleted.path] = _SandboxChange(added.path, "moved", old_path=deleted.path)
                    consumed.add(added.path)
                    break
            except OSError:
                continue
    result: list[_SandboxChange] = []
    for change in changes:
        if change.status == "deleted" and change.path in moves:
            result.append(moves[change.path])
        elif change.status == "added" and change.path in consumed:
            continue
        else:
            result.append(change)
    return result


def _hash_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()
