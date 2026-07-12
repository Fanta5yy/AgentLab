"""Git worktree sandbox for isolated file edits."""

from __future__ import annotations

import asyncio
import difflib
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from agentlab.permissions import resolve_workspace_path, shell_policy_report
from agentlab.session import ApplyTransactionFile, SessionStore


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


@dataclass(slots=True)
class SandboxApplyResult:
    transaction_id: str
    changed_files: list[str]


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
        path = str(arguments.get("path") or "")
        return [path] if path else []
    return []


def should_use_sandbox(tool_name: str, arguments: dict | None = None, *, permission_mode=None, run_config=None, cwd: Path | None = None) -> bool:
    if tool_name in WRITE_TOOLS:
        return True
    if tool_name == "run_shell":
        command = str((arguments or {}).get("command", ""))
        if permission_mode is None or cwd is None:
            return False
        return shell_policy_report(command=command, mode=permission_mode, cwd=cwd, run_config=run_config).needs_worktree
    return False


class GitWorktreeSandbox:
    def __init__(self, *, cwd: Path, session: SessionStore, run_id: str, worktree_base: str = "head") -> None:
        self.cwd = cwd.resolve()
        self.session = session
        self.run_id = run_id
        self.worktree_base = worktree_base
        self.sandbox_id = f"wts-{run_id[:12]}"
        self.path = (self.cwd / ".agentlab" / "worktrees" / session.session_id / self.sandbox_id).resolve()
        self.active = False
        self._locked = False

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
        try:
            await self._git(self.cwd, "worktree", "lock", "--reason", "AgentLab active sandbox", str(self.path))
            self._locked = True
        except SandboxError:
            self._locked = False
        self.active = True

    async def prepare_tool(self, tool_name: str, arguments: dict, *, permission_mode=None, run_config=None) -> None:
        if should_use_sandbox(tool_name, arguments, permission_mode=permission_mode, run_config=run_config, cwd=self.cwd):
            self._assert_git_repository()
            for target in tool_targets(tool_name, arguments):
                self._assert_clean_target(target)
            await self.ensure_started()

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
        changed = await self.changed_files()
        if not changed:
            return SandboxDiff(self.sandbox_id, str(self.path), "", [], [])
        binary: list[str] = []
        parts: list[str] = []
        for rel in changed:
            main_path = self.cwd / rel
            sandbox_path = self.path / rel
            before_exists = main_path.exists() and main_path.is_file()
            after_exists = sandbox_path.exists() and sandbox_path.is_file()
            if (before_exists and _is_binary(main_path)) or (after_exists and _is_binary(sandbox_path)):
                binary.append(rel)
                continue
            before = main_path.read_text(encoding="utf-8", errors="replace") if before_exists else ""
            after = sandbox_path.read_text(encoding="utf-8", errors="replace") if after_exists else ""
            lines = difflib.unified_diff(
                before.splitlines(),
                after.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
            )
            part = "\n".join(lines)
            if part:
                parts.append(part)
        return SandboxDiff(self.sandbox_id, str(self.path), "\n".join(parts), changed, binary)

    async def changed_files(self) -> list[str]:
        if not self.active:
            return []
        output = await self._git(self.path, "status", "--porcelain", "--untracked-files=all")
        files: list[str] = []
        for line in output.splitlines():
            if not line.strip() or len(line) < 4:
                continue
            status = line[:2]
            rel = line[3:].strip()
            if " -> " in rel:
                rel = rel.rsplit(" -> ", 1)[1].strip()
            if not rel or rel.endswith("/"):
                continue
            path = self.path / rel
            if status == "??":
                if path.is_dir():
                    for child in sorted(path.rglob("*")):
                        if child.is_file():
                            files.append(str(child.relative_to(self.path)))
                    continue
            files.append(rel)
        return sorted(dict.fromkeys(files))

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
        diff = await self.diff()
        if diff is None or not diff.changed_files:
            return SandboxApplyResult("", [])
        if diff.binary_files:
            raise SandboxError("binary files are not supported by worktree apply: " + ", ".join(diff.binary_files))
        dirty = _dirty_paths(self.cwd)
        conflicts = [rel for rel in diff.changed_files if rel in dirty]
        if conflicts:
            raise SandboxError("workspace changed before apply: " + ", ".join(conflicts))
        records: list[ApplyTransactionFile] = []
        for rel in diff.changed_files:
            main_path = self.cwd / rel
            sandbox_path = self.path / rel
            before_exists = main_path.exists()
            after_exists = sandbox_path.exists() and sandbox_path.is_file()
            if before_exists and not main_path.is_file():
                raise SandboxError(f"cannot apply sandbox change over non-file path: {rel}")
            before = main_path.read_text(encoding="utf-8", errors="replace") if before_exists else ""
            after = sandbox_path.read_text(encoding="utf-8", errors="replace") if after_exists else ""
            records.append(
                ApplyTransactionFile(
                    path=rel,
                    before_exists=before_exists,
                    before_content=before,
                    before_hash=_hash_text(before) if before_exists else "",
                    after_exists=after_exists,
                    after_content=after,
                    after_hash=_hash_text(after) if after_exists else "",
                )
            )
        for record in records:
            target = self.cwd / record.path
            if record.after_exists:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(record.after_content, encoding="utf-8")
            elif target.exists() and target.is_file():
                target.unlink()
        tx_id = self.session.record_apply_transaction(label, records)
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


def _hash_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()
