"""Sandboxed shell command execution."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from agentlab.permissions import PermissionMode
from agentlab.shell_policy import ShellPolicyReport
from agentlab.tool_artifacts import preview_with_artifact

if TYPE_CHECKING:
    from agentlab.tools.base import ToolExecutionContext, ToolResult


MAX_OUTPUT_BYTES = 1024 * 1024


class ShellExecutionOrigin(StrEnum):
    """Who authored a shell request; only direct user input can escalate."""

    AGENT = "agent"
    SUBAGENT = "subagent"
    USER_DIRECT = "user_direct"


@dataclass(frozen=True, slots=True)
class SandboxStatus:
    backend: str
    available: bool
    reason: str


class SandboxBackend(Protocol):
    def status(self) -> SandboxStatus: ...


class SeatbeltSandboxBackend:
    """macOS ``sandbox-exec`` backend used by every model shell invocation."""

    def status(self) -> SandboxStatus:
        executable = shutil.which("sandbox-exec")
        if sys.platform != "darwin":
            return SandboxStatus("seatbelt", False, "Seatbelt is only available on macOS")
        if not executable:
            return SandboxStatus("seatbelt", False, "sandbox-exec was not found on PATH")
        try:
            probe = subprocess.run(
                [executable, "-p", "(version 1) (allow default)", "/usr/bin/true"],
                check=False,
                capture_output=True,
                timeout=2,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return SandboxStatus("seatbelt", False, f"sandbox-exec profile probe failed: {exc}")
        if probe.returncode != 0:
            detail = probe.stderr.decode("utf-8", errors="replace").strip()
            return SandboxStatus("seatbelt", False, f"sandbox-exec profile probe failed: {detail or probe.returncode}")
        return SandboxStatus("seatbelt", True, "sandbox-exec and a generated profile are usable")


@dataclass(slots=True)
class ShellRunRequest:
    command: str
    cwd: Path
    workspace: Path
    timeout_seconds: int
    policy: ShellPolicyReport
    permission_mode: PermissionMode
    write_roots: tuple[Path, ...] = ()
    verification_command: bool = False
    allow_environment_writes: bool = False
    origin: ShellExecutionOrigin = ShellExecutionOrigin.AGENT
    unsafe_direct_confirmation: bool = False


class ShellRunner:
    async def run(self, request: ShellRunRequest, ctx: ToolExecutionContext) -> ToolResult:
        from agentlab.tools.base import ToolResult, ToolStatus

        runtime_dir = Path(tempfile.mkdtemp(prefix="agentlab-shell-")).resolve()
        try:
            status = SeatbeltSandboxBackend().status()
            if not status.available:
                if request.origin == ShellExecutionOrigin.USER_DIRECT and request.unsafe_direct_confirmation:
                    result = await self._run_plain(request, ctx, runtime_dir)
                    result.metadata.update(
                        {
                            "unsafe_direct_shell": True,
                            "shell_execution_origin": request.origin.value,
                            "shell_sandbox_status": status.reason,
                        }
                    )
                    return result
                return ToolResult(
                    ToolStatus.ERROR,
                    "Shell execution was blocked because the macOS Seatbelt backend is unavailable.",
                    {
                        "error_type": "blocked_by_sandbox",
                        "sandbox_backend": status.backend,
                        "sandbox_available": False,
                        "sandbox_reason": status.reason,
                        "shell_execution_origin": request.origin.value,
                        **request.policy.metadata(),
                    },
                )
            if request.policy.sandbox_backend == "seatbelt":
                return await self._run_seatbelt(request, ctx, runtime_dir)
            return ToolResult(
                ToolStatus.ERROR,
                f"Unsupported shell sandbox backend: {request.policy.sandbox_backend}",
                {"error_type": "sandbox_error", **request.policy.metadata()},
            )
        finally:
            shutil.rmtree(runtime_dir, ignore_errors=True)

    async def _run_plain(self, request: ShellRunRequest, ctx: ToolExecutionContext, runtime_dir: Path) -> ToolResult:
        return await _run_process(
            ["/bin/zsh", "-lc", request.command],
            cwd=request.cwd,
            env=_sanitized_env(runtime_dir),
            timeout_seconds=request.timeout_seconds,
            ctx=ctx,
            policy=request.policy,
        )

    async def _run_seatbelt(self, request: ShellRunRequest, ctx: ToolExecutionContext, runtime_dir: Path) -> ToolResult:
        profile = _seatbelt_profile(request, runtime_dir)
        profile_path = runtime_dir / "seatbelt.sb"
        profile_path.write_text(profile, encoding="utf-8")
        return await _run_process(
            ["sandbox-exec", "-f", str(profile_path), "/bin/zsh", "-lc", request.command],
            cwd=request.cwd,
            env=_sanitized_env(runtime_dir),
            timeout_seconds=request.timeout_seconds,
            ctx=ctx,
            policy=request.policy,
        )


async def _run_process(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_seconds: int,
    ctx: ToolExecutionContext,
    policy: ShellPolicyReport,
) -> ToolResult:
    from agentlab.tools.base import ToolResult, ToolStatus

    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        preexec_fn=os.setsid if hasattr(os, "setsid") else None,
    )
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    captured_chars = 0
    capture_truncated = False

    async def read_stream(stream: asyncio.StreamReader | None, channel: str, bucket: list[str]) -> None:
        nonlocal captured_chars, capture_truncated
        if stream is None:
            return
        while True:
            chunk = await stream.read(8192)
            if not chunk:
                return
            text = chunk.decode("utf-8", errors="replace")
            remaining = MAX_OUTPUT_BYTES - captured_chars
            if remaining > 0:
                captured = text[:remaining]
                bucket.append(captured)
                captured_chars += len(captured)
                await ctx.emit_progress({"channel": channel, "chunk": captured})
            if len(text) > max(0, remaining):
                capture_truncated = True

    try:
        stdout_task = asyncio.create_task(read_stream(process.stdout, "stdout", stdout_chunks))
        stderr_task = asyncio.create_task(read_stream(process.stderr, "stderr", stderr_chunks))
        await asyncio.wait_for(process.wait(), timeout=timeout_seconds)
        await asyncio.gather(stdout_task, stderr_task)
    except asyncio.TimeoutError:
        _terminate_process(process)
        await process.wait()
        out = "".join(stdout_chunks)
        err = "".join(stderr_chunks)
        content = f"$ {policy.normalized_command}\nstatus=timeout after {timeout_seconds}s\n\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        metadata = {
            **policy.metadata(),
            "timed_out": True,
            "stdout": out,
            "stderr": err,
            "truncated": capture_truncated,
            "capture_truncated": capture_truncated,
            "error_type": "timeout",
        }
        preview, metadata = preview_with_artifact(ctx=ctx, tool_name="run_shell", full_content=content, metadata=metadata)
        return ToolResult(
            ToolStatus.ERROR,
            preview,
            metadata,
        )
    except asyncio.CancelledError:
        _terminate_process(process)
        await process.wait()
        out = "".join(stdout_chunks)
        err = "".join(stderr_chunks)
        content = f"$ {policy.normalized_command}\nstatus=cancelled\n\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        metadata = {
            **policy.metadata(),
            "stdout": out,
            "stderr": err,
            "truncated": capture_truncated,
            "capture_truncated": capture_truncated,
            "error_type": "cancelled",
        }
        preview, metadata = preview_with_artifact(ctx=ctx, tool_name="run_shell", full_content=content, metadata=metadata)
        return ToolResult(
            ToolStatus.CANCELLED,
            preview,
            metadata,
        )
    if ctx.is_cancelled():
        _terminate_process(process)
        await process.wait()
        out = "".join(stdout_chunks)
        err = "".join(stderr_chunks)
        content = f"$ {policy.normalized_command}\nstatus=cancelled\n\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        metadata = {
            **policy.metadata(),
            "stdout": out,
            "stderr": err,
            "truncated": capture_truncated,
            "capture_truncated": capture_truncated,
            "error_type": "cancelled",
        }
        preview, metadata = preview_with_artifact(ctx=ctx, tool_name="run_shell", full_content=content, metadata=metadata)
        return ToolResult(
            ToolStatus.CANCELLED,
            preview,
            metadata,
        )
    out = "".join(stdout_chunks)
    err = "".join(stderr_chunks)
    content = f"$ {policy.normalized_command}\nexit={process.returncode}\n\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    limit = ctx.output_limit
    metadata = {
        **policy.metadata(),
        "returncode": process.returncode,
        "stdout": out,
        "stderr": err,
        "truncated": capture_truncated or len(content) > limit,
        "capture_truncated": capture_truncated,
        "error_type": None if process.returncode == 0 else "tool_error",
    }
    preview, metadata = preview_with_artifact(ctx=ctx, tool_name="run_shell", full_content=content, metadata=metadata, limit=limit)
    return ToolResult(
        ToolStatus.OK if process.returncode == 0 else ToolStatus.ERROR,
        preview,
        metadata,
    )


def _sanitized_env(runtime_dir: Path) -> dict[str, str]:
    keep = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin"),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", os.environ.get("LANG", "C.UTF-8")),
        "TERM": os.environ.get("TERM", "xterm-256color"),
        "HOME": str(runtime_dir / "home"),
        "TMPDIR": str(runtime_dir / "tmp"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    Path(keep["HOME"]).mkdir(parents=True, exist_ok=True)
    Path(keep["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    for key in ("SYSTEMROOT", "WINDIR"):
        if key in os.environ:
            keep[key] = os.environ[key]
    return keep


def _seatbelt_profile(request: ShellRunRequest, runtime_dir: Path) -> str:
    workspace = request.workspace.resolve()
    cwd = request.cwd.resolve()
    writable_roots = [runtime_dir, *request.write_roots]
    readable_roots = _readable_roots(workspace, cwd, runtime_dir)
    lines = [
        "(version 1)",
        "(deny default)",
        "(allow process*)",
        "(allow sysctl-read)",
        "(allow mach-lookup)",
        "(allow file-read*",
    ]
    for path in readable_roots:
        lines.append(f'  (subpath "{_escape_sb(path)}")')
    lines.append(")")
    lines.append("(allow file-map-executable")
    for path in readable_roots:
        lines.append(f'  (subpath "{_escape_sb(path)}")')
    lines.append(")")
    lines.append("(allow file-write*")
    for path in writable_roots:
        lines.append(f'  (subpath "{_escape_sb(path)}")')
    lines.append(")")
    lines.extend(
        _sensitive_denies(
            workspace,
            cwd,
            allow_test_caches=request.verification_command,
            allow_environment_writes=request.allow_environment_writes,
        )
    )
    if request.policy.network_allowed:
        lines.append("(allow network*)")
    else:
        lines.append("(deny network*)")
    return "\n".join(lines) + "\n"


def _readable_roots(workspace: Path, cwd: Path, runtime_dir: Path) -> list[Path]:
    roots = [
        Path("/bin"),
        Path("/sbin"),
        Path("/usr"),
        Path("/System"),
        Path("/Library"),
        Path("/opt"),
        workspace,
        cwd,
        runtime_dir,
    ]
    for part in os.environ.get("PATH", "").split(os.pathsep):
        if part:
            path = Path(part).expanduser()
            if path.exists():
                roots.append(path)
                roots.append(path.parent)
    return sorted({path.resolve() for path in roots if path.exists()}, key=lambda item: str(item))


def _sensitive_denies(
    workspace: Path,
    cwd: Path,
    *,
    allow_test_caches: bool = False,
    allow_environment_writes: bool = False,
) -> list[str]:
    home = Path.home().resolve()
    workspace_env = [workspace / ".env", *sorted(workspace.glob(".env*"))]
    paths = [
        *workspace_env,
        workspace / ".git",
        workspace / ".agentlab",
        workspace / ".venv",
        workspace / "node_modules",
        home / ".ssh",
        home / ".aws",
        home / ".config" / "gcloud",
        home / ".azure",
        home / ".kube",
        home / ".docker" / "config.json",
        home / ".netrc",
        home / ".npmrc",
        home / ".pypirc",
        home / ".git-credentials",
    ]
    lines: list[str] = []
    for path in paths:
        if path == cwd or cwd.is_relative_to(path):
            continue
        if path.exists() or path.name.startswith(".env") or path.name in {".git", ".agentlab", ".venv", "node_modules"}:
            form = "subpath" if path.is_dir() or path.name in {".git", ".agentlab", ".venv", "node_modules", ".ssh", ".aws", "gcloud", ".azure", ".kube"} else "literal"
            lines.append(f'(deny file-read* ({form} "{_escape_sb(path.resolve())}"))')
            lines.append(f'(deny file-write* ({form} "{_escape_sb(path.resolve())}"))')
    protected = [workspace / ".git", workspace / ".agentlab"]
    if not allow_environment_writes:
        protected.extend([workspace / ".venv", workspace / "node_modules"])
    if not allow_test_caches:
        protected.extend(
            [
                workspace / "__pycache__",
                workspace / ".pytest_cache",
                workspace / ".mypy_cache",
                workspace / ".ruff_cache",
            ]
        )
    for path in protected:
        lines.append(f'(deny file-write* (subpath "{_escape_sb(path.resolve())}"))')
    return lines


def _escape_sb(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def _terminate_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    try:
        if hasattr(os, "killpg") and process.pid:
            os.killpg(process.pid, 15)
        else:
            process.terminate()
    except ProcessLookupError:
        return
