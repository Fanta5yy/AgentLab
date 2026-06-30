"""Sandboxed shell command execution."""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from agentlab.permissions import PermissionMode
from agentlab.shell_policy import ShellPolicyReport

if TYPE_CHECKING:
    from agentlab.tools.base import ToolExecutionContext, ToolResult


MAX_OUTPUT_BYTES = 80_000


@dataclass(slots=True)
class ShellRunRequest:
    command: str
    cwd: Path
    workspace: Path
    timeout_seconds: int
    policy: ShellPolicyReport
    permission_mode: PermissionMode


class ShellRunner:
    async def run(self, request: ShellRunRequest, ctx: ToolExecutionContext) -> ToolResult:
        from agentlab.tools.base import ToolResult, ToolStatus

        runtime_dir = Path(tempfile.mkdtemp(prefix="agentlab-shell-")).resolve()
        try:
            if not request.policy.sandbox_available and not request.policy.workspace_write and not request.policy.network:
                return await self._run_plain(request, ctx, runtime_dir)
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

    async def read_stream(stream: asyncio.StreamReader | None, channel: str, bucket: list[str]) -> None:
        if stream is None:
            return
        while True:
            chunk = await stream.readline()
            if not chunk:
                return
            text = chunk.decode("utf-8", errors="replace")
            bucket.append(text)
            await ctx.emit_progress({"channel": channel, "chunk": text})

    try:
        stdout_task = asyncio.create_task(read_stream(process.stdout, "stdout", stdout_chunks))
        stderr_task = asyncio.create_task(read_stream(process.stderr, "stderr", stderr_chunks))
        await asyncio.wait_for(process.wait(), timeout=timeout_seconds)
        await asyncio.gather(stdout_task, stderr_task)
    except asyncio.TimeoutError:
        _terminate_process(process)
        await process.wait()
        return ToolResult(
            ToolStatus.ERROR,
            f"Command timed out after {timeout_seconds}s",
            {**policy.metadata(), "timed_out": True, "stdout": "".join(stdout_chunks), "stderr": "".join(stderr_chunks), "error_type": "timeout"},
        )
    except asyncio.CancelledError:
        _terminate_process(process)
        await process.wait()
        return ToolResult(
            ToolStatus.CANCELLED,
            f"Command cancelled: {policy.normalized_command}",
            {**policy.metadata(), "stdout": "".join(stdout_chunks), "stderr": "".join(stderr_chunks), "error_type": "cancelled"},
        )
    if ctx.is_cancelled():
        _terminate_process(process)
        await process.wait()
        return ToolResult(
            ToolStatus.CANCELLED,
            f"Command cancelled: {policy.normalized_command}",
            {**policy.metadata(), "stdout": "".join(stdout_chunks), "stderr": "".join(stderr_chunks), "error_type": "cancelled"},
        )
    out = "".join(stdout_chunks)
    err = "".join(stderr_chunks)
    content = f"$ {policy.normalized_command}\nexit={process.returncode}\n\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    limit = min(MAX_OUTPUT_BYTES, ctx.output_limit)
    return ToolResult(
        ToolStatus.OK if process.returncode == 0 else ToolStatus.ERROR,
        content[:limit],
        {
            **policy.metadata(),
            "returncode": process.returncode,
            "stdout": out[:limit],
            "stderr": err[:limit],
            "truncated": len(content) > limit,
            "error_type": None if process.returncode == 0 else "tool_error",
        },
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
    writable_roots = [runtime_dir]
    if request.policy.workspace_write:
        writable_roots.append(cwd)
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
    lines.extend(_sensitive_denies(workspace, cwd))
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


def _sensitive_denies(workspace: Path, cwd: Path) -> list[str]:
    home = Path.home().resolve()
    paths = [
        workspace / ".env",
        workspace / ".env.local",
        workspace / ".env.development",
        workspace / ".env.production",
        workspace / ".env.test",
        workspace / ".agentlab" / "sessions",
        workspace / ".agentlab" / "local.toml",
        workspace / ".agentlab" / "mcp.json",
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
        if path.exists() or path.name.startswith(".env") or ".agentlab" in path.parts:
            form = "subpath" if path.is_dir() or path.name in {".agentlab", ".ssh", ".aws", "gcloud", ".azure", ".kube"} else "literal"
            lines.append(f'(deny file-read* ({form} "{_escape_sb(path.resolve())}"))')
            lines.append(f'(deny file-write* ({form} "{_escape_sb(path.resolve())}"))')
    lines.append(f'(deny file-write* (subpath "{_escape_sb(home)}"))')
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
