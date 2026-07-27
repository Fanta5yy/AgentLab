"""Claude Code-style Bash runtime with Seatbelt, domain proxy, cwd, and jobs."""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from agentlab.permissions import PermissionMode, permission_context_from_run_config
from agentlab.shell_config import ShellConfig
from agentlab.shell_environment import ShellEnvironmentSnapshot
from agentlab.shell_jobs import ActiveShellJob, ShellJobManager
from agentlab.shell_policy import ShellPolicyReport
from agentlab.shell_proxy import DomainPolicy, DomainProxy
from agentlab.tool_artifacts import preview_with_artifact

if TYPE_CHECKING:
    from agentlab.tools.base import ToolExecutionContext, ToolResult


class ShellExecutionOrigin(StrEnum):
    AGENT = "agent"
    SUBAGENT = "subagent"
    USER_DIRECT = "user_direct"


@dataclass(frozen=True, slots=True)
class SandboxStatus:
    backend: str
    available: bool
    reason: str


@dataclass(frozen=True, slots=True)
class SandboxPolicy:
    workspace: Path
    cwd: Path
    runtime_dir: Path
    config: ShellConfig
    report: ShellPolicyReport
    additional_read_directories: tuple[Path, ...] = ()
    proxy_port: int = 0


@dataclass(frozen=True, slots=True)
class SandboxExecution:
    argv: tuple[str, ...]
    sandboxed: bool
    backend: str
    profile_path: Path | None = None


class SandboxBackend(Protocol):
    def status(self) -> SandboxStatus: ...
    def prepare(self, policy: SandboxPolicy, wrapper_path: Path) -> SandboxExecution: ...


class SeatbeltBackend:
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
        return SandboxStatus("seatbelt", True, "sandbox-exec and generated profiles are usable")

    def prepare(self, policy: SandboxPolicy, wrapper_path: Path) -> SandboxExecution:
        profile_path = policy.runtime_dir / "seatbelt.sb"
        profile_path.write_text(_seatbelt_profile(policy), encoding="utf-8")
        return SandboxExecution(
            ("/usr/bin/sandbox-exec", "-f", str(profile_path), "/bin/zsh", "-df", str(wrapper_path)),
            True,
            "seatbelt",
            profile_path,
        )


@dataclass(slots=True)
class ShellRunRequest:
    command: str
    cwd: Path
    workspace: Path
    timeout_ms: int
    policy: ShellPolicyReport
    config: ShellConfig
    permission_mode: PermissionMode
    run_in_background: bool = False
    origin: ShellExecutionOrigin = ShellExecutionOrigin.AGENT
    on_complete: object | None = None
    additional_read_directories: tuple[Path, ...] = ()


class ShellRunner:
    async def run(self, request: ShellRunRequest, ctx: ToolExecutionContext) -> ToolResult:
        from agentlab.tools.base import ToolResult, ToolStatus

        if ctx.session is None:
            return ToolResult(ToolStatus.ERROR, "Bash requires an active v8 session.", {"error_type": "session_required"})
        cwd, cwd_reset = _validated_cwd(request, ctx)
        runtime_dir = _runtime_dir(ctx.session)
        environment = (
            getattr(ctx.session, "shell_environment", None) or ShellEnvironmentSnapshot.for_session(ctx.session)
            if request.config.environment == "safeSnapshot"
            else ShellEnvironmentSnapshot.minimal()
        )
        command_path, wrapper_path, final_cwd_path = _write_runtime_files(runtime_dir, request.command, environment.bootstrap)
        del command_path

        session_domains = getattr(ctx.run_config, "shell_session_allowed_domains", set())
        domain_policy = DomainPolicy(
            allowed_patterns=request.config.network.allowed_domains,
            denied_patterns=request.config.network.denied_domains,
            session_allowed=session_domains,
        )
        interactive = (
            not request.run_in_background
            and request.origin in {ShellExecutionOrigin.AGENT, ShellExecutionOrigin.USER_DIRECT}
            and PermissionMode.normalize(request.permission_mode) != PermissionMode.DONT_ASK
        )
        proxy = DomainProxy(
            domain_policy,
            request_approval=lambda host: _approve_dynamic_host(ctx, request.command, host),
            interactive=interactive,
            on_decision=lambda host, decision: _record_domain_decision(ctx, host, decision),
        )

        sandboxed = request.policy.sandboxed
        status = SeatbeltBackend().status()
        if sandboxed and not status.available:
            shutil.rmtree(runtime_dir, ignore_errors=True)
            return ToolResult(
                ToolStatus.ERROR,
                "Bash execution was blocked because macOS Seatbelt is unavailable.",
                {
                    "error_type": "blocked_by_sandbox",
                    "sandbox_backend": status.backend,
                    "sandbox_available": False,
                    "sandbox_reason": status.reason,
                    **request.policy.metadata(),
                },
            )
        if sandboxed:
            await proxy.start()
        env = environment.runtime_env(runtime_dir, proxy_url=proxy.url if sandboxed else "")
        if sandboxed:
            execution = SeatbeltBackend().prepare(
                SandboxPolicy(
                    request.workspace.resolve(),
                    cwd,
                    runtime_dir,
                    request.config,
                    request.policy,
                    request.additional_read_directories,
                    proxy.port,
                ),
                wrapper_path,
            )
        else:
            execution = SandboxExecution(("/bin/zsh", "-df", str(wrapper_path)), False, "none")

        manager = ShellJobManager.for_session(ctx.session)

        async def cleanup() -> None:
            await proxy.close()
            shutil.rmtree(runtime_dir, ignore_errors=True)

        job = await manager.start(
            argv=list(execution.argv),
            cwd=cwd,
            env=env,
            command=request.command,
            sandboxed=execution.sandboxed,
            final_cwd_path=final_cwd_path,
            emit_progress=ctx.emit_progress,
            output_limit=request.config.max_output_chars,
            blocked_hosts=lambda: set(proxy.blocked_hosts),
            on_complete=request.on_complete,  # type: ignore[arg-type]
            cleanup=cleanup,
        )
        if request.run_in_background:
            job.record.backgrounded = True
            manager._save(job.record)
            manager._event("shell_job_backgrounded", job.record)
            return _background_result(job, request, cwd_reset=cwd_reset)

        try:
            completed = await manager.wait(job, request.timeout_ms)
        except asyncio.CancelledError:
            await manager.interrupt(job.record.job_id)
            raise
        if not completed:
            job.record.timed_out = True
            if not request.config.background_on_timeout:
                await manager.stop(job.record.job_id)
                return _completed_result(job, request, ctx, cwd_reset=cwd_reset)
            job.record.backgrounded = True
            manager._save(job.record)
            manager._event("shell_job_backgrounded", job.record)
            proxy.interactive = False
            return _background_result(job, request, cwd_reset=cwd_reset, timed_out=True)

        main_foreground = (
            request.origin == ShellExecutionOrigin.AGENT
            and permission_context_from_run_config(ctx.run_config, mode=request.permission_mode).caller_kind == "main"
        )
        if main_foreground and request.policy.plan.external_cwd_change:
            propagated, boundary_reset = _propagate_cwd(ctx, request, str(request.workspace.resolve()))
            job.record.final_cwd = str(propagated)
            cwd_reset = True
        elif job.record.return_code == 0 and main_foreground:
            propagated, boundary_reset = _propagate_cwd(ctx, request, job.record.final_cwd)
            job.record.final_cwd = str(propagated)
            cwd_reset = cwd_reset or boundary_reset
        return _completed_result(job, request, ctx, cwd_reset=cwd_reset)


def _runtime_dir(session: object) -> Path:
    session_id = str(getattr(session, "session_id", "session"))[:12]
    path = Path(tempfile.mkdtemp(prefix=f"agentlab-{session_id}-")).resolve()
    path.chmod(0o700)
    return path


def _write_runtime_files(runtime_dir: Path, command: str, bootstrap: str) -> tuple[Path, Path, Path]:
    command_path = runtime_dir / "command.zsh"
    bootstrap_path = runtime_dir / "bootstrap.zsh"
    wrapper_path = runtime_dir / "wrapper.zsh"
    final_cwd_path = runtime_dir / "final-cwd"
    command_path.write_text(command, encoding="utf-8")
    bootstrap_path.write_text(bootstrap, encoding="utf-8")
    wrapper_path.write_text(
        "emulate -L zsh\n"
        "setopt aliases\n"
        f"source -- {_zsh_quote(str(bootstrap_path))}\n"
        f"function _agentlab_final_cwd() {{ print -r -- \"$PWD\" > {_zsh_quote(str(final_cwd_path))}; }}\n"
        "trap _agentlab_final_cwd EXIT HUP INT TERM\n"
        f"source -- {_zsh_quote(str(command_path))}\n",
        encoding="utf-8",
    )
    for path in (command_path, bootstrap_path, wrapper_path):
        try:
            path.chmod(0o400)
        except OSError:
            pass
    return command_path, wrapper_path, final_cwd_path


def _validated_cwd(request: ShellRunRequest, ctx: ToolExecutionContext) -> tuple[Path, bool]:
    workspace = request.workspace.resolve()
    candidate = request.cwd.resolve(strict=False)
    permission = permission_context_from_run_config(ctx.run_config, mode=request.permission_mode)
    configured = tuple(_resolve_setting_path(workspace, value) for value in request.config.filesystem.allow_write)
    roots = (workspace, *permission.additional_read_directories, *configured)
    if candidate.exists() and candidate.is_dir() and any(_is_within(candidate, root) for root in roots):
        return candidate, False
    return workspace, True


async def _approve_dynamic_host(ctx: ToolExecutionContext, command: str, host: str) -> bool:
    if ctx.approve is None:
        return False
    from agentlab.core.models import ApprovalDecision
    from agentlab.providers import ToolCall
    from agentlab.permissions import PermissionDecision

    call = ToolCall(
        f"shell-domain-{uuid4().hex[:12]}",
        "Bash",
        {"command": command, "description": f"Connect to dynamic hostname {host}", "host": host, "domain_approval": True},
    )
    decision = await ctx.approve(call, PermissionDecision.ASK)
    if isinstance(decision, bool):
        return decision
    return isinstance(decision, ApprovalDecision) and decision.approved


def _record_domain_decision(ctx: ToolExecutionContext, host: str, decision: str) -> None:
    try:
        ctx.session.append(
            "shell_domain_decision",
            {"host": host, "decision": decision, "run_id": ctx.run_id, "tool_call_id": ctx.tool_call_id},
            force_fsync=True,
        )
    except Exception:
        pass


def _propagate_cwd(ctx: ToolExecutionContext, request: ShellRunRequest, final_cwd: str) -> tuple[Path, bool]:
    if not final_cwd:
        return request.workspace.resolve(), False
    candidate = Path(final_cwd).resolve(strict=False)
    workspace = request.workspace.resolve()
    permission = permission_context_from_run_config(ctx.run_config, mode=request.permission_mode)
    configured = tuple(_resolve_setting_path(workspace, value) for value in request.config.filesystem.allow_write)
    roots = (workspace, *permission.additional_read_directories, *configured)
    reset = not candidate.exists() or not candidate.is_dir() or not any(_is_within(candidate, root) for root in roots)
    if reset:
        candidate = workspace
    setter = getattr(ctx.session, "set_shell_cwd", None)
    if setter is not None:
        setter(candidate, run_id=ctx.run_id, tool_call_id=ctx.tool_call_id)
    return candidate, reset


def _background_result(
    job: ActiveShellJob,
    request: ShellRunRequest,
    *,
    cwd_reset: bool,
    timed_out: bool = False,
) -> ToolResult:
    from agentlab.tools.base import ToolResult, ToolStatus

    message = f"Bash command is running in background as {job.record.job_id}."
    if timed_out:
        message = f"Bash command exceeded {request.timeout_ms} ms and continues in background as {job.record.job_id}."
    return ToolResult(
        ToolStatus.OK,
        message,
        {
            **request.policy.metadata(),
            "stdout": "".join(job.stdout),
            "stderr": "".join(job.stderr),
            "return_code": None,
            "interrupted": False,
            "timed_out": timed_out,
            "background_job_id": job.record.job_id,
            "output_ref": "",
            "final_cwd": "",
            "sandboxed": job.record.sandboxed,
            "transaction_id": "",
            "rewindable": False,
            "cwd_reset": cwd_reset,
        },
    )


def _completed_result(job: ActiveShellJob, request: ShellRunRequest, ctx: ToolExecutionContext, *, cwd_reset: bool) -> ToolResult:
    from agentlab.tools.base import ToolResult, ToolStatus

    stdout = "".join(job.stdout)
    stderr = "".join(job.stderr)
    content = (
        f"$ {request.policy.normalized_command}\n"
        f"exit={job.record.return_code}\n\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    )
    sandbox_denied = bool(job.record.sandboxed and job.record.return_code not in {0, None} and "Operation not permitted" in stderr)
    metadata = {
        **request.policy.metadata(),
        "stdout": stdout,
        "stderr": stderr,
        "return_code": job.record.return_code,
        "interrupted": job.record.status == "interrupted",
        "timed_out": job.record.timed_out,
        "background_job_id": None,
        "output_ref": job.record.output_ref,
        "final_cwd": job.record.final_cwd,
        "sandboxed": job.record.sandboxed,
        "transaction_id": job.record.transaction_id,
        "rewindable": job.record.rewindable,
        "blocked_hosts": list(job.record.blocked_hosts),
        "cwd_reset": cwd_reset,
        "error_type": (
            "timeout"
            if job.record.timed_out and not job.record.backgrounded
            else None
            if job.record.return_code == 0
            else "sandbox_violation"
            if sandbox_denied
            else "tool_error"
        ),
        "retryable": False if sandbox_denied else None,
        "recommended_next_action": (
            "The sandbox denied a protected path. Do not retry the same Bash command; use Glob, Grep, or Read for workspace discovery."
            if sandbox_denied
            else ""
        ),
    }
    preview, metadata = preview_with_artifact(
        ctx=ctx,
        tool_name="Bash",
        full_content=content,
        metadata=metadata,
        limit=min(ctx.output_limit, request.config.max_output_chars),
    )
    return ToolResult(ToolStatus.OK if job.record.return_code == 0 else ToolStatus.ERROR, preview, metadata)


def _seatbelt_profile(policy: SandboxPolicy) -> str:
    workspace = policy.workspace.resolve()
    runtime = policy.runtime_dir.resolve()
    read_roots = [
        Path("/usr"),
        Path("/System"),
        Path("/Library"),
        Path("/opt"),
        Path("/private/etc"),
        Path("/private/var/db/timezone"),
        workspace,
        runtime,
        *policy.additional_read_directories,
    ]
    read_roots.extend(_resolve_setting_path(workspace, value) for value in policy.config.filesystem.allow_read)
    write_roots = [workspace, runtime]
    write_roots.extend(_resolve_setting_path(workspace, value) for value in policy.config.filesystem.allow_write)
    read_roots.extend(write_roots)
    lines = [
        "(version 1)",
        "(deny default)",
        "(allow process*)",
        "(allow sysctl-read)",
        "(allow mach-lookup)",
        '(allow file-read-data (literal "/"))',
        '(allow file-read-metadata (literal "/bin"))',
        '(allow file-read-metadata (literal "/sbin"))',
        '(allow file-read-metadata (literal "/etc"))',
        '(allow file-read-metadata (literal "/var"))',
        '(allow file-read-metadata (literal "/tmp"))',
        # `ls -la` stats `..`; granting metadata for only the workspace parent
        # preserves the workspace boundary without exposing parent contents.
        f'(allow file-read-metadata (literal "{_escape_sb(workspace.parent)}"))',
        '(allow file-read* (literal "/dev/null"))',
        '(allow file-read* (literal "/dev/urandom"))',
        '(allow file-write* (literal "/dev/null"))',
    ]
    for path in sorted({path.resolve(strict=False) for path in read_roots}, key=str):
        lines.append(f'(allow file-read* (subpath "{_escape_sb(path)}"))')
    for path in (Path.home() / ".gitconfig", Path.home() / ".config" / "git" / "config"):
        if path.exists():
            lines.append(f'(allow file-read* (literal "{_escape_sb(path.resolve())}"))')
    lines.append("(allow file-write*")
    for path in sorted({path.resolve(strict=False) for path in write_roots}, key=str):
        lines.append(f'  (subpath "{_escape_sb(path)}")')
    lines.append(")")
    lines.extend(_sensitive_denies(workspace, policy))
    for value in policy.config.filesystem.deny_read:
        lines.append(_deny_path("file-read*", _resolve_setting_path(workspace, value)))
    for value in policy.config.filesystem.deny_write:
        lines.append(_deny_path("file-write*", _resolve_setting_path(workspace, value)))
    lines.append("(deny network*)")
    if policy.proxy_port:
        lines.append(f'(allow network-outbound (remote ip "localhost:{policy.proxy_port}"))')
    return "\n".join(lines) + "\n"


def _sensitive_denies(workspace: Path, policy: SandboxPolicy) -> list[str]:
    home = Path.home().resolve()
    workspace_sensitive_paths = [
        workspace / ".env",
        workspace / ".agentlab",
    ]
    home_sensitive_paths = [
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
    # Directory listings require metadata reads on each visible entry. Keep
    # `.env*` and `.agentlab` discoverable, but deny their contents and writes.
    lines.append(_deny_workspace_env_paths("file-read-data", workspace))
    lines.append(_deny_workspace_env_paths("file-write*", workspace))
    for path in workspace_sensitive_paths:
        lines.append(_deny_path("file-read-data", path))
        lines.append(_deny_path("file-write*", path))
    for path in home_sensitive_paths:
        lines.append(_deny_path("file-read*", path))
        lines.append(_deny_path("file-write*", path))
    git = workspace / ".git"
    if policy.report.plan.git_metadata_write:
        lines.extend(
            [
                _deny_path("file-write*", git / "hooks"),
                _deny_path("file-write*", git / "config", literal=True),
                _deny_path("file-write*", git / "config.worktree", literal=True),
            ]
        )
    else:
        lines.append(_deny_path("file-write*", git))
    return lines


def _deny_path(operation: str, path: Path, *, literal: bool = False) -> str:
    form = "literal" if literal or path.suffix else "subpath"
    return f'(deny {operation} ({form} "{_escape_sb(path.resolve(strict=False))}"))'


def _deny_workspace_env_paths(operation: str, workspace: Path) -> str:
    """Deny all direct workspace `.env*` names, including files created later."""

    pattern = re.escape(str(workspace.resolve() / ".env")) + r"[^/]*"
    return f'(deny {operation} (regex #"{_escape_sb_regex(pattern)}"))'


def _resolve_setting_path(workspace: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve(strict=False) if path.is_absolute() else (workspace / path).resolve(strict=False)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


def _escape_sb(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def _escape_sb_regex(pattern: str) -> str:
    """Escape a raw Seatbelt regex without changing its regex backslashes."""

    return pattern.replace('"', '\\"')


def _zsh_quote(value: str) -> str:
    return "'" + value.replace("'", "'\\''") + "'"
