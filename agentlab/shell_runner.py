"""Claude Code-style Bash runtime with Seatbelt, domain proxy, cwd, and jobs."""

from __future__ import annotations

import asyncio
import inspect
import shutil
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from agentlab.permissions import ApprovalPolicy, PermissionMode, effective_permission_policy, permission_context_from_run_config
from agentlab.shell_config import ShellConfig
from agentlab.shell_environment import ShellEnvironmentSnapshot
from agentlab.shell_jobs import ActiveShellJob, ShellJobManager
from agentlab.shell_policy import ShellExecutionRoute, ShellPolicyReport
from agentlab.shell_proxy import DomainPolicy, DomainProxy
from agentlab.shell_sandbox import (
    EffectiveSandboxPolicy,
    SandboxExecution,
    SandboxFailure,
    SandboxStatus,
    SandboxViolation,
    SeatbeltBackend,
    ShellSandboxBackend,
    detect_sandbox_violations,
    classify_sandbox_failure,
    shell_sandbox_backend,
)
from agentlab.tool_artifacts import preview_with_artifact

if TYPE_CHECKING:
    from agentlab.tools.base import ToolExecutionContext, ToolResult


class ShellExecutionOrigin(StrEnum):
    AGENT = "agent"
    SUBAGENT = "subagent"
    USER_DIRECT = "user_direct"


class ShellOutcome(StrEnum):
    SUCCESS = "success"
    INFORMATIONAL = "informational"
    PARTIAL = "partial"
    COMMAND_FAILED = "command_failed"
    SANDBOX_BLOCKED = "sandbox_blocked"
    TIMED_OUT = "timed_out"
    INTERRUPTED = "interrupted"
    BACKGROUNDED = "backgrounded"


# Backward-compatible import aliases for callers that previously imported the
# runner-local protocol and policy types.
SandboxPolicy = EffectiveSandboxPolicy
SandboxBackend = ShellSandboxBackend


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
            return ToolResult(ToolStatus.ERROR, "Bash requires an active v10 session.", {"error_type": "session_required"})
        permission = permission_context_from_run_config(ctx.run_config, mode=request.permission_mode)
        effective_permission = effective_permission_policy(permission)
        unsandboxed_retry = (
            request.policy.authorization.route == ShellExecutionRoute.UNSANDBOXED_RETRY
            and bool(request.policy.authorization.grant_id)
        )
        if not request.policy.sandboxed and not effective_permission.dangerous_bypass and not unsandboxed_retry:
            return ToolResult(
                ToolStatus.ERROR,
                "Bash execution was blocked because the configured sandbox is required.",
                {
                    "error_type": "blocked_by_sandbox",
                    "sandboxed": False,
                    **request.policy.metadata(),
                },
            )
        cwd, cwd_reset = _validated_cwd(request, ctx)
        runtime_dir = _runtime_dir(ctx.session)
        environment = (
            ShellEnvironmentSnapshot.for_session(
                ctx.session,
                trusted_bootstrap=bool(getattr(request.config, "trusted_bootstrap", False)),
            )
            if request.config.environment == "safeSnapshot"
            else ShellEnvironmentSnapshot.minimal()
        )
        command_path, wrapper_path, final_cwd_path = _write_runtime_files(runtime_dir, request.command, environment.bootstrap)
        del command_path

        session_domains = set(getattr(ctx.run_config, "shell_session_allowed_domains", set()))
        session_domains.update(getattr(ctx.run_config, "shell_call_allowed_domains", {}).get(ctx.tool_call_id, set()))
        domain_policy = DomainPolicy(
            allowed_patterns=request.config.network.allowed_domains,
            denied_patterns=request.config.network.denied_domains,
            session_allowed=session_domains,
            allowed_ports=tuple(getattr(request.config.network, "allowed_ports", (80, 443))),
        )
        interactive = (
            (effective_permission.auto_review_enabled or (
                not request.run_in_background
                and request.origin in {ShellExecutionOrigin.AGENT, ShellExecutionOrigin.USER_DIRECT}
            ))
            and effective_permission.approval_policy == ApprovalPolicy.ON_REQUEST
            and request.policy.sandboxed
        )
        job: ActiveShellJob | None = None
        proxy = DomainProxy(
            domain_policy,
            request_approval=lambda host: _approve_dynamic_host(
                ctx, request.command, host,
                background=request.run_in_background or bool(job and job.record.backgrounded),
            ),
            interactive=interactive,
            on_decision=lambda host, decision: _record_domain_decision(ctx, host, decision),
        )

        sandboxed = request.policy.sandboxed
        backend = shell_sandbox_backend(request.config)
        status = backend.status() if sandboxed else SandboxStatus(
            "none",
            True,
            "one-shot approved unsandboxed retry" if unsandboxed_retry else "explicit dangerous bypass",
            ("full_access",),
            "not_applicable",
        )
        if sandboxed and not status.available:
            shutil.rmtree(runtime_dir, ignore_errors=True)
            return ToolResult(
                ToolStatus.ERROR,
                f"Bash execution was blocked because the {status.backend} sandbox is unavailable: {status.reason}.",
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
            env = environment.runtime_env(runtime_dir, proxy_url=proxy.url, local_network=bool(request.policy.approved_local_ports))
            sandbox_policy = EffectiveSandboxPolicy(
                request.workspace.resolve(),
                cwd,
                runtime_dir,
                request.config,
                request.policy,
                request.additional_read_directories,
                proxy.port,
            )
            execution = backend.prepare(sandbox_policy, wrapper_path)
        else:
            env = environment.runtime_env(runtime_dir, proxy_url="")
            execution = SandboxExecution(("/bin/zsh", "-df", str(wrapper_path)), False, "none")

        manager = ShellJobManager.for_session(ctx.session)

        async def cleanup() -> None:
            await proxy.close()
            shutil.rmtree(runtime_dir, ignore_errors=True)

        async def on_complete(record) -> None:
            violations = detect_sandbox_violations(
                sandboxed=record.sandboxed,
                stderr="".join(job.stderr),
                blocked_hosts=record.blocked_hosts,
            )
            record.sandbox_violations = tuple(item.metadata() for item in violations)
            record.partial_execution = bool(violations)
            if violations:
                try:
                    ctx.session.append(
                        "sandbox_violation",
                        {
                            "job_id": record.job_id,
                            "command": request.policy.normalized_command,
                            "violations": list(record.sandbox_violations),
                            "run_id": ctx.run_id,
                            "tool_call_id": ctx.tool_call_id,
                        },
                        force_fsync=True,
                    )
                except Exception:
                    pass
            if request.on_complete is not None:
                completed = request.on_complete(record)  # type: ignore[operator]
                if inspect.isawaitable(completed):
                    await completed

        job = await manager.start(
            argv=list(execution.argv),
            cwd=cwd,
            env=env,
            command=request.command,
            sandboxed=execution.sandboxed,
            final_cwd_path=final_cwd_path,
            emit_progress=ctx.emit_progress,
            output_limit=request.config.max_output_chars,
            interactive_stall_ms=request.config.interactive_stall_ms,
            blocked_hosts=lambda: set(proxy.blocked_hosts),
            on_complete=on_complete,
            cleanup=cleanup,
        )
        job.record.sandbox_status = status.metadata()
        job.record.effective_network_policy = {
            "allowed_domains": list(domain_policy.allowed_patterns),
            "denied_domains": list(domain_policy.denied_patterns),
            "allowed_ports": list(domain_policy.allowed_ports),
        }
        manager._save(job.record)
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
    bootstrap_source = f"source -- {_zsh_quote(str(bootstrap_path))}\n" if bootstrap else ""
    wrapper_path.write_text(
        "emulate -L zsh\n"
        "setopt aliases\n"
        + bootstrap_source
        + f"function _agentlab_final_cwd() {{ print -r -- \"$PWD\" > {_zsh_quote(str(final_cwd_path))}; }}\n"
        + "trap _agentlab_final_cwd EXIT HUP INT TERM\n"
        + f"source -- {_zsh_quote(str(command_path))}\n",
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
    roots = (workspace, *configured)
    if candidate.exists() and candidate.is_dir() and any(_is_within(candidate, root) for root in roots):
        return candidate, False
    # A legacy or manually corrupted session cwd must not survive merely
    # because the command fails before the normal cwd propagation step.
    ctx.session.set_shell_cwd(workspace)
    return workspace, True


async def _approve_dynamic_host(ctx: ToolExecutionContext, command: str, host: str, *, background: bool = False) -> bool:
    if ctx.approve is None:
        return False
    from agentlab.core.models import ApprovalDecision
    from agentlab.providers import ToolCall
    from agentlab.permissions import PermissionDecision

    call = ToolCall(
        f"shell-domain-{uuid4().hex[:12]}",
        "Bash",
        {"command": command, "description": f"Connect to dynamic hostname {host}", "host": host, "domain_approval": True, "run_in_background": background},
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
    roots = (workspace, *configured)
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
            "sandbox_status": job.record.sandbox_status,
            "sandbox_violations": list(job.record.sandbox_violations),
            "partial_execution": job.record.partial_execution,
            "awaiting_input": job.record.awaiting_input,
            "effective_network_policy": job.record.effective_network_policy,
            "shell_outcome": ShellOutcome.BACKGROUNDED.value,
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
    violations = list(job.record.sandbox_violations)
    parsed_violations = tuple(
        SandboxViolation(str(item.get("kind") or "filesystem"), str(item.get("summary") or "Seatbelt denied an operation"), str(item.get("evidence") or ""))
        for item in violations
    )
    failure = classify_sandbox_failure(return_code=job.record.return_code, violations=parsed_violations)
    outcome = _interpret_shell_outcome(job, request, failure)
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
        "sandbox_status": job.record.sandbox_status,
        "sandbox_violations": violations,
        "partial_execution": job.record.partial_execution,
        "awaiting_input": job.record.awaiting_input,
        "effective_network_policy": job.record.effective_network_policy,
        "cwd_reset": cwd_reset,
        "shell_outcome": outcome.value,
        "sandbox_failure": failure.metadata() if failure is not None else None,
        "error_type": _shell_error_type(outcome),
        "retryable": outcome == ShellOutcome.SANDBOX_BLOCKED,
        "recommended_next_action": _shell_next_action(outcome, failure),
    }
    preview, metadata = preview_with_artifact(
        ctx=ctx,
        tool_name="Bash",
        full_content=content,
        metadata=metadata,
        limit=min(ctx.output_limit, request.config.max_output_chars),
    )
    return ToolResult(
        ToolStatus.OK if outcome in {ShellOutcome.SUCCESS, ShellOutcome.INFORMATIONAL, ShellOutcome.PARTIAL} else ToolStatus.ERROR,
        preview,
        metadata,
    )


def _interpret_shell_outcome(
    job: ActiveShellJob,
    request: ShellRunRequest,
    failure: SandboxFailure | None,
) -> ShellOutcome:
    if job.record.status == "interrupted":
        return ShellOutcome.INTERRUPTED
    if job.record.timed_out and not job.record.backgrounded:
        return ShellOutcome.TIMED_OUT
    if failure is not None:
        return ShellOutcome.SANDBOX_BLOCKED
    if job.record.return_code == 0:
        return ShellOutcome.PARTIAL if job.record.sandbox_violations else ShellOutcome.SUCCESS
    executables = {item.executable for item in request.policy.plan.subcommands}
    if job.record.return_code == 1 and executables and executables <= {"rg", "grep", "diff", "test", "["}:
        return ShellOutcome.INFORMATIONAL
    if job.record.return_code == 1 and executables == {"find"}:
        return ShellOutcome.PARTIAL
    return ShellOutcome.COMMAND_FAILED


def _shell_error_type(outcome: ShellOutcome) -> str | None:
    return {
        ShellOutcome.SANDBOX_BLOCKED: "sandbox_violation",
        ShellOutcome.TIMED_OUT: "timeout",
        ShellOutcome.INTERRUPTED: "interrupted",
        ShellOutcome.COMMAND_FAILED: "tool_error",
    }.get(outcome)


def _shell_next_action(outcome: ShellOutcome, failure: SandboxFailure | None) -> str:
    if outcome != ShellOutcome.SANDBOX_BLOCKED or failure is None:
        return ""
    if failure.kind == "network":
        return "Request the exact hostname capability and retry inside the sandbox."
    return "A one-time read-only sandbox fallback may be requested when the command has no side effects."


def _resolve_setting_path(workspace: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve(strict=False) if path.is_absolute() else (workspace / path).resolve(strict=False)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


def _zsh_quote(value: str) -> str:
    return "'" + value.replace("'", "'\\''") + "'"
