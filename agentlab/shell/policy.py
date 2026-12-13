"""Permission policy derived from one structured Bash command plan."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

from agentlab.security.models import (
    ApprovalPolicy,
    EffectivePermissionPolicy,
    PermissionAction,
    PermissionContext,
    PermissionDecision,
    PermissionMode,
    PermissionOutcome,
    PermissionRisk,
    effective_permission_policy,
)
from agentlab.shell.analysis import (
    ShellCommandPlan,
    ShellRisk,
    analyze_shell_command,
    loopback_ports_for_command,
    normalize_shell_command,
)
from agentlab.shell.config import ShellConfig, ShellSandboxBackend


class ShellExecutionRoute(StrEnum):
    SANDBOXED = "sandboxed"
    EXPANDED_SANDBOX = "expanded_sandbox"
    UNSANDBOXED_RETRY = "unsandboxed_retry"


@dataclass(frozen=True, slots=True)
class ShellAuthorization:
    """Host-issued execution route; tools cannot manufacture a fallback."""

    route: ShellExecutionRoute = ShellExecutionRoute.SANDBOXED
    grant_id: str = ""
    retry_of_job_id: str = ""


@dataclass(frozen=True, slots=True)
class ShellPolicyReport:
    plan: ShellCommandPlan
    risk: ShellRisk
    permission_decision: PermissionDecision
    outcome: PermissionOutcome
    workspace_write: bool
    network: bool
    network_allowed: bool
    sandbox_backend: ShellSandboxBackend
    reason: str
    normalized_command: str
    sandbox_available: bool
    sandboxed: bool
    authorization: ShellAuthorization = ShellAuthorization()
    approved_local_ports: tuple[int, ...] = ()

    def metadata(self) -> dict[str, object]:
        return {
            "shell_risk": self.risk,
            "shell_sandbox_backend": self.sandbox_backend,
            "shell_network": self.network,
            "shell_network_allowed": self.network_allowed,
            "shell_network_isolation": "domain_proxy" if self.sandboxed else "none",
            "shell_workspace_write": self.workspace_write,
            "external_write": self.plan.external_path_write,
            "shell_policy_reason": self.reason,
            "shell_normalized_command": self.normalized_command,
            "shell_sandbox_status": "available" if self.sandbox_available else "unavailable",
            "shell_sandboxed": self.sandboxed,
            "shell_execution_route": self.authorization.route.value,
            "shell_authorization_grant": self.authorization.grant_id,
            "shell_approved_local_ports": list(self.approved_local_ports),
            **self.plan.metadata(),
            **self.outcome.metadata_dict(),
        }


def classify_shell_risk(command: str) -> tuple[ShellRisk, str, bool, bool]:
    plan = analyze_shell_command(command)
    return plan.risk, _risk_reason(plan), plan.network, plan.workspace_write


def is_plan_safe_shell(command: str) -> bool:
    return analyze_shell_command(command).read_only


def shell_policy_for_command(
    command: str,
    *,
    mode: PermissionMode,
    cwd: Path,
    config: ShellConfig | None = None,
    effective_policy: EffectivePermissionPolicy | None = None,
    session_allowed_domains: set[str] | None = None,
    approved_local_ports: set[int] | None = None,
    run_in_background: bool = False,
    dangerously_disable_sandbox: bool = False,
    user_direct_shell: bool = False,
) -> ShellPolicyReport:
    config = config or ShellConfig()
    mode = PermissionMode.normalize(mode)
    effective_policy = effective_policy or effective_permission_policy(PermissionContext(mode=mode))
    from agentlab.shell.analysis import strip_noop_cwd_prefix

    # Preflight and execution must inspect the same command. A redundant
    # absolute `cd <cwd> &&` is not an external write capability.
    plan = analyze_shell_command(strip_noop_cwd_prefix(command, cwd))
    backend, available = resolve_shell_backend(config.sandbox_backend)
    # v1 has only the macOS Seatbelt backend.  A request must never fall back
    # to an ordinary shell when that backend is disabled or unavailable.
    sandboxed = bool(config.enabled and available and not dangerously_disable_sandbox and not effective_policy.dangerous_bypass)
    outcome = _outcome_for(
        plan=plan,
        mode=mode,
        effective_policy=effective_policy,
        config=config,
        sandboxed=sandboxed,
        sandbox_available=available,
        dangerously_disable_sandbox=dangerously_disable_sandbox,
        run_in_background=run_in_background,
        session_allowed_domains=session_allowed_domains or set(),
        approved_local_ports=approved_local_ports or set(),
        user_direct_shell=user_direct_shell,
    )
    outcome = replace(
        outcome,
        metadata={
            **outcome.metadata,
            "shell_sandboxed": sandboxed,
            "shell_dangerously_disable_sandbox": dangerously_disable_sandbox,
            "shell_dangerous_bypass": effective_policy.dangerous_bypass,
            "shell_run_in_background": run_in_background,
            "shell_user_direct": user_direct_shell,
            "shell_filesystem_allow_write": ["<workspace>", *config.filesystem.allow_write],
            "shell_filesystem_deny_write": list(config.filesystem.deny_write),
            "shell_filesystem_read_scope": "broad_except_sensitive",
            "shell_filesystem_deny_read": ["<sensitive-path-registry>", *config.filesystem.deny_read],
            "shell_filesystem_deny_read_data": ["<workspace>/.env secrets", "<workspace>/.agentlab"],
            "shell_filesystem_sensitive_metadata_visible": True,
            "shell_allowed_domains": list(config.network.allowed_domains),
            "shell_denied_domains": list(config.network.denied_domains),
            "shell_allowed_ports": list(getattr(config.network, "allowed_ports", (80, 443))),
            "shell_environment": config.environment,
            "shell_checkpoint_scope": "ordinary_files_except_dependency_caches_and_known_build_outputs",
            "shell_trusted_bootstrap": bool(getattr(config, "trusted_bootstrap", False)),
            "shell_allow_unsandboxed_fallback": config.allow_unsandboxed_fallback,
            "shell_interactive_stall_ms": config.interactive_stall_ms,
            "rewindable": bool(plan.workspace_write and not plan.network and plan.risk not in {"dependency_install", "migration"} and sandboxed),
        },
    )
    network_allowed = _network_preallowed(plan, config, session_allowed_domains or set(), approved_local_ports or set())
    return ShellPolicyReport(
        plan=plan,
        risk=plan.risk,
        permission_decision=outcome.decision,
        outcome=outcome,
        workspace_write=plan.workspace_write or not plan.read_only,
        network=plan.network,
        network_allowed=network_allowed,
        sandbox_backend=backend,
        reason=outcome.reason,
        normalized_command=plan.normalized_command,
        sandbox_available=available,
        sandboxed=sandboxed,
        authorization=ShellAuthorization(),
        approved_local_ports=tuple(sorted(approved_local_ports or set())),
    )


def resolve_shell_backend(configured: ShellSandboxBackend) -> tuple[ShellSandboxBackend, bool]:
    # Keep policy preflight, command execution, and /doctor on the same
    # backend status contract instead of maintaining a second probe here.
    from agentlab.shell.sandbox import shell_sandbox_backend

    status = shell_sandbox_backend(ShellConfig(sandbox_backend=configured)).status()
    return configured, status.available


def _outcome_for(
    *,
    plan: ShellCommandPlan,
    mode: PermissionMode,
    effective_policy: EffectivePermissionPolicy,
    config: ShellConfig,
    sandboxed: bool,
    sandbox_available: bool,
    dangerously_disable_sandbox: bool,
    run_in_background: bool,
    session_allowed_domains: set[str],
    approved_local_ports: set[int],
    user_direct_shell: bool,
) -> PermissionOutcome:
    if not plan.normalized_command:
        return _outcome(PermissionAction.HARD_DENY, "empty Bash command", plan)
    if effective_policy.dangerous_bypass:
        return _outcome(
            PermissionAction.ALLOW,
            "explicit dangerous bypass permits unsandboxed Bash execution",
            plan,
        )
    if plan.dangerous:
        return _outcome(
            PermissionAction.HARD_DENY,
            "Bash command targets a protected root/home boundary or pipes a remote script into a shell",
            plan,
            instruction="Do not retry this command. Choose a narrower, inspectable operation.",
            safer_alternative="Inspect the exact target first, then use a workspace-scoped command or a dedicated file tool.",
        )
    if plan.unsafe_git_override:
        return _outcome(
            PermissionAction.HARD_DENY,
            "Git environment or command-line path override is not allowed",
            plan,
            instruction="Remove GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE and --git-dir/--work-tree overrides.",
        )
    if plan.sensitive_path_reference:
        return _outcome(
            PermissionAction.HARD_DENY,
            "Bash references a protected credential or AgentLab control path",
            plan,
            instruction="Use a non-sensitive workspace file. Real .env, credentials and AgentLab state are never available to Bash.",
        )
    if plan.parse_status == "invalid_syntax":
        return _outcome(
            PermissionAction.HARD_DENY,
            "Bash syntax is invalid",
            plan,
            instruction="Fix the shell syntax before retrying; this is not a permission request.",
        )
    if dangerously_disable_sandbox:
        return _outcome(
            PermissionAction.BLOCKED_BY_SANDBOX,
            "AgentLab v1 does not execute Bash without a sandbox backend",
            plan,
            instruction="Remove dangerouslyDisableSandbox and use an available sandbox backend.",
        )
    if not config.enabled:
        return _outcome(
            PermissionAction.BLOCKED_BY_SANDBOX,
            "AgentLab requires an enabled sandbox backend",
            plan,
            instruction="Enable sandbox.enabled and use an available sandbox backend.",
        )
    if not sandbox_available:
        return _outcome(
            PermissionAction.BLOCKED_BY_SANDBOX,
            f"The {config.sandbox_backend} sandbox is unavailable; AgentLab fails closed",
            plan,
            instruction="Use dedicated tools or ask the user to run the command manually.",
        )
    denied_hosts = [
        host
        for host in plan.hosts
        if any(_domain_matches(host, pattern) for pattern in config.network.denied_domains)
    ]
    if denied_hosts:
        return _outcome(
            PermissionAction.HARD_DENY,
            f"Bash network access is denied for hostname(s): {', '.join(denied_hosts)}",
            plan,
            instruction="Use a hostname allowed by sandbox.network policy.",
        )
    if plan.network and not _network_preallowed(plan, config, session_allowed_domains, approved_local_ports):
        return _review_or_block(effective_policy, "Bash network access requires hostname approval", plan)
    if user_direct_shell and sandboxed and not run_in_background:
        return _outcome(
            PermissionAction.ALLOW,
            "user-authored direct Bash command is a one-shot sandboxed authorization",
            plan,
        )
    if mode == PermissionMode.PLAN:
        if plan.read_only:
            return _outcome(PermissionAction.ALLOW, "AST-proven read-only Bash command in plan mode", plan)
        return _outcome(PermissionAction.BLOCKED_BY_MODE, "non-read-only Bash command is blocked in plan mode", plan)
    if plan.external_path_write:
        return _review_or_block(
            effective_policy,
            "workspace-external Bash writes require a user-approved exact path capability",
            plan,
        )
    if any(capability in {"destructive", "config"} for capability in plan.git_capabilities):
        outcome = _review_or_block(effective_policy, "destructive Git operation requires explicit human review", plan)
        return replace(outcome, metadata={**outcome.metadata, "auto_review_forbidden": True, "git_human_review": True})
    if plan.git_metadata_write:
        return _review_or_block(effective_policy, "Git metadata writes require explicit review", plan)
    if plan.risk in {"dependency_install", "migration"}:
        return _review_or_block(effective_policy, f"{plan.risk} requires review outside the normal workspace-edit allowance", plan)
    if (
        sandboxed
        and plan.network
        and _network_preallowed(plan, config, session_allowed_domains, approved_local_ports)
        and not plan.workspace_write
        and not plan.external_path_write
        and not plan.unknown
    ):
        return _outcome(PermissionAction.ALLOW, "sandboxed network command uses approved hostname capability", plan)
    if sandboxed and plan.read_only and not plan.unknown:
        return _outcome(PermissionAction.ALLOW, "sandbox-contained read-only Bash command", plan)
    # default 模式对齐 Codex 的 workspace-write 默认档：沙箱内、无网络、无外部写、
    # AST 可证明安全的 workspace 写直接放行。external_path_write / git 写 /
    # dependency_install / migration / 网络都在上方分支优先拦截。network+write
    # 组合（如 curl -o file <host>）故意不在此放行，落到 review。
    if sandboxed and plan.workspace_write and not plan.network and not plan.external_path_write and not plan.unknown:
        return _outcome(PermissionAction.ALLOW, f"sandbox-contained workspace write is allowed in {mode.value}", plan)
    return _review_or_block(effective_policy, f"{plan.risk} Bash command requires review", plan)


def _review_or_block(policy: EffectivePermissionPolicy, reason: str, plan: ShellCommandPlan) -> PermissionOutcome:
    if policy.approval_policy == ApprovalPolicy.NEVER:
        return _outcome(PermissionAction.BLOCKED_BY_MODE, f"{reason}; approval policy is never", plan)
    return _outcome(PermissionAction.REVIEW_REQUIRED, reason, plan)


def _network_preallowed(plan: ShellCommandPlan, config: ShellConfig, session_allowed_domains: set[str], local_ports: set[int] | None = None) -> bool:
    if not plan.network:
        return False
    denied = config.network.denied_domains
    allowed = config.network.allowed_domains
    if any(_domain_matches(host, pattern) for host in plan.hosts for pattern in denied):
        return False
    loopback_hosts = {"localhost", "127.0.0.1", "::1"}
    requested_local = loopback_ports_for_command(plan.command)
    if set(plan.hosts) & loopback_hosts and (not requested_local or not set(requested_local) <= (local_ports or set())):
        return False
    return bool(plan.hosts) and all(
        host in loopback_hosts or host in session_allowed_domains or any(_domain_matches(host, pattern) for pattern in allowed)
        for host in plan.hosts
    )


def _domain_matches(host: str, pattern: str) -> bool:
    host = host.lower().rstrip(".")
    pattern = pattern.lower().rstrip(".")
    if pattern == "*":
        return True
    if pattern.startswith("*."):
        suffix = pattern[1:]
        return host.endswith(suffix) and host != suffix[1:]
    return host == pattern


def _risk_reason(plan: ShellCommandPlan) -> str:
    if plan.parse_status == "legacy":
        return "Bash parser is unavailable; a bounded legacy tokenizer analyzed this simple command"
    if plan.parse_status != "ok":
        return f"Bash parsing status is {plan.parse_status}"
    return f"structured Bash analysis classified command as {plan.risk}"


def _outcome(
    action: PermissionAction,
    reason: str,
    plan: ShellCommandPlan,
    *,
    instruction: str = "",
    safer_alternative: str = "",
) -> PermissionOutcome:
    risk = {
        "read_only": PermissionRisk.READ_ONLY,
        "workspace_write": PermissionRisk.WORKSPACE_WRITE,
        "dependency_install": PermissionRisk.INSTALL,
        "migration": PermissionRisk.MIGRATION,
        "network": PermissionRisk.NETWORK,
        "dangerous": PermissionRisk.DANGEROUS,
        "unknown": PermissionRisk.UNKNOWN,
    }[plan.risk]
    return PermissionOutcome(
        action=action,
        reason=reason,
        risk=risk,
        agent_instruction=instruction,
        user_explanation=reason,
        safer_alternative=safer_alternative,
        metadata=plan.metadata(),
    )


def unsandboxed_retry_permission(
    report: ShellPolicyReport,
    *,
    policy: EffectivePermissionPolicy,
    config: ShellConfig,
) -> PermissionOutcome:
    """Return the only approval path that may unlock an unsandboxed retry.

    This is intentionally narrower than Claude Code: Auto can only consider a
    proven read-only local command.  Writes and network operations keep the OS
    sandbox as their enforcement boundary and therefore need a human route.
    """

    plan = report.plan
    if not config.allow_unsandboxed_fallback:
        return _outcome(PermissionAction.BLOCKED_BY_SANDBOX, "unsandboxed fallback is disabled by sandbox settings", plan)
    if plan.dangerous or plan.unsafe_git_override or plan.sensitive_path_reference or plan.external_path_write or plan.network or not plan.read_only or plan.unknown:
        return _outcome(
            PermissionAction.HARD_DENY,
            "this command is not eligible for an unsandboxed fallback",
            plan,
            instruction="Keep the operation inside the sandbox or ask the user for a narrower capability.",
        )
    if policy.approval_policy == ApprovalPolicy.NEVER:
        return _outcome(PermissionAction.BLOCKED_BY_MODE, "unsandboxed fallback requires approval but approval policy is never", plan)
    return _outcome(PermissionAction.REVIEW_REQUIRED, "sandbox blocked a read-only command; one unsandboxed retry requires approval", plan)


__all__ = [
    "ShellAuthorization",
    "ShellExecutionRoute",
    "ShellPolicyReport",
    "classify_shell_risk",
    "is_plan_safe_shell",
    "normalize_shell_command",
    "shell_policy_for_command",
    "unsandboxed_retry_permission",
]
