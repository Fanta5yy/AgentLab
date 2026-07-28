"""Permission policy derived from one structured Bash command plan."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from agentlab.permissions import PermissionAction, PermissionDecision, PermissionMode, PermissionOutcome, PermissionRisk
from agentlab.shell_analysis import ShellCommandPlan, ShellRisk, analyze_shell_command, normalize_shell_command
from agentlab.shell_config import ShellConfig, ShellSandboxBackend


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

    def metadata(self) -> dict[str, object]:
        return {
            "shell_risk": self.risk,
            "shell_sandbox_backend": self.sandbox_backend,
            "shell_network": self.network,
            "shell_network_allowed": self.network_allowed,
            "shell_network_isolation": "domain_proxy" if self.sandboxed else "none",
            "shell_workspace_write": self.workspace_write,
            "shell_policy_reason": self.reason,
            "shell_normalized_command": self.normalized_command,
            "shell_sandbox_status": "available" if self.sandbox_available else "unavailable",
            "shell_sandboxed": self.sandboxed,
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
    session_allowed_domains: set[str] | None = None,
    run_in_background: bool = False,
    dangerously_disable_sandbox: bool = False,
    user_direct_shell: bool = False,
) -> ShellPolicyReport:
    del cwd
    config = config or ShellConfig()
    mode = PermissionMode.normalize(mode)
    plan = analyze_shell_command(command)
    backend, available = resolve_shell_backend(config.sandbox_backend)
    # v1 has only the macOS Seatbelt backend.  A request must never fall back
    # to an ordinary shell when that backend is disabled or unavailable.
    sandboxed = bool(config.enabled and available and not dangerously_disable_sandbox)
    outcome = _outcome_for(
        plan=plan,
        mode=mode,
        config=config,
        sandboxed=sandboxed,
        sandbox_available=available,
        dangerously_disable_sandbox=dangerously_disable_sandbox,
        run_in_background=run_in_background,
        session_allowed_domains=session_allowed_domains or set(),
        user_direct_shell=user_direct_shell,
    )
    outcome = replace(
        outcome,
        metadata={
            **outcome.metadata,
            "shell_sandboxed": sandboxed,
            "shell_dangerously_disable_sandbox": dangerously_disable_sandbox,
            "shell_run_in_background": run_in_background,
            "shell_user_direct": user_direct_shell,
            "shell_filesystem_allow_write": ["<workspace>", *config.filesystem.allow_write],
            "shell_filesystem_deny_write": list(config.filesystem.deny_write),
            "shell_filesystem_deny_read": ["<real-home>", *config.filesystem.deny_read],
            "shell_filesystem_deny_read_data": ["<workspace>/.env*", "<workspace>/.agentlab"],
            "shell_filesystem_sensitive_metadata_visible": True,
            "shell_allowed_domains": list(config.network.allowed_domains),
            "shell_denied_domains": list(config.network.denied_domains),
            "shell_allowed_ports": list(getattr(config.network, "allowed_ports", (80, 443))),
            "shell_environment": config.environment,
            "shell_trusted_bootstrap": bool(getattr(config, "trusted_bootstrap", False)),
            "rewindable": bool(plan.workspace_write and not plan.network and plan.risk not in {"dependency_install", "migration"} and sandboxed),
        },
    )
    network_allowed = _network_preallowed(plan, config, session_allowed_domains or set())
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
    )


def resolve_shell_backend(configured: ShellSandboxBackend) -> tuple[ShellSandboxBackend, bool]:
    # Keep policy preflight, command execution, and /doctor on the same
    # backend status contract instead of maintaining a second probe here.
    from agentlab.shell_sandbox import SeatbeltBackend

    del configured
    status = SeatbeltBackend().status()
    return "seatbelt", status.available


def _outcome_for(
    *,
    plan: ShellCommandPlan,
    mode: PermissionMode,
    config: ShellConfig,
    sandboxed: bool,
    sandbox_available: bool,
    dangerously_disable_sandbox: bool,
    run_in_background: bool,
    session_allowed_domains: set[str],
    user_direct_shell: bool,
) -> PermissionOutcome:
    if not plan.normalized_command:
        return _outcome(PermissionAction.HARD_DENY, "empty Bash command", plan)
    if plan.dangerous:
        return _outcome(
            PermissionAction.HARD_DENY,
            "Bash command targets a protected root/home boundary or pipes a remote script into a shell",
            plan,
            instruction="Do not retry this command. Choose a narrower, inspectable operation.",
            safer_alternative="Inspect the exact target first, then use a workspace-scoped command or a dedicated file tool.",
        )
    if dangerously_disable_sandbox:
        return _outcome(
            PermissionAction.BLOCKED_BY_SANDBOX,
            "AgentLab v1 does not execute Bash without a sandbox backend",
            plan,
            instruction="Remove dangerouslyDisableSandbox and run on macOS with sandbox-exec available.",
        )
    if not config.enabled:
        return _outcome(
            PermissionAction.BLOCKED_BY_SANDBOX,
            "AgentLab v1 requires the macOS Seatbelt sandbox backend",
            plan,
            instruction="Enable sandbox.enabled and run on macOS with sandbox-exec available.",
        )
    if not sandbox_available:
        return _outcome(
            PermissionAction.BLOCKED_BY_SANDBOX,
            "macOS Seatbelt is unavailable; AgentLab v1 fails closed",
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
    if plan.network and not _network_preallowed(plan, config, session_allowed_domains):
        if mode == PermissionMode.DONT_ASK:
            return _outcome(PermissionAction.BLOCKED_BY_MODE, "network hosts are not pre-approved in dontAsk mode", plan)
        return _outcome(PermissionAction.REVIEW_REQUIRED, "Bash network access requires hostname approval", plan)
    if user_direct_shell and sandboxed and not run_in_background:
        return _outcome(
            PermissionAction.ALLOW,
            "user-authored direct Bash command is a one-shot sandboxed authorization",
            plan,
        )
    if mode == PermissionMode.PLAN:
        if plan.read_only:
            return _outcome(PermissionAction.ALLOW, "AST-proven read-only Bash command in plan mode", plan)
        return _outcome(PermissionAction.REVIEW_REQUIRED, "non-read-only Bash command requires review in plan mode", plan)
    if plan.git_metadata_write:
        if mode == PermissionMode.DONT_ASK:
            return _outcome(PermissionAction.BLOCKED_BY_MODE, "Git metadata writes require review but dontAsk cannot prompt", plan)
        return _outcome(PermissionAction.REVIEW_REQUIRED, "Git metadata writes require explicit review", plan)
    if sandboxed and config.auto_allow_sandboxed and not plan.unknown:
        return _outcome(PermissionAction.ALLOW, "sandbox auto-allow permits this Seatbelt-contained Bash command", plan)
    if mode == PermissionMode.BYPASS_PERMISSIONS:
        return _outcome(PermissionAction.ALLOW, "authorized bypassPermissions mode", plan)
    if mode == PermissionMode.DONT_ASK:
        return _outcome(PermissionAction.BLOCKED_BY_MODE, "Bash command requires review but dontAsk cannot prompt", plan)
    return _outcome(PermissionAction.REVIEW_REQUIRED, f"{plan.risk} Bash command requires review", plan)


def _network_preallowed(plan: ShellCommandPlan, config: ShellConfig, session_allowed_domains: set[str]) -> bool:
    if not plan.network:
        return False
    denied = config.network.denied_domains
    allowed = config.network.allowed_domains
    if any(_domain_matches(host, pattern) for host in plan.hosts for pattern in denied):
        return False
    return bool(plan.hosts) and all(
        host in session_allowed_domains or any(_domain_matches(host, pattern) for pattern in allowed)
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


__all__ = [
    "ShellPolicyReport",
    "classify_shell_risk",
    "is_plan_safe_shell",
    "normalize_shell_command",
    "shell_policy_for_command",
]
