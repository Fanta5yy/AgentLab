"""集中决定工具应当执行、询问还是拒绝。"""

from __future__ import annotations

import ipaddress
from fnmatch import fnmatch
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from agentlab.security.models import (
    PermissionAction,
    PermissionContext,
    PermissionDecision,
    PermissionMode,
    PermissionOutcome,
    PermissionRisk,
    ToolCapability,
    ToolDescriptor,
    _permission_context_from_run_config,
    effective_permission_policy,
)
from agentlab.security.paths import is_protected_write_path, is_sensitive_path, resolve_workspace_path
from agentlab.security.rules import (
    PermissionRule,
    PermissionRuleAction,
    PermissionRuleMatch,
    PermissionRules,
    _split_subject,
)
from agentlab.web.config import normalize_host


def tool_allowlist_allows(
    rules: tuple[PermissionRule, ...] | list[PermissionRule],
    *,
    tool_name: str,
    tool_annotations: object | None,
    arguments: dict,
    cwd: Path,
) -> bool:
    """Whether a run-local workflow allowlist permits this exact invocation.

    This is deliberately separate from user permission rules: matching here is
    an additional ceiling and never turns a normal review into an allow.
    """

    if not rules:
        return True
    descriptor = describe_tool(tool_name=tool_name, tool_annotations=tool_annotations, arguments=arguments)
    return PermissionRules(allow=tuple(rules)).match(descriptor=descriptor, arguments=arguments, cwd=cwd) is not None


def tool_allowlist_may_expose(
    rules: tuple[PermissionRule, ...] | list[PermissionRule],
    *,
    tool_name: str,
    tool_annotations: object | None,
) -> bool:
    """Conservative schema filter for a run-local workflow allowlist."""

    if not rules:
        return True
    descriptor = describe_tool(tool_name=tool_name, tool_annotations=tool_annotations, arguments={})
    subject_tool, _ = _split_subject(descriptor.permission_subject)
    for rule in rules:
        if rule.tool in {"Read", "Edit", "Bash", "Agent"} and rule.tool == subject_tool:
            return True
        if rule.tool.startswith("mcp__") and (tool_name.startswith("mcp__") or tool_name == "mcp_call_tool"):
            return True
        if fnmatch(tool_name, rule.tool):
            return True
    return False


READ_TOOL_DEFAULTS = {
    "Read",
    "Glob",
    "Grep",
    "read_file",
    "read_tool_result",
    "read_artifact",
    "list_dir",
    "search_text",
    "glob_files",
    "web_search",
    "web_fetch",
    "TaskList",
    "TaskGet",
}
PLAN_ONLY_TOOL_DEFAULTS = {"ExitPlanMode"}
WRITE_TOOL_DEFAULTS = {"edit_file", "write_file", "apply_patch"}
WRITE_TOOL_DEFAULTS |= {"Edit", "Write", "NotebookEdit"}
SHELL_TOOLS = {"Bash"}


def _outcome(
    action: PermissionAction,
    reason: str,
    *,
    risk: PermissionRisk = PermissionRisk.UNKNOWN,
    agent_instruction: str = "",
    user_explanation: str = "",
    safer_alternative: str = "",
    metadata: dict[str, Any] | None = None,
) -> PermissionOutcome:
    return PermissionOutcome(
        action=action,
        reason=reason,
        risk=risk,
        agent_instruction=agent_instruction,
        user_explanation=user_explanation or reason,
        safer_alternative=safer_alternative,
        metadata=metadata or {},
    )


def classify_shell_command(command: str) -> PermissionDecision:
    from agentlab.shell.policy import classify_shell_risk

    risk, _, _, _ = classify_shell_risk(command)
    if risk == "dangerous":
        return PermissionDecision.DENY
    if risk in {"read_only", "verification"}:
        return PermissionDecision.ALLOW
    return PermissionDecision.ASK


def classify_plan_shell_command(command: str) -> PermissionDecision:
    from agentlab.shell.policy import is_plan_safe_shell

    return PermissionDecision.ALLOW if is_plan_safe_shell(command) else PermissionDecision.DENY


def describe_tool(*, tool_name: str, tool_annotations: object | None = None, arguments: dict | None = None) -> ToolDescriptor:
    arguments = arguments or {}
    read_only = bool(getattr(tool_annotations, "read_only", tool_name in READ_TOOL_DEFAULTS))
    side_effects = bool(getattr(tool_annotations, "side_effects", tool_name not in READ_TOOL_DEFAULTS))
    plan_only = bool(getattr(tool_annotations, "plan_only", False) or tool_name in PLAN_ONLY_TOOL_DEFAULTS)
    path_arg = str(getattr(tool_annotations, "path_arg", "") or "")
    permission_subject = str(getattr(tool_annotations, "permission_subject", "") or "")
    plan_safe = bool(getattr(tool_annotations, "plan_safe", False))
    destructive = bool(getattr(tool_annotations, "destructive", False))
    if tool_name == "apply_patch":
        try:
            from agentlab.workspace.patch import parse_patch

            destructive = any(operation.operation in {"delete", "move"} for operation in parse_patch(str(arguments.get("patch") or "")))
        except Exception:
            destructive = False
    capabilities = _annotation_capabilities(tool_annotations)
    if not capabilities:
        capabilities = _default_capabilities(tool_name, read_only=read_only, side_effects=side_effects, plan_safe=plan_safe, destructive=destructive)
    if not path_arg:
        if tool_name in {"Read", "Write", "Edit", "NotebookEdit", "read_file", "write_file", "edit_file"}:
            path_arg = "file_path"
        elif tool_name in WRITE_TOOL_DEFAULTS | {"Glob", "Grep", "list_dir", "search_text", "glob_files"}:
            path_arg = "path"
    if not permission_subject:
        permission_subject = _default_subject(tool_name, arguments=arguments)
    return ToolDescriptor(
        name=tool_name,
        capabilities=frozenset(capabilities),
        permission_subject=permission_subject,
        path_arg=path_arg,
        plan_only=plan_only,
        read_only=read_only,
        side_effects=side_effects,
        plan_safe=plan_safe,
        destructive=destructive,
    )


def decide_tool_permission(
    *,
    mode: PermissionMode,
    tool_name: str,
    tool_annotations: object | None = None,
    arguments: dict,
    cwd: Path,
    run_config: object | None = None,
    session_id: str = "",
    user_direct_shell: bool = False,
) -> PermissionDecision:
    """Classify whether a tool can run immediately, needs approval, or is denied."""

    return decide_tool_permission_outcome(
        mode=mode,
        tool_name=tool_name,
        tool_annotations=tool_annotations,
        arguments=arguments,
        cwd=cwd,
        run_config=run_config,
        session_id=session_id,
        user_direct_shell=user_direct_shell,
    ).decision


def decide_tool_permission_outcome(
    *,
    mode: PermissionMode,
    tool_name: str,
    tool_annotations: object | None = None,
    arguments: dict,
    cwd: Path,
    run_config: object | None = None,
    session_id: str = "",
    user_direct_shell: bool = False,
    tool_call_id: str = "",
) -> PermissionOutcome:
    context = _permission_context_from_run_config(run_config, mode=PermissionMode.normalize(mode))
    policy = effective_permission_policy(context)
    outcome = _decide_tool_permission_outcome(
        mode=policy.mode,
        tool_name=tool_name,
        tool_annotations=tool_annotations,
        arguments=arguments,
        cwd=cwd,
        run_config=run_config,
        session_id=session_id,
        user_direct_shell=user_direct_shell,
        tool_call_id=tool_call_id,
    )
    metadata = {**policy.metadata(), **outcome.metadata}
    if outcome.action == PermissionAction.REVIEW_REQUIRED and not policy.approvals_allowed:
        return PermissionOutcome(
            PermissionAction.BLOCKED_BY_MODE,
            f"{outcome.reason}; approval policy is never",
            risk=outcome.risk,
            agent_instruction=outcome.agent_instruction or "Use an operation allowed inside the current sandbox policy.",
            user_explanation=outcome.user_explanation,
            safer_alternative=outcome.safer_alternative,
            metadata={**metadata, "approval_suppressed": True},
        )
    return PermissionOutcome(
        outcome.action,
        outcome.reason,
        risk=outcome.risk,
        agent_instruction=outcome.agent_instruction,
        user_explanation=outcome.user_explanation,
        safer_alternative=outcome.safer_alternative,
        metadata=metadata,
    )


def _decide_tool_permission_outcome(
    *,
    mode: PermissionMode,
    tool_name: str,
    tool_annotations: object | None = None,
    arguments: dict,
    cwd: Path,
    run_config: object | None = None,
    session_id: str = "",
    user_direct_shell: bool = False,
    tool_call_id: str = "",
) -> PermissionOutcome:
    """Return a structured permission outcome for tool execution."""

    mode = PermissionMode.normalize(mode)
    context = _permission_context_from_run_config(run_config, mode=mode)
    policy = effective_permission_policy(context)
    mode = policy.mode
    descriptor = describe_tool(tool_name=tool_name, tool_annotations=tool_annotations, arguments=arguments)
    metadata = {
        "matched_mode": mode.value,
        "tool_capabilities": sorted(capability.value for capability in descriptor.capabilities),
        "permission_subject": descriptor.permission_subject,
        "permission_context_sources": list(context.settings_sources),
        "permission_caller_kind": context.caller_kind,
        "permission_caller_id": context.caller_id,
        "project_trusted": context.project_trusted,
        "project_settings_digest": context.project_settings_digest,
        "project_identity": list(context.project_identity),
        "ignored_untrusted_settings": list(context.ignored_untrusted_fields),
        "sandbox_backend_status": context.sandbox_backend_status,
        "user_direct_shell": user_direct_shell,
        "permission_tool_call_id": tool_call_id,
        **policy.metadata(),
    }
    rule_match = None

    if descriptor.plan_only and mode != PermissionMode.PLAN:
        return _outcome(
            PermissionAction.BLOCKED_BY_MODE,
            f"{tool_name} is only available in plan mode",
            risk=PermissionRisk.READ_ONLY,
            agent_instruction="Use this planning tool only after switching to plan mode.",
            safer_alternative="Reply normally or switch to plan mode before asking planning questions.",
            metadata=metadata,
        )

    if tool_name == "ExitPlanMode" and mode == PermissionMode.PLAN:
        return _outcome(PermissionAction.ALLOW, "ExitPlanMode is the plan approval boundary", risk=PermissionRisk.READ_ONLY, metadata=metadata)
    if tool_name == "EnterPlanMode" and mode != PermissionMode.PLAN:
        return _outcome(PermissionAction.ALLOW, "EnterPlanMode creates only session-scoped plan state", risk=PermissionRisk.READ_ONLY, metadata=metadata)

    # Fetching a page is an external network operation even though it does not
    # mutate the workspace. Keep its public-read policy ahead of generic rules
    # so neither a broad allow rule nor AUTO can bypass URL/SSRF protections.
    if tool_name == "web_fetch":
        return _web_fetch_permission_outcome(
            mode=mode,
            arguments=arguments,
            run_config=run_config,
            tool_call_id=tool_call_id,
            metadata=metadata,
        )

    # The shell report is a mandatory OS-boundary precondition.  A Bash allow
    # rule can remove a prompt only after Seatbelt is available; it cannot
    # turn an unavailable sandbox or a hard-danger command into an allow.
    if ToolCapability.RUN_SHELL in descriptor.capabilities or tool_name in SHELL_TOOLS:
        if bool(arguments.get("dangerouslyDisableSandbox") or arguments.get("dangerously_disable_sandbox")):
            return _outcome(
                PermissionAction.HARD_DENY,
                "dangerouslyDisableSandbox is a retired tool argument and cannot bypass the Shell sandbox",
                risk=PermissionRisk.DANGEROUS,
                agent_instruction="Run the command normally; only the host can authorize a one-shot fallback after a real sandbox failure.",
                metadata=metadata,
            )
        shell_report = shell_policy_report(
            command=str(arguments.get("command", "")),
            mode=mode,
            cwd=cwd,
            run_config=run_config,
            run_in_background=bool(arguments.get("run_in_background", arguments.get("runInBackground", False))),
            dangerously_disable_sandbox=False,
            user_direct_shell=user_direct_shell,
        )
        shell_outcome = shell_report.outcome
        rule_match = context.rules.match(descriptor=descriptor, arguments=arguments, cwd=cwd)
        if shell_outcome.action == PermissionAction.HARD_DENY:
            return PermissionOutcome(
                shell_outcome.action,
                shell_outcome.reason,
                risk=shell_outcome.risk,
                agent_instruction=shell_outcome.agent_instruction,
                user_explanation=shell_outcome.user_explanation,
                safer_alternative=shell_outcome.safer_alternative,
                metadata={**metadata, **shell_outcome.metadata},
            )
        # A user-maintained deny remains the most specific explanation for a
        # rejected legacy sandbox-disable request. It cannot make execution
        # more permissive, but it must retain deny-before-sandbox precedence.
        if shell_outcome.action == PermissionAction.BLOCKED_BY_SANDBOX:
            if rule_match is not None and rule_match.action == PermissionRuleAction.DENY:
                return _outcome_for_rule(tool_name, descriptor, arguments, cwd, mode=mode, rule_match=rule_match, metadata=metadata)
            return PermissionOutcome(
                shell_outcome.action,
                shell_outcome.reason,
                risk=shell_outcome.risk,
                agent_instruction=shell_outcome.agent_instruction,
                user_explanation=shell_outcome.user_explanation,
                safer_alternative=shell_outcome.safer_alternative,
                metadata={**metadata, **shell_outcome.metadata},
            )
    if rule_match is None:
        rule_match = context.rules.match(descriptor=descriptor, arguments=arguments, cwd=cwd)
    if rule_match is not None:
        mandatory_shell_review = bool(
            (ToolCapability.RUN_SHELL in descriptor.capabilities or tool_name in SHELL_TOOLS)
            and (
                not shell_report.sandboxed
                or (shell_report.network and not shell_report.network_allowed)
            )
        )
        if rule_match.action != PermissionRuleAction.ALLOW or not mandatory_shell_review:
            return _outcome_for_rule(tool_name, descriptor, arguments, cwd, mode=mode, rule_match=rule_match, metadata=metadata)

    if ToolCapability.DANGEROUS in descriptor.capabilities:
        return _outcome(
            PermissionAction.HARD_DENY,
            f"{tool_name} is classified as dangerous",
            risk=PermissionRisk.DANGEROUS,
            agent_instruction="Do not retry dangerous tool calls. Choose a safer alternative.",
            metadata=metadata,
        )

    if ToolCapability.RUN_SHELL in descriptor.capabilities or tool_name in SHELL_TOOLS:
        return shell_policy_report(
            command=str(arguments.get("command", "")),
            mode=mode,
            cwd=cwd,
            run_config=run_config,
            run_in_background=bool(arguments.get("run_in_background", arguments.get("runInBackground", False))),
            dangerously_disable_sandbox=False,
            user_direct_shell=user_direct_shell,
        ).outcome

    if mode == PermissionMode.PLAN and _is_plan_artifact_write(descriptor, arguments, run_config=run_config):
        return _outcome(
            PermissionAction.ALLOW,
            "Plan mode may edit only its exact active plan file",
            risk=PermissionRisk.READ_ONLY,
            metadata={**metadata, "plan_artifact_write": True},
        )
    if tool_name in {"Read", "read_file"} and is_active_plan_path(
        arguments.get("file_path") or "", mode=mode, run_config=run_config
    ):
        return _outcome(
            PermissionAction.ALLOW,
            "Plan mode may read its exact active plan file",
            risk=PermissionRisk.READ_ONLY,
            metadata={**metadata, "plan_artifact_read": True},
        )

    path_error = _workspace_path_error(
        descriptor,
        arguments,
        cwd,
        context=context,
        metadata=metadata,
        tool_call_id=tool_call_id,
    )
    if path_error is not None:
        return path_error

    if descriptor.is_read_only:
        sensitive = _sensitive_read_target(descriptor, arguments, cwd)
        if sensitive is not None and not policy.dangerous_bypass:
            return _outcome(
                PermissionAction.HARD_DENY,
                f"{tool_name} cannot read protected path {sensitive}",
                risk=PermissionRisk.DANGEROUS,
                agent_instruction="Use a non-sensitive source file or an explicit redacted example.",
                metadata={**metadata, "sensitive_path": True, "path": str(sensitive)},
            )
        return _outcome(PermissionAction.ALLOW, f"{tool_name} is a non-sensitive read-only action", risk=PermissionRisk.READ_ONLY, metadata={**metadata, "broad_read": True})

    if mode == PermissionMode.PLAN:
        if tool_name == "Agent" and _is_builtin_readonly_agent(arguments):
            return _outcome(
                PermissionAction.ALLOW,
                "Built-in read-only subagent is plan-safe",
                risk=PermissionRisk.READ_ONLY,
                metadata={**metadata, "readonly_subagent_auto_allowed": True},
            )
        return _outcome(
            PermissionAction.BLOCKED_BY_MODE,
            f"{tool_name} has side effects and cannot run in plan mode",
            risk=_risk_for_descriptor(descriptor),
            agent_instruction="Stay in read-only exploration. Propose a plan instead of modifying files or external state.",
            safer_alternative="Use read_file, search_text, glob_files, list_dir, or ExitPlanMode.",
            metadata=metadata,
        )

    if tool_name == "apply_agent_candidate":
        return _outcome(
            PermissionAction.ALLOW,
            "subagent candidate owns its own final sandbox review",
            risk=PermissionRisk.WORKSPACE_WRITE,
            metadata={**metadata, "subagent_candidate_apply": True},
        )

    if _requires_protected_path_review(descriptor, arguments, cwd):
        return _protected_path_outcome(tool_name, descriptor, arguments, metadata=metadata)

    if policy.dangerous_bypass:
        return _outcome(
            PermissionAction.ALLOW,
            f"{tool_name} is allowed by the explicit dangerous bypass flag",
            risk=_risk_for_descriptor(descriptor),
            metadata={**metadata, "dangerous_bypass": True},
        )

    if ToolCapability.WRITE_WORKSPACE in descriptor.capabilities:
        # default 模式对齐 Codex 的 workspace-write 默认档：非破坏性、workspace 内、
        # 可 rewind 的普通文件写直接放行；破坏性操作（apply_patch delete/move）仍 review。
        # protected 路径（.git/.agentlab）已在 _requires_protected_path_review 拦截。
        if policy.workspace_write or not descriptor.destructive:
            return _outcome(
                PermissionAction.ALLOW,
                f"{tool_name} writes a normal workspace file in {mode.value} mode",
                risk=PermissionRisk.WORKSPACE_WRITE,
                metadata=metadata,
            )
        return _outcome(
            PermissionAction.REVIEW_REQUIRED,
            f"{tool_name} writes a workspace file",
            risk=PermissionRisk.WORKSPACE_WRITE,
            user_explanation=f"{tool_name} wants to modify {arguments.get(descriptor.path_arg or 'path', '')}",
            agent_instruction="Wait for user approval before changing workspace files.",
            metadata=metadata,
        )

    if ToolCapability.EXTERNAL_SIDE_EFFECT in descriptor.capabilities or ToolCapability.NETWORK in descriptor.capabilities:
        return _outcome(
            PermissionAction.REVIEW_REQUIRED,
            f"{tool_name} may affect external state",
            risk=_risk_for_descriptor(descriptor),
            user_explanation=f"{tool_name} may have external side effects and requires review.",
            agent_instruction="Wait for review before using external side-effect tools.",
            metadata=metadata,
        )

    if ToolCapability.SESSION_MUTATION in descriptor.capabilities or ToolCapability.SUBAGENT in descriptor.capabilities:
        if tool_name == "Agent" and _is_builtin_readonly_agent(arguments):
            return _outcome(
                PermissionAction.ALLOW,
                "Built-in read-only subagent is plan-safe",
                risk=PermissionRisk.READ_ONLY,
                metadata={**metadata, "readonly_subagent_auto_allowed": True},
            )
        return _outcome(
            PermissionAction.REVIEW_REQUIRED,
            f"{tool_name} mutates session/runtime state",
            risk=PermissionRisk.UNKNOWN,
            user_explanation=f"{tool_name} changes AgentLab session state and requires review.",
            agent_instruction="Wait for review before mutating session state.",
            metadata=metadata,
        )

    return _outcome(
        PermissionAction.REVIEW_REQUIRED,
        f"{tool_name} is not classified as read-only",
        risk=PermissionRisk.UNKNOWN,
        user_explanation=f"{tool_name} may have side effects and requires review.",
        agent_instruction="Wait for review before using unclassified tools.",
        metadata=metadata,
    )


def _web_fetch_permission_outcome(
    *,
    mode: PermissionMode,
    arguments: dict,
    run_config: object | None,
    tool_call_id: str,
    metadata: dict[str, Any],
) -> PermissionOutcome:
    del mode
    raw_url = str(arguments.get("url") or "")
    try:
        parsed = urlsplit(raw_url)
        host = normalize_host(parsed.hostname or "")
    except (ValueError, TypeError):
        parsed = None
        host = ""
    try:
        literal = ipaddress.ip_address(host) if host else None
    except ValueError:
        literal = None
    if (
        parsed is None
        or parsed.scheme.lower() not in {"http", "https"}
        or not host
        or parsed.username is not None
        or parsed.password is not None
        or host == "localhost"
        or host.endswith(".localhost")
        or literal is not None
    ):
        return _outcome(
            PermissionAction.HARD_DENY,
            "web_fetch only permits public HTTP(S) hostnames; localhost, IP literals, and URL credentials are forbidden",
            risk=PermissionRisk.NETWORK,
            agent_instruction="Do not retry this URL. Use a public hostname without credentials.",
            metadata={**metadata, "web_domain_approval": True, "web_host": host, "web_permanent_deny": True},
        )
    from agentlab.shell.config import shell_config_from_run_config
    from agentlab.shell.proxy import DomainPolicy
    from agentlab.web.trust import is_preapproved_web_fetch_url

    shell = shell_config_from_run_config(run_config)
    web_allowed = tuple(getattr(run_config, "web_fetch_allowed_domains", ()) or ())
    web_denied = tuple(getattr(run_config, "web_fetch_denied_domains", ()) or ())
    # A denial from either surface always wins. sandbox.network remains a
    # backward-compatible Fetch control, while web.fetch only scopes to Fetch.
    denied_policy = DomainPolicy(
        denied_patterns=(*shell.network.denied_domains, *web_denied),
    ).decision(host)
    shell_policy = DomainPolicy(
        allowed_patterns=shell.network.allowed_domains,
        denied_patterns=shell.network.denied_domains,
    ).decision(host)
    web_policy = DomainPolicy(
        allowed_patterns=web_allowed,
        denied_patterns=web_denied,
    ).decision(host)
    web_metadata = {
        **metadata,
        "web_domain_approval": True,
        "web_host": host,
        "web_fetch_policy": web_policy,
        "shell_host_policy": shell_policy,
    }
    if denied_policy == "deny":
        return _outcome(
            PermissionAction.HARD_DENY,
            f"web_fetch is denied for hostname {host}",
            risk=PermissionRisk.NETWORK,
            agent_instruction="Do not retry this hostname. Choose another public source.",
            metadata=web_metadata,
        )
    if web_policy == "allow":
        return _outcome(
            PermissionAction.ALLOW,
            f"web_fetch hostname {host} is approved by web.fetch settings",
            risk=PermissionRisk.NETWORK,
            metadata={**web_metadata, "web_trust_source": "web_settings"},
        )
    if shell_policy == "allow":
        return _outcome(
            PermissionAction.ALLOW,
            f"web_fetch hostname {host} is approved by sandbox.network",
            risk=PermissionRisk.NETWORK,
            metadata={**web_metadata, "web_trust_source": "sandbox_network"},
        )
    session_allowed = set(getattr(run_config, "web_fetch_session_allowed_domains", set()) or ())
    call_allowed = getattr(run_config, "web_fetch_call_allowed_domains", {})
    if tool_call_id and isinstance(call_allowed, dict):
        session_allowed.update(call_allowed.get(tool_call_id, set()))
    if host in session_allowed:
        return _outcome(
            PermissionAction.ALLOW,
            f"web_fetch hostname {host} is approved for this Web session",
            risk=PermissionRisk.NETWORK,
            metadata={**web_metadata, "web_trust_source": "session_grant"},
        )
    if is_preapproved_web_fetch_url(raw_url):
        return _outcome(
            PermissionAction.ALLOW,
            f"web_fetch URL is an approved public documentation target",
            risk=PermissionRisk.NETWORK,
            metadata={**web_metadata, "web_trust_source": "builtin_preapproved"},
        )
    grants = getattr(run_config, "web_read_grants", None)
    if grants is not None and grants.permits(raw_url):
        return _outcome(
            PermissionAction.ALLOW,
            "web_fetch URL was returned by this run's web_search",
            risk=PermissionRisk.NETWORK,
            metadata={**web_metadata, "web_trust_source": "search_source"},
        )
    return _outcome(
        PermissionAction.REVIEW_REQUIRED,
        f"web_fetch needs approval for public hostname {host}",
        risk=PermissionRisk.NETWORK,
        user_explanation=f"AgentLab will fetch public hostname {host}.",
        agent_instruction="Wait for hostname approval before fetching this page.",
        metadata=web_metadata,
    )


def shell_policy_report(
    *,
    command: str,
    mode: PermissionMode,
    cwd: Path,
    run_config: object | None = None,
    run_in_background: bool = False,
    dangerously_disable_sandbox: bool = False,
    user_direct_shell: bool = False,
    tool_call_id: str = "",
):
    from agentlab.shell.config import shell_config_from_run_config
    from agentlab.shell.policy import shell_policy_for_command

    context = _permission_context_from_run_config(run_config, mode=PermissionMode.normalize(mode))
    allowed_domains = set(getattr(run_config, "shell_session_allowed_domains", set()))
    call_domains = getattr(run_config, "shell_call_allowed_domains", {})
    if tool_call_id and isinstance(call_domains, dict):
        allowed_domains.update(call_domains.get(tool_call_id, set()))
    local_ports = set(getattr(run_config, "shell_session_allowed_local_ports", set()))
    call_ports = getattr(run_config, "shell_call_allowed_local_ports", {})
    if tool_call_id and isinstance(call_ports, dict):
        local_ports.update(call_ports.get(tool_call_id, set()))
    return shell_policy_for_command(
        command,
        mode=context.mode,
        cwd=cwd,
        config=shell_config_from_run_config(run_config),
        effective_policy=effective_permission_policy(context),
        session_allowed_domains=allowed_domains,
        approved_local_ports=local_ports,
        run_in_background=run_in_background,
        dangerously_disable_sandbox=dangerously_disable_sandbox,
        user_direct_shell=user_direct_shell,
    )


def _annotation_capabilities(tool_annotations: object | None) -> set[ToolCapability]:
    raw = getattr(tool_annotations, "capabilities", None)
    if raw is None:
        return set()
    capabilities: set[ToolCapability] = set()
    for item in raw:
        try:
            capabilities.add(item if isinstance(item, ToolCapability) else ToolCapability(str(item)))
        except ValueError:
            continue
    return capabilities


def _default_capabilities(tool_name: str, *, read_only: bool, side_effects: bool, plan_safe: bool, destructive: bool) -> set[ToolCapability]:
    if tool_name in WRITE_TOOL_DEFAULTS:
        return {ToolCapability.WRITE_WORKSPACE}
    if tool_name in SHELL_TOOLS:
        return {ToolCapability.RUN_SHELL}
    if tool_name == "Agent":
        return {ToolCapability.SUBAGENT, ToolCapability.SESSION_MUTATION}
    if tool_name == "SendMessage":
        return {ToolCapability.SUBAGENT, ToolCapability.SESSION_MUTATION}
    if tool_name in {"TaskCreate", "TaskUpdate", "EnterPlanMode", "ExitPlanMode"}:
        return {ToolCapability.SESSION_MUTATION}
    if tool_name == "mcp_call_tool" or tool_name.startswith("mcp__"):
        if destructive:
            return {ToolCapability.EXTERNAL_SIDE_EFFECT}
        if read_only or plan_safe:
            return {ToolCapability.READ_WORKSPACE}
        return {ToolCapability.EXTERNAL_SIDE_EFFECT}
    if read_only and not side_effects:
        return {ToolCapability.READ_WORKSPACE}
    if side_effects:
        return {ToolCapability.EXTERNAL_SIDE_EFFECT}
    return set()


def _default_subject(tool_name: str, *, arguments: dict) -> str:
    if tool_name in {"Read", "Glob", "Grep", "read_file", "read_tool_result", "read_artifact", "list_dir", "search_text", "glob_files"}:
        return f"Read({arguments.get('file_path') or arguments.get('path') or '.'})"
    if tool_name in {"web_search", "web_fetch"}:
        return tool_name
    if tool_name in WRITE_TOOL_DEFAULTS:
        if tool_name == "apply_patch":
            return "Edit(*)"
        return f"Edit({arguments.get('file_path') or '*'})"
    if tool_name == "Bash":
        return f"Bash({arguments.get('command', '')})"
    if tool_name == "Agent":
        return f"Agent({arguments.get('subagent_type') or arguments.get('subagentType') or arguments.get('agent') or arguments.get('agent_name') or 'explore'})"
    if tool_name == "mcp_call_tool":
        server = str(arguments.get("server") or "*")
        tool = str(arguments.get("tool") or arguments.get("name") or "*")
        return f"mcp__{server}__{tool}"
    return tool_name


def _is_builtin_readonly_agent(arguments: dict) -> bool:
    agent = str(
        arguments.get("subagent_type")
        or arguments.get("subagentType")
        or arguments.get("agent")
        or arguments.get("agent_name")
        or ""
    ).strip()
    if not agent:
        task = f"{arguments.get('task') or ''} {arguments.get('focus') or ''}".lower()
        external_markers = ("tavily", "latest", "news", "web", "docs", "competitor", "research", "最新", "动向", "新闻", "竞品", "资料", "文档", "调研")
        local_markers = ("codebase", "workspace", "repo", "file", "readme", "本地", "代码", "文件", "仓库")
        agent = "research" if any(marker in task for marker in external_markers) and not any(marker in task for marker in local_markers) else "explore"
    if agent not in {"explore", "research", "plan"}:
        return False
    allowed_tools = arguments.get("allowed_tools") or arguments.get("allowedTools") or []
    if not allowed_tools:
        return True
    readonly = {
        "Read",
        "Glob",
        "Grep",
        "read_file",
        "read_tool_result",
        "read_artifact",
        "list_dir",
        "search_text",
        "glob_files",
        "web_search",
        "web_fetch",
        "TaskList",
        "TaskGet",
        "AskUserQuestion",
        "ExitPlanMode",
        "mcp_list_servers",
        "mcp_list_tools",
        "mcp_call_tool",
    }
    return set(str(item) for item in allowed_tools).issubset(readonly)


def _sensitive_read_target(descriptor: ToolDescriptor, arguments: dict, cwd: Path) -> Path | None:
    if not descriptor.path_arg:
        return None
    raw = arguments.get(descriptor.path_arg)
    if not raw:
        return None
    try:
        path = Path(raw).expanduser()
        resolved = (cwd / path).resolve(strict=False) if not path.is_absolute() else path.resolve(strict=False)
    except OSError:
        return Path(raw).expanduser()
    return resolved if is_sensitive_path(resolved, cwd) else None


def _outcome_for_rule(
    tool_name: str,
    descriptor: ToolDescriptor,
    arguments: dict,
    cwd: Path,
    *,
    mode: PermissionMode,
    rule_match: PermissionRuleMatch,
    metadata: dict[str, Any],
) -> PermissionOutcome:
    rule_metadata = {**metadata, "matched_rule": rule_match.rule.raw, "matched_rule_action": rule_match.action.value}
    if rule_match.action == PermissionRuleAction.DENY:
        return _outcome(
            PermissionAction.HARD_DENY,
            f"{tool_name} is denied by permission rule {rule_match.rule.raw}",
            risk=_risk_for_descriptor(descriptor),
            agent_instruction="Do not retry this tool call. Choose a safer tool or ask the user to change permission rules.",
            metadata=rule_metadata,
        )
    if rule_match.action == PermissionRuleAction.ASK:
        return _outcome(
            PermissionAction.REVIEW_REQUIRED,
            f"{tool_name} requires review by permission rule {rule_match.rule.raw}",
            risk=_risk_for_descriptor(descriptor),
            agent_instruction="Wait for user approval before continuing.",
            metadata=rule_metadata,
        )
    external_target = _external_write_target(descriptor, arguments, cwd)
    if external_target is not None:
        if is_sensitive_path(external_target, cwd):
            return _outcome(
                PermissionAction.HARD_DENY,
                f"permission rules cannot authorize sensitive external path {external_target}",
                risk=PermissionRisk.DANGEROUS,
                metadata={**rule_metadata, "sensitive_path": True, "path": str(external_target)},
            )
        return _outcome(
            PermissionAction.ALLOW,
            f"{tool_name} external write is allowed by permission rule {rule_match.rule.raw}",
            risk=PermissionRisk.WORKSPACE_WRITE,
            metadata={**rule_metadata, "external_write": True, "external_write_path": str(external_target), "human_approval_required": True},
        )
    path_error = _workspace_path_error(descriptor, arguments, cwd, context=PermissionContext(mode=mode), metadata=rule_metadata)
    if path_error is not None:
        return path_error
    if _requires_protected_path_review(descriptor, arguments, cwd):
        return _protected_path_outcome(tool_name, descriptor, arguments, metadata=rule_metadata)
    return _outcome(
        PermissionAction.ALLOW,
        f"{tool_name} is allowed by permission rule {rule_match.rule.raw}",
        risk=_risk_for_descriptor(descriptor),
        metadata=rule_metadata,
    )


def _requires_protected_path_review(descriptor: ToolDescriptor, arguments: dict, cwd: Path) -> bool:
    if ToolCapability.WRITE_WORKSPACE not in descriptor.capabilities:
        return False
    if descriptor.name == "apply_patch":
        try:
            from agentlab.workspace.patch import parse_patch

            operations = parse_patch(str(arguments.get("patch") or ""))
        except Exception:
            return False
        for operation in operations:
            for relative in filter(None, (operation.path, operation.move_path)):
                try:
                    if is_protected_write_path(resolve_workspace_path(cwd, relative), cwd):
                        return True
                except ValueError:
                    continue
        return False
    path_value = arguments.get(descriptor.path_arg or "path")
    if not path_value:
        return False
    try:
        resolved = resolve_workspace_path(cwd, path_value)
    except ValueError:
        return False
    return is_protected_write_path(resolved, cwd)


def _is_plan_artifact_write(descriptor: ToolDescriptor, arguments: dict, *, run_config: object | None = None) -> bool:
    if ToolCapability.WRITE_WORKSPACE not in descriptor.capabilities:
        return False
    path_value = arguments.get(descriptor.path_arg or "path")
    if not path_value:
        return False
    return is_active_plan_path(path_value, mode=PermissionMode.PLAN, run_config=run_config)


def is_active_plan_path(path_value: str | Path, *, mode: PermissionMode, run_config: object | None = None) -> bool:
    """Allow file tools to access only the allocated plan while planning."""

    if PermissionMode.normalize(mode) != PermissionMode.PLAN:
        return False
    active = str(getattr(run_config, "plan_write_path", "") or "")
    if not active:
        return False
    try:
        return Path(path_value).expanduser().resolve(strict=False) == Path(active).expanduser().resolve(strict=False)
    except (OSError, TypeError, ValueError):
        return False


def _protected_path_outcome(tool_name: str, descriptor: ToolDescriptor, arguments: dict, *, metadata: dict[str, Any]) -> PermissionOutcome:
    path_value = arguments.get(descriptor.path_arg or "path", "")
    if descriptor.name == "apply_patch":
        try:
            from agentlab.workspace.patch import parse_patch

            path_value = ", ".join(path for operation in parse_patch(str(arguments.get("patch") or "")) for path in (operation.path, operation.move_path) if path)
        except Exception:
            path_value = "patch targets"
    return _outcome(
        PermissionAction.REVIEW_REQUIRED,
        f"{path_value} is protected and requires explicit review",
        risk=PermissionRisk.WORKSPACE_WRITE,
        user_explanation=f"{tool_name} wants to modify a protected path: {path_value}",
        agent_instruction="Explain why this protected path must change and wait for user approval.",
        safer_alternative="Prefer editing a non-protected project file or asking the user to make the protected change manually.",
        metadata={**metadata, "protected_path": True, "path": str(path_value)},
    )


def _external_write_target(descriptor: ToolDescriptor, arguments: dict, cwd: Path) -> Path | None:
    if ToolCapability.WRITE_WORKSPACE not in descriptor.capabilities or descriptor.name == "apply_patch":
        return None
    path_value = arguments.get(descriptor.path_arg or "path")
    if not path_value:
        return None
    raw = Path(path_value).expanduser()
    candidate = raw if raw.is_absolute() else cwd / raw
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(cwd.resolve())
        return None
    except ValueError:
        return resolved


def _workspace_path_error(
    descriptor: ToolDescriptor,
    arguments: dict,
    cwd: Path,
    *,
    context: PermissionContext,
    metadata: dict[str, Any],
    tool_call_id: str = "",
) -> PermissionOutcome | None:
    if ToolCapability.WRITE_WORKSPACE not in descriptor.capabilities:
        return None
    if descriptor.name == "apply_patch":
        try:
            from agentlab.workspace.patch import parse_patch

            operations = parse_patch(str(arguments.get("patch") or ""))
            for operation in operations:
                for relative in filter(None, (operation.path, operation.move_path)):
                    resolve_workspace_path(cwd, relative)
            return None
        except Exception as exc:
            return _outcome(
                PermissionAction.HARD_DENY,
                f"invalid apply_patch target: {exc}",
                risk=PermissionRisk.DANGEROUS,
                agent_instruction="Regenerate the patch with workspace-relative paths.",
                metadata=metadata,
            )
    path_value = arguments.get(descriptor.path_arg or "path")
    if not path_value:
        return _outcome(
            PermissionAction.HARD_DENY,
            f"{descriptor.name} requires a workspace path",
            risk=PermissionRisk.UNKNOWN,
            agent_instruction="Call the tool again with an explicit workspace-relative path.",
            metadata=metadata,
        )
    try:
        resolve_workspace_path(cwd, path_value)
    except ValueError:
        target = _external_write_target(descriptor, arguments, cwd)
        if target is None:
            return _outcome(
                PermissionAction.HARD_DENY,
                f"invalid write path: {path_value}",
                risk=PermissionRisk.DANGEROUS,
                metadata=metadata,
            )
        policy = effective_permission_policy(context)
        if policy.dangerous_bypass or any(
            grant.permits(target, tool_call_id=tool_call_id)
            for grant in policy.external_write_grants
        ):
            return None
        if is_sensitive_path(target, cwd):
            return _outcome(
                PermissionAction.HARD_DENY,
                f"sensitive external path cannot be written: {target}",
                risk=PermissionRisk.DANGEROUS,
                agent_instruction="Do not write credentials, key material, or protected control files.",
                metadata={**metadata, "sensitive_path": True, "path": str(target)},
            )
        return _outcome(
            PermissionAction.REVIEW_REQUIRED,
            f"workspace-external write requires human approval: {target}",
            risk=PermissionRisk.WORKSPACE_WRITE,
            agent_instruction="Wait for the user to approve this exact external path.",
            safer_alternative="Write inside the workspace when possible.",
            metadata={
                **metadata,
                "external_write": True,
                "external_write_path": str(target),
                "human_approval_required": True,
                "auto_review_forbidden": True,
            },
        )
    return None


def _risk_for_descriptor(descriptor: ToolDescriptor) -> PermissionRisk:
    if ToolCapability.DANGEROUS in descriptor.capabilities:
        return PermissionRisk.DANGEROUS
    if ToolCapability.NETWORK in descriptor.capabilities:
        return PermissionRisk.NETWORK
    if descriptor.destructive and ToolCapability.WRITE_WORKSPACE in descriptor.capabilities:
        return PermissionRisk.MIGRATION
    if ToolCapability.WRITE_WORKSPACE in descriptor.capabilities:
        return PermissionRisk.WORKSPACE_WRITE
    if ToolCapability.EXTERNAL_SIDE_EFFECT in descriptor.capabilities:
        return PermissionRisk.EXTERNAL_SIDE_EFFECT
    if descriptor.is_read_only:
        return PermissionRisk.READ_ONLY
    return PermissionRisk.UNKNOWN
