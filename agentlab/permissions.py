"""Permission modes and local safety policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from fnmatch import fnmatch
import ipaddress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from agentlab.web.config import normalize_host


class PermissionMode(StrEnum):
    DEFAULT = "default"
    ACCEPT_EDITS = "acceptEdits"
    PLAN = "plan"
    AUTO = "auto"
    DONT_ASK = "dontAsk"
    BYPASS_PERMISSIONS = "bypassPermissions"
    ASK = "ask"

    @classmethod
    def normalize(cls, value: "PermissionMode | str | None") -> "PermissionMode":
        if isinstance(value, PermissionMode):
            return PermissionMode.DEFAULT if value == PermissionMode.ASK else value
        raw = str(value or PermissionMode.DEFAULT.value).strip()
        if raw == PermissionMode.ASK.value:
            return PermissionMode.DEFAULT
        try:
            mode = PermissionMode(raw)
        except ValueError:
            return PermissionMode.DEFAULT
        return PermissionMode.DEFAULT if mode == PermissionMode.ASK else mode

    @classmethod
    def parse(cls, value: "PermissionMode | str | None") -> "PermissionMode":
        return cls.normalize(value)

    def next_interactive(
        self,
        *,
        bypass_available: bool = False,
        auto_available: bool = True,
    ) -> "PermissionMode":
        """Return the next Shift+Tab mode using the Claude Code carousel."""
        order = [
            PermissionMode.DEFAULT,
            PermissionMode.ACCEPT_EDITS,
            PermissionMode.PLAN,
        ]
        if bypass_available:
            order.append(PermissionMode.BYPASS_PERMISSIONS)
        if auto_available:
            order.append(PermissionMode.AUTO)
        current = PermissionMode.normalize(self)
        try:
            index = order.index(current)
        except ValueError:
            return PermissionMode.DEFAULT
        return order[(index + 1) % len(order)]


class PermissionDecision(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class PermissionAction(StrEnum):
    ALLOW = "allow"
    REVIEW_REQUIRED = "review_required"
    HARD_DENY = "hard_deny"
    BLOCKED_BY_MODE = "blocked_by_mode"
    BLOCKED_BY_SANDBOX = "blocked_by_sandbox"


class PermissionRisk(StrEnum):
    READ_ONLY = "read_only"
    WORKSPACE_WRITE = "workspace_write"
    NETWORK = "network"
    INSTALL = "install"
    MIGRATION = "migration"
    EXTERNAL_SIDE_EFFECT = "external_side_effect"
    DANGEROUS = "dangerous"
    UNKNOWN = "unknown"


class ToolCapability(StrEnum):
    READ_WORKSPACE = "read_workspace"
    WRITE_WORKSPACE = "write_workspace"
    RUN_SHELL = "bash"
    NETWORK = "network"
    EXTERNAL_SIDE_EFFECT = "external_side_effect"
    SESSION_MUTATION = "session_mutation"
    SUBAGENT = "subagent"
    DANGEROUS = "dangerous"


@dataclass(frozen=True, slots=True)
class PermissionOutcome:
    action: PermissionAction
    reason: str
    agent_instruction: str = ""
    user_explanation: str = ""
    safer_alternative: str = ""
    risk: PermissionRisk = PermissionRisk.UNKNOWN
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def decision(self) -> PermissionDecision:
        if self.action == PermissionAction.ALLOW:
            return PermissionDecision.ALLOW
        if self.action == PermissionAction.REVIEW_REQUIRED:
            return PermissionDecision.ASK
        return PermissionDecision.DENY

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "permission_action": self.action.value,
            "permission_risk": self.risk.value,
            "permission_reason": self.reason,
            "agent_instruction": self.agent_instruction,
            "user_explanation": self.user_explanation,
            "safer_alternative": self.safer_alternative,
            **self.metadata,
        }


@dataclass(frozen=True, slots=True)
class PermissionContext:
    """Session-scoped authorization inputs shared by every tool evaluator.

    Settings are loaded once by the runtime; this object deliberately carries
    provenance so approval UI and transcripts can explain a decision.
    """

    mode: PermissionMode = PermissionMode.DEFAULT
    rules: "PermissionRules" = field(default_factory=lambda: PermissionRules())
    additional_read_directories: tuple[Path, ...] = ()
    settings_sources: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()
    disable_bypass_permissions_mode: bool = False
    disable_auto_mode: bool = False
    bypass_authorized: bool = False
    should_avoid_permission_prompts: bool = False
    caller_kind: str = "main"
    caller_id: str = ""
    auto_review_model: str = ""
    # Project settings are untrusted until the user approves the exact
    # workspace/Git/settings digest tuple.  These fields are deliberately
    # session-scoped: tools inspect one immutable policy snapshot instead of
    # rereading mutable workspace configuration during a run.
    project_trusted: bool = False
    project_settings_digest: str = ""
    project_identity: tuple[str, str, str] = ()
    ignored_untrusted_fields: tuple[str, ...] = ()
    sandbox_backend_status: str = ""

    def for_subagent(self, *, caller_id: str, background: bool, mode: PermissionMode | None = None) -> "PermissionContext":
        return PermissionContext(
            mode=PermissionMode.normalize(mode or self.mode),
            rules=self.rules,
            additional_read_directories=self.additional_read_directories,
            settings_sources=self.settings_sources,
            diagnostics=self.diagnostics,
            disable_bypass_permissions_mode=self.disable_bypass_permissions_mode,
            disable_auto_mode=self.disable_auto_mode,
            bypass_authorized=self.bypass_authorized,
            should_avoid_permission_prompts=background,
            caller_kind="subagent",
            caller_id=caller_id,
            auto_review_model=self.auto_review_model,
            project_trusted=self.project_trusted,
            project_settings_digest=self.project_settings_digest,
            project_identity=self.project_identity,
            ignored_untrusted_fields=self.ignored_untrusted_fields,
            sandbox_backend_status=self.sandbox_backend_status,
        )


# The existing PermissionContext is the API used throughout the agent loop.
# Exporting this name makes the security boundary explicit without introducing
# a second, drift-prone configuration object.
EffectiveSecurityPolicy = PermissionContext


@dataclass(frozen=True, slots=True)
class ToolDescriptor:
    name: str
    capabilities: frozenset[ToolCapability]
    permission_subject: str
    path_arg: str = ""
    plan_only: bool = False
    read_only: bool = False
    side_effects: bool = True
    plan_safe: bool = False
    destructive: bool = False

    @property
    def is_read_only(self) -> bool:
        effect_caps = {
            ToolCapability.WRITE_WORKSPACE,
            ToolCapability.RUN_SHELL,
            ToolCapability.NETWORK,
            ToolCapability.EXTERNAL_SIDE_EFFECT,
            ToolCapability.SESSION_MUTATION,
            ToolCapability.SUBAGENT,
            ToolCapability.DANGEROUS,
        }
        return self.read_only and not bool(self.capabilities & effect_caps)


class PermissionRuleAction(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class PermissionRule:
    action: PermissionRuleAction
    tool: str
    specifier: str = ""
    raw: str = ""
    source: str = "runtime"
    managed: bool = False

    @classmethod
    def parse(
        cls,
        action: PermissionRuleAction | str,
        value: str,
        *,
        source: str = "runtime",
        managed: bool = False,
    ) -> "PermissionRule":
        rule_action = action if isinstance(action, PermissionRuleAction) else PermissionRuleAction(str(action))
        raw = str(value).strip()
        if raw.endswith(")") and "(" in raw:
            tool, specifier = raw[:-1].split("(", 1)
            return cls(rule_action, tool.strip(), specifier.strip(), raw, source, managed)
        return cls(rule_action, raw, "", raw, source, managed)


@dataclass(frozen=True, slots=True)
class PermissionRuleMatch:
    action: PermissionRuleAction
    rule: PermissionRule


@dataclass(frozen=True, slots=True)
class PermissionRules:
    allow: tuple[PermissionRule, ...] = ()
    ask: tuple[PermissionRule, ...] = ()
    deny: tuple[PermissionRule, ...] = ()

    @classmethod
    def from_config(cls, config: object | None) -> "PermissionRules":
        if config is None:
            return cls()
        if isinstance(config, PermissionRules):
            return config
        context = getattr(config, "permission_context", None)
        if context is not None and isinstance(getattr(context, "rules", None), PermissionRules):
            return context.rules
        return cls(
            allow=tuple(PermissionRule.parse(PermissionRuleAction.ALLOW, item) for item in _rule_values(config, "allow")),
            ask=tuple(PermissionRule.parse(PermissionRuleAction.ASK, item) for item in _rule_values(config, "ask")),
            deny=tuple(PermissionRule.parse(PermissionRuleAction.DENY, item) for item in _rule_values(config, "deny")),
        )

    def match(self, *, descriptor: ToolDescriptor, arguments: dict, cwd: Path) -> PermissionRuleMatch | None:
        for rules in (self.deny, self.ask, self.allow):
            for rule in rules:
                if _rule_matches(rule, descriptor=descriptor, arguments=arguments, cwd=cwd):
                    return PermissionRuleMatch(rule.action, rule)
        return None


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

SENSITIVE_NAMES = {
    ".git",
    ".agentlab",
    ".mcp.json",
    ".ssh",
    "id_rsa",
    "id_ed25519",
}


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


def resolve_workspace_path(cwd: Path, value: str | Path) -> Path:
    """Resolve a path and ensure it stays under cwd."""

    cwd = cwd.resolve()
    candidate = Path(value)
    if not candidate.is_absolute() and ".." in candidate.parts:
        raise ValueError(f"path escapes workspace: {value}")
    if not candidate.is_absolute():
        candidate = cwd / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(cwd)
    except ValueError as exc:
        raise ValueError(f"path escapes workspace: {value}") from exc
    return resolved


def is_sensitive_path(path: Path, cwd: Path) -> bool:
    """Return true for files that should not be edited automatically."""

    try:
        relative_parts = path.resolve().relative_to(cwd.resolve()).parts
    except ValueError:
        return True
    for part in relative_parts:
        if part in SENSITIVE_NAMES:
            return True
        if part.startswith(".env") or part.startswith(".claude"):
            return True
        if part.endswith(".pem") or part.endswith(".key"):
            return True
    return False


def classify_shell_command(command: str) -> PermissionDecision:
    from agentlab.shell_policy import classify_shell_risk

    risk, _, _, _ = classify_shell_risk(command)
    if risk == "dangerous":
        return PermissionDecision.DENY
    if risk in {"read_only", "verification"}:
        return PermissionDecision.ALLOW
    return PermissionDecision.ASK


def classify_plan_shell_command(command: str) -> PermissionDecision:
    from agentlab.shell_policy import is_plan_safe_shell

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
            from agentlab.tools.patch_format import parse_patch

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
) -> PermissionOutcome:
    """Return a structured permission outcome for tool execution."""

    mode = PermissionMode.normalize(mode)
    context = _permission_context_from_run_config(run_config, mode=mode)
    mode = context.mode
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
    }
    rule_match = None

    if mode == PermissionMode.BYPASS_PERMISSIONS and (
        context.disable_bypass_permissions_mode or not context.bypass_authorized
    ):
        return _outcome(
            PermissionAction.BLOCKED_BY_MODE,
            "bypassPermissions requires --dangerously-skip-permissions and is disabled by settings or session policy",
            risk=PermissionRisk.DANGEROUS,
            agent_instruction="Use default, acceptEdits, or auto mode instead.",
            metadata={**metadata, "bypass_authorized": context.bypass_authorized},
        )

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
    # mutate the workspace. Keep host approval policy ahead of generic rules so
    # neither a broad allow rule nor AUTO can bypass SSRF protections.
    if tool_name == "web_fetch":
        return _web_fetch_permission_outcome(mode=mode, arguments=arguments, run_config=run_config, metadata=metadata)

    # The shell report is a mandatory OS-boundary precondition.  A Bash allow
    # rule can remove a prompt only after Seatbelt is available; it cannot
    # turn an unavailable sandbox or a hard-danger command into an allow.
    if ToolCapability.RUN_SHELL in descriptor.capabilities or tool_name in SHELL_TOOLS:
        shell_report = shell_policy_report(
            command=str(arguments.get("command", "")),
            mode=mode,
            cwd=cwd,
            run_config=run_config,
            run_in_background=bool(arguments.get("run_in_background", arguments.get("runInBackground", False))),
            dangerously_disable_sandbox=bool(arguments.get("dangerously_disable_sandbox", arguments.get("dangerouslyDisableSandbox", False))),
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
            dangerously_disable_sandbox=bool(arguments.get("dangerously_disable_sandbox", arguments.get("dangerouslyDisableSandbox", False))),
            user_direct_shell=user_direct_shell,
        ).outcome

    if mode == PermissionMode.PLAN and _is_plan_artifact_write(descriptor, arguments, run_config=run_config):
        return _outcome(
            PermissionAction.ALLOW,
            "Plan mode may edit only its exact active plan file",
            risk=PermissionRisk.READ_ONLY,
            metadata={**metadata, "plan_artifact_write": True},
        )

    path_error = _workspace_path_error(descriptor, arguments, cwd, metadata=metadata)
    if path_error is not None:
        return path_error

    if descriptor.is_read_only:
        if getattr(run_config, "permission_context", None) is not None and not _read_path_in_permission_scope(descriptor, arguments, cwd, context):
            return _outcome(
                PermissionAction.HARD_DENY,
                f"{tool_name} path is outside the workspace and configured additional read directories",
                risk=PermissionRisk.DANGEROUS,
                agent_instruction="Read only workspace files or a configured additional directory.",
                metadata={**metadata, "outside_permission_scope": True},
            )
        return _outcome(PermissionAction.ALLOW, f"{tool_name} is read-only", risk=PermissionRisk.READ_ONLY, metadata=metadata)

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

    # Bypass mode is intentionally below protected-path handling. It suppresses
    # ordinary prompts, not the hard boundary around credentials and AgentLab
    # control files. Plan artifact writes are handled above as a narrow
    # exception that never changes user workspace files.
    if _requires_protected_path_review(descriptor, arguments, cwd):
        return _protected_path_outcome(tool_name, descriptor, arguments, metadata=metadata)

    if mode == PermissionMode.BYPASS_PERMISSIONS:
        return _outcome(
            PermissionAction.ALLOW,
            f"{tool_name} is allowed by authorized bypassPermissions mode",
            risk=_risk_for_descriptor(descriptor),
            metadata={**metadata, "bypass_permissions": True},
        )

    if mode == PermissionMode.DONT_ASK:
        return _outcome(
            PermissionAction.BLOCKED_BY_MODE,
            f"{tool_name} requires review but dontAsk mode cannot prompt",
            risk=_risk_for_descriptor(descriptor),
            agent_instruction="Use read-only tools or add an explicit allow rule before retrying.",
            metadata=metadata,
        )

    if ToolCapability.WRITE_WORKSPACE in descriptor.capabilities:
        if mode in {PermissionMode.ACCEPT_EDITS, PermissionMode.AUTO}:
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


def _web_fetch_permission_outcome(*, mode: PermissionMode, arguments: dict, run_config: object | None, metadata: dict[str, Any]) -> PermissionOutcome:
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
    from agentlab.shell_config import shell_config_from_run_config
    from agentlab.shell_proxy import DomainPolicy

    shell = shell_config_from_run_config(run_config)
    session_allowed = getattr(run_config, "shell_session_allowed_domains", set())
    policy_decision = DomainPolicy(
        allowed_patterns=shell.network.allowed_domains,
        denied_patterns=shell.network.denied_domains,
        session_allowed=session_allowed,
    ).decision(host)
    web_metadata = {**metadata, "web_domain_approval": True, "web_host": host, "web_host_policy": policy_decision}
    if policy_decision == "deny":
        return _outcome(
            PermissionAction.HARD_DENY,
            f"web_fetch is denied for hostname {host}",
            risk=PermissionRisk.NETWORK,
            agent_instruction="Do not retry this hostname. Choose another public source.",
            metadata=web_metadata,
        )
    if policy_decision == "allow":
        return _outcome(
            PermissionAction.ALLOW,
            f"web_fetch hostname {host} is approved",
            risk=PermissionRisk.NETWORK,
            metadata=web_metadata,
        )
    if mode == PermissionMode.DONT_ASK:
        return _outcome(
            PermissionAction.BLOCKED_BY_MODE,
            f"web_fetch needs hostname approval for {host}, but dontAsk mode cannot prompt",
            risk=PermissionRisk.NETWORK,
            agent_instruction="Use an already approved hostname or ask the user to allow this hostname.",
            metadata=web_metadata,
        )
    return _outcome(
        PermissionAction.REVIEW_REQUIRED,
        f"web_fetch needs approval for public hostname {host}",
        risk=PermissionRisk.NETWORK,
        user_explanation=f"AgentLab will fetch {host}. Normal approval permanently allows this exact hostname in your user configuration.",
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
):
    from agentlab.shell_config import shell_config_from_run_config
    from agentlab.shell_policy import shell_policy_for_command

    return shell_policy_for_command(
        command,
        mode=PermissionMode.normalize(mode),
        cwd=cwd,
        config=shell_config_from_run_config(run_config),
        session_allowed_domains=set(getattr(run_config, "shell_session_allowed_domains", set())),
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
        return f"Agent({arguments.get('agent') or arguments.get('agent_name') or 'explore'})"
    if tool_name == "mcp_call_tool":
        server = str(arguments.get("server") or "*")
        tool = str(arguments.get("tool") or arguments.get("name") or "*")
        return f"mcp__{server}__{tool}"
    return tool_name


def _is_builtin_readonly_agent(arguments: dict) -> bool:
    agent = str(arguments.get("agent") or arguments.get("agent_name") or "").strip()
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
        "ask_user_question",
        "ExitPlanMode",
        "mcp_list_servers",
        "mcp_list_tools",
        "mcp_call_tool",
    }
    return set(str(item) for item in allowed_tools).issubset(readonly)


def _permission_rules_from_run_config(run_config: object | None) -> PermissionRules:
    rules = getattr(run_config, "permission_rules", None)
    if rules is None and isinstance(run_config, dict):
        rules = run_config.get("permission_rules")
    permission_rules = PermissionRules.from_config(rules)
    # Legacy agentlab.toml shell prefixes are intentionally never merged into
    # runtime permissions; old transcripts remain viewable as historical data.
    return permission_rules


def _permission_context_from_run_config(run_config: object | None, *, mode: PermissionMode) -> PermissionContext:
    context = getattr(run_config, "permission_context", None)
    if context is None and isinstance(run_config, dict):
        context = run_config.get("permission_context")
    if isinstance(context, PermissionContext):
        return PermissionContext(
            mode=PermissionMode.normalize(mode),
            rules=context.rules,
            additional_read_directories=context.additional_read_directories,
            settings_sources=context.settings_sources,
            diagnostics=context.diagnostics,
            disable_bypass_permissions_mode=context.disable_bypass_permissions_mode,
            disable_auto_mode=context.disable_auto_mode,
            bypass_authorized=context.bypass_authorized,
            should_avoid_permission_prompts=context.should_avoid_permission_prompts,
            caller_kind=context.caller_kind,
            caller_id=context.caller_id,
            auto_review_model=context.auto_review_model,
            project_trusted=context.project_trusted,
            project_settings_digest=context.project_settings_digest,
            project_identity=context.project_identity,
            ignored_untrusted_fields=context.ignored_untrusted_fields,
            sandbox_backend_status=context.sandbox_backend_status,
        )
    return PermissionContext(mode=PermissionMode.normalize(mode), rules=_permission_rules_from_run_config(run_config))


def permission_context_from_run_config(run_config: object | None, *, mode: PermissionMode | str | None = None) -> PermissionContext:
    """Public helper for shell policy, subagents, and UI adapters."""

    configured_mode = mode
    if configured_mode is None:
        configured_mode = getattr(run_config, "permission_context", None)
        configured_mode = getattr(configured_mode, "mode", PermissionMode.DEFAULT)
    return _permission_context_from_run_config(run_config, mode=PermissionMode.normalize(configured_mode))


def _read_path_in_permission_scope(descriptor: ToolDescriptor, arguments: dict, cwd: Path, context: PermissionContext) -> bool:
    if not descriptor.path_arg:
        return True
    raw = arguments.get(descriptor.path_arg)
    if not raw:
        return True
    try:
        path = Path(raw).expanduser()
        resolved = (cwd / path).resolve() if not path.is_absolute() else path.resolve()
    except OSError:
        return False
    roots = (cwd.resolve(), *context.additional_read_directories)
    for root in roots:
        try:
            resolved.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def _rule_values(config: object, name: str) -> tuple[str, ...]:
    value = getattr(config, name, None)
    if value is None and isinstance(config, dict):
        value = config.get(name)
    if value is None:
        return ()
    return tuple(str(item) for item in value)


def _rule_matches(rule: PermissionRule, *, descriptor: ToolDescriptor, arguments: dict, cwd: Path) -> bool:
    tool = rule.tool
    if tool in {"Read", "Edit", "Bash", "Agent"}:
        subject_tool, subject_value = _split_subject(descriptor.permission_subject)
        if subject_tool != tool:
            return False
        if not rule.specifier:
            return True
        if tool in {"Read", "Edit"}:
            if tool == "Edit" and descriptor.name == "apply_patch":
                return _patch_rule_matches(rule.specifier, arguments, cwd)
            return _file_rule_matches(rule.specifier, subject_value, cwd)
        if tool == "Bash":
            return _bash_rule_matches(rule, arguments)
        return _command_or_name_matches(rule.specifier, subject_value)
    if tool.startswith("mcp__") or descriptor.name.startswith("mcp__") or descriptor.name == "mcp_call_tool":
        subject = descriptor.permission_subject if descriptor.permission_subject.startswith("mcp__") else descriptor.name
        return _mcp_rule_matches(tool, subject)
    if not fnmatch(descriptor.name, tool):
        return False
    if not rule.specifier:
        return True
    subject_tool, subject_value = _split_subject(descriptor.permission_subject)
    if subject_tool in {"Read", "Edit"}:
        return _file_rule_matches(rule.specifier, subject_value, cwd)
    return _command_or_name_matches(rule.specifier, subject_value or descriptor.permission_subject)


def _split_subject(subject: str) -> tuple[str, str]:
    raw = str(subject or "")
    if raw.endswith(")") and "(" in raw:
        tool, value = raw[:-1].split("(", 1)
        return tool, value
    return raw, ""


def _file_rule_matches(pattern: str, value: str, cwd: Path) -> bool:
    try:
        resolved = resolve_workspace_path(cwd, value or ".")
        relative = str(resolved.relative_to(cwd.resolve()))
    except ValueError:
        return False
    normalized = pattern.strip()
    if normalized.startswith("./"):
        normalized = normalized[2:]
    elif normalized.startswith("/"):
        normalized = normalized[1:]
    if normalized in {"", "."}:
        normalized = "*"
    return fnmatch(relative, normalized) or fnmatch(f"/{relative}", pattern) or fnmatch(f"./{relative}", pattern)


def _patch_rule_matches(pattern: str, arguments: dict, cwd: Path) -> bool:
    try:
        from agentlab.tools.patch_format import parse_patch

        operations = parse_patch(str(arguments.get("patch") or ""))
    except Exception:
        return False
    paths = [path for operation in operations for path in (operation.path, operation.move_path) if path]
    return bool(paths) and all(_file_rule_matches(pattern, path, cwd) for path in paths)


def _command_or_name_matches(pattern: str, value: str) -> bool:
    return value.startswith(pattern) or fnmatch(value, pattern)


def _bash_rule_matches(rule: PermissionRule, arguments: dict) -> bool:
    from agentlab.shell_analysis import analyze_shell_command, strip_for_rule

    specifier = rule.specifier.strip()
    for parameter, aliases in (
        ("run_in_background", ("run_in_background", "runInBackground")),
        ("dangerouslyDisableSandbox", ("dangerously_disable_sandbox", "dangerouslyDisableSandbox")),
    ):
        prefix = f"{parameter}:"
        if specifier.startswith(prefix):
            expected = specifier[len(prefix) :].strip().lower()
            value = next((arguments[name] for name in aliases if name in arguments), None)
            return value is not None and (expected == "*" or str(value).lower() == expected)
    if specifier.startswith("command:"):
        return False
    plan = analyze_shell_command(str(arguments.get("command") or ""))
    if plan.parse_status != "ok" and rule.action == PermissionRuleAction.ALLOW:
        return False
    allow_rule = rule.action == PermissionRuleAction.ALLOW
    for subcommand in plan.subcommands:
        subject = strip_for_rule(subcommand.text, allow_rule=allow_rule)
        if not _command_or_name_matches(specifier, subject):
            return False
    return bool(plan.subcommands)


def _mcp_rule_matches(pattern: str, subject: str) -> bool:
    if pattern.count("__") == 1:
        return subject == pattern or subject.startswith(f"{pattern}__")
    return fnmatch(subject, pattern)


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
        if mode == PermissionMode.DONT_ASK:
            return _outcome(
                PermissionAction.BLOCKED_BY_MODE,
                f"{tool_name} requires review but dontAsk mode cannot prompt",
                risk=_risk_for_descriptor(descriptor),
                agent_instruction="Do not open approval UI in dontAsk mode. Use read-only tools or an explicit allow rule.",
                metadata=rule_metadata,
            )
        return _outcome(
            PermissionAction.REVIEW_REQUIRED,
            f"{tool_name} requires review by permission rule {rule_match.rule.raw}",
            risk=_risk_for_descriptor(descriptor),
            agent_instruction="Wait for user approval before continuing.",
            metadata=rule_metadata,
        )
    if _workspace_path_error(descriptor, arguments, cwd, metadata=rule_metadata) is not None:
        return _workspace_path_error(descriptor, arguments, cwd, metadata=rule_metadata)  # type: ignore[return-value]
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
            from agentlab.tools.patch_format import parse_patch

            operations = parse_patch(str(arguments.get("patch") or ""))
        except Exception:
            return False
        for operation in operations:
            for relative in filter(None, (operation.path, operation.move_path)):
                try:
                    if is_sensitive_path(resolve_workspace_path(cwd, relative), cwd):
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
    return is_sensitive_path(resolved, cwd)


def _is_plan_artifact_write(descriptor: ToolDescriptor, arguments: dict, *, run_config: object | None = None) -> bool:
    if ToolCapability.WRITE_WORKSPACE not in descriptor.capabilities:
        return False
    path_value = arguments.get(descriptor.path_arg or "path")
    if not path_value:
        return False
    active = str(getattr(run_config, "plan_write_path", "") or "")
    if not active:
        return False
    try:
        return Path(path_value).expanduser().resolve(strict=False) == Path(active).expanduser().resolve(strict=False)
    except (OSError, ValueError):
        return False


def _protected_path_outcome(tool_name: str, descriptor: ToolDescriptor, arguments: dict, *, metadata: dict[str, Any]) -> PermissionOutcome:
    path_value = arguments.get(descriptor.path_arg or "path", "")
    if descriptor.name == "apply_patch":
        try:
            from agentlab.tools.patch_format import parse_patch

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


def _workspace_path_error(descriptor: ToolDescriptor, arguments: dict, cwd: Path, *, metadata: dict[str, Any]) -> PermissionOutcome | None:
    if ToolCapability.WRITE_WORKSPACE not in descriptor.capabilities:
        return None
    if descriptor.name == "apply_patch":
        try:
            from agentlab.tools.patch_format import parse_patch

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
        return _outcome(
            PermissionAction.HARD_DENY,
            f"path escapes workspace: {path_value}",
            risk=PermissionRisk.DANGEROUS,
            agent_instruction="Do not write outside the workspace. Choose a path under the project root.",
            safer_alternative="Write to a workspace-relative path.",
            metadata=metadata,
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
