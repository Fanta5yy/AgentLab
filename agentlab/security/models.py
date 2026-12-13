"""权限模式、操作描述与有效策略。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from agentlab.security.rules import PermissionRules


class PermissionMode(StrEnum):
    DEFAULT = "default"
    ACCEPT_EDITS = "acceptEdits"
    PLAN = "plan"
    AUTO = "auto"

    @classmethod
    def normalize(cls, value: "PermissionMode | str | None") -> "PermissionMode":
        if isinstance(value, PermissionMode):
            return value
        raw = str(value or PermissionMode.DEFAULT.value).strip()
        if raw == "ask":
            return PermissionMode.DEFAULT
        if raw == "dontAsk":
            return PermissionMode.ACCEPT_EDITS
        if raw == "bypassPermissions":
            return PermissionMode.DEFAULT
        try:
            return PermissionMode(raw)
        except ValueError:
            return PermissionMode.DEFAULT

    @classmethod
    def parse(cls, value: "PermissionMode | str | None") -> "PermissionMode":
        return cls.normalize(value)

    def next_interactive(
        self,
        *,
        bypass_available: bool = False,
        auto_available: bool = True,
    ) -> "PermissionMode":
        """Return the next user-visible Shift+Tab mode."""

        del bypass_available
        order = [
            PermissionMode.DEFAULT,
            PermissionMode.ACCEPT_EDITS,
            PermissionMode.PLAN,
        ]
        if auto_available:
            order.append(PermissionMode.AUTO)
        current = PermissionMode.normalize(self)
        try:
            index = order.index(current)
        except ValueError:
            return PermissionMode.DEFAULT
        return order[(index + 1) % len(order)]


class ApprovalPolicy(StrEnum):
    ON_REQUEST = "on_request"
    NEVER = "never"


class ApprovalReviewer(StrEnum):
    USER = "user"
    AUTO_REVIEW = "auto_review"
    NONE = "none"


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
    READ_WEB = "read_web"
    WRITE_WORKSPACE = "write_workspace"
    RUN_SHELL = "bash"
    NETWORK = "network"
    EXTERNAL_SIDE_EFFECT = "external_side_effect"
    SESSION_MUTATION = "session_mutation"
    SUBAGENT = "subagent"
    DANGEROUS = "dangerous"


@dataclass(frozen=True, slots=True)
class PermissionWriteGrant:
    """A canonical external write capability issued by the host."""

    path: Path
    tool_call_id: str = ""
    scope: str = "once"

    def permits(self, path: Path, *, tool_call_id: str = "") -> bool:
        if self.tool_call_id and self.tool_call_id != tool_call_id:
            return False
        target = path.expanduser().resolve(strict=False)
        root = self.path.expanduser().resolve(strict=False)
        if self.scope == "directory":
            try:
                target.relative_to(root)
                return True
            except ValueError:
                return False
        return target == root


@dataclass(frozen=True, slots=True)
class EffectivePermissionPolicy:
    """One resolved policy consumed by tools, Shell, MCP, and agent loops."""

    mode: PermissionMode
    approval_policy: ApprovalPolicy
    reviewer: ApprovalReviewer
    broad_read: bool
    workspace_write: bool
    plan_read_only: bool
    dangerous_bypass: bool
    external_write_grants: tuple[PermissionWriteGrant, ...] = ()

    @property
    def approvals_allowed(self) -> bool:
        return self.approval_policy == ApprovalPolicy.ON_REQUEST and not self.dangerous_bypass

    @property
    def auto_review_enabled(self) -> bool:
        return self.reviewer == ApprovalReviewer.AUTO_REVIEW and self.approvals_allowed

    def metadata(self) -> dict[str, Any]:
        return {
            "effective_permission_mode": self.mode.value,
            "approval_policy": self.approval_policy.value,
            "approval_reviewer": self.reviewer.value,
            "broad_read": self.broad_read,
            "workspace_write": self.workspace_write,
            "plan_read_only": self.plan_read_only,
            "dangerous_bypass": self.dangerous_bypass,
            "external_write_grant_count": len(self.external_write_grants),
        }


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
    external_write_grants: tuple[PermissionWriteGrant, ...] = ()
    settings_sources: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()
    disable_dangerous_bypass: bool = False
    disable_auto_mode: bool = False
    dangerous_bypass: bool = False
    approval_policy: ApprovalPolicy = ApprovalPolicy.ON_REQUEST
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

    def for_subagent(
        self, *, caller_id: str, background: bool, mode: PermissionMode | None = None
    ) -> "PermissionContext":
        return PermissionContext(
            mode=PermissionMode.normalize(mode or self.mode),
            rules=self.rules,
            additional_read_directories=self.additional_read_directories,
            external_write_grants=self.external_write_grants,
            settings_sources=self.settings_sources,
            diagnostics=self.diagnostics,
            disable_dangerous_bypass=self.disable_dangerous_bypass,
            disable_auto_mode=self.disable_auto_mode,
            dangerous_bypass=self.dangerous_bypass,
            approval_policy=self.approval_policy,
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


def effective_permission_policy(
    context: PermissionContext, *, mode: PermissionMode | None = None
) -> EffectivePermissionPolicy:
    resolved_mode = PermissionMode.normalize(mode or context.mode)
    bypass = bool(context.dangerous_bypass and not context.disable_dangerous_bypass)
    approval_policy = ApprovalPolicy.NEVER if bypass else context.approval_policy
    if bypass or approval_policy == ApprovalPolicy.NEVER or resolved_mode == PermissionMode.PLAN:
        reviewer = ApprovalReviewer.NONE
    elif resolved_mode == PermissionMode.AUTO and not context.disable_auto_mode:
        reviewer = ApprovalReviewer.AUTO_REVIEW
    else:
        reviewer = ApprovalReviewer.USER
    return EffectivePermissionPolicy(
        mode=resolved_mode,
        approval_policy=approval_policy,
        reviewer=reviewer,
        broad_read=True,
        workspace_write=bypass or resolved_mode in {PermissionMode.ACCEPT_EDITS, PermissionMode.AUTO},
        plan_read_only=resolved_mode == PermissionMode.PLAN,
        dangerous_bypass=bypass,
        external_write_grants=context.external_write_grants,
    )


EffectiveSecurityPolicy = EffectivePermissionPolicy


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
        configured_rules = _permission_rules_from_run_config(run_config)
        rules = context.rules
        if not (rules.allow or rules.ask or rules.deny) and (
            configured_rules.allow or configured_rules.ask or configured_rules.deny
        ):
            rules = configured_rules
        return PermissionContext(
            mode=PermissionMode.normalize(mode),
            rules=rules,
            additional_read_directories=context.additional_read_directories,
            external_write_grants=context.external_write_grants,
            settings_sources=context.settings_sources,
            diagnostics=context.diagnostics,
            disable_dangerous_bypass=context.disable_dangerous_bypass,
            disable_auto_mode=context.disable_auto_mode,
            dangerous_bypass=context.dangerous_bypass,
            approval_policy=context.approval_policy,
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


def permission_context_from_run_config(
    run_config: object | None, *, mode: PermissionMode | str | None = None
) -> PermissionContext:
    """Public helper for shell policy, subagents, and UI adapters."""

    configured_mode = mode
    if configured_mode is None:
        configured_mode = getattr(run_config, "permission_context", None)
        configured_mode = getattr(configured_mode, "mode", PermissionMode.DEFAULT)
    return _permission_context_from_run_config(run_config, mode=PermissionMode.normalize(configured_mode))
