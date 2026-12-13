"""Tool execution planning and dispatch."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from agentlab.core.models import AgentRunConfig, ApprovalDecision, ToolStepState
from agentlab.security.auto_reviewer import (
    AutoClassifierAudit,
    AutoReviewAction,
    AutoReviewResult,
    AutoReviewRisk,
    ProviderAutoReviewer,
    RuleBasedAutoReviewer,
)
from agentlab.security.models import (
    PermissionAction,
    PermissionDecision,
    PermissionMode,
    PermissionOutcome,
    PermissionRisk,
    PermissionWriteGrant,
    effective_permission_policy,
    permission_context_from_run_config,
)
from agentlab.security.permissions import (
    decide_tool_permission_outcome,
    describe_tool,
    shell_policy_report,
    tool_allowlist_allows,
)
from agentlab.security.rules import PermissionRuleAction
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import shell_config_from_run_config
from agentlab.shell.policy import ShellAuthorization, ShellExecutionRoute, unsandboxed_retry_permission
from agentlab.tools import ToolRegistry, ToolResult, ToolStatus
from agentlab.tools.base import ToolExecutionContext
from agentlab.workspace.mutations import FileMutationError, ReadStateCache, prepare_edit, prepare_patch, prepare_write
from agentlab.workspace.worktree import GitWorktreeSandbox


def _review_context_message(message: dict[str, Any], *, limit: int) -> dict[str, Any]:
    row = {"role": str(message.get("role") or ""), "content": str(message.get("content") or "")[:limit]}
    if message.get("tool_calls"):
        row["tool_calls"] = json.dumps(message["tool_calls"], ensure_ascii=False, default=str)[:limit]
    if message.get("tool_call_id"):
        row["tool_call_id"] = str(message["tool_call_id"])
    return row


@dataclass(slots=True)
class ToolExecutionOutcome:
    step: ToolStepState
    result: ToolResult
    started_at: float
    ended_at: float

    @property
    def duration_ms(self) -> int:
        return int((self.ended_at - self.started_at) * 1000)


@dataclass(slots=True)
class PlannedToolCall:
    step: ToolStepState
    tool_call: Any
    decision: PermissionDecision
    outcome: PermissionOutcome | None = None
    result: ToolResult | None = None
    prepared_mutation: Any | None = None


def _session_memory_key(tool_name: str, arguments: dict[str, Any], cwd, *, permission_mode: PermissionMode = PermissionMode.DEFAULT, run_config: AgentRunConfig | None = None) -> str | None:
    if tool_name == "web_fetch":
        from urllib.parse import urlsplit

        from agentlab.web.config import normalize_host

        host = normalize_host(urlsplit(str(arguments.get("url") or "")).hostname or "")
        return f"web_fetch:{host}" if host else None
    if tool_name in {"Write", "Edit", "NotebookEdit", "write_file", "edit_file", "apply_patch", "Read", "Glob", "Grep", "read_file", "list_dir", "search_text", "glob_files"}:
        path = arguments.get("file_path") or arguments.get("notebook_path") or arguments.get("path")
        if tool_name == "apply_patch":
            import hashlib

            patch = str(arguments.get("patch") or "")
            return f"apply_patch:{hashlib.sha256(patch.encode('utf-8')).hexdigest()}"
        if not path:
            return None
        try:
            normalized = str((cwd / path).resolve().relative_to(cwd.resolve()))
        except ValueError:
            normalized = str(path)
        return f"{tool_name}:{normalized}"
    if tool_name == "Bash":
        command = str(arguments.get("command", ""))
        from agentlab.security.permissions import shell_policy_report

        report = shell_policy_report(
            command=command,
            mode=permission_mode,
            cwd=cwd,
            run_config=run_config,
            run_in_background=bool(arguments.get("run_in_background", arguments.get("runInBackground", False))),
            dangerously_disable_sandbox=False,
        )
        if not report.sandboxed:
            return None
        return f"{tool_name}:{report.normalized_command}:network={report.network}:write={report.workspace_write}:backend={report.sandbox_backend}"
    return tool_name


def _shell_retry_result_metadata(result: ToolResult) -> dict[str, object]:
    """Keep retry audit compact and avoid duplicating potentially large shell output."""

    return {
        "status": result.status.value,
        "outcome": str(result.metadata.get("shell_outcome") or ""),
        "return_code": result.metadata.get("return_code"),
        "error_type": result.metadata.get("error_type"),
        "sandbox_failure": result.metadata.get("sandbox_failure"),
        "output_ref": result.metadata.get("output_ref") or "",
    }


class ToolExecutor:
    def __init__(
        self,
        *,
        cwd,
        registry: ToolRegistry,
        session: SessionRuntime,
        permission_mode: PermissionMode,
        approve,
        run_config: AgentRunConfig,
        emit_progress,
        is_cancelled,
        request_user_input,
        review_plan,
        review_sandbox=None,
        provider=None,
        model: str = "",
        sandbox: GitWorktreeSandbox | None = None,
        artifact_session=None,
        mcp_lock=None,
        agent_supervisor=None,
        subagent_supervisor=None,
        read_state: ReadStateCache | None = None,
    ) -> None:
        self.cwd = cwd
        self.registry = registry
        self.session = session
        self.permission_mode = PermissionMode.normalize(permission_mode)
        self.approve = approve
        self.run_config = run_config
        self.provider = provider
        self.model = model
        self.sandbox = sandbox
        self.artifact_session = artifact_session
        self.mcp_lock = mcp_lock
        self.agent_supervisor = agent_supervisor or subagent_supervisor
        self.subagent_supervisor = self.agent_supervisor
        self.emit_progress = emit_progress
        self.is_cancelled = is_cancelled
        self.request_user_input = request_user_input
        self.review_plan = review_plan
        self.review_sandbox = review_sandbox
        self.session_permissions: dict[str, ApprovalDecision] = {}
        self.auto_reviewer = RuleBasedAutoReviewer()
        self.read_state = read_state or ReadStateCache()

    def set_permission_mode(self, mode: PermissionMode) -> None:
        self.permission_mode = PermissionMode.normalize(mode)

    def plan(
        self,
        run_id: str,
        tool_call,
        *,
        user_direct_shell: bool = False,
    ) -> tuple[ToolStepState, PermissionDecision, PermissionOutcome]:
        step = ToolStepState(run_id=run_id, tool_call_id=tool_call.id, name=tool_call.name, arguments=tool_call.arguments)
        tool = self.registry.get(tool_call.name)
        annotations = tool.tool_annotations if tool is not None else None
        rules = tuple(getattr(self.run_config, "tool_allowlist", ()) or ())
        profile_tool_allowed = self.registry.agent_tool_allowed(tool_call.name, self.run_config)
        if (tool_call.name == "Bash" and tool_call.arguments.get("run_in_background")
                and not shell_config_from_run_config(self.run_config).allow_background):
            profile_tool_allowed = False
        configured_mcp_servers = getattr(self.run_config, "agent_mcp_servers", None)
        if configured_mcp_servers is None and isinstance(self.run_config, dict):
            configured_mcp_servers = self.run_config.get("agent_mcp_servers")
        if profile_tool_allowed and configured_mcp_servers is not None and (
            tool_call.name == "mcp_call_tool" or tool_call.name.startswith("mcp__")
        ):
            allowed_mcp_servers = {str(item) for item in configured_mcp_servers}
            requested_server = str(tool_call.arguments.get("server") or "")
            if tool_call.name.startswith("mcp__"):
                requested_server = tool_call.name.split("__", 2)[1] if "__" in tool_call.name else ""
            profile_tool_allowed = requested_server in allowed_mcp_servers
        if not profile_tool_allowed:
            outcome = PermissionOutcome(
                PermissionAction.HARD_DENY,
                f"{tool_call.name} is outside the active agent profile's tool set",
                risk=PermissionRisk.DANGEROUS,
                agent_instruction="Use only the tools exposed by the active agent profile.",
                metadata={"agent_tool_not_allowed": True},
            )
        elif not tool_allowlist_allows(
            rules,
            tool_name=tool_call.name,
            tool_annotations=annotations,
            arguments=tool_call.arguments,
            cwd=self.cwd,
        ):
            outcome = PermissionOutcome(
                PermissionAction.HARD_DENY,
                f"{tool_call.name} is outside this workflow's allowed-tools policy",
                risk=PermissionRisk.DANGEROUS,
                agent_instruction="Use only the tools declared by the active workflow.",
                metadata={"workflow_tool_denied": True},
            )
        else:
            outcome = decide_tool_permission_outcome(
                mode=self.permission_mode,
                tool_name=tool_call.name,
                tool_annotations=annotations,
                arguments=tool_call.arguments,
                cwd=self.cwd,
                run_config=self.run_config,
                session_id=self.session.session_id,
                user_direct_shell=user_direct_shell,
                tool_call_id=tool_call.id,
            )
        if tool_call.name == "Bash":
            denied_resource = self._previously_denied_file_resource(str(tool_call.arguments.get("command") or ""))
            if denied_resource:
                outcome = PermissionOutcome(
                    PermissionAction.HARD_DENY,
                    f"Bash cannot bypass a previous sensitive file denial for {denied_resource}",
                    risk=PermissionRisk.DANGEROUS,
                    agent_instruction="Use a non-sensitive workspace file; do not retry the denied resource through Bash.",
                    safer_alternative="Use Read on an authorized workspace path.",
                    metadata={**outcome.metadata, "sensitive_path": True, "denied_resource": denied_resource},
                )
        if tool_call.name == "Bash" and outcome.action not in {
            PermissionAction.HARD_DENY,
            PermissionAction.BLOCKED_BY_SANDBOX,
            PermissionAction.BLOCKED_BY_MODE,
        }:
            report = shell_policy_report(
                command=str(tool_call.arguments.get("command") or ""),
                mode=self.permission_mode,
                cwd=self.cwd,
                run_config=self.run_config,
                run_in_background=bool(tool_call.arguments.get("run_in_background", False)),
                dangerously_disable_sandbox=False,
                user_direct_shell=user_direct_shell,
                tool_call_id=tool_call.id,
            )
            if report.workspace_write:
                from agentlab.workspace.mutations import snapshot_write_roots

                try:
                    snapshot_write_roots(
                        self.cwd,
                        ["."],
                        max_file_bytes=16 * 1024 * 1024,
                        max_total_bytes=256 * 1024 * 1024,
                        max_files=20_000,
                        allow_workspace_root=True,
                    )
                except FileMutationError as exc:
                    context = permission_context_from_run_config(self.run_config, mode=self.permission_mode)
                    action = PermissionAction.BLOCKED_BY_MODE if context.approval_policy.value == "never" else PermissionAction.REVIEW_REQUIRED
                    outcome = PermissionOutcome(
                        action,
                        "Bash workspace snapshot exceeds rewind budget",
                        risk=outcome.risk,
                        user_explanation=f"The command can run, but AgentLab cannot capture a complete rewind snapshot: {exc}",
                        agent_instruction="Wait for explicit approval to run without complete rewind coverage.",
                        metadata={**outcome.metadata, "requires_non_rewindable_approval": True, "snapshot_error": str(exc), "rewindable": False},
                    )
        if tool_call.name == "mcp_call_tool":
            outcome = self._mcp_call_permission_outcome(tool_call.arguments, fallback=outcome)
        elif str(tool_call.name).startswith("mcp__"):
            outcome = self._mcp_direct_permission_outcome(tool_call.name, fallback=outcome)
        decision = outcome.decision
        if decision == PermissionDecision.ASK and not outcome.metadata.get("requires_non_rewindable_approval"):
            cached = self.session_permissions.get(
                _session_memory_key(
                    tool_call.name,
                    tool_call.arguments,
                    self.cwd,
                    permission_mode=self.permission_mode,
                    run_config=self.run_config,
                )
                or ""
            )
            if cached is not None:
                decision = PermissionDecision.ALLOW if cached.approved else PermissionDecision.DENY
                outcome = PermissionOutcome(
                    action=PermissionAction.ALLOW if cached.approved else PermissionAction.HARD_DENY,
                    reason="session approval memory",
                    risk=outcome.risk,
                    agent_instruction=outcome.agent_instruction,
                    user_explanation=outcome.user_explanation,
                    safer_alternative=outcome.safer_alternative,
                    metadata=outcome.metadata,
                )
        if decision == PermissionDecision.ALLOW and outcome.metadata.get("external_write"):
            self._grant_external_write(tool_call, scope="session" if outcome.reason == "session approval memory" else "once")
        step.permission_decision = decision.value
        step.metadata.update(outcome.metadata_dict())
        if tool_call.name == "Bash":
            report = shell_policy_report(
                command=str(tool_call.arguments.get("command", "")),
                mode=self.permission_mode,
                cwd=self.cwd,
                run_config=self.run_config,
                run_in_background=bool(tool_call.arguments.get("run_in_background", tool_call.arguments.get("runInBackground", False))),
                dangerously_disable_sandbox=False,
                user_direct_shell=user_direct_shell,
                tool_call_id=tool_call.id,
            )
            step.metadata.update(report.metadata())
        if str(tool_call.name).startswith("mcp__") or tool_call.name == "mcp_call_tool":
            step.metadata.update(self._mcp_permission_metadata(tool_call.name, tool_call.arguments))
        self._record_permission_decision(tool_call, outcome, decision, step.metadata)
        return step, decision, outcome

    def _previously_denied_file_resource(self, command: str) -> str:
        try:
            events = self.session.load()
        except Exception:
            return ""
        for event in reversed(events):
            payload = getattr(event, "payload", {})
            if not isinstance(payload, dict) or payload.get("error_type") != "sensitive_path":
                continue
            path = str(payload.get("path") or "")
            if path and path in command:
                return path
        return ""

    def prepare_file_mutation(self, tool_call, *, run_id: str = "") -> tuple[Any | None, ToolResult | None]:
        """Build the immutable edit plan before approval, once per tool call."""

        if tool_call.name not in {"Write", "Edit", "NotebookEdit", "write_file", "edit_file", "apply_patch"}:
            return None, None
        tool = self.registry.get(tool_call.name)
        if tool is None:
            return None, ToolResult(ToolStatus.ERROR, f"Unknown tool: {tool_call.name}", {"error_type": "tool_error"})
        try:
            args = tool.args_model.model_validate(tool_call.arguments)
        except Exception as exc:
            return None, ToolResult(ToolStatus.ERROR, f"Invalid arguments for {tool_call.name}: {exc}", {"error_type": "validation_error"})
        workspace = self.sandbox.tool_cwd(self.cwd) if self.sandbox is not None else self.cwd
        if self.sandbox is not None and hasattr(tool, "map_model_path_for_context"):
            raw_path = getattr(args, "file_path", None) or getattr(args, "notebook_path", None)
            if raw_path:
                mapped = tool.map_model_path_for_context(
                    str(raw_path),
                    ToolExecutionContext(cwd=self.cwd, sandbox=self.sandbox, run_config=self.run_config, permission_mode=self.permission_mode),
                )
                if mapped != str(raw_path):
                    tool_call.arguments = {**tool_call.arguments}
                    field = "file_path" if getattr(args, "file_path", None) else "notebook_path"
                    tool_call.arguments[field] = mapped
                    args = tool.args_model.model_validate(tool_call.arguments)
        from agentlab.security.permissions import is_active_plan_path

        if is_active_plan_path(
            getattr(args, "file_path", ""), mode=self.permission_mode, run_config=self.run_config
        ):
            # Plan artifacts have their own exact-path authorization and are
            # outside workspace transactions; the tool handles their write.
            return None, None
        try:
            if tool_call.name in {"Write", "Edit", "NotebookEdit"}:
                from agentlab.workspace.files import WorkspaceFileService

                raw_path = getattr(args, "file_path", None) or getattr(args, "notebook_path", None)
                raw = Path(raw_path).expanduser()
                resolved = raw.resolve(strict=False) if raw.is_absolute() else (workspace / raw).resolve(strict=False)
                try:
                    resolved.relative_to(workspace.resolve())
                except ValueError:
                    context = permission_context_from_run_config(self.run_config, mode=self.permission_mode)
                    if not any(grant.permits(resolved, tool_call_id=tool_call.id) for grant in context.external_write_grants):
                        return None, None
                target = WorkspaceFileService(workspace).resolve(
                    raw_path,
                    ctx=ToolExecutionContext(run_config=self.run_config, permission_mode=self.permission_mode, tool_call_id=tool_call.id),
                    write=True,
                )
                mutation_root = target.root
                if tool_call.name == "NotebookEdit":
                    return None, None
                file_path = target.relative_path
            else:
                mutation_root = workspace
                file_path = None
            if tool_call.name in {"Write", "write_file"}:
                plan = prepare_write(
                    mutation_root,
                    file_path=file_path or args.file_path,
                    content=args.content,
                    read_cache=self.read_state,
                    run_id=run_id,
                    tool_call_id=tool_call.id,
                )
            elif tool_call.name in {"Edit", "edit_file"}:
                plan = prepare_edit(
                    mutation_root,
                    file_path=file_path or args.file_path,
                    old_string=args.old_string,
                    new_string=args.new_string,
                    replace_all=args.replace_all,
                    read_cache=self.read_state,
                    run_id=run_id,
                    tool_call_id=tool_call.id,
                )
            else:
                plan = prepare_patch(
                    workspace,
                    patch=args.patch,
                    read_cache=self.read_state,
                    run_id=run_id,
                    tool_call_id=tool_call.id,
                )
            return plan, None
        except FileMutationError as exc:
            return None, ToolResult(
                ToolStatus.ERROR,
                str(exc),
                {"error_type": exc.error_type, "path": exc.path, "retryable": exc.retryable},
            )

    def _mcp_call_permission_outcome(self, arguments: dict, *, fallback: PermissionOutcome) -> PermissionOutcome:
        if fallback.metadata.get("matched_rule") and fallback.action in {PermissionAction.ALLOW, PermissionAction.HARD_DENY, PermissionAction.BLOCKED_BY_MODE, PermissionAction.BLOCKED_BY_SANDBOX}:
            return fallback
        manager = getattr(self.registry, "mcp_manager", None)
        lookup = getattr(manager, "cached_tool", None)
        tool_info = None
        if lookup is not None:
            server = str(arguments.get("server") or "")
            tool = str(arguments.get("tool") or "")
            if server and tool:
                tool_info = lookup(server, tool)
        if tool_info is not None and getattr(tool_info, "plan_safe", False) and not getattr(tool_info, "destructive", False):
            return PermissionOutcome(PermissionAction.ALLOW, "MCP tool is plan-safe/read-only", risk=PermissionRisk.READ_ONLY, metadata={**fallback.metadata, "mcp_destructive": False})
        if self.permission_mode == PermissionMode.PLAN:
            return PermissionOutcome(
                PermissionAction.BLOCKED_BY_MODE,
                f"MCP tool may affect external state and is blocked in {self.permission_mode.value} mode",
                risk=PermissionRisk.EXTERNAL_SIDE_EFFECT,
                agent_instruction="Use read-only MCP tools in plan mode or propose a plan before external side effects.",
                safer_alternative="Use a safe/read-only MCP tool.",
                metadata={**fallback.metadata, "mcp_unclassified": True},
            )
        if tool_info is None:
            return PermissionOutcome(
                PermissionAction.REVIEW_REQUIRED,
                "MCP tool is not cached/classified and requires review",
                risk=PermissionRisk.UNKNOWN,
                agent_instruction="Wait for review before calling unclassified MCP tools.",
                metadata=fallback.metadata,
            )
        return PermissionOutcome(
            PermissionAction.REVIEW_REQUIRED,
            "MCP tool may affect external state and requires review",
            risk=PermissionRisk.EXTERNAL_SIDE_EFFECT,
            user_explanation=f"MCP tool {getattr(tool_info, 'server', '')}/{getattr(tool_info, 'name', '')} may have side effects.",
            agent_instruction="Explain why this external tool is needed and wait for review.",
            metadata={
                **fallback.metadata,
                "mcp_destructive": bool(getattr(tool_info, "destructive", False)),
                "mcp_server": str(getattr(tool_info, "server", "")),
                "mcp_tool": str(getattr(tool_info, "name", "")),
                "auto_review_forbidden": bool(getattr(tool_info, "destructive", False)),
            },
        )

    def _mcp_direct_permission_outcome(self, tool_name: str, *, fallback: PermissionOutcome) -> PermissionOutcome:
        if fallback.metadata.get("matched_rule") and fallback.action in {PermissionAction.ALLOW, PermissionAction.HARD_DENY, PermissionAction.BLOCKED_BY_MODE, PermissionAction.BLOCKED_BY_SANDBOX}:
            return fallback
        manager = getattr(self.registry, "mcp_manager", None)
        lookup = getattr(manager, "cached_tool_by_direct_name", None)
        tool_info = lookup(tool_name) if lookup is not None else None
        if tool_info is None:
            return fallback
        if getattr(tool_info, "plan_safe", False) and not getattr(tool_info, "destructive", False):
            return PermissionOutcome(PermissionAction.ALLOW, "MCP tool is plan-safe/read-only", risk=PermissionRisk.READ_ONLY, metadata={**fallback.metadata, "mcp_destructive": False})
        if self.permission_mode == PermissionMode.PLAN:
            return PermissionOutcome(
                PermissionAction.BLOCKED_BY_MODE,
                f"MCP tool may affect external state and is blocked in {self.permission_mode.value} mode",
                risk=PermissionRisk.EXTERNAL_SIDE_EFFECT,
                agent_instruction="Use read-only MCP tools in plan mode or propose a plan before external side effects.",
                safer_alternative="Use a safe/read-only MCP tool.",
                metadata=fallback.metadata,
            )
        return PermissionOutcome(
            PermissionAction.REVIEW_REQUIRED,
            "MCP tool may affect external state and requires review",
            risk=PermissionRisk.EXTERNAL_SIDE_EFFECT,
            user_explanation=f"MCP tool {getattr(tool_info, 'server', '')}/{getattr(tool_info, 'name', '')} may have side effects.",
            agent_instruction="Explain why this external tool is needed and wait for review.",
            metadata={
                **fallback.metadata,
                "mcp_destructive": bool(getattr(tool_info, "destructive", False)),
                "mcp_server": str(getattr(tool_info, "server", "")),
                "mcp_tool": str(getattr(tool_info, "name", "")),
                "auto_review_forbidden": bool(getattr(tool_info, "destructive", False)),
            },
        )

    async def auto_review(self, tool_call, outcome: PermissionOutcome) -> tuple[AutoReviewResult, AutoClassifierAudit | None]:
        if tool_call.name == "Bash" and (
            len(str(tool_call.arguments.get("command") or "")) > 4_000
            or str(outcome.metadata.get("shell_parse_status") or "ok") != "ok"
            or outcome.metadata.get("shell_analysis_confident") is False
        ):
            return AutoReviewResult(
                AutoReviewAction.ESCALATE_TO_USER,
                "Bash syntax or dynamic execution cannot be reliably inspected by auto-review",
                "Simplify the command into inspectable subcommands or ask the user for approval.",
                AutoReviewRisk.HIGH,
            ), None
        if self._auto_review_requires_human(tool_call, outcome):
            return AutoReviewResult(
                AutoReviewAction.ESCALATE_TO_USER,
                "host policy requires human review for this high-risk boundary",
                outcome.safer_alternative or "Ask the user to approve this exact operation.",
                AutoReviewRisk.HIGH,
            ), None
        context = permission_context_from_run_config(self.run_config, mode=self.permission_mode)
        if context.disable_auto_mode:
            return AutoReviewResult(
                AutoReviewAction.ESCALATE_TO_USER,
                "auto mode is disabled by AgentLab settings",
                outcome.safer_alternative,
                AutoReviewRisk.HIGH,
            ), None
        reviewer = ProviderAutoReviewer(
            provider=self.provider,
            model=context.auto_review_model or getattr(self.run_config, "auto_review_model", "") or self.model,
            timeout_seconds=getattr(self.run_config, "auto_review_timeout_seconds", 20),
            max_context_chars=getattr(self.run_config, "auto_review_max_context_chars", 12_000),
            run_config=self.run_config,
        )
        recent = self._recent_permission_context()
        result, audit = await reviewer.review(
            tool_name=tool_call.name,
            arguments=tool_call.arguments,
            outcome=outcome,
            recent_context=recent,
        )
        if result.action == AutoReviewAction.APPROVE and result.risk in {AutoReviewRisk.HIGH, AutoReviewRisk.CRITICAL}:
            result = AutoReviewResult(
                AutoReviewAction.ESCALATE_TO_USER,
                "reviewer marked the request high risk; host policy forbids automatic approval",
                outcome.safer_alternative,
                result.risk,
            )
            audit = replace(audit, action=result.action, reason=result.reason)
        return result, audit

    def _auto_review_requires_human(self, tool_call, outcome: PermissionOutcome) -> bool:
        if outcome.risk in {PermissionRisk.DANGEROUS, PermissionRisk.MIGRATION}:
            return True
        if outcome.risk == PermissionRisk.UNKNOWN and tool_call.name != "Bash":
            return True
        if any(
            outcome.metadata.get(key)
            for key in (
                "sensitive_path",
                "protected_path",
                "external_write",
                "auto_review_forbidden",
                "requires_non_rewindable_approval",
                "mcp_destructive",
            )
        ):
            return True
        if outcome.metadata.get("shell_sandboxed") is False:
            return True
        name = str(tool_call.name).lower()
        return any(marker in name for marker in ("delete", "remove", "publish", "release", "send_message", "payment"))

    def _recent_permission_context(self) -> str:
        try:
            messages = self.session.messages()
        except Exception:
            return ""
        # Runtime/streaming events and hidden reasoning are not authorization.
        # Reserve separate budgets so tool output cannot crowd out user intent.
        users = [item for item in messages if item.get("role") == "user"]
        anchors = ([users[0]] if len(users) > 6 else []) + users[-6:]
        evidence = [item for item in messages if item.get("role") in {"assistant", "tool"}][-8:]
        payload = {
            "workspace": str(self.cwd),
            "user_requests": [_review_context_message(item, limit=1_000) for item in anchors],
            "recent_evidence": [_review_context_message(item, limit=600) for item in evidence],
        }
        budget = max(1_000, self.run_config.auto_review_max_context_chars)
        rendered = json.dumps(payload, ensure_ascii=False)
        while len(rendered) > budget and payload["recent_evidence"]:
            payload["recent_evidence"].pop(0)
            rendered = json.dumps(payload, ensure_ascii=False)
        while len(rendered) > budget and len(payload["user_requests"]) > 2:
            payload["user_requests"].pop(1)
            rendered = json.dumps(payload, ensure_ascii=False)
        if len(rendered) > budget:
            for item in payload["user_requests"]:
                item["content"] = item["content"][:budget // 4] + " <truncated>"
            rendered = json.dumps(payload, ensure_ascii=False)
        return rendered

    async def approve_execution_request(self, tool_call, decision):
        """Route runtime-discovered network requests through the same reviewer."""

        context = permission_context_from_run_config(self.run_config, mode=self.permission_mode)
        policy = effective_permission_policy(context)
        if not policy.approvals_allowed:
            return ApprovalDecision.deny()
        descriptor = describe_tool(tool_name=tool_call.name, arguments=tool_call.arguments)
        rule = context.rules.match(descriptor=descriptor, arguments=tool_call.arguments, cwd=self.cwd)
        if rule is not None and rule.action.value == "deny":
            return ApprovalDecision.deny()
        explicit_ask = rule is not None and rule.action.value == "ask"
        if tool_call.arguments.get("domain_approval") and policy.auto_review_enabled and not explicit_ask:
            report = shell_policy_report(
                command=str(tool_call.arguments.get("command") or ""),
                mode=self.permission_mode,
                cwd=self.cwd,
                run_config=self.run_config,
            )
            if report.outcome.action in {PermissionAction.HARD_DENY, PermissionAction.BLOCKED_BY_MODE, PermissionAction.BLOCKED_BY_SANDBOX}:
                return ApprovalDecision.deny()
            outcome = PermissionOutcome(
                PermissionAction.REVIEW_REQUIRED,
                f"running command requests network access to {tool_call.arguments.get('host')}",
                risk=PermissionRisk.NETWORK,
                metadata={
                    **report.metadata(),
                    "shell_domain_approval": True,
                    "shell_hosts": [str(tool_call.arguments.get("host") or "")],
                    "shell_observed_host": str(tool_call.arguments.get("host") or ""),
                },
            )
            review, audit = await self.auto_review(tool_call, outcome)
            self.record_auto_review(tool_call, review, audit)
            if review.action != AutoReviewAction.ESCALATE_TO_USER:
                approved = review.action == AutoReviewAction.APPROVE
                result = ApprovalDecision.approve() if approved else ApprovalDecision.deny()
                self.remember_approval(tool_call, result, source="auto_reviewer")
                return result
        if context.should_avoid_permission_prompts or tool_call.arguments.get("run_in_background") or self.approve is None:
            return ApprovalDecision.deny()
        return await self.approve(tool_call, decision)

    def _mcp_permission_metadata(self, tool_name: str, arguments: dict) -> dict[str, object]:
        manager = getattr(self.registry, "mcp_manager", None)
        tool_info = None
        if manager is not None and str(tool_name).startswith("mcp__"):
            lookup = getattr(manager, "cached_tool_by_direct_name", None)
            if lookup is not None:
                tool_info = lookup(tool_name)
        if manager is not None and tool_name == "mcp_call_tool":
            server = str(arguments.get("server") or "")
            original_tool = str(arguments.get("tool") or "")
            lookup = getattr(manager, "cached_tool", None)
            if lookup is not None and server and original_tool:
                tool_info = lookup(server, original_tool)
        if tool_info is None:
            return {"mcp": True}
        return {
            "mcp": True,
            "mcp_server": getattr(tool_info, "server", ""),
            "mcp_tool": getattr(tool_info, "name", ""),
            "mcp_direct_name": getattr(tool_info, "direct_name", ""),
            "mcp_scope": getattr(tool_info, "scope", ""),
            "mcp_transport": getattr(tool_info, "transport", ""),
            "mcp_read_only": getattr(tool_info, "read_only", False),
            "mcp_plan_safe": getattr(tool_info, "plan_safe", False),
            "mcp_destructive": getattr(tool_info, "destructive", False),
        }

    def remember_approval(self, tool_call, decision: ApprovalDecision, *, source: str = "user") -> None:
        try:
            self.session.append(
                "security_event",
                {
                    "event": "approval_resolution",
                    "tool_call_id": str(tool_call.id),
                    "tool": str(tool_call.name),
                    "approved": decision.approved,
                    "action": decision.action.value,
                    "scope": decision.remember,
                    "source": source,
                },
                force_fsync=True,
            )
        except Exception:
            pass
        if decision.approved:
            self._grant_external_write(tool_call, scope="session" if decision.remember == "session" else "once")
        if tool_call.name == "Bash" and decision.approved:
            from agentlab.shell.analysis import loopback_ports_for_command

            report = shell_policy_report(
                command=str(tool_call.arguments.get("command") or ""),
                mode=self.permission_mode,
                cwd=self.cwd,
                run_config=self.run_config,
                run_in_background=bool(tool_call.arguments.get("run_in_background", False)),
                tool_call_id=tool_call.id,
            )
            if not report.sandboxed:
                return
            local_ports = loopback_ports_for_command(str(tool_call.arguments.get("command") or ""))
            if decision.remember == "session":
                self.run_config.shell_session_allowed_local_ports.update(local_ports)
            else:
                self.run_config.shell_call_allowed_local_ports.setdefault(tool_call.id, set()).update(local_ports)
            if decision.remember == "session":
                self.run_config.shell_session_allowed_domains.update(report.plan.hosts)
            else:
                self.run_config.shell_call_allowed_domains.setdefault(tool_call.id, set()).update(report.plan.hosts)
            for host in report.plan.hosts:
                try:
                    self.session.append(
                        "shell_domain_decision",
                        {"host": host, "decision": "session_allow" if decision.remember == "session" else "once_allow", "source": source, "tool_call_id": tool_call.id},
                        force_fsync=True,
                    )
                except Exception:
                    pass
        if tool_call.name == "web_fetch" and decision.approved:
            from urllib.parse import urlsplit

            from agentlab.shell.proxy import normalize_domain

            host = normalize_domain(urlsplit(str(tool_call.arguments.get("url") or "")).hostname or "")
            if host:
                if decision.remember == "session":
                    self.run_config.web_fetch_session_allowed_domains.add(host)
                else:
                    self.run_config.web_fetch_call_allowed_domains.setdefault(tool_call.id, set()).add(host)
                try:
                    self.session.append_session_meta(
                        {
                            "kind": "web_fetch_domain_decision",
                            "host": host,
                            "decision": "session_allow" if decision.remember == "session" else "once_allow",
                            "source": source,
                            "tool_call_id": tool_call.id,
                        },
                        force_fsync=True,
                    )
                except Exception:
                    pass
                if decision.remember == "user_web_host":
                    from agentlab.security.settings import persist_web_fetch_allowed_domain

                    try:
                        persist_web_fetch_allowed_domain(self.cwd, host)
                    except (OSError, ValueError):
                        pass
            return
        if decision.approved and decision.remember in {"user_permission", "project_permission", "local_permission"}:
            from agentlab.security.settings import persist_permission_rule

            scope = decision.remember.removesuffix("_permission")
            tool = self.registry.get(tool_call.name)
            descriptor = describe_tool(
                tool_name=tool_call.name,
                tool_annotations=tool.tool_annotations if tool is not None else None,
                arguments=tool_call.arguments,
            )
            try:
                persist_permission_rule(
                    self.cwd,
                    scope=scope,  # type: ignore[arg-type]
                    action=PermissionRuleAction.ALLOW,
                    rule=descriptor.permission_subject,
                )
            except OSError:
                # The approval itself remains valid for this action; the UI can
                # report persistence errors from the next settings reload.
                pass
            return
        if decision.remember != "session":
            return
        key = _session_memory_key(
            tool_call.name,
            tool_call.arguments,
            self.cwd,
            permission_mode=self.permission_mode,
            run_config=self.run_config,
        )
        if key:
            self.session_permissions[key] = decision

    def _grant_external_write(self, tool_call, *, scope: str) -> None:
        if tool_call.name not in {"Write", "Edit", "NotebookEdit", "write_file", "edit_file"}:
            return
        raw_path = tool_call.arguments.get("file_path") or tool_call.arguments.get("notebook_path")
        if not raw_path:
            return
        raw = Path(str(raw_path)).expanduser()
        target = raw.resolve(strict=False) if raw.is_absolute() else (self.cwd / raw).resolve(strict=False)
        try:
            target.relative_to(self.cwd.resolve())
            return
        except ValueError:
            pass
        context = permission_context_from_run_config(self.run_config, mode=self.permission_mode)
        grant = PermissionWriteGrant(target, "" if scope == "session" else str(tool_call.id), scope)
        if grant in context.external_write_grants:
            return
        self.run_config.permission_context = replace(
            context,
            external_write_grants=(*context.external_write_grants, grant),
        )

    def _record_permission_decision(self, tool_call, outcome: PermissionOutcome, decision: PermissionDecision, metadata: dict[str, Any]) -> None:
        audit = {
            "event": "permission_decision",
            "tool_call_id": str(tool_call.id),
            "tool": str(tool_call.name),
            "decision": decision.value,
            "action": outcome.action.value,
            "risk": outcome.risk.value,
            "reason": outcome.reason,
            "approval_policy": str(metadata.get("approval_policy") or ""),
            "approval_reviewer": str(metadata.get("approval_reviewer") or ""),
            "matched_rule": str(metadata.get("matched_rule") or ""),
            "matched_rule_source": str(metadata.get("matched_rule_source") or ""),
            "sandbox_backend": str(metadata.get("shell_sandbox_backend") or metadata.get("sandbox_backend_status") or ""),
            "sandboxed": metadata.get("shell_sandboxed"),
            "external_write": bool(metadata.get("external_write")),
            "network": bool(metadata.get("shell_network") or outcome.risk == PermissionRisk.NETWORK),
        }
        try:
            self.session.append("security_event", audit)
        except Exception:
            pass

    def record_auto_review(self, tool_call, result: AutoReviewResult, audit: AutoClassifierAudit | None) -> None:
        payload = {
            "event": "auto_review_result",
            "tool_call_id": str(tool_call.id),
            "tool": str(tool_call.name),
            "decision": result.action.value,
            "risk": result.risk.value,
            "reason": result.reason,
            "grant": result.grant,
            "model": audit.model if audit is not None else "",
            "duration_ms": audit.duration_ms if audit is not None else 0,
            "fallback": audit.fallback if audit is not None else "host_policy",
        }
        try:
            self.session.append("security_event", payload, force_fsync=True)
        except Exception:
            pass

    def _clear_call_scoped_grants(self, tool_call_id: str) -> None:
        self.run_config.shell_call_allowed_domains.pop(tool_call_id, None)
        self.run_config.shell_call_allowed_local_ports.pop(tool_call_id, None)
        self.run_config.web_fetch_call_allowed_domains.pop(tool_call_id, None)
        context = permission_context_from_run_config(self.run_config, mode=self.permission_mode)
        retained = tuple(grant for grant in context.external_write_grants if grant.tool_call_id != tool_call_id)
        if retained != context.external_write_grants:
            self.run_config.permission_context = replace(context, external_write_grants=retained)

    async def execute(
        self,
        step: ToolStepState,
        tool_call,
        prepared_mutation=None,
        *,
        verification_command: bool = False,
        shell_execution_origin: str | None = None,
    ) -> ToolResult:
        step.status = "running"
        started_at = monotonic()
        ctx = ToolExecutionContext(
            cwd=self.cwd,
            run_id=step.run_id,
            tool_call_id=tool_call.id,
            session_id=self.session.session_id,
            session=self.session,
            artifact_session=self.artifact_session or self.session,
            provider=self.provider,
            model=self.model,
            run_config=self.run_config,
            permission_mode=self.permission_mode,
            approve=self.approve_execution_request,
            output_limit=self.run_config.tool_output_limit,
            emit_progress=lambda payload: self.emit_progress(step, payload),
            is_cancelled=self.is_cancelled,
            request_user_input=self.request_user_input,
            review_plan=self.review_plan,
            review_sandbox=self.review_sandbox,
            sandbox=self.sandbox,
            read_state=self.read_state,
            prepared_mutation=prepared_mutation,
            verification_command=verification_command,
            shell_execution_origin=(
                shell_execution_origin
                or (
                    "subagent"
                    if permission_context_from_run_config(self.run_config, mode=self.permission_mode).caller_kind == "subagent"
                    else "agent"
                )
            ),
            allow_non_rewindable_shell=bool(step.metadata.get("requires_non_rewindable_approval")),
            mcp_manager=getattr(self.registry, "mcp_manager", None),
            mcp_lock=self.mcp_lock,
            agent_supervisor=self.agent_supervisor,
            subagent_supervisor=self.subagent_supervisor,
        )
        try:
            try:
                result = await self.registry.run_validated(tool_call.name, tool_call.arguments, ctx)
                if tool_call.name == "Bash":
                    result = await self._maybe_retry_shell_after_sandbox_failure(step, tool_call, ctx, result)
                if tool_call.name == "web_search" and result.status == ToolStatus.OK:
                    provider = str(result.metadata.get("provider") or "")
                    for source in result.metadata.get("sources") or []:
                        if isinstance(source, dict):
                            self.run_config.web_read_grants.issue(
                                url=str(source.get("url") or ""),
                                source_id=str(source.get("id") or ""),
                                provider=provider,
                            )
            except asyncio.CancelledError:
                ended_at = monotonic()
                step.status = ToolStatus.CANCELLED.value
                step.result = f"Tool cancelled: {tool_call.name}"
                step.duration_ms = int((ended_at - started_at) * 1000)
                step.error_type = "cancelled"
                return ToolResult(ToolStatus.CANCELLED, step.result, {"duration_ms": step.duration_ms, "error_type": "cancelled"})
        finally:
            self._clear_call_scoped_grants(str(tool_call.id))
        ended_at = monotonic()
        step.status = result.status.value
        step.result = result.content
        step.duration_ms = int((ended_at - started_at) * 1000)
        step.metadata = dict(result.metadata)
        step.error_type = str(result.metadata.get("error_type")) if result.metadata.get("error_type") else None
        result.metadata["duration_ms"] = step.duration_ms
        return result

    async def _maybe_retry_shell_after_sandbox_failure(self, step, tool_call, ctx: ToolExecutionContext, result: ToolResult) -> ToolResult:
        """Perform at most one host-authorized retry after a real Seatbelt block."""

        if result.metadata.get("shell_outcome") != "sandbox_blocked":
            return result
        report = shell_policy_report(
            command=str(tool_call.arguments.get("command") or ""),
            mode=self.permission_mode,
            cwd=self.cwd,
            run_config=self.run_config,
            run_in_background=bool(tool_call.arguments.get("run_in_background", False)),
            tool_call_id=tool_call.id,
        )
        policy = effective_permission_policy(permission_context_from_run_config(self.run_config, mode=self.permission_mode))
        retry_outcome = unsandboxed_retry_permission(
            report,
            policy=policy,
            config=shell_config_from_run_config(self.run_config),
        )
        retry_outcome = replace(
            retry_outcome,
            metadata={
                **retry_outcome.metadata,
                "shell_retry": True,
                "shell_retry_of_outcome": result.metadata.get("shell_outcome"),
                "shell_retry_failure": result.metadata.get("sandbox_failure"),
            },
        )
        if retry_outcome.action != PermissionAction.REVIEW_REQUIRED:
            retry_audit = {
                "tool_call_id": str(tool_call.id),
                "command": report.normalized_command,
                "first_result": _shell_retry_result_metadata(result),
                "upgrade": {"eligible": False, "reason": retry_outcome.reason},
                "approval": {"source": "none", "approved": False},
                "grant": "",
                "second_result": None,
            }
            self._record_shell_sandbox_retry(retry_audit)
            result.metadata["sandbox_retry"] = {"attempted": False, "reason": retry_outcome.reason}
            return result

        approved = False
        source = "user"
        if policy.auto_review_enabled:
            review, audit = await self.auto_review(tool_call, retry_outcome)
            self.record_auto_review(tool_call, review, audit)
            approved = review.action == AutoReviewAction.APPROVE
            source = "auto_reviewer"
        elif self.approve is not None:
            # Distinguish the elevated retry from the original sandboxed operation in approval UIs.
            retry_call = replace(tool_call, arguments={
                **tool_call.arguments, "_agentlab_permission": {"unsandboxed_retry": True},
            })
            approval = await self.approve(retry_call, PermissionDecision.ASK)
            if isinstance(approval, bool):
                approved = approval
            else:
                approved = bool(getattr(approval, "approved", False))
        if not approved:
            retry_audit = {
                "tool_call_id": str(tool_call.id),
                "command": report.normalized_command,
                "first_result": _shell_retry_result_metadata(result),
                "upgrade": {"eligible": True, "reason": retry_outcome.reason},
                "approval": {"source": source, "approved": False},
                "grant": "",
                "second_result": None,
            }
            self._record_shell_sandbox_retry(retry_audit)
            result.metadata["sandbox_retry"] = {"attempted": False, "reason": "fallback was not approved", "source": source}
            return result

        authorization = ShellAuthorization(
            route=ShellExecutionRoute.UNSANDBOXED_RETRY,
            grant_id=f"shell-retry-{uuid4().hex[:16]}",
        )
        retry_context = replace(ctx, shell_authorization=authorization)
        retry = await self.registry.run_validated(tool_call.name, tool_call.arguments, retry_context)
        retry_audit = {
            "tool_call_id": str(tool_call.id),
            "command": report.normalized_command,
            "first_result": _shell_retry_result_metadata(result),
            "upgrade": {"eligible": True, "reason": retry_outcome.reason},
            "approval": {"source": source, "approved": True},
            "grant": authorization.grant_id,
            "second_result": _shell_retry_result_metadata(retry),
        }
        self._record_shell_sandbox_retry(retry_audit)
        retry.metadata["sandbox_retry"] = {
            "attempted": True,
            "source": source,
            "grant": authorization.grant_id,
            "first_outcome": result.metadata.get("shell_outcome"),
            "first_failure": result.metadata.get("sandbox_failure"),
        }
        return retry

    def _record_shell_sandbox_retry(self, payload: dict[str, object]) -> None:
        """Persist one complete fallback decision without storing raw command output."""

        self.session.append("shell_sandbox_retry", payload, force_fsync=True)


    async def execute_many(
        self, planned: list[PlannedToolCall], *,
        on_start: Callable[[PlannedToolCall], Awaitable[None]] | None = None,
    ) -> list[tuple[ToolStepState, ToolResult]]:
        async def run(item: PlannedToolCall) -> ToolResult:
            if self.is_cancelled():
                return ToolResult(ToolStatus.CANCELLED, "Cancelled before execution")
            if on_start is not None:
                await on_start(item)
            if self.is_cancelled():
                return ToolResult(ToolStatus.CANCELLED, "Cancelled before execution")
            return await self.execute(item.step, item.tool_call, item.prepared_mutation)

        results: list[tuple[ToolStepState, ToolResult]] = []
        index = 0
        while index < len(planned):
            current = planned[index]
            tool = self.registry.get(current.tool_call.name)
            if current.result is not None:
                results.append((current.step, current.result))
                index += 1
                continue

            if tool is not None and tool.tool_annotations.read_only:
                read_segment: list[PlannedToolCall] = [current]
                index += 1
                while index < len(planned):
                    next_item = planned[index]
                    next_tool = self.registry.get(next_item.tool_call.name)
                    if next_item.result is not None:
                        break
                    if next_tool is None or not next_tool.tool_annotations.read_only:
                        break
                    read_segment.append(next_item)
                    index += 1

                for chunk_start in range(0, len(read_segment), self.run_config.max_parallel_read_tools):
                    batch = read_segment[chunk_start : chunk_start + self.run_config.max_parallel_read_tools]
                    # 单个读取异常时先收回同批任务，避免它们在下一轮继续访问会话。
                    async with asyncio.TaskGroup() as group:
                        tasks = [group.create_task(run(item)) for item in batch]
                    results.extend((item.step, task.result()) for item, task in zip(batch, tasks, strict=True))
                continue

            result = await run(current)
            results.append((current.step, result))
            index += 1
        return results
