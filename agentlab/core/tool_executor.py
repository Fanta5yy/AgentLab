"""Tool execution planning and dispatch."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from time import monotonic
from typing import Any

from agentlab.core.models import AgentRunConfig, ApprovalDecision, ToolStepState
from agentlab.core.auto_reviewer import AutoClassifierAudit, AutoReviewAction, AutoReviewResult, ProviderAutoReviewer, RuleBasedAutoReviewer
from agentlab.core.file_mutations import FileMutationError, ReadStateCache, prepare_edit, prepare_patch, prepare_write
from agentlab.core.sandbox import GitWorktreeSandbox
from agentlab.permissions import PermissionAction, PermissionDecision, PermissionMode, PermissionOutcome, PermissionRisk, describe_tool, decide_tool_permission_outcome, permission_context_from_run_config, shell_policy_report, tool_allowlist_allows
from agentlab.shell_errors import is_shell_unavailable_error, is_worktree_head_missing_error, shell_unavailable_message, shell_unavailable_metadata
from agentlab.session_runtime import SessionRuntime
from agentlab.tools import ToolRegistry, ToolResult, ToolStatus
from agentlab.tools.base import ToolExecutionContext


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
        from agentlab.web.config import normalize_host
        from urllib.parse import urlsplit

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
        from agentlab.permissions import shell_policy_report

        report = shell_policy_report(
            command=command,
            mode=permission_mode,
            cwd=cwd,
            run_config=run_config,
            run_in_background=bool(arguments.get("run_in_background", arguments.get("runInBackground", False))),
            dangerously_disable_sandbox=bool(arguments.get("dangerously_disable_sandbox", arguments.get("dangerouslyDisableSandbox", False))),
        )
        if not report.sandboxed:
            return None
        return f"{tool_name}:{report.normalized_command}:network={report.network}:write={report.workspace_write}:backend={report.sandbox_backend}"
    return tool_name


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
        if not tool_allowlist_allows(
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
                dangerously_disable_sandbox=bool(tool_call.arguments.get("dangerouslyDisableSandbox", False)),
                user_direct_shell=user_direct_shell,
            )
            if report.workspace_write:
                from agentlab.core.file_mutations import snapshot_write_roots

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
                    action = PermissionAction.BLOCKED_BY_MODE if self.permission_mode == PermissionMode.DONT_ASK else PermissionAction.REVIEW_REQUIRED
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
        step.permission_decision = decision.value
        step.metadata.update(outcome.metadata_dict())
        if tool_call.name == "Bash":
            report = shell_policy_report(
                command=str(tool_call.arguments.get("command", "")),
                mode=self.permission_mode,
                cwd=self.cwd,
                run_config=self.run_config,
                run_in_background=bool(tool_call.arguments.get("run_in_background", tool_call.arguments.get("runInBackground", False))),
                dangerously_disable_sandbox=bool(tool_call.arguments.get("dangerously_disable_sandbox", tool_call.arguments.get("dangerouslyDisableSandbox", False))),
                user_direct_shell=user_direct_shell,
            )
            step.metadata.update(report.metadata())
        if str(tool_call.name).startswith("mcp__") or tool_call.name == "mcp_call_tool":
            step.metadata.update(self._mcp_permission_metadata(tool_call.name, tool_call.arguments))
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
        try:
            if tool_call.name in {"Write", "Edit", "NotebookEdit"}:
                from agentlab.tools.workspace_files import WorkspaceFileService

                raw_path = getattr(args, "file_path", None) or getattr(args, "notebook_path", None)
                target = WorkspaceFileService(workspace).resolve(raw_path, ctx=ToolExecutionContext(run_config=self.run_config, permission_mode=self.permission_mode), write=True)
                if target.relative_path is None:
                    raise FileMutationError("writes outside the workspace are not allowed", error_type="path_escape", path=str(target.absolute_path))
                if tool_call.name == "NotebookEdit":
                    return None, None
                file_path = target.relative_path
            else:
                file_path = None
            if tool_call.name in {"Write", "write_file"}:
                plan = prepare_write(
                    workspace,
                    file_path=file_path or args.file_path,
                    content=args.content,
                    read_cache=self.read_state,
                    run_id=run_id,
                    tool_call_id=tool_call.id,
                )
            elif tool_call.name in {"Edit", "edit_file"}:
                plan = prepare_edit(
                    workspace,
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
            return PermissionOutcome(PermissionAction.ALLOW, "MCP tool is plan-safe/read-only", risk=PermissionRisk.READ_ONLY, metadata=fallback.metadata)
        if self.permission_mode in {PermissionMode.PLAN, PermissionMode.DONT_ASK}:
            return PermissionOutcome(
                PermissionAction.BLOCKED_BY_MODE,
                f"MCP tool may affect external state and is blocked in {self.permission_mode.value} mode",
                risk=PermissionRisk.EXTERNAL_SIDE_EFFECT,
                agent_instruction="Use read-only MCP tools in plan mode or propose a plan before external side effects.",
                safer_alternative="Use a safe/read-only MCP tool.",
                metadata=fallback.metadata,
            )
        if tool_info is None and self.permission_mode == PermissionMode.DONT_ASK:
            return PermissionOutcome(
                PermissionAction.BLOCKED_BY_MODE,
                "MCP tool is not cached/classified and dontAsk mode cannot prompt",
                risk=PermissionRisk.UNKNOWN,
                agent_instruction="Use cached safe/read-only MCP tools or explicit allow rules in dontAsk mode.",
                metadata=fallback.metadata,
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
            metadata=fallback.metadata,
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
            return PermissionOutcome(PermissionAction.ALLOW, "MCP tool is plan-safe/read-only", risk=PermissionRisk.READ_ONLY, metadata=fallback.metadata)
        if self.permission_mode in {PermissionMode.PLAN, PermissionMode.DONT_ASK}:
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
            metadata=fallback.metadata,
        )

    async def auto_review(self, tool_call, outcome: PermissionOutcome) -> tuple[AutoReviewResult, AutoClassifierAudit | None]:
        if tool_call.name == "Bash" and (
            outcome.risk == PermissionRisk.UNKNOWN
            or str(outcome.metadata.get("shell_parse_status") or "ok") != "ok"
            or bool(outcome.metadata.get("shell_unknown"))
        ):
            return AutoReviewResult(
                AutoReviewAction.ESCALATE_TO_USER,
                "Bash AST parsing or semantic classification is unknown; provider auto-review cannot approve it",
                "Simplify the command into inspectable subcommands or ask the user for approval.",
            ), None
        if (
            outcome.risk == PermissionRisk.NETWORK
            or outcome.metadata.get("web_domain_approval")
            or outcome.metadata.get("shell_sandboxed") is False
            or outcome.metadata.get("requires_non_rewindable_approval")
        ):
            return AutoReviewResult(
                AutoReviewAction.ESCALATE_TO_USER,
                "network, unsandboxed, and non-rewindable Bash approvals require human review",
                outcome.safer_alternative or "Ask the user to approve this exact operation.",
            ), None
        context = permission_context_from_run_config(self.run_config, mode=self.permission_mode)
        if context.disable_auto_mode:
            return AutoReviewResult(
                AutoReviewAction.ESCALATE_TO_USER,
                "auto mode is disabled by AgentLab settings",
                outcome.safer_alternative,
            ), None
        # Settings-backed sessions use Claude-style semantic review.  Legacy
        # callers retain the deterministic reviewer during the migration.
        if getattr(self.run_config, "permission_context", None) is not None:
            reviewer = ProviderAutoReviewer(
                provider=self.provider,
                model=context.auto_review_model or getattr(self.run_config, "auto_review_model", "") or self.model,
                timeout_seconds=getattr(self.run_config, "auto_review_timeout_seconds", 20),
                max_context_chars=getattr(self.run_config, "auto_review_max_context_chars", 12_000),
            )
            recent = self._recent_permission_context()
            result, audit = await reviewer.review(
                tool_name=tool_call.name,
                arguments=tool_call.arguments,
                outcome=outcome,
                recent_context=recent,
            )
            return result, audit
        return self.auto_reviewer.review(tool_name=tool_call.name, arguments=tool_call.arguments, outcome=outcome), None

    def _recent_permission_context(self) -> str:
        try:
            events = self.session.load()[-12:]
        except Exception:
            return ""
        rows: list[str] = []
        for event in events:
            payload = getattr(event, "payload", {})
            content = payload.get("content") if isinstance(payload, dict) else ""
            if content:
                rows.append(str(content)[:1_000])
        return "\n".join(rows)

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

    def remember_approval(self, tool_call, decision: ApprovalDecision) -> None:
        if tool_call.name == "Bash" and decision.approved:
            report = shell_policy_report(
                command=str(tool_call.arguments.get("command") or ""),
                mode=self.permission_mode,
                cwd=self.cwd,
                run_config=self.run_config,
                run_in_background=bool(tool_call.arguments.get("run_in_background", False)),
            )
            if not report.sandboxed:
                return
            self.run_config.shell_session_allowed_domains.update(report.plan.hosts)
            for host in report.plan.hosts:
                try:
                    self.session.append("shell_domain_decision", {"host": host, "decision": "session_allow", "source": "Bash"}, force_fsync=True)
                except Exception:
                    pass
        if tool_call.name == "web_fetch" and decision.approved:
            from agentlab.shell_proxy import normalize_domain
            from urllib.parse import urlsplit

            host = normalize_domain(urlsplit(str(tool_call.arguments.get("url") or "")).hostname or "")
            if host:
                self.run_config.shell_session_allowed_domains.add(host)
                try:
                    self.session.append("shell_domain_decision", {"host": host, "decision": "session_allow", "source": "web_fetch"}, force_fsync=True)
                except Exception:
                    pass
                if decision.remember == "user_web_host":
                    from agentlab.permission_settings import persist_allowed_domain

                    try:
                        persist_allowed_domain(self.cwd, host)
                    except (OSError, ValueError):
                        pass
            return
        if decision.approved and decision.remember in {"user_permission", "project_permission", "local_permission"}:
            from agentlab.permission_settings import persist_permission_rule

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
        tool = self.registry.get(tool_call.name)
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
            approve=self.approve,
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
            result = await self.registry.run_validated(tool_call.name, tool_call.arguments, ctx)
        except asyncio.CancelledError:
            ended_at = monotonic()
            step.status = ToolStatus.CANCELLED.value
            step.result = f"Tool cancelled: {tool_call.name}"
            step.duration_ms = int((ended_at - started_at) * 1000)
            step.error_type = "cancelled"
            return ToolResult(ToolStatus.CANCELLED, step.result, {"duration_ms": step.duration_ms, "error_type": "cancelled"})
        ended_at = monotonic()
        step.status = result.status.value
        step.result = result.content
        step.duration_ms = int((ended_at - started_at) * 1000)
        step.metadata = dict(result.metadata)
        step.error_type = str(result.metadata.get("error_type")) if result.metadata.get("error_type") else None
        result.metadata["duration_ms"] = step.duration_ms
        return result

    async def execute_many(self, planned: list[PlannedToolCall]) -> list[tuple[ToolStepState, ToolResult]]:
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
                    batch_results = await asyncio.gather(*(self.execute(item.step, item.tool_call, item.prepared_mutation) for item in batch))
                    results.extend((item.step, result) for item, result in zip(batch, batch_results, strict=False))
                continue

            result = await self.execute(current.step, current.tool_call, current.prepared_mutation)
            results.append((current.step, result))
            index += 1
        return results
