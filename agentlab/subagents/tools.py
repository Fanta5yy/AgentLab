"""Apply child-specific tool restrictions, approvals and shared execution."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentlab.core.models import AgentIsolation, AgentWorkerStatus, ApprovalDecision
from agentlab.core.tool_executor import PlannedToolCall, ToolExecutor
from agentlab.providers.base import ToolCall
from agentlab.security.auto_reviewer import AutoReviewAction
from agentlab.security.models import PermissionDecision, effective_permission_policy, permission_context_from_run_config
from agentlab.subagents.profiles import READ_ONLY_MCP_TOOLS
from agentlab.tools import ToolResult, ToolStatus
from agentlab.workspace.worktree import SandboxError

if TYPE_CHECKING:
    from agentlab.subagents.runner import SubagentRunner


async def execute_tool_call(runner: SubagentRunner, tool_call: ToolCall) -> ToolResult:
    tool = runner.registry.get(tool_call.name)
    if tool is None or not tool_allowed(runner, tool_call.name):
        result = ToolResult(
            ToolStatus.DENIED,
            (
                f"Agent {runner.profile.name} cannot use tool: {tool_call.name}.\n\n"
                "This profile does not expose that tool. Return a blocked result to the parent agent instead of retrying a disallowed, nested, or unsafe operation."
            ),
            {
                "error_type": "agent_tool_not_allowed",
                "agent_blocked": True,
                "requested_tool": tool_call.name,
                "requested_arguments": tool_call.arguments,
            },
        )
        await runner._emit_progress(
            "agent_tool_finished",
            {
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "arguments": tool_call.arguments,
                "status": result.status.value,
                "result": result.content,
                "metadata": result.metadata,
            },
        )
        return result
    control_path = child_control_path(runner, tool_call)
    if control_path:
        result = ToolResult(
            ToolStatus.DENIED,
            f"Subagent cannot modify AgentLab control path: {control_path}",
            {
                "error_type": "subagent_control_path_denied",
                "agent_blocked": True,
                "path": control_path,
            },
        )
        await runner._emit_progress(
            "agent_tool_finished",
            {
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "arguments": tool_call.arguments,
                "status": result.status.value,
                "result": result.content,
                "metadata": result.metadata,
            },
        )
        return result
    try:
        if runner.sandbox is not None:
            await runner.sandbox.prepare_tool(
                tool_call.name,
                tool_call.arguments,
                permission_mode=runner.permission_mode,
                run_config=runner.run_config,
            )
    except SandboxError as exc:
        return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "sandbox_error"})
    if (
        runner.parent_session is not None
        and runner.profile.isolation == AgentIsolation.WORKTREE
        and runner.sandbox is not None
        and runner.sandbox.active
    ):
        runner.parent_session.update_agent_record(
            runner.sub_run_id,
            worktree_id=runner.sandbox.sandbox_id,
            worktree_path=str(runner.sandbox.path),
            worktree_baseline=dict(getattr(runner.sandbox, "_baseline_versions", {}) or {}),
        )
    executor = ToolExecutor(
        cwd=runner.cwd,
        registry=runner.registry,
        session=runner.parent_session or runner.session,
        permission_mode=runner.permission_mode,
        approve=runner.approve,
        run_config=runner.run_config,
        emit_progress=_noop_progress,
        is_cancelled=lambda: False,
        request_user_input=runner.request_user_input,
        review_plan=runner.review_plan,
        provider=runner.provider,
        model=runner.model,
        sandbox=runner.sandbox,
        artifact_session=runner.session,
        mcp_lock=runner.mcp_lock,
        agent_supervisor=runner.supervisor,
        read_state=runner.read_state,
    )
    step, decision, outcome = executor.plan(runner.sub_run_id, tool_call)
    prepared_mutation, preparation_error = executor.prepare_file_mutation(tool_call, run_id=runner.sub_run_id)
    if preparation_error is not None:
        await runner._emit_progress(
            "agent_tool_finished",
            {
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "status": preparation_error.status.value,
                "result": preparation_error.content,
                "metadata": preparation_error.metadata,
            },
        )
        return preparation_error
    base_payload = {
        "tool_call_id": tool_call.id,
        "name": tool_call.name,
        "arguments": tool_call.arguments,
        "decision": decision.value,
        "metadata": step.metadata,
    }
    await runner._emit_progress("agent_tool_requested", base_payload)
    if decision == PermissionDecision.ASK:
        context = permission_context_from_run_config(runner.run_config, mode=runner.permission_mode)
        explicit_ask_rule = outcome.metadata.get("matched_rule_action") == "ask"
        if effective_permission_policy(context).auto_review_enabled and not explicit_ask_rule:
            review, audit = await executor.auto_review(tool_call, outcome)
            if audit is not None:
                base_payload["metadata"].update(
                    {
                        "auto_classifier_action": audit.action.value,
                        "auto_classifier_reason": audit.reason,
                        "auto_classifier_model": audit.model,
                        "auto_classifier_duration_ms": audit.duration_ms,
                        "auto_classifier_fallback": audit.fallback,
                        "auto_classifier_risk": audit.risk.value,
                        "auto_classifier_grant": audit.grant,
                    }
                )
            executor.record_auto_review(tool_call, review, audit)
            if review.action == AutoReviewAction.APPROVE:
                executor.remember_approval(tool_call, ApprovalDecision.approve(), source="auto_reviewer")
                decision = PermissionDecision.ALLOW
            elif review.action == AutoReviewAction.REJECT_WITH_GUIDANCE:
                result = ToolResult(
                    ToolStatus.DENIED,
                    f"Auto review blocked {tool_call.name}: {review.reason}",
                    {"error_type": "auto_review_guidance", "agent_blocked": True, **outcome.metadata_dict()},
                )
                await runner._emit_progress(
                    "agent_tool_finished",
                    {
                        **base_payload,
                        "status": result.status.value,
                        "result": result.content,
                        "metadata": result.metadata,
                    },
                )
                return result
        if decision == PermissionDecision.ASK:
            runner._update_run_record(
                AgentWorkerStatus.WAITING_PERMISSION,
                last_event=f"waiting for parent approval: {tool_call.name}",
                waiting_for=tool_call.name,
            )
            await runner._emit_progress("agent_permission_requested", base_payload)
            approval_call = ToolCall(
                id=tool_call.id,
                name=tool_call.name,
                arguments={
                    **tool_call.arguments,
                    "_agentlab_subagent": {
                        "agent_id": runner.sub_run_id,
                        "agent_name": runner.profile.name,
                        "isolation": runner.profile.isolation.value,
                    },
                    "_agentlab_permission": dict(step.metadata),
                },
            )
            approval = await runner.approve(approval_call, decision)
            executor.remember_approval(tool_call, approval)
            await runner._emit_progress(
                "agent_permission_resolved",
                {
                    **base_payload,
                    "approved": approval.approved,
                    "action": approval.action.value,
                    "feedback": approval.feedback,
                },
            )
            runner._update_run_record(
                AgentWorkerStatus.RUNNING, last_event=f"permission resolved: {tool_call.name}", waiting_for=""
            )
            if not approval.approved:
                result = ToolResult(
                    ToolStatus.DENIED,
                    f"Parent denied {tool_call.name} for subagent {runner.profile.name}.",
                    {
                        "error_type": "parent_permission_denied",
                        "agent_blocked": True,
                        "subagent_blocked": True,
                        **outcome.metadata_dict(),
                    },
                )
                await runner._emit_progress(
                    "agent_tool_finished",
                    {
                        **base_payload,
                        "status": result.status.value,
                        "result": result.content,
                        "metadata": result.metadata,
                    },
                )
                return result
            decision = PermissionDecision.ALLOW
            base_payload["decision"] = decision.value
    if decision == PermissionDecision.DENY:
        content = "\n\n".join(
            part
            for part in (
                f"Permission blocked {tool_call.name}: {outcome.reason}",
                f"Agent instruction: {outcome.agent_instruction}" if outcome.agent_instruction else "",
                f"Safer alternative: {outcome.safer_alternative}" if outcome.safer_alternative else "",
            )
            if part
        )
        result = ToolResult(ToolStatus.DENIED, content, {"error_type": outcome.action.value, **outcome.metadata_dict()})
        await runner._emit_progress(
            "agent_tool_finished",
            {**base_payload, "status": result.status.value, "result": result.content, "metadata": result.metadata},
        )
        return result
    planned = [
        PlannedToolCall(
            step=step, tool_call=tool_call, decision=decision, outcome=outcome, prepared_mutation=prepared_mutation
        )
    ]
    runner._update_run_record(AgentWorkerStatus.RUNNING, last_event=f"running tool: {tool_call.name}", waiting_for="")
    await runner._emit_progress("agent_tool_started", base_payload)
    if tool_call.name == "mcp_call_tool" or str(tool_call.name).startswith("mcp__"):
        outcomes = await executor.execute_many(planned)
    else:
        try:
            async with asyncio.timeout(max(1, runner.run_config.subagent_tool_timeout_seconds)):
                outcomes = await executor.execute_many(planned)
        except asyncio.TimeoutError:
            result = ToolResult(
                ToolStatus.ERROR,
                f"Agent tool call timed out after {runner.run_config.subagent_tool_timeout_seconds} seconds: {tool_call.name}",
                {"error_type": "tool_timeout", "tool": tool_call.name},
            )
            await runner._emit_progress(
                "agent_tool_finished",
                {**base_payload, "status": result.status.value, "result": result.content, "metadata": result.metadata},
            )
            return result
    result = outcomes[0][1]
    await runner._emit_progress(
        "agent_tool_finished",
        {
            **base_payload,
            "status": result.status.value,
            "result": result.content,
            "metadata": result.metadata,
            "duration_ms": outcomes[0][0].duration_ms,
            "error_type": outcomes[0][0].error_type,
        },
    )
    return result


def child_control_path(runner: SubagentRunner, tool_call: ToolCall) -> str:
    """Return a protected project-rule path targeted by a child write."""

    if tool_call.name == "Bash":
        command = str(tool_call.arguments.get("command") or "")
        if re.search(
            r"(?:(?:>>?|\btee\b|\bsed\s+-i|\bperl\s+-i|\b(?:mv|cp|rm)\b).*?(?:AGENTS\.md|\.claude(?:/|\b)|\.mcp\.json|\.agentlab(?:/|\b))|(?:AGENTS\.md|\.claude(?:/|\b)|\.mcp\.json|\.agentlab(?:/|\b)).*(?:open\(|write_text|write_bytes|['\"](?:w|a|x))|(?:open\(|write_text|write_bytes).*(?:AGENTS\.md|\.claude(?:/|\b)|\.mcp\.json|\.agentlab(?:/|\b)))",
            command,
            flags=re.IGNORECASE | re.DOTALL,
        ):
            return "control-path referenced by Bash command"
        return ""
    if tool_call.name not in {"Write", "Edit", "NotebookEdit", "write_file", "edit_file", "apply_patch"}:
        return ""
    raw = str(
        tool_call.arguments.get("file_path")
        or tool_call.arguments.get("path")
        or tool_call.arguments.get("notebook_path")
        or tool_call.arguments.get("patch")
        or ""
    ).strip()
    if not raw:
        return ""
    if tool_call.name == "apply_patch":
        for line in raw.splitlines():
            candidate_line = line.strip()
            if candidate_line.startswith(("*** Update File:", "*** Add File:", "*** Delete File:", "+++ ", "--- ")):
                path_text = (
                    candidate_line.split(":", 1)[1].strip() if ":" in candidate_line else candidate_line[4:].strip()
                )
                path_text = path_text.removeprefix("a/").removeprefix("b/")
                if (
                    ".agentlab" in Path(path_text).parts
                    or ".claude" in Path(path_text).parts
                    or Path(path_text).name.casefold() in {".mcp.json", "agents.md"}
                ):
                    return path_text
        return ""
    try:
        candidate = Path(raw).expanduser()
        resolved = (
            (runner.cwd / candidate).resolve(strict=False)
            if not candidate.is_absolute()
            else candidate.resolve(strict=False)
        )
        relative = resolved.relative_to(runner.cwd)
    except (OSError, ValueError):
        return ""
    parts = {part.casefold() for part in relative.parts}
    if ".agentlab" in parts or ".claude" in parts or relative.name.casefold() in {".mcp.json", "agents.md"}:
        return str(relative)
    return ""


def schemas(runner: SubagentRunner) -> list[dict[str, Any]]:
    schemas = []
    for schema in runner.registry.schemas(runner.permission_mode, run_config=runner.run_config):
        name = str(schema.get("function", {}).get("name", ""))
        if tool_allowed(runner, name):
            schemas.append(schema)
    return schemas


def effective_allowed_tools(runner: SubagentRunner, base: set[str]) -> set[str]:
    if runner.allow_plan_safe_mcp and runner.mcp_manager is not None:
        return base | READ_ONLY_MCP_TOOLS
    return base


def tool_allowed(runner: SubagentRunner, name: str) -> bool:
    if name in runner.profile.disallowed_tools:
        return False
    if runner.fork and name in {"Agent", "SendMessage", "TaskStop"}:
        return False
    if "*" in runner.allowed_tools or name in runner.allowed_tools:
        return True
    aliases = {"Read": {"read_file"}, "Glob": {"glob_files"}, "Grep": {"search_text"}}
    if name in aliases and aliases[name] & runner.allowed_tools:
        return True
    allowed_direct_mcp = {tool for tool in runner.allowed_tools if tool.startswith("mcp__")}
    if allowed_direct_mcp and name.startswith("mcp__"):
        return name in allowed_direct_mcp
    if not (runner.allow_plan_safe_mcp and runner.mcp_manager is not None and name.startswith("mcp__")):
        return False
    lookup = getattr(runner.mcp_manager, "cached_tool_by_direct_name", None)
    tool_info = lookup(name) if lookup is not None else None
    if tool_info is None:
        return False
    return bool(getattr(tool_info, "plan_safe", False) and not getattr(tool_info, "destructive", False))


async def _noop_progress(_: Any, __: dict[str, Any]) -> None:
    return None
