"""Construct tool feedback and detect repeated denials or failed research."""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from agentlab.providers.base import ToolCall
from agentlab.security.models import PermissionOutcome
from agentlab.tools import ToolResult, ToolStatus

if TYPE_CHECKING:
    from agentlab.core.agent import CodingAgent


def is_deterministic_tool_failure(result: ToolResult) -> bool:
    if result.status != ToolStatus.ERROR:
        return False
    error_type = str(result.metadata.get("error_type") or "")
    return error_type not in {
        "cancelled",
        "user_denied",
        "needs_user_guidance",
        "permission_denied",
        "blocked_by_mode",
        "blocked_by_sandbox",
        "tool_timeout",
        "web_provider_timeout",
    }


def tool_progress_evidence(tool_name: str, result: ToolResult) -> str:
    files = [str(path) for path in result.metadata.get("files_modified") or result.metadata.get("files_read") or []]
    suffix = f" ({', '.join(files[:3])})" if files else ""
    return f"{tool_name} succeeded{suffix}"


def permission_denied_result(tool_call: ToolCall, outcome: PermissionOutcome) -> ToolResult:
    content = "\n\n".join(
        part
        for part in (
            f"Permission blocked {tool_call.name}: {outcome.reason}",
            f"Agent instruction: {outcome.agent_instruction}" if outcome.agent_instruction else "",
            f"Safer alternative: {outcome.safer_alternative}" if outcome.safer_alternative else "",
        )
        if part
    )
    return ToolResult(
        ToolStatus.DENIED,
        content,
        {"error_type": outcome.action.value, **outcome.metadata_dict()},
    )


def permission_guidance_result(
    tool_call: ToolCall, outcome: PermissionOutcome, reason: str, safer_alternative: str = ""
) -> ToolResult:
    content = "\n\n".join(
        part
        for part in (
            f"Auto reviewer did not approve {tool_call.name}: {reason}",
            f"Agent instruction: {outcome.agent_instruction}" if outcome.agent_instruction else "",
            f"Safer alternative: {safer_alternative or outcome.safer_alternative}"
            if (safer_alternative or outcome.safer_alternative)
            else "",
        )
        if part
    )
    return ToolResult(
        ToolStatus.DENIED,
        content,
        {
            "error_type": "auto_review_guidance",
            "auto_review_reason": reason,
            **outcome.metadata_dict(),
        },
    )


def user_guidance_result(tool_call: ToolCall, feedback: str, outcome: PermissionOutcome) -> ToolResult:
    command = str(tool_call.arguments.get("command") or "")
    content = f"User provided guidance instead of approving {tool_call.name}: {feedback.strip()}"
    return ToolResult(
        ToolStatus.DENIED,
        content,
        {
            "error_type": "needs_user_guidance",
            "status": "needs_user_guidance",
            "feedback": feedback,
            "original_command": command,
            **outcome.metadata_dict(),
        },
    )


def shell_loop_breaker_result(
    agent: CodingAgent,
    tool_call: ToolCall,
    *,
    shell_workspace_unavailable: bool,
    shell_denied_counts: dict[str, int],
) -> ToolResult | None:
    if tool_call.name != "Bash":
        return None
    command_key = shell_command_family(agent, tool_call)
    if shell_workspace_unavailable:
        return shell_loop_breaker_tool_result(
            "shell workspace sandbox is unavailable in this run",
            global_block=True,
        )
    if shell_denied_counts.get(command_key, 0) >= 2:
        return shell_loop_breaker_tool_result(
            "user denied similar Bash commands twice in this run",
            global_block=False,
        )
    return None


def shell_loop_breaker_tool_result(blocked_reason: str, *, global_block: bool) -> ToolResult:
    scope = "all Bash calls" if global_block else "similar Bash calls"
    content = (
        f"Loop breaker denied {scope}: {blocked_reason}.\n\n"
        "Do not retry Bash for this path. Use Read, Glob, Grep, web_search/web_fetch, or read-only MCP/browser tools instead; "
        "if the existing evidence is enough, summarize it for the user."
    )
    return ToolResult(
        ToolStatus.DENIED,
        content,
        {
            "error_type": "loop_breaker_denied",
            "blocked_reason": blocked_reason,
            "suggested_alternatives": ["Read", "Glob", "Grep", "web_search", "web_fetch"],
            "global_shell_block": global_block,
        },
    )


def shell_command_family(agent: CodingAgent, tool_call: ToolCall) -> str:
    command = str(tool_call.arguments.get("command", ""))
    try:
        from agentlab.security.permissions import shell_policy_report

        return shell_policy_report(
            command=command, mode=agent.permission_mode, cwd=agent.cwd, run_config=agent.run_config
        ).normalized_command
    except Exception:
        return " ".join(command.split())


def research_loop_breaker_result(tool_call: ToolCall, *, research_error_counts: dict[str, int]) -> ToolResult | None:
    name = tool_call.name
    if name in {"web_search", "web_fetch"} and research_error_counts.get("web_terminal", 0) >= 1:
        return research_loop_breaker_tool_result(
            "web research is already blocked by quota or backend availability in this run",
            blocked_tool=name,
        )
    if name in {
        "Read",
        "Glob",
        "Grep",
        "read_artifact",
        "read_tool_result",
        "read_file",
        "list_dir",
        "search_text",
        "glob_files",
    } and any(key.startswith(f"{name}:") and value >= 2 for key, value in research_error_counts.items()):
        return research_loop_breaker_tool_result(
            "the same normalized file resource and operation already failed repeatedly in this run",
            blocked_tool=name,
        )
    return None


def repeated_failure_loop_breaker_result(tool_call: ToolCall) -> ToolResult:
    content = (
        f"Loop breaker denied {tool_call.name}: this exact call already failed repeatedly in this run.\n\n"
        "Do not repeat the same tool arguments. Use an alternative source or approach, or summarize the evidence and limitation already available."
    )
    return ToolResult(
        ToolStatus.DENIED,
        content,
        {
            "error_type": "repeated_tool_failure",
            "blocked_tool": tool_call.name,
            "retryable": False,
            "recommended_next_action": "Use a different tool or arguments, or report the evidence gap instead of retrying this failed call.",
        },
    )


def record_research_tool_error(tool_call: ToolCall, result: ToolResult, research_error_counts: dict[str, int]) -> None:
    tool_name = tool_call.name
    error_type = str(result.metadata.get("error_type") or "")
    if error_type in {
        "web_quota_exceeded",
        "web_backend_unavailable",
        "mcp_quota_exceeded",
        "web_provider_quota",
        "web_provider_unavailable",
        "web_provider_timeout",
        "web_provider_error",
    } or bool(result.metadata.get("quota_error")):
        research_error_counts["web_terminal"] = research_error_counts.get("web_terminal", 0) + 1
    # Path corrections and invalid arguments are recoverable; count only
    # repeated failures for one normalized resource and operation.
    if error_type in {"invalid_path_argument", "path_escape", "artifact_path_invalid"}:
        return
    if result.status not in {ToolStatus.ERROR, ToolStatus.DENIED}:
        return
    if error_type not in {
        "artifact_not_found",
        "path_kind",
        "tool_error",
        "grep_error",
        "glob_invalid",
        "notebook_parse",
        "binary_file",
        "invalid_utf8",
        "sensitive_path",
    } and not result.metadata.get("retryable"):
        return
    resource = str(
        result.metadata.get("resource_id")
        or result.metadata.get("path")
        or tool_call.arguments.get("file_path")
        or tool_call.arguments.get("path")
        or tool_call.arguments.get("ref")
        or "unknown"
    )
    category = error_type or "io_error"
    key = f"{tool_name}:{resource}:{category}"
    research_error_counts[key] = research_error_counts.get(key, 0) + 1


def record_web_evidence_result(agent: CodingAgent, tool_call: ToolCall, result: ToolResult) -> None:
    """Track web failures until a later call recovers the same evidence target."""

    if tool_call.name not in {"web_search", "web_fetch"}:
        return
    metadata = result.metadata
    if tool_call.name == "web_fetch":
        target = str(metadata.get("url") or tool_call.arguments.get("url") or "")
        host = str(metadata.get("host") or urlsplit(target).hostname or "")
        source = host or target or "unknown host"
    else:
        target = str(metadata.get("query") or tool_call.arguments.get("query") or "")
        source = str(metadata.get("provider") or metadata.get("backend") or "search provider")
    category = str(metadata.get("error_type") or result.status.value or "web_request_failed")
    # A cross-host redirect is recovered by a later successful fetch of the
    # structured redirect target, not by repeating the original request.
    recovery_target = str(metadata.get("redirect_url") or "") if category == "redirect_requires_approval" else ""
    key = (tool_call.name, recovery_target or target)
    if result.status == ToolStatus.OK:
        agent._active_web_failures.pop(key, None)
        return
    if result.status not in {ToolStatus.ERROR, ToolStatus.DENIED, ToolStatus.CANCELLED}:
        return
    agent._active_web_failures[key] = {
        "tool": tool_call.name,
        "source": source,
        "category": category,
    }


def unrecovered_web_failures(agent: CodingAgent) -> list[dict[str, str]]:
    return list(agent._active_web_failures.values())


def research_loop_breaker_tool_result(blocked_reason: str, *, blocked_tool: str) -> ToolResult:
    content = (
        f"Research loop breaker denied {blocked_tool}: {blocked_reason}.\n\n"
        "Do not retry the same search, fetch, or guessed artifact path. Use existing sources and tool results to answer; "
        "if evidence is incomplete, state the limitation and cite the sources already available. "
        "Use read_artifact only with exact artifact_ref/result_ref/transcript_ref values returned by tools."
    )
    return ToolResult(
        ToolStatus.DENIED,
        content,
        {
            "error_type": "research_loop_breaker_denied",
            "blocked_reason": blocked_reason,
            "blocked_tool": blocked_tool,
            "retryable": False,
            "recommended_next_action": "Summarize existing evidence or explain the research limitation instead of retrying the same tool path.",
        },
    )
