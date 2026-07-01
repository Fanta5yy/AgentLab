"""Shared shell error metadata helpers."""

from __future__ import annotations

from typing import Any

SHELL_READ_ONLY_ALTERNATIVES = ["read_file", "search_text", "glob_files", "mcp/read-only tools"]
SHELL_UNAVAILABLE_CODE = "shell_unavailable_for_workspace"


def is_shell_unavailable_error(message: str) -> bool:
    text = message.lower()
    return "git worktree sandbox requires a git repository" in text or "shell sandbox backend is unavailable" in text


def is_worktree_head_missing_error(message: str) -> bool:
    return "git worktree sandbox requires a valid head commit" in message.lower()


def shell_unavailable_metadata(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        **(extra or {}),
        "error_type": "sandbox_error",
        "error_code": SHELL_UNAVAILABLE_CODE,
        "retryable": False,
        "suggested_alternatives": list(SHELL_READ_ONLY_ALTERNATIVES),
    }


def shell_unavailable_message(reason: str) -> str:
    detail = reason.strip() or "Shell sandbox backend is unavailable."
    return (
        f"{detail}\n\n"
        "Current workspace cannot run shell commands because AgentLab cannot prepare the shell sandbox here. "
        "Do not retry run_shell in this run. Use read_file, search_text, glob_files, web_search/web_fetch, or read-only MCP/browser tools instead; "
        "or ask the user to initialize/enter a git repository or change the shell sandbox settings."
    )
