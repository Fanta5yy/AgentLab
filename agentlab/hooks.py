"""Lifecycle hooks, including Claude Code style compact hooks."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any
from typing import Protocol


@dataclass(slots=True)
class HookContext:
    cwd: str
    session_id: str
    trigger: str = ""
    phase: str = ""
    compaction_id: str = ""


@dataclass(slots=True)
class HookResult:
    display_message: str = ""
    injections: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CompactHookRequest:
    """Public compact hook contract.

    ``trigger`` is intentionally limited to manual/auto. ``cause`` retains
    internal overflow diagnostics without turning it into a hook trigger.
    """

    trigger: str
    phase: str
    direction: str = "full"
    cause: str = "proactive"
    summary: str = ""
    compaction_id: str = ""
    before_tokens: int = 0
    after_tokens: int = 0


class AgentHook(Protocol):
    async def session_start(self, context: HookContext) -> None:
        """Called when a session starts."""

    async def pre_tool_use(self, context: HookContext, tool_name: str, arguments: dict) -> None:
        """Called before a tool is used."""

    async def post_tool_use(self, context: HookContext, tool_name: str, result: str) -> None:
        """Called after a tool is used."""

    async def session_end(self, context: HookContext) -> None:
        """Called when a session ends."""

    async def pre_compact(self, context: HookContext, request: CompactHookRequest) -> HookResult:
        """Called before a full compact summary is requested."""

    async def post_compact(self, context: HookContext, request: CompactHookRequest) -> HookResult:
        """Called after the compact boundary is durable."""

    async def session_start_after_compact(self, context: HookContext, request: CompactHookRequest) -> HookResult:
        """Called after runtime state has been restored."""


async def run_compact_hooks(
    hooks: list[AgentHook],
    name: str,
    context: HookContext,
    request: CompactHookRequest,
    *,
    timeout_seconds: float = 10.0,
    fail_fast: bool = True,
) -> HookResult:
    combined = HookResult()
    for hook in hooks:
        callback = getattr(hook, name, None)
        if callback is None:
            continue
        try:
            result = await asyncio.wait_for(callback(context, request), timeout=timeout_seconds)
        except Exception as exc:
            if fail_fast:
                raise
            combined.metadata.setdefault("errors", []).append(f"{name}: {exc}")
            continue
        if result is None:
            continue
        combined.display_message = "\n".join(item for item in (combined.display_message, result.display_message) if item)
        combined.injections.extend(result.injections)
        combined.metadata.update(result.metadata)
        combined.usage.update(result.usage)
    return combined
