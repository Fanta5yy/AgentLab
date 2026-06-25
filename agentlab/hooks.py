"""Lifecycle hook placeholders for future extensions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(slots=True)
class HookContext:
    cwd: str
    session_id: str


class AgentHook(Protocol):
    async def session_start(self, context: HookContext) -> None:
        """Called when a session starts."""

    async def pre_tool_use(self, context: HookContext, tool_name: str, arguments: dict) -> None:
        """Called before a tool is used."""

    async def post_tool_use(self, context: HookContext, tool_name: str, result: str) -> None:
        """Called after a tool is used."""

    async def session_end(self, context: HookContext) -> None:
        """Called when a session ends."""

