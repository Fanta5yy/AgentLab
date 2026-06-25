"""View models for the structured terminal transcript."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any


class ToolStepStatus(StrEnum):
    REQUESTED = "requested"
    AWAITING_APPROVAL = "awaiting_approval"
    RUNNING = "running"
    OK = "ok"
    ERROR = "error"
    DENIED = "denied"


@dataclass(slots=True)
class ApprovalViewModel:
    tool_call_id: str
    future: asyncio.Future[bool]


@dataclass(slots=True)
class ToolStepViewModel:
    run_id: str
    tool_call_id: str
    name: str
    arguments: dict[str, Any]
    status: ToolStepStatus = ToolStepStatus.REQUESTED
    started_at: datetime | None = None
    ended_at: datetime | None = None
    result_excerpt: str = ""
    diff_preview: dict[str, Any] | None = None
    approval: ApprovalViewModel | None = None

    @property
    def elapsed_ms(self) -> int | None:
        if not self.started_at or not self.ended_at:
            return None
        return int((self.ended_at - self.started_at).total_seconds() * 1000)

    @property
    def subject(self) -> str:
        if self.name == "run_shell":
            return str(self.arguments.get("command", ""))
        path = self.arguments.get("path")
        if path:
            return str(path)
        if self.name == "search_text":
            return str(self.arguments.get("pattern", ""))
        return ""


@dataclass(slots=True)
class RunViewModel:
    run_id: str
    user_text: str
    assistant_messages: list[str] = field(default_factory=list)
    tool_steps: dict[str, ToolStepViewModel] = field(default_factory=dict)
