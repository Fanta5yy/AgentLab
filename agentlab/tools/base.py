"""Tool primitives."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

from agentlab.permissions import ToolCapability

ArgsT = TypeVar("ArgsT", bound=BaseModel)
ProgressCallback = Callable[[dict[str, Any]], Awaitable[None]]


async def _noop_progress(_: dict[str, Any]) -> None:
    return None


async def _noop_user_input(_: dict[str, Any]) -> dict[str, Any]:
    return {"answer": ""}


async def _noop_plan_review(_: dict[str, Any]) -> dict[str, Any]:
    return {"decision": "cancel", "feedback": ""}


async def _deny_sandbox_review(_: dict[str, Any]) -> Any:
    from agentlab.core.models import SandboxReviewDecision

    return SandboxReviewDecision(approved=False)


class ToolStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    DENIED = "denied"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class ToolAnnotations:
    read_only: bool = False
    side_effects: bool = True
    needs_checkpoint: bool = False
    result_limit: int = 80_000
    capabilities: tuple[ToolCapability | str, ...] = ()
    permission_subject: str = ""
    path_arg: str = ""
    protected_path_arg: str = ""
    session_mutation: bool = False
    plan_only: bool = False
    plan_safe: bool = False
    destructive: bool = False


@dataclass(slots=True)
class ToolExecutionContext:
    run_id: str = ""
    tool_call_id: str = ""
    session_id: str = ""
    session: Any | None = None
    artifact_session: Any | None = None
    provider: Any | None = None
    model: str = ""
    run_config: Any | None = None
    permission_mode: Any | None = None
    approve: Callable[[Any, Any], Awaitable[Any]] | None = None
    output_limit: int = 80_000
    emit_progress: ProgressCallback = _noop_progress
    is_cancelled: Callable[[], bool] = lambda: False
    request_user_input: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] = _noop_user_input
    review_plan: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] = _noop_plan_review
    review_sandbox: Callable[[dict[str, Any]], Awaitable[Any]] = _deny_sandbox_review
    sandbox: Any | None = None
    mcp_manager: Any | None = None
    mcp_lock: Any | None = None
    agent_supervisor: Any | None = None
    subagent_supervisor: Any | None = None


@dataclass(slots=True)
class ToolResult:
    status: ToolStatus
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        metadata = dict(self.metadata or {})
        metadata.setdefault("files_read", [])
        metadata.setdefault("files_modified", [])
        metadata.setdefault("file_changes", [])
        metadata.setdefault("diagnostics", {})
        metadata.setdefault("next_offset", None)
        metadata.setdefault("stdout", "")
        metadata.setdefault("stderr", "")
        metadata.setdefault("truncated", False)
        metadata.setdefault("duration_ms", None)
        metadata.setdefault("checkpoint_id", None)
        metadata.setdefault("sandbox_id", None)
        metadata.setdefault("sandbox_path", None)
        metadata.setdefault("applied_transaction_id", None)
        metadata.setdefault("sandbox_changed_files", [])
        metadata.setdefault("error_type", None)
        metadata.setdefault("artifact_ref", "")
        metadata.setdefault("full_char_count", None)
        metadata.setdefault("full_sha256", "")
        metadata.setdefault("truncated_for_model", False)
        metadata.setdefault("sources", [])
        metadata.setdefault("retryable", None)
        metadata.setdefault("recommended_next_action", "")
        self.metadata = metadata

    def to_model_content(self) -> str:
        model_content = self.metadata.get("model_content")
        if model_content:
            return f"status={self.status}\n{model_content}"
        return f"status={self.status}\n{self.content}"

    @property
    def files_read(self) -> list[str]:
        metadata = self.metadata or {}
        return list(metadata.get("files_read") or [])

    @property
    def files_modified(self) -> list[str]:
        metadata = self.metadata or {}
        return list(metadata.get("files_modified") or [])

    @property
    def stdout(self) -> str:
        metadata = self.metadata or {}
        return str(metadata.get("stdout", ""))

    @property
    def stderr(self) -> str:
        metadata = self.metadata or {}
        return str(metadata.get("stderr", ""))

    @property
    def truncated(self) -> bool:
        metadata = self.metadata or {}
        return bool(metadata.get("truncated", False))

    @property
    def duration_ms(self) -> int | None:
        metadata = self.metadata or {}
        value = metadata.get("duration_ms")
        return int(value) if value is not None else None

    @property
    def checkpoint_id(self) -> str | None:
        metadata = self.metadata or {}
        value = metadata.get("checkpoint_id")
        return str(value) if value is not None else None


class Tool(Generic[ArgsT]):
    name: str
    description: str
    args_model: type[ArgsT]
    read_only: bool = False
    annotations: ToolAnnotations | None = None

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }

    @property
    def tool_annotations(self) -> ToolAnnotations:
        if self.annotations is not None:
            return self.annotations
        return ToolAnnotations(read_only=self.read_only, side_effects=not self.read_only, needs_checkpoint=not self.read_only)

    def checkpoint_targets(self, args: ArgsT) -> list[str]:
        return []

    async def run(self, args: ArgsT, ctx: ToolExecutionContext) -> ToolResult:
        raise NotImplementedError
