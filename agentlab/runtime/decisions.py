"""FIFO broker for all interactions that pause core execution."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from uuid import uuid4

from agentlab.core.models import (
    ApprovalDecision,
    PlanDecision,
    PlanReviewResult,
    SandboxReviewDecision,
)
from agentlab.providers.base import ToolCall
from agentlab.security.models import PermissionDecision


class DecisionKind(StrEnum):
    APPROVAL = "approval"
    QUESTION = "question"
    PLAN_REVIEW = "plan_review"
    SANDBOX_REVIEW = "sandbox_review"
    PROJECT_TRUST = "project_trust"


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    id: str
    kind: DecisionKind
    payload: dict[str, Any]


@dataclass(slots=True)
class _PendingDecision:
    request: DecisionRequest
    future: asyncio.Future[Any]
    cancel_result: Any


DecisionListener = Callable[[DecisionRequest | None], Awaitable[None] | None]


class DecisionBroker:
    """Serialize heterogeneous decisions without putting Futures in AppState."""

    def __init__(self, listener: DecisionListener | None = None, *, timeout: float | None = None) -> None:
        self._timeout = timeout
        self._queue: deque[_PendingDecision] = deque()
        self._current: _PendingDecision | None = None
        self._listener = listener
        self._lock = asyncio.Lock()

    @property
    def current(self) -> DecisionRequest | None:
        return self._current.request if self._current is not None else None

    @property
    def pending_count(self) -> int:
        return len(self._queue) + (1 if self._current is not None else 0)

    def set_listener(self, listener: DecisionListener) -> None:
        self._listener = listener

    async def approve_tool(self, tool_call: ToolCall, decision: PermissionDecision) -> ApprovalDecision:
        arguments = dict(tool_call.arguments)
        source = dict(arguments.pop("_agentlab_subagent", {}) or {})
        permission = dict(arguments.pop("_agentlab_permission", {}) or {})
        payload = {
            "tool_call_id": tool_call.id,
            "tool_name": tool_call.name,
            "arguments": arguments,
            "decision": decision.value,
            "subagent": source,
            **permission,
        }
        if arguments.get("domain_approval") and arguments.get("host"):
            payload["shell_domain_approval"] = True
            payload["shell_host"] = str(arguments["host"])
        return await self._ask(DecisionKind.APPROVAL, payload, ApprovalDecision.deny())

    async def request_user_input(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._ask(
            DecisionKind.QUESTION,
            dict(payload),
            {"answer": "", "selected": "", "cancelled": True},
        )

    async def review_plan(self, payload: dict[str, Any]) -> PlanReviewResult:
        return await self._ask(
            DecisionKind.PLAN_REVIEW,
            dict(payload),
            PlanReviewResult(PlanDecision.CANCEL, next_permission_mode="plan"),
        )

    async def review_sandbox(self, payload: dict[str, Any]) -> SandboxReviewDecision:
        return await self._ask(
            DecisionKind.SANDBOX_REVIEW,
            dict(payload),
            SandboxReviewDecision(approved=False),
        )

    async def review_project_trust(self, payload: dict[str, Any]) -> bool:
        return bool(await self._ask(DecisionKind.PROJECT_TRUST, dict(payload), False))

    async def resolve(self, request_id: str, result: Any) -> bool:
        async with self._lock:
            current = self._current
            if current is None or current.request.id != request_id or current.future.done():
                return False
            self._current = None
            if not current.future.done():
                current.future.set_result(result)
            await self._advance_locked()
            return True

    async def cancel_all(self) -> None:
        async with self._lock:
            pending = ([self._current] if self._current is not None else []) + list(self._queue)
            self._current = None
            self._queue.clear()
            for item in pending:
                if item is not None and not item.future.done():
                    item.future.set_result(item.cancel_result)
            await self._notify(None)

    async def _ask(self, kind: DecisionKind, payload: dict[str, Any], cancel_result: Any) -> Any:
        if self._timeout == 0:
            return cancel_result
        loop = asyncio.get_running_loop()
        request = DecisionRequest(f"decision-{uuid4().hex[:12]}", kind, payload)
        pending = _PendingDecision(request, loop.create_future(), cancel_result)
        # 超时包含排队时间。调用协程被取消时也要让出队首，迟到答复不能复活请求。
        try:
            async with asyncio.timeout(self._timeout):
                async with self._lock:
                    self._queue.append(pending)
                    await self._advance_locked()
                return await pending.future
        except TimeoutError:
            return cancel_result
        finally:
            async with self._lock:
                if self._current is pending:
                    self._current = None
                    await self._advance_locked()
                elif pending in self._queue:
                    self._queue.remove(pending)

    async def _advance_locked(self) -> None:
        if self._current is None and self._queue:
            self._current = self._queue.popleft()
            await self._notify(self._current.request)
        elif self._current is None:
            await self._notify(None)

    async def _notify(self, request: DecisionRequest | None) -> None:
        if self._listener is None:
            return
        result = self._listener(request)
        if result is not None:
            await result
