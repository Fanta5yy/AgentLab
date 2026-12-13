"""单次执行的归属、等待和取消。所有状态更改都在宿主事件循环内完成。"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any
from uuid import uuid4

from agentlab_server.decisions import DecisionPrompt, DecisionResponse
from agentlab_server.events import TurnEvent, TurnStream, TurnUsage


class TurnBusyError(RuntimeError):
    pass


class TurnStatus(StrEnum):
    STARTING = "starting"
    RUNNING = "running"
    WAITING_DECISION = "waiting_decision"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    PAUSED = "paused"
    NEEDS_INPUT = "needs_input"
    BLOCKED = "blocked"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class TurnRequest:
    text: str
    model_text: str | None = None
    source_message_id: str | None = None
    compact_focus: str | None = None
    tool_allowlist: tuple = ()

    def __post_init__(self):
        if not self.text.strip() or (self.model_text is not None and not self.model_text.strip()):
            raise ValueError("A turn requires non-empty text")


@dataclass(frozen=True, slots=True)
class TurnResult:
    turn_id: str
    session_id: str
    status: TurnStatus
    stop_reason: str
    final_text: str
    run_ids: tuple[str, ...]
    usage: TurnUsage
    error: str | None = None


class TurnHandle:
    def __init__(self, session_id: str, *, turn_id: str | None = None):
        self.id = turn_id or f"turn-{uuid4().hex}"
        self.session_id = session_id
        self._status = TurnStatus.STARTING
        self._stream = TurnStream(self.id, session_id)
        self._result: asyncio.Future[TurnResult] = asyncio.get_running_loop().create_future()
        self._pending: DecisionPrompt | None = None
        self._respond: Callable[[str, DecisionResponse], Awaitable[bool]] | None = None
        self._interrupt: Callable[[], None] | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def status(self) -> TurnStatus:
        return self._status

    @property
    def pending_decision(self) -> DecisionPrompt | None:
        return self._pending

    @property
    def done(self) -> bool:
        return self._result.done()

    def events(self) -> AsyncIterator[TurnEvent]:
        return self._stream.events()

    async def wait(self) -> TurnResult:
        return await asyncio.shield(self._result)

    async def cancel(self) -> None:
        if not self.done and self.status != TurnStatus.CANCELLING:
            started = self.status != TurnStatus.STARTING
            self._status = TurnStatus.CANCELLING
            # 未进入协程时直接取消 Task 会跳过所有 finally 和结果发布。
            if started and self._interrupt is not None and self._task is not None:
                self._interrupt()
                self._task.cancel()
        await self.wait()

    async def respond(self, request_id: str, response: DecisionResponse) -> bool:
        if (self.status != TurnStatus.WAITING_DECISION or self._pending is None
                or self._pending.id != request_id or self._respond is None):
            return False
        return await self._respond(request_id, response)

    def _start(
        self,
        run: Coroutine[Any, Any, None],
        interrupt: Callable[[], None],
        respond: Callable[[str, DecisionResponse], Awaitable[bool]],
    ) -> None:
        self._respond = respond
        self._interrupt = interrupt
        self._task = asyncio.create_task(run, name=self.id)

    def _begin(self) -> None:
        if self.status == TurnStatus.CANCELLING:
            raise asyncio.CancelledError
        self._status = TurnStatus.RUNNING
        self._stream.publish("turn.started")

    def _decision_changed(self, prompt: DecisionPrompt | None, outcome: str = "") -> None:
        if self.done:
            return
        if self._pending is not None:
            reason = "cancelled" if self.status == TurnStatus.CANCELLING else "timed_out"
            self._stream.publish("decision.resolved", replace(self._pending, outcome=outcome or reason))
        self._pending = prompt
        if self.status != TurnStatus.CANCELLING:
            self._status = TurnStatus.WAITING_DECISION if prompt else TurnStatus.RUNNING
            if prompt:
                self._stream.publish("decision.requested", prompt)

    def _finish(self, result: TurnResult) -> None:
        if self.done:
            return
        self._status = result.status
        self._pending = self._interrupt = self._respond = self._task = None
        self._stream.publish("usage.updated", result.usage)
        self._stream.publish(f"turn.{result.status.value}", terminal=True)
        self._result.set_result(result)
