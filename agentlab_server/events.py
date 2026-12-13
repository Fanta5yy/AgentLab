"""每轮一个有界的本地事件流。订阅者的生命周期与执行结果分开。"""

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace

from agentlab_server.decisions import DecisionPrompt


@dataclass(frozen=True, slots=True)
class TurnUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    usage_known: bool = False
    model_calls: int = 0
    tool_steps: int = 0
    verifications: int = 0


@dataclass(frozen=True, slots=True)
class TextDelta:
    item_id: str
    delta: str


@dataclass(frozen=True, slots=True)
class ToolUpdate:
    tool_call_id: str
    name: str
    status: str = ""


@dataclass(frozen=True, slots=True)
class TurnEvent:
    turn_id: str
    session_id: str
    sequence: int
    kind: str
    run_id: str = ""
    payload: TextDelta | ToolUpdate | DecisionPrompt | TurnUsage | None = None


class EventsExpired(RuntimeError):
    """消费者落后过多。应读取当前决策或等待最终结果。"""


class TurnStream:
    def __init__(self, turn_id: str, session_id: str, *, capacity: int = 256):
        self.turn_id = turn_id
        self.session_id = session_id
        self._queue: deque[TurnEvent] = deque()
        self._capacity = capacity
        self._ready = asyncio.Event()
        self._subscribed = self._expired = self._closed = False
        self._sequence = 0

    def publish(self, kind: str, payload=None, *, run_id: str = "", terminal: bool = False) -> None:
        if self._closed or self._expired:
            return
        # 只合并尚未交付且来自同一模型调用的连续文本，保留该条事件的顺序号。
        if self._queue and isinstance(payload, TextDelta):
            last = self._queue[-1]
            previous = last.payload
            if (isinstance(previous, TextDelta) and previous.item_id == payload.item_id
                    and len(previous.delta) + len(payload.delta) <= 4096):
                self._queue[-1] = replace(last, payload=TextDelta(payload.item_id, previous.delta + payload.delta))
                return
        if len(self._queue) >= self._capacity:
            self._expired = True
            self._queue.clear()
        else:
            self._sequence += 1
            self._queue.append(TurnEvent(self.turn_id, self.session_id, self._sequence, kind, run_id, payload))
        self._closed = terminal
        self._ready.set()

    async def events(self) -> AsyncIterator[TurnEvent]:
        if self._subscribed:
            raise RuntimeError("Only one consumer per turn is supported")
        self._subscribed = True
        while True:
            if self._expired:
                raise EventsExpired("Event buffer exceeded. Read pending_decision or wait for the result.")
            if self._queue:
                yield self._queue.popleft()
            elif self._closed:
                return
            else:
                self._ready.clear()
                await self._ready.wait()
