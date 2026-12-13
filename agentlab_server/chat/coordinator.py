"""单轮的唯一事件消费者。浏览器的建立、离开和重连都不拥有执行句柄。"""

import asyncio
import logging
from dataclasses import asdict, dataclass, field
from uuid import uuid4

from agentlab_server.database import Database
from agentlab_server.decisions import DecisionPrompt
from agentlab_server.event_hub import EventHub
from agentlab_server.events import EventsExpired, TextDelta, ToolUpdate, TurnEvent
from agentlab_server.turns import TurnHandle, TurnResult

from . import repository as repo
from .models import BOT, Message
from .projection import Projection

log = logging.getLogger(__name__)


@dataclass
class Active:
    handle: TurnHandle
    status: str = "starting"
    source: str = ""
    item: str | None = None
    tail: str = ""
    response: str = ""
    partial: str = ""
    pending: Message | None = None
    tools: dict[str, str] = field(default_factory=dict)

    def wire(self):
        return dict(turnId=self.handle.id, status=self.status, itemId=self.item, partialText=self.partial,
                    pendingDecision=self.pending.wire() if self.pending else None)


class Coordinator:
    def __init__(self, db: Database, hub: EventHub, thread_id: str, view: Projection):
        self.db, self.hub, self.thread_id, self.view = db, hub, thread_id, view
        self.lock = asyncio.Lock()
        self.active: Active | None = None
        self.task: asyncio.Task | None = None
        self.unavailable = False

    def message(self, kind: str, msg: Message):
        self.hub.publish(kind, threadId=self.thread_id, message=msg.wire())

    def runtime(self, turn_id, event_type, **fields):
        self.hub.publish("runtime", event=dict(type=event_type, threadId=self.thread_id,
                                               botId=BOT["id"], turnId=turn_id, **fields))

    def turn(self, turn_id, status):
        self.hub.publish("turn", threadId=self.thread_id, turnId=turn_id, status=status,
                         activeTurn=self.active.wire() if self.active else None)

    async def transition(self, active: Active, status: str):
        await self.db.run(repo.state, active.handle.id, status)
        active.status = status
        self.turn(active.handle.id, status)

    def start(self, handle: TurnHandle):
        self.active = Active(handle)
        self.runtime(handle.id, "turn.started")
        self.turn(handle.id, "starting")
        self.task = asyncio.create_task(self._drain(self.active), name="project-" + handle.id)

    def discard(self, a: Active):
        if a.item:
            self.runtime(a.handle.id, "item.discarded", itemId=a.item)
            a.tail = a.partial = a.source = ""
            a.item = None

    def _delta(self, a: Active, data: TextDelta):
        if a.source != data.item_id:
            self.discard(a)
            a.source, a.item = data.item_id, uuid4().hex
        if len(a.tail) >= 4096 or len(a.partial) >= 128_000:
            return
        safe, a.tail = self.view.streaming(a.tail + data.delta)
        if safe:
            self.runtime(a.handle.id, "content.delta", streamKind="assistant_text", itemId=a.item, delta=safe)
            a.partial += safe

    async def _decision(self, a: Active, prompt: DecisionPrompt, outcome: str = ""):
        if a.status != "cancelling":
            a.status = "running" if outcome else "waiting_decision"
        label = {"question": "需要你的回答", "plan_review": "审核计划", "sandbox_review": "审核工作区变更"}
        msg = Message(id=uuid4().hex, at=repo.now(), turn_id=a.handle.id, kind="approval",
                      item_id=prompt.id, request_id=prompt.id, status=outcome or "pending",
                      text=label.get(prompt.kind, "授权操作 · " + self.view.clean(prompt.tool)[:80]))
        kind, saved = await self.db.run(repo.card, self.thread_id, msg, a.status)
        a.pending = None if outcome else saved
        a.response = ""
        self.message(kind, saved)
        self.turn(a.handle.id, a.status)

    async def _event(self, a: Active, event: TurnEvent):
        data = event.payload
        if event.kind == "turn.started" and a.status == "starting":
            await self.transition(a, "running")
        elif isinstance(data, TextDelta) and a.status != "cancelling":
            self._delta(a, data)
        elif event.kind == "content.discarded":
            self.discard(a)
        elif isinstance(data, DecisionPrompt):
            await self._decision(a, data, data.outcome)
        elif isinstance(data, ToolUpdate):
            item = a.tools.setdefault(data.tool_call_id, uuid4().hex)
            status = {"tool.requested": "requested", "tool.started": "running"}.get(event.kind, data.status)
            msg = Message(id=uuid4().hex, at=repo.now(), turn_id=a.handle.id, kind="activity",
                          text=self.view.clean(data.name)[:80], item_id=item, status=status)
            self.message(*await self.db.run(repo.card, self.thread_id, msg, a.status))
            if event.kind == "tool.finished":
                a.tools.pop(data.tool_call_id, None)

    async def _degraded(self, a: Active):
        # 活动流溢出仍能答复决策。只轮询当前句柄，绝不补跑或回放原始 transcript。
        async with self.lock:
            self.discard(a)
        while True:
            async with self.lock:
                pending = a.handle.pending_decision
                if a.pending and (not pending or pending.id != a.pending.request_id):
                    default = "cancelled" if a.handle.status in {"cancelling", "cancelled"} else "timed_out"
                    await self._decision(a, DecisionPrompt(a.pending.request_id, ""), a.response or default)
                if a.handle.done:
                    return
                if pending and not a.pending:
                    await self._decision(a, pending)
            await asyncio.sleep(0.1)

    async def _drain(self, a: Active):
        try:
            try:
                async for event in a.handle.events():
                    async with self.lock:
                        await self._event(a, event)
            except EventsExpired:
                await self._degraded(a)
        except Exception as exc:
            log.error("Chat projection failed (%s)", type(exc).__name__)
            await a.handle.cancel()
        result = await a.handle.wait()
        async with self.lock:
            await self.finish(a.handle.id, result)

    async def finish(self, turn_id: str, result: TurnResult | None):
        item = self.active.item if self.active else None
        msg = self.view.final(turn_id, result, item or uuid4().hex)
        try:
            patches, saved = await self.db.run(
                repo.finish, self.thread_id, msg, msg.status,
                result.stop_reason if result else "interrupted", asdict(result.usage) if result else {},
            )
        except Exception:
            # 保留未闭合行供下次启动对账。禁止在索引失真时接受新执行。
            self.unavailable = True
            self.active = None
            self.hub.publish("unavailable", threadId=self.thread_id)
            log.error("Chat commit failed, restart required")
            return
        for patch in patches:
            self.message("message.patch", patch)
        if saved.kind == "text":
            self.runtime(turn_id, "item.completed", itemType="assistant_text", itemId=saved.item_id, text=saved.text)
        self.message("message", saved)
        self.runtime(turn_id, "turn.completed")
        self.active = None
        self.turn(turn_id, saved.status)
