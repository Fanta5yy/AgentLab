"""一个本地工作区、一条持久私聊。串行化接收和发布，不在锁内等待模型或工具。"""

import asyncio
from contextlib import AsyncExitStack
from uuid import uuid4

from agentlab_server.config import ServerConfig
from agentlab_server.database import Database
from agentlab_server.decisions import DecisionResponse
from agentlab_server.event_hub import EventHub
from agentlab_server.execution import (
    ExecutionConfig, ExecutionHost, ExecutionSession, ProviderUnavailable, RecoveryRequired, platform_path,
)
from agentlab_server.turns import TurnBusyError, TurnRequest, TurnResult, TurnStatus, TurnUsage

from . import repository as repo
from .coordinator import Coordinator
from .models import BOT, ChatError, Message, Respond, Send
from .projection import Projection, fingerprint, quoted_input


def unavailable():
    return ChatError(503, "execution_unavailable", "执行服务不可用，请检查服务状态后重试。")


def expired():
    return ChatError(409, "decision_expired", "这项请求已结束或不属于当前执行。")


class ChatService:
    def __init__(self, host: ExecutionHost, config: ServerConfig, server_id: str, provider=None):
        self.config = ExecutionConfig(config.workspace, config.decision_timeout)
        self.host, self.provider = host, provider
        self.hub = EventHub(server_id)
        self.view = Projection(self.config.workspace)
        self.stack = AsyncExitStack()
        self.session: ExecutionSession | None = None
        self.closing = False
        self.requests: set[asyncio.Task] = set()

    async def __aenter__(self):
        try:
            path = platform_path(self.config.workspace)
            self.db = await self.stack.enter_async_context(Database(path))
            thread = await self.db.run(repo.initialize, path.parent.name)
            self.thread_id, self.sid = thread["id"], thread["session_id"]
            self.flow = Coordinator(self.db, self.hub, self.thread_id, self.view)
            if row := await self.db.run(repo.active, self.thread_id):
                if not self.sid or self.sid != row["session_id"]:
                    raise RecoveryRequired()
                session = await self._session()
                await self.flow.finish(row["id"], session.recover_turn_result(row["id"]))
            return self
        except BaseException:
            await self.stack.aclose()
            raise

    async def __aexit__(self, *_):
        self.closing = True
        try:
            await asyncio.gather(*self.requests, return_exceptions=True)
            if self.flow.active:
                await self.flow.active.handle.cancel()
            if self.flow.task:
                await self.flow.task
        finally:
            await self.stack.aclose()

    async def submit(self, operation, *args):
        if self.closing:
            raise unavailable()
        task = asyncio.create_task(operation(*args))
        self.requests.add(task)
        task.add_done_callback(self.requests.discard)
        return await asyncio.shield(task)

    async def _session(self):
        if not self.session:
            try:
                self.session = await self.stack.enter_async_context(self.host.open_session(
                    self.config, resume_session=self.sid, provider=self.provider,
                ))
            except TurnBusyError:
                raise ChatError(409, "session_locked", "会话正被另一个进程使用。") from None
            except Exception:
                if self.sid:
                    raise ChatError(409, "session_recovery_required", "托管会话无法恢复，请检查本地记录。") from None
                raise unavailable() from None
        return self.session

    def check(self, thread_id: str, bot_id: str = BOT["id"]):
        if bot_id != BOT["id"]:
            raise ChatError(404, "bot_not_found", "找不到智能体。")
        if thread_id != self.thread_id:
            raise ChatError(404, "thread_not_found", "找不到私聊。")
        if self.flow.unavailable:
            raise unavailable()

    async def snapshot(self, limit):
        async with self.flow.lock:
            self.check(self.thread_id)
            page = await self.db.run(repo.page, self.thread_id, None, limit)
            active = self.flow.active
            bot = dict(BOT, threadId=self.thread_id, description="本地工作区", **page,
                       busy=bool(active), activeTurn=active.wire() if active else None)
            return dict(serverId=self.hub.server_id, cursor=self.hub.cursor, bots=[bot], groups=[])

    async def history(self, thread_id, before, limit):
        self.check(thread_id)
        async with self.flow.lock:
            return await self.db.run(repo.page, thread_id, before, limit)

    def _receipt(self, msg):
        return dict(ok=True, threadId=self.thread_id, turnId=msg.turn_id, message=msg.wire())

    async def send(self, bot_id: str, body: Send):
        async with self.flow.lock:
            self.check(body.thread_id, bot_id)
            send_id = str(body.send_id)
            digest = fingerprint(body)
            previous = await self.db.run(repo.receipt, self.thread_id, send_id)
            if previous:
                if previous[1] != digest:
                    raise ChatError(409, "send_id_conflict", "同一发送标识不能用于不同的消息。")
                return self._receipt(previous[0])
            if self.flow.active:
                raise ChatError(409, "thread_busy", "请等待当前回复结束或先停止执行。")
            excerpt = None
            if body.reply_to_id is not None:
                excerpt = await self.db.run(repo.quote, self.thread_id, body.reply_to_id)
                if excerpt is None:
                    raise ChatError(422, "invalid_reply", "只能引用当前私聊已保存的文本消息。")
            session = await self._session()
            try:
                session.prepare()
            except ProviderUnavailable:
                raise ChatError(503, "provider_not_configured", "请在终端通过 /providers 配置模型连接并重启服务。") from None
            except RecoveryRequired:
                raise ChatError(409, "session_recovery_required", "工作区有未解决的文件事务。") from None
            except Exception:
                raise unavailable() from None
            msg = Message(id=uuid4().hex, turn_id="turn-" + uuid4().hex, at=repo.now(), role="user",
                          text=self.view.clean(body.text), send_id=send_id, reply_to_id=body.reply_to_id,
                          reply_excerpt=excerpt)
            request = TurnRequest(body.text, quoted_input(body.text, excerpt), msg.id)
            saved = await self.db.run(repo.accept, self.thread_id, session.session_id, msg, digest)
            self.sid = session.session_id
            self.flow.message("message", saved)
            try:
                handle = await session.start_turn(request, turn_id=msg.turn_id)
            except Exception:
                await self.flow.finish(msg.turn_id, TurnResult(
                    msg.turn_id, self.sid, TurnStatus.FAILED, "error", "", (), TurnUsage(),
                ))
            else:
                self.flow.start(handle)
            return self._receipt(saved)

    async def interrupt(self, bot_id, body):
        async with self.flow.lock:
            self.check(body.thread_id, bot_id)
            active = self.flow.active
            if not active or active.handle.id != body.turn_id:
                return {"ok": True, "stopped": False}
            if active.status != "cancelling":
                await self.flow.transition(active, "cancelling")
            task = self.flow.task
        await active.handle.cancel()
        await asyncio.shield(task)
        return {"ok": True, "stopped": True}

    def details(self, thread_id, request_id):
        self.check(thread_id)
        a = self.flow.active
        if not a or a.status != "waiting_decision" or not a.pending or a.pending.request_id != request_id:
            raise expired()
        prompt = a.handle.pending_decision
        if not prompt or prompt.id != request_id:
            raise expired()
        return dict(turnId=a.handle.id, **self.view.details(prompt))

    async def respond(self, thread_id, body: Respond):
        async with self.flow.lock:
            detail = self.details(thread_id, body.request_id)
            if body.turn_id != detail["turnId"]:
                raise expired()
            if not detail["reviewable"] and body.action != "deny":
                raise ChatError(422, "review_unavailable", "操作无法完整展示，只能拒绝。")
            reply = DecisionResponse(action=body.action, answers=body.answers)
            if not await self.flow.active.handle.respond(body.request_id, reply):
                raise ChatError(422, "invalid_answer", "答复与请求不匹配。")
            self.flow.active.response = {"approve": "approved", "answer": "answered", "deny": "denied"}[body.action]
            return {"ok": True}
