"""单会话的可编辑输入队列和子代理完成通知。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from agentlab.core.models import AgentRunResult
    from agentlab.runtime.engine import AgentLabRuntime


@dataclass(slots=True)
class PromptSubmission:
    display_text: str
    model_text: str
    shell: bool = False
    message_metadata: dict[str, Any] = field(default_factory=dict)
    tool_allowlist: tuple[Any, ...] = ()
    submission_id: str = field(default_factory=lambda: f"prompt-{uuid4().hex[:12]}")


@dataclass(slots=True)
class QueueItem:
    submission: PromptSubmission
    created_at: float = field(default_factory=monotonic)
    status: str = "queued"


@dataclass(slots=True)
class QueueState:
    items: list[QueueItem] = field(default_factory=list)


class TurnDispatcher:
    """在当前事件循环串行接收请求。界面可编辑尚未取出的用户输入。"""

    def __init__(self, runtime: AgentLabRuntime):
        self.runtime = runtime
        self.queue = QueueState()
        self.pending: dict[str, dict[str, Any]] = {}
        self.task: asyncio.Task[None] | None = None
        self._timer: asyncio.TimerHandle | None = None
        self.on_result: Callable[[AgentRunResult], Awaitable[None]] | None = None

    def notify(self, payload: dict[str, Any]) -> None:
        agent_id = str(payload.get("agent_id") or payload.get("sub_run_id") or "")
        if not agent_id:
            return
        self.pending[agent_id] = dict(payload)
        if self._timer is not None:
            self._timer.cancel()
        self._timer = asyncio.get_running_loop().call_later(0.5, self._ready)

    def _ready(self) -> None:
        self._timer = None
        self.kick()

    def kick(self) -> None:
        if self.task is not None or self.runtime.busy or self.runtime.closed:
            return
        if self.queue.items:
            submission = self.queue.items.pop(0).submission
            self.task = asyncio.create_task(self._run(submission))
        elif self.pending and self._timer is None:
            self.task = asyncio.create_task(self._run(None))
        else:
            return
        self.task.add_done_callback(self._done)

    def _done(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and (error := task.exception()) is not None:
            task.get_loop().call_exception_handler({"message": "AgentLab event sink failed", "exception": error})
        if task is self.task:
            self.task = None
            self.kick()

    async def _run(self, submission: PromptSubmission | None) -> None:
        try:
            async with self.runtime.turn():
                if submission is None:
                    if self.queue.items or self._timer is not None:
                        return
                    notification = self._background_notification_payload()
                    self.pending.clear()
                    await self.runtime._run_turn(background_notification=notification)
                elif submission.shell:
                    await self.runtime._run_shell(submission.model_text)
                else:
                    result = await self.runtime._run_turn(submission)
                    if self.on_result is not None:
                        await self.on_result(result)
        except Exception as exc:
            await self.runtime.emit("dispatch_failed", {"background": submission is None, "error": str(exc)})
        finally:
            await self.runtime.emit("dispatch_finished", {})

    def clear_notifications(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self.pending.clear()

    def reset(self) -> None:
        self.clear_notifications()
        self.queue.items.clear()

    def _background_notification_payload(self) -> dict[str, Any]:
        workers: list[dict[str, Any]] = []
        for payload in self.pending.values():
            result = payload.get("result")
            workers.append(
                {
                    "agent_id": str(payload.get("agent_id") or payload.get("sub_run_id") or ""),
                    "agent_name": str(payload.get("agent_name") or payload.get("agent") or "agent"),
                    "status": str(payload.get("status") or "completed"),
                    "headline": str(
                        (result or {}).get("headline") if isinstance(result, dict) else payload.get("summary") or ""
                    ),
                    "result": result if isinstance(result, dict) else {},
                    "result_ref": str(payload.get("result_ref") or ""),
                    "transcript_ref": str(payload.get("transcript_ref") or ""),
                    "termination_reason": str(payload.get("termination_reason") or ""),
                }
            )
        active = [
            {
                "agent_id": record.agent_id,
                "agent_name": record.agent_name,
                "status": record.status.value,
                "task": record.task,
            }
            for record in self.runtime.store.latest_agents()
            if record.status.value in {"queued", "running", "waiting_permission", "idle"}
        ]
        return {
            "source": "background_agent_notification",
            "workers": workers,
            "active_workers": active,
            "instruction": (
                "These background subagents have just reached a terminal state. Use their compact handoffs directly. "
                "If active_workers is non-empty, do not claim the overall task is complete or wait by polling; continue "
                "independent work or give a concise progress update. If no workers remain, synthesize only when the completed "
                "handoffs are sufficient for the user's request."
            ),
        }
