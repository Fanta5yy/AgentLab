"""Own running workers and notify the parent when a background job ends."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from agentlab.core.models import AgentIsolation, AgentRunRecord, AgentWorkerMode, AgentWorkerStatus
from agentlab.session.session import SessionRuntime
from agentlab.storage import now_iso
from agentlab.subagents.handoff import AgentResult, SubagentResult

if TYPE_CHECKING:
    from agentlab.subagents.runner import SubagentRunner

RunnerFactory = Callable[[AgentRunRecord], "SubagentRunner | None"]


def _permission_snapshot(runner: "SubagentRunner") -> dict[str, Any]:
    context = getattr(runner.run_config, "permission_context", None)
    snapshot = {
        "mode": runner.permission_mode.value,
        "tools": sorted(runner.allowed_tools),
        "disallowed_tools": sorted(runner.profile.disallowed_tools),
        "isolation": runner.profile.isolation.value,
    }
    if context is not None:
        for name in ("caller_kind", "caller_id", "background"):
            if hasattr(context, name):
                snapshot[name] = getattr(context, name)
    return snapshot


def _effective_effort(run_config: Any, profile: Any | None = None) -> str:
    selection = getattr(run_config, "model_selection", None)
    return str(
        getattr(selection, "effort", "") or getattr(run_config, "effort", "") or getattr(profile, "effort", "") or ""
    )


class AgentWorkerSupervisor:
    """Session-local background subagent task manager."""

    def __init__(self, session: SessionRuntime | None, runner_factory: RunnerFactory | None = None) -> None:
        self.session = session
        self._runner_factory = runner_factory
        self._tasks: dict[str, asyncio.Task[AgentResult]] = {}
        self._runners: dict[str, SubagentRunner] = {}
        # shutdown uses cancellation too; retain its requested lifecycle state
        # instead of collapsing a resumable pause into a generic cancellation.
        self._cancellation_status: dict[str, tuple[AgentWorkerStatus, str]] = {}

    def configure_runner_factory(self, factory: RunnerFactory) -> None:
        self._runner_factory = factory

    def record(self, agent_id: str) -> AgentRunRecord | None:
        """Return a durable worker record for lifecycle-aware callers."""

        return self.session.get_agent(agent_id) if self.session is not None else None

    def active_ids(self) -> list[str]:
        return [sub_run_id for sub_run_id, task in self._tasks.items() if not task.done()]

    async def join(self, agent_id: str, *, timeout_seconds: int = 0) -> AgentResult | None:
        task = self._tasks.get(agent_id)
        if task is None:
            return None
        try:
            if timeout_seconds > 0:
                return await asyncio.wait_for(asyncio.shield(task), timeout=timeout_seconds)
            return await asyncio.shield(task)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"Timed out waiting for agent {agent_id}") from exc

    def start(
        self,
        runner: "SubagentRunner",
        *,
        task: str,
        focus: str = "",
        parent_run_id: str = "",
        previous_sub_run_id: str = "",
        depth: int | None = None,
    ) -> AgentRunRecord:
        if self.session is None:
            raise ValueError("background subagents require an active session")
        configured_depth = runner.depth if depth is None else max(0, depth)
        effective_parent_run_id = parent_run_id or runner.parent_run_id
        configured_max_depth = getattr(runner.run_config, "max_subagent_depth", 3)
        max_depth = 3 if configured_max_depth is None else int(configured_max_depth)
        if configured_depth > max_depth:
            raise ValueError(f"Subagent nesting depth {configured_depth} exceeds max_subagent_depth={max_depth}")
        configured_max_agents = getattr(runner.run_config, "max_subagents", 20)
        max_agents = 20 if configured_max_agents is None else int(configured_max_agents)
        active_count = sum(
            1
            for item in self.session.latest_agents()
            if item.status
            in {
                AgentWorkerStatus.QUEUED,
                AgentWorkerStatus.RUNNING,
                AgentWorkerStatus.WAITING_PERMISSION,
                AgentWorkerStatus.IDLE,
            }
        )
        if active_count >= max_agents:
            raise ValueError(f"Subagent concurrency limit reached: max_subagents={max_agents}")
        existing = self.session.get_agent(runner.sub_run_id)
        generation = (existing.run_generation + 1) if existing is not None else 1
        record = AgentRunRecord(
            agent_id=runner.sub_run_id,
            agent_name=runner.profile.name,
            task=task,
            description=focus,
            task_id=runner.task_id,
            session_id=self.session.session_id,
            model=runner.model,
            requested_model=runner.requested_model,
            effective_model=runner.model,
            effort=_effective_effort(runner.run_config, runner.profile),
            parent_run_id=effective_parent_run_id,
            parent_tool_call_id=runner.parent_tool_call_id,
            parent_agent_id=runner.parent_agent_id or runner.previous_sub_run_id,
            depth=configured_depth,
            run_generation=generation,
            context_mode=runner.context_mode,
            profile_snapshot=runner.profile.to_dict(),
            permission_snapshot=_permission_snapshot(runner),
            baseline_checkpoint=getattr(self.session, "active_checkpoint_id", "") or "",
            worktree_id=getattr(runner.sandbox, "sandbox_id", "")
            if runner.profile.isolation == AgentIsolation.WORKTREE
            else "",
            worktree_path=str(getattr(runner.sandbox, "path", "") or "")
            if runner.profile.isolation == AgentIsolation.WORKTREE
            else "",
            worktree_baseline=dict(getattr(runner.sandbox, "_baseline_versions", {}) or {})
            if runner.profile.isolation == AgentIsolation.WORKTREE
            else {},
            status=AgentWorkerStatus.RUNNING,
            mode=AgentWorkerMode.BACKGROUND,
            permission_mode=runner.permission_mode.value,
            isolation=runner.profile.isolation,
            transcript_ref=runner._subagent_transcript_ref(),
            result_ref="",
            task_output_ref="",
            last_event="started",
            started_at=now_iso(),
            updated_at=now_iso(),
        )
        self.session.upsert_agent_record(record)
        # Nested Agent calls must remain on this supervisor so they are
        # joinable, stoppable, and counted against one session-wide quota.
        runner.supervisor = self
        self.session.append(
            "run_resumed" if existing is not None else "run_started",
            {"agent_id": runner.sub_run_id, "run_generation": generation, "depth": configured_depth},
            force_fsync=True,
        )
        background_task = asyncio.create_task(
            self._run_background(runner, task=task, focus=focus), name=f"agentlab-agent-{runner.sub_run_id}"
        )
        self._tasks[runner.sub_run_id] = background_task
        self._runners[runner.sub_run_id] = runner
        return record

    async def resume(self, agent_id: str, *, message: str = "") -> bool:
        """Resume a retained child transcript without replaying its task prompt."""

        task = self._tasks.get(agent_id)
        runner = self._runners.get(agent_id)
        # Completed workers in the normal runtime close their child writer so
        # the parent session can be reopened in the same process. Rehydrate a
        # fresh runner from the durable snapshot before appending guidance.
        if runner is not None:
            writer = getattr(getattr(runner, "session", None), "writer", None)
            if bool(getattr(writer, "_closed", False)):
                runner = None
                self._runners.pop(agent_id, None)
        if runner is None and self.session is not None and self._runner_factory is not None:
            record = self.session.get_agent(agent_id)
            if record is not None:
                runner = self._runner_factory(record)
                if runner is not None:
                    self._runners[agent_id] = runner
        if runner is None:
            return False
        if self.session is not None:
            record = self.session.get_agent(agent_id)
            if record is None or record.status in {AgentWorkerStatus.CANCELLED, AgentWorkerStatus.DISMISSED}:
                return False
            runner.delegated_task = runner.delegated_task or record.task
            runner.focus = runner.focus or record.description
        runner.supervisor = self
        if message.strip() and not await runner.enqueue_user_message(message):
            return False
        if task is not None and not task.done():
            return True
        # A terminal worker starts a fresh model turn immediately. The
        # queued message is already in the child transcript; leaving the
        # counter set would trigger an extra provider turn after the response.
        runner._queued_user_messages = 0
        self._tasks[agent_id] = asyncio.create_task(
            self._run_background(runner, task=runner.delegated_task, focus=runner.focus, resume=True),
            name=f"agentlab-agent-resume-{agent_id}",
        )
        return True

    async def send_message(self, agent_id: str, message: str) -> bool:
        """Queue direction and resume a retained worker at a safe boundary."""

        if not message.strip():
            return False
        return await self.resume(agent_id, message=message)

    async def stop(self, sub_run_id: str) -> bool:
        task = self._tasks.get(sub_run_id)
        if task is None or task.done():
            return False
        self._cancellation_status[sub_run_id] = (AgentWorkerStatus.CANCELLED, "cancelled")
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        # asyncio delivers a cancellation raised before the task's first step
        # without executing the coroutine body at all, so _run_background's
        # CancelledError handler (which normally persists the record) may never
        # run. Reconcile here — stop_all() does the same sweep below.
        if self.session is not None:
            record = self.session.get_agent(sub_run_id)
            if record is not None and record.status.value in {
                AgentWorkerStatus.QUEUED.value,
                AgentWorkerStatus.RUNNING.value,
                AgentWorkerStatus.WAITING_PERMISSION.value,
                AgentWorkerStatus.IDLE.value,
            }:
                self.session.update_agent_record(
                    sub_run_id, status=AgentWorkerStatus.CANCELLED.value, last_event="cancelled", waiting_for=""
                )
        return True

    async def stop_all(
        self, *, status: AgentWorkerStatus = AgentWorkerStatus.CANCELLED, reason: str = "cancelled"
    ) -> None:
        running = [(agent_id, task) for agent_id, task in self._tasks.items() if not task.done()]
        for agent_id, _ in running:
            self._cancellation_status[agent_id] = (status, reason)
        for _, task in running:
            task.cancel()
        if running:
            await asyncio.gather(*(task for _, task in running), return_exceptions=True)
        if self.session is not None:
            for record in self.session.latest_agents():
                if record.status in {
                    AgentWorkerStatus.QUEUED,
                    AgentWorkerStatus.RUNNING,
                    AgentWorkerStatus.WAITING_PERMISSION,
                    AgentWorkerStatus.IDLE,
                }:
                    self.session.update_agent_record(
                        record.agent_id, status=status.value, last_event=reason, waiting_for=""
                    )

    async def pause_all(self) -> None:
        await self.stop_all(
            status=AgentWorkerStatus.PAUSED,
            reason="paused because AgentLab exited before this background subagent finished",
        )

    async def _run_background(
        self, runner: "SubagentRunner", *, task: str, focus: str, resume: bool = False
    ) -> SubagentResult:
        try:
            result = await (runner.resume() if resume else runner.run(task=task, focus=focus))
            await runner.emit_progress(
                {
                    "event": {"error": "agent_failed", "blocked": "agent_blocked", "paused": "agent_paused"}.get(
                        result.status, "agent_finished"
                    ),
                    **result.to_metadata(),
                    "background": True,
                }
            )
            if self.session is not None and runner.fork:
                self.session.append(
                    "fork_event",
                    {"event": "completed", "agent_id": runner.sub_run_id, "status": result.status},
                    force_fsync=True,
                )
        except asyncio.CancelledError:
            status, reason = self._cancellation_status.pop(
                runner.sub_run_id,
                (AgentWorkerStatus.CANCELLED, "cancelled"),
            )
            if self.session is not None:
                self.session.update_agent_record(
                    runner.sub_run_id, status=status.value, last_event=reason, waiting_for=""
                )
            await runner.emit_progress(
                {
                    "event": "agent_paused" if status == AgentWorkerStatus.PAUSED else "agent_failed",
                    "agent": runner.profile.name,
                    "agent_name": runner.profile.name,
                    "sub_run_id": runner.sub_run_id,
                    "agent_id": runner.sub_run_id,
                    "status": status.value,
                    "background": True,
                    "summary": "Background subagent was paused and can be resumed."
                    if status == AgentWorkerStatus.PAUSED
                    else "Background subagent was cancelled.",
                    "termination_reason": reason,
                }
            )
            if self.session is not None and runner.fork:
                self.session.append(
                    "fork_event",
                    {"event": "stopped", "agent_id": runner.sub_run_id, "status": status.value, "reason": reason},
                    force_fsync=True,
                )
            raise
        except Exception as exc:
            if self.session is not None:
                self.session.update_agent_record(
                    runner.sub_run_id,
                    status=AgentWorkerStatus.FAILED.value,
                    last_event=str(exc) or exc.__class__.__name__,
                    waiting_for="",
                )
            await runner.emit_progress(
                {
                    "event": "agent_failed",
                    "agent": runner.profile.name,
                    "agent_name": runner.profile.name,
                    "sub_run_id": runner.sub_run_id,
                    "agent_id": runner.sub_run_id,
                    "status": "error",
                    "background": True,
                    "summary": str(exc) or exc.__class__.__name__,
                }
            )
            raise
        finally:
            # Keep completed runners addressable for transcript inspection and
            # follow-up messages; only their asyncio work has ended. The normal
            # runtime closes the child writer here and resume() rehydrates it
            # from the durable profile/transcript snapshot. Test/embed
            # supervisors without a factory retain the writer for compatibility.
            self._runners[runner.sub_run_id] = runner
            if self._runner_factory is not None:
                runner.close_transcript()
        return result


SubagentSupervisor = AgentWorkerSupervisor
