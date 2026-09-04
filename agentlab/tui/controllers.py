"""State-oriented controllers for streaming and prompt submission."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

from agentlab.storage import PromptHistoryEntry, PromptHistoryStore
from agentlab.tui.events import Region, UiEvent, adapt_runtime_event, reduce_event
from agentlab.tui.mentions import MentionExpansion, expand_file_mentions
from agentlab.tui.runtime import AgentLabRuntime
from agentlab.tui.state import AppState, PromptSubmission, QueueItem


RefreshCallback = Callable[[Region], Awaitable[None] | None]
LaunchCallback = Callable[[PromptSubmission], Awaitable[None]]


class PromptHistoryNavigator:
    """Stateful up/down traversal that restores the draft at the lower bound."""

    def __init__(self, store: PromptHistoryStore) -> None:
        self.store = store
        self._entries: list[PromptHistoryEntry] = []
        self._index: int | None = None
        self._original = PromptHistoryEntry("", "prompt", "", "")

    @property
    def active(self) -> bool:
        return self._index is not None

    def reset(self) -> None:
        self._entries = []
        self._index = None

    def previous(self, text: str, *, mode: str) -> PromptHistoryEntry | None:
        if self._index is None:
            self._entries = [entry for entry in reversed(self.store.read()) if entry.mode == mode]
            self._original = PromptHistoryEntry(text, mode, "", "")
            if not self._entries:
                return None
            self._index = 0
        elif self._index < len(self._entries) - 1:
            self._index += 1
        return self._entries[self._index]

    def next(self) -> PromptHistoryEntry | None:
        if self._index is None:
            return None
        if self._index == 0:
            self._index = None
            return self._original
        self._index -= 1
        return self._entries[self._index]


class StreamingController:
    """Batch model and tool deltas before reducing them into AppState."""

    def __init__(self, state: AppState, refresh: RefreshCallback) -> None:
        self.state = state
        self.refresh = refresh
        self._buffers: dict[str, UiEvent] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    async def handle(self, event_type: str, payload: dict[str, Any]) -> None:
        event = adapt_runtime_event(event_type, payload)
        pending_regions = Region.NONE
        if event_type in {"assistant_delta", "thinking_delta"}:
            key = f"{event_type}:{event.run_id}:{event.model_call}"
            self._merge_delta(key, event, "delta")
            self._schedule(key, 0.05)
            return
        if event_type == "tool_call_delta":
            key = self._tool_delta_key(event)
            self._merge_delta(key, event, "arguments_delta")
            self._schedule(key, 0.1)
            return
        if event_type == "tool_progress":
            key = self._tool_progress_key(event)
            self._buffers[key] = event
            self._schedule(key, 0.1)
            return
        if event_type in {"assistant_message", "assistant_progress", "thinking_message"}:
            prefix = "thinking_delta" if event_type == "thinking_message" else "assistant_delta"
            pending_regions |= await self._flush_key(f"{prefix}:{event.run_id}:{event.model_call}", refresh=False)
        if event_type in {"tool_requested", "permission_requested", "tool_started", "tool_finished"}:
            pending_regions |= await self._flush_matching(self._tool_delta_key(event), refresh=False)
            for key in self._tool_progress_keys(event):
                pending_regions |= await self._flush_matching(key, refresh=False)
        regions = pending_regions | reduce_event(self.state, event)
        await self._refresh(regions)

    async def replay(self, events: list[UiEvent]) -> Region:
        regions = Region.NONE
        for event in events:
            regions |= reduce_event(self.state, event)
        await self._refresh(regions)
        return regions

    async def flush_all(self) -> None:
        for key in list(self._buffers):
            await self._flush_key(key)

    async def close(self) -> None:
        await self.flush_all()
        for task in self._tasks.values():
            if not task.done():
                task.cancel()
        self._tasks.clear()

    def _merge_delta(self, key: str, event: UiEvent, field: str) -> None:
        current = self._buffers.get(key)
        if current is None:
            self._buffers[key] = event
            return
        payload = dict(current.payload)
        payload[field] = str(payload.get(field) or "") + str(event.payload.get(field) or "")
        for name in ("name", "tool_call_id", "tool_call_index"):
            if event.payload.get(name) not in {None, ""}:
                payload[name] = event.payload[name]
        self._buffers[key] = replace(current, payload=payload, step_key=event.step_key or current.step_key)

    def _schedule(self, key: str, delay: float) -> None:
        task = self._tasks.get(key)
        if task is None or task.done():
            self._tasks[key] = asyncio.create_task(self._flush_later(key, delay))

    async def _flush_later(self, key: str, delay: float) -> None:
        await asyncio.sleep(delay)
        await self._flush_key(key)

    async def _flush_matching(self, key: str, *, refresh: bool = True) -> Region:
        regions = Region.NONE
        if key in self._buffers:
            regions |= await self._flush_key(key, refresh=refresh)
        return regions

    async def _flush_key(self, key: str, *, refresh: bool = True) -> Region:
        event = self._buffers.pop(key, None)
        current_task = asyncio.current_task()
        task = self._tasks.pop(key, None)
        if task is not None and task is not current_task and not task.done():
            task.cancel()
        if event is None:
            return Region.NONE
        regions = reduce_event(self.state, event)
        if refresh:
            await self._refresh(regions)
        return regions

    async def _refresh(self, regions: Region) -> None:
        if not regions:
            return
        result = self.refresh(regions)
        if result is not None:
            await result

    def _tool_delta_key(self, event: UiEvent) -> str:
        index = event.payload.get("tool_call_index", event.payload.get("tool_index"))
        identity = f"index:{index}" if index is not None else f"id:{event.payload.get('tool_call_id', '')}"
        return f"tool_call_delta:{event.run_id}:{event.model_call}:{identity}"

    def _tool_progress_key(self, event: UiEvent) -> str:
        return self._tool_progress_keys(event)[0]

    def _tool_progress_keys(self, event: UiEvent) -> tuple[str, ...]:
        payload = event.payload
        keys: list[str] = []
        tool_call_id = str(payload.get("tool_call_id") or payload.get("toolCallId") or "")
        if tool_call_id:
            keys.append(f"tool_progress:{event.run_id}:id:{tool_call_id}")
        tool_index = payload.get("tool_index", payload.get("tool_call_index", ""))
        if tool_index != "":
            keys.append(f"tool_progress:{event.run_id}:index:{tool_index}")
        if not keys:
            keys.append(f"tool_progress:{event.run_id}:unbound")
        return tuple(keys)


class SubmissionController:
    """Own FIFO queueing, recall, and steer transfer rules."""

    def __init__(
        self,
        *,
        state: AppState,
        runtime: AgentLabRuntime,
        launch: LaunchCallback,
        prompt_history: PromptHistoryStore | None = None,
    ) -> None:
        self.state = state
        self.runtime = runtime
        self.launch = launch
        self.prompt_history = prompt_history
        self.history = PromptHistoryNavigator(prompt_history) if prompt_history is not None else None

    async def submit(self, text: str) -> str:
        raw = text.strip()
        if not raw:
            return "empty"
        shell = raw.startswith("!")
        display = raw if not shell else raw[1:].lstrip()
        if shell:
            submission = PromptSubmission(display_text=display, model_text=display, shell=True)
        else:
            expanded = expand_file_mentions(self.runtime.cwd, raw)
            metadata = {}
            # A leading @profile is an explicit delegation hint. Keep the
            # original text visible while making the requested tool call
            # unambiguous to the main model.
            first, _, remainder = raw.partition(" ")
            if first.startswith("@") and remainder.strip():
                profile_name = first[1:]
                profile = self.runtime.agent_profiles().get(profile_name)
                if profile is not None:
                    metadata = {
                        "agent_mention": profile_name,
                        "agent_description": profile.description,
                        "agent_prompt": remainder.strip(),
                    }
                    expanded = MentionExpansion(
                        expanded.display_text,
                        f"Use the Agent tool with subagent_type={profile_name} for this request.\n\n{remainder.strip()}",
                        expanded.paths,
                        expanded.warnings,
                    )
            submission = PromptSubmission(display_text=expanded.display_text, model_text=expanded.model_text, message_metadata=metadata)
            if expanded.warnings:
                self.state.footer.notice = "; ".join(expanded.warnings)
        if self.runtime.busy:
            self.state.queue.items.append(QueueItem(submission))
            return "queued"
        await self.launch(submission)
        return "launched"

    async def submit_submission(self, submission: PromptSubmission) -> str:
        """Queue an already-expanded submission (used by slash workflows)."""
        if not submission.display_text.strip():
            return "empty"
        if self.runtime.busy:
            self.state.queue.items.append(QueueItem(submission))
            return "queued"
        await self.launch(submission)
        return "launched"

    async def schedule_next(self) -> bool:
        if self.runtime.busy or not self.state.queue.items:
            return False
        item = self.state.queue.items.pop(0)
        item.status = "running"
        await self.launch(item.submission)
        return True

    def record_history(self, text: str, *, mode: str) -> None:
        if self.prompt_history is not None:
            self.prompt_history.append(text, mode=mode, session_id=self.runtime.session_id)

    def reclaim_editable_queue(self, draft: str = "") -> str:
        """Return all queued model prompts to the editor and keep shell work queued."""

        editable: list[PromptSubmission] = []
        retained: list[QueueItem] = []
        for item in self.state.queue.items:
            if item.submission.shell:
                retained.append(item)
            else:
                editable.append(item.submission)
        if not editable:
            return ""
        self.state.queue.items = retained
        self.reset_history_navigation()
        values = [draft.strip(), *(item.display_text for item in editable)]
        return "\n".join(value for value in values if value)

    def recall_latest(self) -> str:
        if not self.state.queue.items:
            return ""
        return self.state.queue.items.pop().submission.display_text

    def previous_history(self, text: str, *, mode: str) -> PromptHistoryEntry | None:
        return self.history.previous(text, mode=mode) if self.history is not None else None

    def next_history(self) -> PromptHistoryEntry | None:
        return self.history.next() if self.history is not None else None

    def reset_history_navigation(self) -> None:
        if self.history is not None:
            self.history.reset()

    @property
    def history_navigation_active(self) -> bool:
        return bool(self.history and self.history.active)

    def steer(self, draft: str = "") -> int:
        candidates: list[PromptSubmission] = []
        retained: list[QueueItem] = []
        for item in self.state.queue.items:
            if item.submission.shell:
                retained.append(item)
            else:
                candidates.append(item.submission)
        draft_text = draft.strip()
        if draft_text and not draft_text.startswith("!"):
            expanded = expand_file_mentions(self.runtime.cwd, draft_text)
            candidates.append(PromptSubmission(expanded.display_text, expanded.model_text))
        sent = 0
        for submission in candidates:
            if self.runtime.request_steer(submission.display_text, submission.model_text):
                sent += 1
            else:
                retained.append(QueueItem(submission))
        self.state.queue.items = retained
        return sent
