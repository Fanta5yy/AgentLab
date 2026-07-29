from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agentlab.tui.controllers import StreamingController, SubmissionController
from agentlab.tui.decisions import DecisionBroker, DecisionKind
from agentlab.tui.events import Region, entry_is_hidden_by_group
from agentlab.storage import PromptHistoryStore, StoragePaths
from agentlab.tui.state import QueueItem
from agentlab.tui.state import AppState, PromptSubmission


@pytest.mark.asyncio
async def test_streaming_controller_batches_model_delta_for_50ms() -> None:
    state = AppState()
    refreshes: list[Region] = []

    def refreshed(region: Region) -> None:
        refreshes.append(region)

    controller = StreamingController(state, refreshed)
    await controller.handle("run_started", {"run_id": "run", "user_text": "hello"})
    refreshes.clear()
    await controller.handle("assistant_delta", {"run_id": "run", "model_call": 1, "delta": "a"})
    await controller.handle("assistant_delta", {"run_id": "run", "model_call": 1, "delta": "b"})

    assert refreshes == []
    await asyncio.sleep(0.06)
    assert len(refreshes) == 1
    assert state.transcript.entries["run:model:1:assistant"].content == "ab"
    await controller.close()


@pytest.mark.asyncio
async def test_streaming_controller_batches_tool_arguments_for_100ms() -> None:
    state = AppState()
    refreshes: list[Region] = []
    controller = StreamingController(state, refreshes.append)
    payload = {"run_id": "run", "model_call": 1, "tool_call_index": 0, "tool_call_id": "call", "name": "read_file"}

    await controller.handle("tool_call_delta", {**payload, "arguments_delta": '{"pa'})
    await controller.handle("tool_call_delta", {**payload, "arguments_delta": 'th":"README.md"}'})
    await asyncio.sleep(0.05)
    assert refreshes == []
    await asyncio.sleep(0.06)

    assert len(refreshes) == 1
    entry = state.transcript.entries["run:model:1:tool:call"]
    assert entry.content == ""
    assert entry.arguments_text == '{"path":"README.md"}'
    await controller.close()


@pytest.mark.asyncio
async def test_tool_delta_and_request_share_one_presentation_refresh() -> None:
    state = AppState()
    refreshes: list[Region] = []
    controller = StreamingController(state, refreshes.append)
    base = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_index": 0,
        "tool_call_id": "read-1",
        "name": "Read",
    }

    await controller.handle("tool_call_delta", {**base, "arguments_delta": '{"file_path":"a.py"}'})
    await controller.handle(
        "tool_requested",
        {**base, "arguments": {"file_path": "a.py"}, "status": "requested"},
    )

    assert len(refreshes) == 1
    assert state.transcript.visible_ids() == ["run:model:1:activity:0"]
    await controller.close()


@pytest.mark.asyncio
async def test_partial_tool_call_id_settles_to_one_replay_stable_entry() -> None:
    state = AppState()
    controller = StreamingController(state, lambda _: None)
    base = {"run_id": "run", "model_call": 1, "tool_call_index": 0, "name": "read_file"}

    await controller.handle("tool_call_delta", {**base, "tool_call_id": "call-", "arguments_delta": '{"path"'})
    await controller.handle("tool_call_delta", {**base, "tool_call_id": "call-1", "arguments_delta": ':"a.py"}'})
    await controller.handle(
        "tool_requested",
        {**base, "tool_index": 0, "tool_call_id": "call-1", "arguments": {"path": "a.py"}},
    )

    tool_ids = [entry.id for entry in state.transcript.entries.values() if entry.kind.value == "tool"]
    assert tool_ids == ["run:model:1:tool:call-1"]
    entry = state.transcript.entries[tool_ids[0]]
    assert entry.content == ""
    assert entry.arguments_text == '{"path":"a.py"}'
    await controller.close()


@pytest.mark.asyncio
async def test_streaming_controller_keeps_latest_tool_progress_per_100ms() -> None:
    state = AppState()
    refreshes: list[Region] = []
    controller = StreamingController(state, refreshes.append)
    base = {"run_id": "run", "tool_call_id": "shell", "name": "Bash", "arguments": {"command": "pytest"}}

    await controller.handle("tool_started", base)
    refreshes.clear()
    await controller.handle("tool_progress", {**base, "progress": {"message": "line one"}})
    await controller.handle("tool_progress", {**base, "progress": {"message": "line two"}})
    await asyncio.sleep(0.11)

    assert len(refreshes) == 1
    entry = state.transcript.entries["run:model:0:tool:shell"]
    assert entry.metadata["progress"] == {"message": "line two"}
    await controller.close()


@pytest.mark.asyncio
async def test_progress_without_model_call_merges_into_requested_tool() -> None:
    state = AppState()
    refreshes: list[Region] = []
    controller = StreamingController(state, refreshes.append)
    base = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "read",
        "name": "Read",
        "arguments": {"file_path": "README.md"},
    }

    await controller.handle("tool_requested", base)
    refreshes.clear()
    await controller.handle("tool_progress", {k: v for k, v in base.items() if k != "model_call"} | {"progress": {"message": "README.md"}})
    await asyncio.sleep(0.11)

    entry = state.transcript.entries["run:model:1:tool:read"]
    assert entry.metadata["progress"] == {"message": "README.md"}
    assert not any(item.id.startswith("run:model:0:") for item in state.transcript.entries.values())
    assert len(refreshes) == 1
    await controller.close()


@pytest.mark.asyncio
async def test_pending_progress_before_request_is_replayed_into_same_tool() -> None:
    state = AppState()
    controller = StreamingController(state, lambda _: None)
    await controller.handle(
        "tool_progress",
        {"run_id": "run", "tool_call_id": "read", "name": "Read", "progress": {"message": "waiting"}},
    )
    await asyncio.sleep(0.11)
    await controller.handle(
        "tool_requested",
        {"run_id": "run", "model_call": 1, "tool_call_id": "read", "name": "Read", "arguments": {"file_path": "README.md"}},
    )

    entry = state.transcript.entries["run:model:1:tool:read"]
    assert entry.metadata["progress"] == {"message": "waiting"}
    assert len([item for item in state.transcript.entries.values() if item.kind.value == "tool"]) == 1
    await controller.close()


@pytest.mark.asyncio
async def test_index_only_progress_is_bound_when_request_arrives() -> None:
    state = AppState()
    controller = StreamingController(state, lambda _: None)
    await controller.handle(
        "tool_progress",
        {"run_id": "run", "tool_index": 2, "name": "Read", "progress": {"message": "waiting"}},
    )
    await asyncio.sleep(0.11)
    await controller.handle(
        "tool_requested",
        {
            "run_id": "run",
            "model_call": 1,
            "tool_index": 2,
            "tool_call_id": "read",
            "name": "Read",
            "arguments": {"file_path": "README.md"},
        },
    )

    assert state.transcript.entries["run:model:1:tool:read"].metadata["progress"] == {"message": "waiting"}
    await controller.close()


@pytest.mark.asyncio
async def test_permission_request_flushes_pending_tool_delta_once() -> None:
    state = AppState()
    refreshes: list[Region] = []
    controller = StreamingController(state, refreshes.append)
    payload = {
        "run_id": "run",
        "model_call": 1,
        "tool_index": 0,
        "tool_call_id": "shell",
        "name": "Bash",
        "arguments": {"command": "ls"},
    }

    await controller.handle("tool_call_delta", {**payload, "arguments_delta": '{"command":"ls"}'})
    await controller.handle("permission_requested", {**payload, "decision": "ask"})

    assert len(refreshes) == 1
    assert state.transcript.visible_ids() == ["run:model:1:activity:0"]
    assert entry_is_hidden_by_group(state, "run:model:1:tool:shell")
    await controller.close()


@pytest.mark.asyncio
async def test_decision_broker_serializes_types_and_cancel_results() -> None:
    seen = []
    broker = DecisionBroker(lambda request: seen.append(request))

    first = asyncio.create_task(broker.request_user_input({"question": "one"}))
    await asyncio.sleep(0)
    second = asyncio.create_task(broker.review_sandbox({"sandbox_id": "two"}))
    await asyncio.sleep(0)

    assert broker.current is not None
    assert broker.current.kind == DecisionKind.QUESTION
    first_id = broker.current.id
    await broker.resolve(first_id, {"answer": "yes", "selected": "yes"})
    assert await first == {"answer": "yes", "selected": "yes"}
    assert broker.current is not None
    assert broker.current.kind == DecisionKind.SANDBOX_REVIEW
    await broker.cancel_all()
    assert not (await second).approved
    assert seen[-1] is None


@pytest.mark.asyncio
async def test_submission_queue_steers_non_shell_and_keeps_shell(tmp_path: Path) -> None:
    class Runtime:
        cwd = tmp_path
        busy = True

        def __init__(self) -> None:
            self.steers = []

        def request_steer(self, display_text: str, model_text: str) -> bool:
            self.steers.append((display_text, model_text))
            return True

    runtime = Runtime()
    state = AppState()
    launched: list[PromptSubmission] = []

    async def launch(submission: PromptSubmission) -> None:
        launched.append(submission)

    controller = SubmissionController(state=state, runtime=runtime, launch=launch)  # type: ignore[arg-type]
    assert await controller.submit("first") == "queued"
    assert await controller.submit("!printf hello") == "queued"
    assert await controller.submit("second") == "queued"

    assert controller.steer("draft") == 3
    assert [item.submission.model_text for item in state.queue.items] == ["printf hello"]
    assert [display for display, _ in runtime.steers] == ["first", "second", "draft"]
    assert launched == []


def test_failed_steer_keeps_input_queued(tmp_path: Path) -> None:
    class Runtime:
        cwd = tmp_path
        busy = False

        def request_steer(self, display_text: str, model_text: str) -> bool:
            return False

    state = AppState()

    async def launch(_: PromptSubmission) -> None:
        return None

    controller = SubmissionController(state=state, runtime=Runtime(), launch=launch)  # type: ignore[arg-type]
    assert controller.steer("keep me") == 0
    assert [item.submission.display_text for item in state.queue.items] == ["keep me"]


def test_shell_draft_is_never_sent_as_steer(tmp_path: Path) -> None:
    class Runtime:
        cwd = tmp_path
        busy = True

        def request_steer(self, display_text: str, model_text: str) -> bool:
            raise AssertionError("shell draft must not call request_steer")

    async def launch(_: PromptSubmission) -> None:
        return None

    controller = SubmissionController(state=AppState(), runtime=Runtime(), launch=launch)  # type: ignore[arg-type]
    assert controller.steer("!uv run pytest -q") == 0


def test_history_navigation_prefers_queue_and_restores_original_draft(tmp_path: Path) -> None:
    class Runtime:
        cwd = tmp_path
        busy = False
        session_id = "session"

    state = AppState()
    store = PromptHistoryStore(StoragePaths(tmp_path, home=tmp_path / "home"))
    store.append("old", mode="prompt", session_id="old")

    async def launch(_: PromptSubmission) -> None:
        return None

    controller = SubmissionController(state=state, runtime=Runtime(), launch=launch, prompt_history=store)  # type: ignore[arg-type]
    state.queue.items.extend([
        QueueItem(PromptSubmission("queued one", "queued one")),
        QueueItem(PromptSubmission("shell", "shell", shell=True)),
        QueueItem(PromptSubmission("queued two", "queued two")),
    ])
    recalled = controller.reclaim_editable_queue("draft")
    assert recalled == "draft\nqueued one\nqueued two"
    assert [item.submission.model_text for item in state.queue.items] == ["shell"]
    entry = controller.previous_history(recalled, mode="prompt")
    assert entry is not None and entry.text == "old"
    restored = controller.next_history()
    assert restored is not None and restored.text == recalled


def test_history_navigation_is_mode_scoped(tmp_path: Path) -> None:
    class Runtime:
        cwd = tmp_path
        busy = False
        session_id = "session"

    store = PromptHistoryStore(StoragePaths(tmp_path, home=tmp_path / "home"))
    store.append("prompt entry", mode="prompt", session_id="one")
    store.append("shell entry", mode="shell", session_id="one")

    async def launch(_: PromptSubmission) -> None:
        return None

    controller = SubmissionController(state=AppState(), runtime=Runtime(), launch=launch, prompt_history=store)  # type: ignore[arg-type]
    prompt = controller.previous_history("", mode="prompt")

    assert prompt is not None and prompt.text == "prompt entry"
