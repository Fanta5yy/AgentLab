from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from textual.events import MouseScrollDown, MouseScrollUp
from textual.widgets import Label

from agentlab.core.diff import build_diff_set, build_file_diff
from agentlab.permissions import PermissionMode
from agentlab.mcp import McpToolInfo
from agentlab.providers import ToolCall
from agentlab.session import SessionStore
from agentlab.tui import clipboard
from agentlab.tui.app import ActivityItemWidget, ActivityPanel, AgentLabApp, AssistantMessage, CommandFlowPanel, DecisionBar, PlanQuestionPrompt, PlanReviewPrompt, PlanSummary, RunBlock, StatusBar, SubagentDetailView, SubagentDock, SubagentDockRow, SubagentGroupWidget, SubagentRunWidget, SystemMessage, TaskBlockWidget, TaskDock, TaskDockRow, ToolStepWidget, ToolSummaryWidget, TranscriptView, UserMessage, format_context_usage
from agentlab.tui.diff_view import DiffReviewView
from agentlab.tui.models import ActivityItemKind, ActivityItemViewModel, ApprovalViewModel, MessageRole, PlanCardStatus, PlanQuestionViewModel, PlanReviewViewModel, RunStatus, TaskItemStatus, ToolStepStatus, ToolStepViewModel
from tests.conftest import FakeMcpManager, FakeProvider, FakeTurn, init_git_repo


def mouse_scroll_up(widget) -> MouseScrollUp:
    return MouseScrollUp(widget, 0, 0, 0, -1, 0, False, False, False)


def mouse_scroll_down(widget) -> MouseScrollDown:
    return MouseScrollDown(widget, 0, 0, 0, 1, 0, False, False, False)


async def fill_transcript(transcript: TranscriptView, count: int = 80) -> None:
    for index in range(count):
        await transcript.add_system(f"line {index}")


def transcript_system_text(transcript: TranscriptView) -> str:
    parts: list[str] = []
    for child in transcript.children:
        if isinstance(child, SystemMessage):
            content = child.content
            parts.append(str(content.plain if hasattr(content, "plain") else content))
    return "\n".join(parts)


def widget_content_text(widget) -> str:
    content = widget.content
    return str(content.plain if hasattr(content, "plain") else content)


def render_rich_content(content, *, width: int = 80) -> str:
    output = StringIO()
    Console(file=output, force_terminal=False, width=width).print(content)
    return output.getvalue()


def task_block_text(block: TaskBlockWidget) -> str:
    parts = [widget_content_text(block.query_one(".task-block-title"))]
    parts.extend(widget_content_text(row) for row in block._rows.values())
    parts.append(widget_content_text(block.query_one(".task-block-summary")))
    return "\n".join(parts)


def subagent_detail_text(detail: SubagentDetailView) -> str:
    parts = [
        widget.raw_content if isinstance(widget, AssistantMessage) else widget_content_text(widget)
        for widget in detail.query("Static")
    ]
    if detail.subagent is not None:
        parts.extend(step.result or step.result_excerpt for step in detail.subagent.tool_steps.values())
    return "\n".join(part for part in parts if part)


def subagent_detail_run(detail: SubagentDetailView) -> RunBlock:
    return detail.query_one(RunBlock)


def sample_mcp_manager() -> FakeMcpManager:
    return FakeMcpManager(
        [
            McpToolInfo(
                server="playwright",
                name="browser_snapshot",
                direct_name="mcp__playwright__browser_snapshot",
                description="Snapshot page",
                input_schema={"type": "object", "properties": {}},
                read_only=True,
                plan_safe=True,
            )
        ]
    )


def test_clipboard_command_prefers_pbcopy_on_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clipboard.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(clipboard.shutil, "which", lambda command: f"/usr/bin/{command}" if command == "pbcopy" else None)

    assert clipboard._clipboard_command() == ["pbcopy"]


def test_copy_to_system_clipboard_writes_text(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], str | None]] = []

    def fake_run(command, *, input=None, **kwargs):
        calls.append((command, input))

    monkeypatch.setattr(clipboard, "_clipboard_command", lambda: ["pbcopy"])
    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    assert clipboard.copy_to_system_clipboard("agent log")
    assert calls == [(["pbcopy"], "agent log")]


@pytest.mark.asyncio
async def test_auto_copy_selected_text_uses_clipboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copied: list[str] = []

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        monkeypatch.setattr(pilot.app.screen, "get_selected_text", lambda: "debug transcript\n")
        monkeypatch.setattr(pilot.app, "_selection_is_in_transcript", lambda: True)
        monkeypatch.setattr(pilot.app, "_copy_text_to_clipboard", lambda text: copied.append(text) or True)

        pilot.app._copy_selected_text_after_mouse_up()
        await pilot.pause()

        assert copied == ["debug transcript"]
        assert pilot.app._last_auto_copied_selection == "debug transcript"
        assert "Copied selection" in str(pilot.app.query_one(StatusBar).content)


@pytest.mark.asyncio
async def test_auto_copy_selected_text_deduplicates_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copied: list[str] = []

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        monkeypatch.setattr(pilot.app.screen, "get_selected_text", lambda: "same text")
        monkeypatch.setattr(pilot.app, "_selection_is_in_transcript", lambda: True)
        monkeypatch.setattr(pilot.app, "_copy_text_to_clipboard", lambda text: copied.append(text) or True)

        pilot.app._copy_selected_text_after_mouse_up()
        pilot.app._copy_selected_text_after_mouse_up()

        assert copied == ["same text"]


@pytest.mark.asyncio
async def test_auto_copy_ignores_non_transcript_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copied: list[str] = []

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        monkeypatch.setattr(pilot.app.screen, "get_selected_text", lambda: "prompt text")
        monkeypatch.setattr(pilot.app, "_selection_is_in_transcript", lambda: False)
        monkeypatch.setattr(pilot.app, "_copy_text_to_clipboard", lambda text: copied.append(text) or True)

        pilot.app._copy_selected_text_after_mouse_up()

        assert copied == []


@pytest.mark.asyncio
async def test_shift_tab_cycles_permission_mode(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        assert pilot.app.permission_mode == PermissionMode.DEFAULT
        assert pilot.app.screen.has_class("mode-default")
        await pilot.press("shift+tab")
        assert pilot.app.permission_mode == PermissionMode.ACCEPT_EDITS
        assert pilot.app.screen.has_class("mode-accept-edits")
        await pilot.press("shift+tab")
        assert pilot.app.permission_mode == PermissionMode.PLAN
        assert pilot.app.screen.has_class("mode-plan")
        await pilot.press("shift+tab")
        assert pilot.app.permission_mode == PermissionMode.AUTO
        assert pilot.app.screen.has_class("mode-auto")


@pytest.mark.asyncio
async def test_mode_status_uses_colored_badge_and_screen_class(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([]), permission_mode=PermissionMode.PLAN).run_test() as pilot:
        status = pilot.app.query_one(StatusBar)
        assert pilot.app.screen.has_class("mode-plan")
        assert " plan " in str(status.content)

        await pilot.app._cmd_mode("auto")
        assert pilot.app.screen.has_class("mode-auto")
        assert not pilot.app.screen.has_class("mode-plan")
        assert " auto " in str(status.content)


@pytest.mark.asyncio
async def test_tui_submit_uses_fake_provider(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="hello from fake")])
    async with AgentLabApp(cwd=tmp_path, provider=provider).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("hi"))
        await pilot.press("enter")
        await pilot.pause()
        assert provider.requests
        transcript = pilot.app.query_one("#transcript")
        assert transcript.runs
        run = next(iter(transcript.runs.values()))
        assert run.user_text == "hi"
        assert run.assistant_messages == ["hello from fake"]


@pytest.mark.asyncio
async def test_busy_escape_requires_second_press_to_interrupt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        messages: list[str] = []

        async def capture_system(message: str) -> None:
            messages.append(message)

        async def wait_forever() -> None:
            await asyncio.Event().wait()

        monkeypatch.setattr(pilot.app, "_add_system", capture_system)
        pilot.app.busy = True
        pilot.app.current_task = asyncio.create_task(wait_forever())
        pilot.app._ensure_agent()

        await pilot.click("#prompt")
        await pilot.press("escape")
        await pilot.pause()

        assert pilot.app.current_task is not None
        assert not pilot.app.current_task.done()
        assert any("Press Esc again" in message for message in messages)

        await pilot.press("escape")
        await pilot.pause()

        assert pilot.app.current_task.done()
        assert pilot.app._ensure_agent()._is_cancelled()
        assert any("interrupt requested" in message for message in messages)


@pytest.mark.asyncio
async def test_busy_escape_keeps_pending_approval_semantics(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        future = asyncio.get_running_loop().create_future()
        pilot.app.busy = True
        pilot.app.current_task = asyncio.create_task(asyncio.Event().wait())
        pilot.app._ensure_agent()
        pilot.app.pending_approval = ApprovalViewModel(
            run_id="run",
            tool_call_id="call",
            tool_name="write_file",
            arguments={"path": "hello.py", "content": "x"},
            future=future,
        )

        await pilot.click("#prompt")
        await pilot.press("escape")
        await pilot.pause()

        assert future.done()
        assert future.result().approved is False
        assert pilot.app.current_task is not None
        assert not pilot.app.current_task.done()
        assert not pilot.app._ensure_agent()._is_cancelled()
        pilot.app.current_task.cancel()


@pytest.mark.asyncio
async def test_busy_escape_keeps_pending_plan_review_semantics(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([]), permission_mode=PermissionMode.PLAN).run_test() as pilot:
        future = asyncio.get_running_loop().create_future()
        pilot.app.busy = True
        pilot.app.current_task = asyncio.create_task(asyncio.Event().wait())
        pilot.app._ensure_agent()
        pilot.app.pending_plan_review = PlanReviewViewModel(
            plan_id="plan",
            run_id="run",
            prompt="plan it",
            title="Plan",
            markdown="Do it",
            future=future,
        )

        await pilot.click("#prompt")
        await pilot.press("escape")
        await pilot.pause()

        assert future.done()
        assert future.result().decision == "cancel"
        assert pilot.app.current_task is not None
        assert not pilot.app.current_task.done()
        assert not pilot.app._ensure_agent()._is_cancelled()
        pilot.app.current_task.cancel()


@pytest.mark.asyncio
async def test_decision_bar_permission_can_deny(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "x"})]),
            FakeTurn(content="denied"),
        ]
    )
    async with AgentLabApp(cwd=tmp_path, provider=provider).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("write"))
        await pilot.press("enter")
        await pilot.pause()
        assert pilot.app.query_one(DecisionBar).display
        await pilot.press("n")
        await pilot.pause()
        assert not (tmp_path / "hello.py").exists()
        transcript = pilot.app.query_one("#transcript")
        run = next(iter(transcript.runs.values()))
        assert run.tool_steps["call-1"].status == ToolStepStatus.DENIED
        assert not pilot.app.query_one(DecisionBar).display


@pytest.mark.asyncio
async def test_decision_bar_permission_can_send_guidance(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "x"})]),
            FakeTurn(content="ok"),
        ]
    )
    async with AgentLabApp(cwd=tmp_path, provider=provider).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("write"))
        await pilot.press("enter")
        await pilot.pause()

        await pilot.click("#prompt")
        await pilot.press("3")
        await pilot.press(*list("先不要写文件"))
        await pilot.press("enter")
        await pilot.pause()

        assert not (tmp_path / "hello.py").exists()
        transcript = pilot.app.query_one("#transcript")
        run = next(iter(transcript.runs.values()))
        step = run.tool_steps["call-1"]
        assert step.status == ToolStepStatus.DENIED
        assert "User provided guidance instead of approving write_file: 先不要写文件" in step.result_excerpt
        assert any(
            message.get("role") == "tool"
            and message.get("tool_call_id") == "call-1"
            and message.get("metadata", {}).get("error_type") == "needs_user_guidance"
            and message.get("metadata", {}).get("feedback") == "先不要写文件"
            for message in pilot.app.store.active_messages_after_compaction()
        )


@pytest.mark.asyncio
async def test_decision_bar_permission_can_approve_and_show_diff(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "x"})]),
            FakeTurn(content="done"),
        ]
    )
    async with AgentLabApp(cwd=tmp_path, provider=provider).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("write"))
        await pilot.press("enter")
        await pilot.pause()
        assert pilot.app.query_one(DecisionBar).display
        assert not pilot.app.query(ToolStepWidget)[0].query("ApprovalPrompt")
        await pilot.press("1")
        await pilot.pause()
        await pilot.press("y")
        await pilot.pause()
        assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x"
        transcript = pilot.app.query_one("#transcript")
        run = next(iter(transcript.runs.values()))
        step = run.tool_steps["call-1"]
        assert step.status == ToolStepStatus.OK
        assert step.diff_preview
        assert "+x" in step.diff_preview["diff"]
        assert pilot.app.store.latest_apply_transaction() is not None


@pytest.mark.asyncio
async def test_auto_verification_failure_prompts_for_sandbox_apply(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "x"})]),
            FakeTurn(content="done"),
        ]
    )
    async with AgentLabApp(cwd=tmp_path, provider=provider, permission_mode=PermissionMode.AUTO).run_test() as pilot:
        pilot.app._ensure_agent().run_config.sandbox_verify_commands = ("python -c 'raise SystemExit(1)'",)
        await pilot.click("#prompt")
        await pilot.press(*list("write"))
        await pilot.press("enter")
        await pilot.pause()

        assert pilot.app.pending_approval is not None
        assert pilot.app.pending_approval.tool_name == "sandbox_apply"

        await pilot.press("y")
        await pilot.pause()

        assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x"
        assert pilot.app.store.latest_apply_transaction() is not None


@pytest.mark.asyncio
async def test_clear_command_clears_structured_transcript(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="hello")])
    async with AgentLabApp(cwd=tmp_path, provider=provider).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("hi"))
        await pilot.press("enter")
        await pilot.pause()
        transcript = pilot.app.query_one("#transcript")
        assert transcript.runs

        await pilot.click("#prompt")
        await pilot.press("/", "c", "l", "e", "a", "r")
        await pilot.press("enter")
        await pilot.pause()

        assert not transcript.runs
        assert transcript.auto_follow


@pytest.mark.asyncio
async def test_bang_command_uses_decision_bar_permission(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press("!", "e", "c", "h", "o", " ", "h", "i")
        await pilot.press("enter")
        await pilot.pause()
        transcript = pilot.app.query_one("#transcript")
        run = next(iter(transcript.runs.values()))
        step = next(iter(run.tool_steps.values()))
        assert step.status == ToolStepStatus.AWAITING_APPROVAL
        assert pilot.app.query_one(DecisionBar).display

        await pilot.press("2")
        await pilot.pause()
        assert step.status == ToolStepStatus.DENIED


@pytest.mark.asyncio
async def test_transcript_follow_mode_controls_auto_scroll(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        transcript = pilot.app.query_one("#transcript")
        assert transcript.auto_follow

        transcript.pause_follow()
        assert not transcript.auto_follow
        await transcript.add_system("new event")
        assert not transcript.auto_follow

        transcript.scroll_transcript_end()
        assert transcript.auto_follow


@pytest.mark.asyncio
async def test_prompt_empty_arrow_keys_scroll_transcript(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        transcript = pilot.app.query_one("#transcript")
        transcript.auto_follow = True

        await pilot.click("#prompt")
        await pilot.press("up")
        assert not transcript.auto_follow

        await pilot.press("down")
        assert transcript.auto_follow


@pytest.mark.asyncio
async def test_mouse_scrolls_transcript_from_any_target(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test(size=(80, 20)) as pilot:
        transcript = pilot.app.query_one("#transcript", TranscriptView)
        await fill_transcript(transcript)
        await pilot.pause()
        transcript.scroll_transcript_end()
        await pilot.pause()
        bottom = transcript.scroll_y
        if bottom <= 0:
            await fill_transcript(transcript, 160)
            transcript.scroll_transcript_end()
            await pilot.pause()
            bottom = transcript.scroll_y
        assert bottom > 0

        pilot.app.post_message(mouse_scroll_up(transcript))
        await pilot.pause()
        assert transcript.scroll_y < bottom
        assert not transcript.auto_follow

        before_down = transcript.scroll_y
        pilot.app.post_message(mouse_scroll_down(pilot.app.query_one("#prompt")))
        await pilot.pause()
        assert transcript.scroll_y > before_down

        pilot.app.post_message(mouse_scroll_up(pilot.app.query_one(StatusBar)))
        await pilot.pause()
        after_status_scroll = transcript.scroll_y
        assert after_status_scroll < bottom

        pilot.app.post_message(mouse_scroll_down(pilot.app.query_one("#prompt")))
        await pilot.pause()
        pilot.app.post_message(mouse_scroll_down(pilot.app.query_one("#prompt")))
        await pilot.pause()
        transcript.scroll_transcript_end()
        assert transcript.auto_follow


@pytest.mark.asyncio
async def test_mouse_scroll_targeting_tool_step_scrolls_transcript(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test(size=(80, 20)) as pilot:
        transcript = pilot.app.query_one("#transcript", TranscriptView)
        await fill_transcript(transcript)
        run = await transcript.add_run("run", "check")
        step = ToolStepViewModel(
            run_id="run",
            tool_call_id="tool",
            name="run_shell",
            arguments={"command": "pytest -q"},
            status=ToolStepStatus.OK,
        )
        run.tool_steps[step.tool_call_id] = step
        transcript.refresh_run("run")
        await pilot.pause()

        bottom = transcript.scroll_y
        widget = pilot.app.query_one(ToolStepWidget)
        pilot.app.post_message(mouse_scroll_up(widget))
        await pilot.pause()
        assert transcript.scroll_y < bottom


@pytest.mark.asyncio
async def test_history_browse_does_not_jump_when_new_message_arrives(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test(size=(80, 20)) as pilot:
        transcript = pilot.app.query_one("#transcript", TranscriptView)
        await fill_transcript(transcript)
        await pilot.pause()

        transcript.scroll_transcript_page_up()
        await pilot.pause()
        browsed_y = transcript.scroll_y
        assert not transcript.auto_follow

        await transcript.add_system("late event")
        await pilot.pause()
        assert transcript.scroll_y == browsed_y

        transcript.scroll_transcript_end()
        await transcript.add_system("followed event")
        await pilot.pause()
        assert transcript.auto_follow
        assert transcript.scroll_y >= browsed_y


@pytest.mark.asyncio
async def test_prompt_text_keeps_arrow_keys_for_input(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        transcript = pilot.app.query_one("#transcript")
        transcript.auto_follow = True

        await pilot.click("#prompt")
        await pilot.press("x")
        await pilot.press("up")
        assert transcript.auto_follow


@pytest.mark.asyncio
async def test_messages_use_compact_text_blocks(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        user = UserMessage("hello")
        assistant = AssistantMessage("world")
        await pilot.app.mount(user)
        await pilot.app.mount(assistant)

        assert str(user.content) == "hello"
        assert user.has_class("user-message")
        assert assistant.raw_content == "world"
        assert assistant.has_class("assistant-message")
        assert user.styles.margin.top == 0
        assert assistant.styles.margin.bottom == 0


def test_assistant_message_renders_markdown_table_without_raw_separator() -> None:
    assistant = AssistantMessage("| 名称 | 状态 |\n|---|---|\n| read_file | ok |")

    rendered = render_rich_content(assistant.content)

    assert assistant.raw_content.startswith("| 名称")
    assert "|---|---|" not in rendered
    assert "read_file" in rendered
    assert "ok" in rendered


def test_assistant_message_renders_code_block_text() -> None:
    assistant = AssistantMessage("```python\nprint('hello')\n```")

    rendered = render_rich_content(assistant.content)

    assert "print" in rendered
    assert "hello" in rendered


def test_assistant_message_keeps_plain_text_readable() -> None:
    assistant = AssistantMessage("plain response")

    rendered = render_rich_content(assistant.content)

    assert assistant.raw_content == "plain response"
    assert "plain response" in rendered


@pytest.mark.asyncio
async def test_tools_default_collapsed_but_diff_and_denied_stay_open(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        ok_widget = ToolStepWidget(
            ToolStepViewModel(
                run_id="run",
                tool_call_id="ok",
                name="read_file",
                arguments={"path": "README.md"},
                status=ToolStepStatus.OK,
                result_excerpt="done",
            )
        )
        running_widget = ToolStepWidget(
            ToolStepViewModel(
                run_id="run",
                tool_call_id="running",
                name="run_shell",
                arguments={"command": "pytest"},
                status=ToolStepStatus.RUNNING,
            )
        )
        diff_step = ToolStepViewModel(
            run_id="run",
            tool_call_id="diff",
            name="write_file",
            arguments={"path": "hello.py"},
            status=ToolStepStatus.OK,
            diff_preview={"path": "hello.py", "diff": "+x", "error": None},
        )
        denied_step = ToolStepViewModel(
            run_id="run",
            tool_call_id="denied",
            name="run_shell",
            arguments={"command": "echo hi"},
            status=ToolStepStatus.DENIED,
        )
        diff_widget = ToolStepWidget(diff_step)
        denied_widget = ToolStepWidget(denied_step)

        await pilot.app.mount(ok_widget)
        await pilot.app.mount(running_widget)
        await pilot.app.mount(diff_widget)
        await pilot.app.mount(denied_widget)
        await pilot.pause()
        ok_widget.refresh_from_model()
        running_widget.refresh_from_model()
        diff_widget.refresh_from_model()
        denied_widget.refresh_from_model()

        assert ok_widget.collapsed
        assert running_widget.collapsed
        assert not diff_widget.collapsed
        assert not denied_widget.collapsed


@pytest.mark.asyncio
async def test_manual_tool_collapse_is_preserved_across_refresh(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        step = ToolStepViewModel(
            run_id="run",
            tool_call_id="denied",
            name="run_shell",
            arguments={"command": "echo hi"},
            status=ToolStepStatus.DENIED,
        )
        widget = ToolStepWidget(step)
        await pilot.app.mount(widget)
        await pilot.pause()
        widget.refresh_from_model()
        assert not widget.collapsed

        await widget.on_click()
        widget.refresh_from_model()

        assert widget.collapsed
        assert step.collapsed is True


@pytest.mark.asyncio
async def test_diff_command_opens_unified_review_and_restores_transcript(tmp_path: Path) -> None:
    first = build_file_diff(path="a.py", before="old\n", after="new\n", before_exists=True, after_exists=True)
    second = build_file_diff(path="b.py", before="", after="added\n", before_exists=False, after_exists=True)
    review = build_diff_set(source="tool_preview", files=[first, second]).to_payload()

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        transcript = pilot.app.query_one("#transcript", TranscriptView)
        run = await transcript.add_run("run-diff", "review")
        run.upsert_tool(
            ToolStepViewModel(
                run_id="run-diff",
                tool_call_id="write-diff",
                name="write_file",
                arguments={"path": "a.py"},
                status=ToolStepStatus.OK,
                diff_preview=review,
            )
        )
        transcript.refresh_run("run-diff")
        await pilot.pause()

        await pilot.click(".diff-preview-summary")
        await pilot.pause()
        assert pilot.app._view_mode == "diff_review"
        await pilot.press("escape")
        await pilot.app._cmd_diff("")
        await pilot.pause()
        detail = pilot.app.query_one(DiffReviewView)
        assert pilot.app._view_mode == "diff_review"
        assert detail.current_file is not None
        assert detail.current_file.path == "a.py"
        assert "old" in widget_content_text(detail.query_one(".diff-review-patch"))

        await pilot.press("right")
        assert detail.current_file is not None
        assert detail.current_file.path == "b.py"
        await pilot.press("escape")
        assert pilot.app._view_mode == "parent"
        assert transcript.display


@pytest.mark.asyncio
async def test_manual_activity_collapse_is_preserved_when_event_updates(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        item = ActivityItemViewModel(
            id="verification-1",
            kind=ActivityItemKind.SYSTEM,
            title="Verification",
            detail="started",
            status="running",
            collapsed=False,
        )
        widget = ActivityItemWidget(item)
        await pilot.app.mount(widget)
        await pilot.pause()

        await widget.on_click()
        item.detail = "still running"
        item.status = "running"
        widget.refresh_from_model()

        assert widget.collapsed
        assert item.collapsed is True
        assert item.user_toggled


@pytest.mark.asyncio
async def test_decision_bar_shows_shell_purpose_effect_and_policy(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "install"})
        await pilot.app._handle_agent_event(
            "tool_requested",
            {
                "run_id": "run-1",
                "tool_call_id": "shell-1",
                "name": "run_shell",
                "arguments": {
                    "command": "npm install",
                    "purpose": "Install dependencies",
                    "expected_effect": "Download packages and update lock files",
                },
                "decision": "ask",
                "metadata": {
                    "permission_action": "review_required",
                    "permission_risk": "install",
                    "permission_reason": "dependency install shell command requires review",
                    "shell_risk": "dependency_install",
                    "shell_sandbox_backend": "seatbelt",
                    "shell_network": True,
                    "shell_network_allowed": False,
                    "shell_workspace_write": True,
                },
            },
        )
        await pilot.app._handle_agent_event(
            "permission_requested",
            {
                "run_id": "run-1",
                "tool_call_id": "shell-1",
                "name": "run_shell",
                "arguments": {
                    "command": "npm install",
                    "purpose": "Install dependencies",
                    "expected_effect": "Download packages and update lock files",
                },
                "decision": "ask",
                "metadata": {
                    "permission_action": "review_required",
                    "permission_risk": "install",
                    "permission_reason": "dependency install shell command requires review",
                    "shell_risk": "dependency_install",
                    "shell_sandbox_backend": "seatbelt",
                    "shell_network": True,
                    "shell_network_allowed": False,
                    "shell_workspace_write": True,
                },
            },
        )
        await pilot.pause()

        widget = pilot.app.query_one(ToolStepWidget)
        tool_text = "\n".join(str(child.content.plain if hasattr(child.content, "plain") else child.content) for child in widget.query("Static"))
        assert "approval waiting in the decision bar" in tool_text
        bar = pilot.app.query_one(DecisionBar)
        text = "\n".join(str(child.content.plain if hasattr(child.content, "plain") else child.content) for child in bar.query("Static"))
        assert "purpose Install dependencies" in text
        assert "expected Download packages and update lock files" in text
        assert "risk install" in text
        assert "dependency install shell command requires review" in text


@pytest.mark.asyncio
async def test_subagent_permission_bubbles_to_parent_decision_bar(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "delegate"})
        await pilot.app._handle_agent_event(
            "subagent_started",
            {"run_id": "run-1", "agent": "general", "sub_run_id": "subrun-1", "task": "edit config"},
        )
        await pilot.app._handle_agent_event(
            "tool_requested",
            {
                "run_id": "run-1",
                "tool_call_id": "shell-1",
                "name": "run_shell",
                "arguments": {"command": "npm install", "_agentlab_subagent": {"sub_run_id": "subrun-1", "agent": "general", "task": "edit config"}},
                "decision": "ask",
                "metadata": {"subagent": {"sub_run_id": "subrun-1", "agent": "general", "task": "edit config"}},
            },
        )
        await pilot.app._handle_agent_event(
            "permission_requested",
            {
                "run_id": "run-1",
                "tool_call_id": "shell-1",
                "name": "run_shell",
                "arguments": {"command": "npm install"},
                "decision": "ask",
                "metadata": {"subagent": {"sub_run_id": "subrun-1", "agent": "general", "task": "edit config"}},
            },
        )
        await pilot.pause()

        bar = pilot.app.query_one(DecisionBar)
        decision_text = "\n".join(widget_content_text(child) for child in bar.query("Static"))
        assert "Subagent general requests" in decision_text
        assert "run_shell" in decision_text
        run = pilot.app.query_one("#transcript", TranscriptView).runs["run-1"]
        assert run.subagent_runs["subrun-1"].status == "waiting_permission"
        group_text = str(pilot.app.query_one(SubagentGroupWidget).content)
        assert "needs Shell" in group_text
        assert "Waiting subagent approval" in str(pilot.app.query_one(RunBlock)._agent_status_text())

        await pilot.app._resolve_pending_approval(False)
        await pilot.pause()

        assert pilot.app._subagents["subrun-1"].status == "blocked"


@pytest.mark.asyncio
async def test_streaming_delta_renders_in_transcript(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="hello from stream")])
    async with AgentLabApp(cwd=tmp_path, provider=provider).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("hi"))
        await pilot.press("enter")
        await pilot.pause()
        transcript = pilot.app.query_one("#transcript")
        run = next(iter(transcript.runs.values()))
        assert run.assistant_messages == ["hello from stream"]


@pytest.mark.asyncio
async def test_assistant_message_does_not_finish_run_before_run_finished(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "hi"})
        await pilot.app._handle_agent_event("assistant_message", {"run_id": "run-1", "content": "candidate"})

        transcript = pilot.app.query_one("#transcript", TranscriptView)
        run = transcript.runs["run-1"]
        assert run.status == RunStatus.RUNNING
        assert run.assistant_messages == ["candidate"]

        await pilot.app._handle_agent_event("run_finished", {"run_id": "run-1", "final_text": "candidate"})
        assert run.status == RunStatus.OK


@pytest.mark.asyncio
async def test_assistant_progress_renders_status_not_message(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "hi"})
        await pilot.app._handle_agent_event("assistant_progress", {"run_id": "run-1", "content": "我现在准备检查测试"})

        run = pilot.app.query_one("#transcript", TranscriptView).runs["run-1"]
        assert run.agent_status == "我现在准备检查测试"
        assert run.assistant_messages == []


@pytest.mark.asyncio
async def test_run_block_places_activity_before_final_messages(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "hi"})
        await pilot.app._handle_agent_event(
            "tool_started",
            {
                "run_id": "run-1",
                "tool_call_id": "tool-1",
                "tool_name": "shell",
                "args": {"command": "pytest"},
                "status": "running",
            },
        )
        await pilot.app._handle_agent_event("assistant_message", {"run_id": "run-1", "content": "done"})
        await pilot.pause()

        block = pilot.app.query_one(RunBlock)
        children = list(block.children)
        activity_index = next(index for index, child in enumerate(children) if isinstance(child, ActivityPanel))
        message_index = next(index for index, child in enumerate(children) if child.has_class("run-messages"))
        assert activity_index < message_index


@pytest.mark.asyncio
async def test_run_paused_event_marks_run_paused(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "hi"})
        await pilot.app._handle_agent_event(
            "run_paused",
            {
                "run_id": "run-1",
                "final_text": "Paused for input.",
                "reason": "missing branch",
                "next_action": "Ask which branch to use.",
                "model_calls": 2,
                "verifications": 1,
            },
        )

        run = pilot.app.query_one("#transcript", TranscriptView).runs["run-1"]
        assert run.status == RunStatus.PAUSED
        assert run.final_text == "Paused for input."
        assert run.pause_reason == "missing branch"
        assert pilot.app._last_model_calls == 2
        assert pilot.app._last_verifications == 1


@pytest.mark.asyncio
async def test_streaming_delta_updates_existing_widget(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        transcript = pilot.app.query_one("#transcript", TranscriptView)
        run = await transcript.add_run("run", "hi")
        run.add_message(MessageRole.ASSISTANT, "he", streaming=True)
        transcript.refresh_run("run")
        await pilot.pause()

        run.messages[-1].content = "hello"
        transcript.refresh_run("run")
        await pilot.pause()

        widget = pilot.app.query_one(AssistantMessage)
        assert widget.raw_content == "hello"


@pytest.mark.asyncio
async def test_assistant_delta_only_refreshes_message_widget(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "hi"})
        transcript = pilot.app.query_one("#transcript", TranscriptView)
        message_refreshes: list[str] = []
        full_refreshes: list[str] = []
        dock_refreshes: list[str] = []
        status_refreshes: list[str] = []
        original_message_refresh = transcript.refresh_run_messages
        original_full_refresh = transcript.refresh_run
        original_dock_refresh = pilot.app._refresh_subagent_dock
        original_status_refresh = pilot.app._refresh_status

        def spy_message_refresh(run_id: str) -> None:
            message_refreshes.append(run_id)
            original_message_refresh(run_id)

        def spy_full_refresh(run_id: str) -> None:
            full_refreshes.append(run_id)
            original_full_refresh(run_id)

        def spy_dock_refresh() -> None:
            dock_refreshes.append("dock")
            original_dock_refresh()

        def spy_status_refresh() -> None:
            status_refreshes.append("status")
            original_status_refresh()

        transcript.refresh_run_messages = spy_message_refresh  # type: ignore[method-assign]
        transcript.refresh_run = spy_full_refresh  # type: ignore[method-assign]
        pilot.app._refresh_subagent_dock = spy_dock_refresh  # type: ignore[method-assign]
        pilot.app._refresh_status = spy_status_refresh  # type: ignore[method-assign]

        await pilot.app._handle_agent_event("assistant_delta", {"run_id": "run-1", "delta": "hello"})

        assert message_refreshes == []
        assert full_refreshes == []
        assert dock_refreshes == []
        assert status_refreshes == []
        assert transcript.runs["run-1"].assistant_messages == []

        await asyncio.sleep(0.08)
        await pilot.pause()

        assert message_refreshes == ["run-1"]
        assert full_refreshes == []
        assert dock_refreshes == []
        assert status_refreshes == []
        assert transcript.runs["run-1"].assistant_messages == ["hello"]


@pytest.mark.asyncio
async def test_assistant_delta_batch_flushes_before_done(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "hi"})
        await pilot.app._handle_agent_event("assistant_delta", {"run_id": "run-1", "delta": "hel"})
        await pilot.app._handle_agent_event("assistant_delta", {"run_id": "run-1", "delta": "lo"})
        await pilot.app._handle_agent_event("run_finished", {"run_id": "run-1", "final_text": "hello"})
        await pilot.pause()

        run = pilot.app.query_one("#transcript", TranscriptView).runs["run-1"]
        assert run.assistant_messages == ["hello"]
        assert run.status == RunStatus.OK


@pytest.mark.asyncio
async def test_tool_progress_refresh_is_throttled_to_activity(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "shell"})
        await pilot.app._handle_agent_event(
            "tool_requested",
            {"run_id": "run-1", "tool_call_id": "shell-1", "name": "run_shell", "arguments": {"command": "pytest"}, "decision": "allow"},
        )
        await pilot.app._handle_agent_event("tool_started", {"run_id": "run-1", "tool_call_id": "shell-1"})
        transcript = pilot.app.query_one("#transcript", TranscriptView)
        activity_refreshes: list[str] = []
        full_refreshes: list[str] = []
        original_activity_refresh = transcript.refresh_run_activity
        original_full_refresh = transcript.refresh_run

        def spy_activity_refresh(run_id: str) -> None:
            activity_refreshes.append(run_id)
            original_activity_refresh(run_id)

        def spy_full_refresh(run_id: str) -> None:
            full_refreshes.append(run_id)
            original_full_refresh(run_id)

        transcript.refresh_run_activity = spy_activity_refresh  # type: ignore[method-assign]
        transcript.refresh_run = spy_full_refresh  # type: ignore[method-assign]

        await pilot.app._handle_agent_event(
            "tool_progress",
            {"run_id": "run-1", "tool_call_id": "shell-1", "progress": {"channel": "stdout", "chunk": "one\n"}},
        )
        await pilot.app._handle_agent_event(
            "tool_progress",
            {"run_id": "run-1", "tool_call_id": "shell-1", "progress": {"channel": "stdout", "chunk": "two\n"}},
        )

        assert full_refreshes == []
        assert activity_refreshes == []

        await asyncio.sleep(0.13)
        await pilot.pause()

        assert activity_refreshes == ["run-1"]
        assert full_refreshes == []
        run = transcript.runs["run-1"]
        assert run.tool_steps["shell-1"].stdout == "one\ntwo\n"


@pytest.mark.asyncio
async def test_status_command_shows_usage_and_model_call_counts(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="ok")])
    async with AgentLabApp(cwd=tmp_path, provider=provider, mcp_manager=sample_mcp_manager()).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("hi"))
        await pilot.press("enter")
        await pilot.pause()
        await pilot.click("#prompt")
        await pilot.press("/", "s", "t", "a", "t", "u", "s")
        await pilot.press("enter")
        await pilot.pause()
        transcript = pilot.app.query_one("#transcript")
        assert transcript.runs
        text = transcript_system_text(transcript)
        assert "model calls 1" in text
        assert "verification mode auto" in text
        assert "verifications 0" in text
        assert "mcp servers=1, cached_tools=1" in text
        assert "mcp not available yet" not in text


@pytest.mark.asyncio
async def test_mcp_command_lists_servers_and_tools(tmp_path: Path) -> None:
    manager = sample_mcp_manager()
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([]), mcp_manager=manager).run_test() as pilot:
        await pilot.app._cmd_mcp("")
        await pilot.app._cmd_mcp("tools playwright")
        await pilot.app._cmd_mcp("refresh playwright")
        await pilot.pause()

        text = transcript_system_text(pilot.app.query_one("#transcript", TranscriptView))
        assert "MCP servers:" in text
        assert "playwright [enabled, stdio, project] cached_tools=1" in text
        assert "mcp__playwright__browser_snapshot -> playwright.browser_snapshot [read-only, plan-safe]" in text
        assert manager.list_calls == ["playwright"]
        assert manager.refresh_calls == ["playwright"]


@pytest.mark.asyncio
async def test_doctor_reports_mcp_status(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([]), mcp_manager=sample_mcp_manager()).run_test() as pilot:
        await pilot.app._cmd_doctor("")
        await pilot.pause()

        text = transcript_system_text(pilot.app.query_one("#transcript", TranscriptView))
        assert "mcp servers=1, cached_tools=1" in text
        assert "mcp not available yet" not in text


@pytest.mark.asyncio
async def test_compact_command_records_compaction_boundary(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        pilot.app.store.append_message({"role": "user", "content": "old request"})
        await pilot.click("#prompt")
        await pilot.press("/", "c", "o", "m", "p", "a", "c", "t", " ", "f", "o", "c", "u", "s")
        await pilot.press("enter")
        await pilot.pause()

        compaction = pilot.app.store.latest_compaction()
        assert compaction is not None
        assert compaction.focus == "focus"
        assert pilot.app._context_summary.startswith("local")
        transcript = pilot.app.query_one("#transcript", TranscriptView)
        assert "Context compacted" in transcript_system_text(transcript)
        assert compaction.summary_markdown in transcript_system_text(transcript)


@pytest.mark.asyncio
async def test_resume_restores_compaction_status(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        pilot.app.store.append_compaction({"strategy": "local", "summary_markdown": "## Goal\n- summary", "summary": "summary", "before_tokens": 50, "after_tokens": 10})
        session_id = pilot.app.store.session_id

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([]), resume_session=session_id).run_test() as pilot:
        assert pilot.app._context_summary == "local 50->10 tokens"
        transcript = pilot.app.query_one("#transcript", TranscriptView)
        assert "## Goal\n- summary" in transcript_system_text(transcript)


@pytest.mark.asyncio
async def test_resume_command_opens_session_picker_and_restores_selection(tmp_path: Path) -> None:
    first = SessionStore(tmp_path)
    first.append_message({"role": "user", "content": "first request"})
    first.set_title("First session")
    second = SessionStore(tmp_path)
    second.append_message({"role": "user", "content": "second request"})

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([]), resume_session=second.session_id).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press("/", "r", "e", "s", "u", "m", "e")
        await pilot.press("enter")
        await pilot.pause()

        panel = pilot.app.query_one(CommandFlowPanel)
        assert panel.display
        assert panel.flow is not None
        assert any(item.title == "First session" for item in panel.flow.items)

        await pilot.press("enter")
        await pilot.pause()

        assert pilot.app.store.session_id == first.session_id
        transcript = pilot.app.query_one("#transcript", TranscriptView)
        assert "Restored session" in transcript_system_text(transcript)


@pytest.mark.asyncio
async def test_resume_command_with_id_still_restores_directly(tmp_path: Path) -> None:
    target = SessionStore(tmp_path)
    target.append_message({"role": "user", "content": "target request"})

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._cmd_resume(target.session_id)
        await pilot.pause()

        assert pilot.app.store.session_id == target.session_id


@pytest.mark.asyncio
async def test_sessions_command_removed_from_help_and_suggestions(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        assert pilot.app.commands.get("sessions") is None

        await pilot.app._cmd_help("")
        await pilot.pause()

        text = transcript_system_text(pilot.app.query_one("#transcript", TranscriptView))
        assert "/undo" in text
        assert "/rewind" in text
        assert "/sessions" not in text


@pytest.mark.asyncio
async def test_rename_command_sets_title_for_resume_picker(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._cmd_rename("Readable session")
        current_id = pilot.app.store.session_id
        assert pilot.app.store.title() == "Readable session"

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._cmd_resume("")
        await pilot.pause()

        panel = pilot.app.query_one(CommandFlowPanel)
        assert panel.display
        assert panel.flow is not None
        assert any(item.id == current_id and item.title == "Readable session" for item in panel.flow.items)


@pytest.mark.asyncio
async def test_rename_command_without_argument_uses_input_flow(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._cmd_rename("")
        await pilot.pause()
        assert pilot.app.query_one(CommandFlowPanel).display

        await pilot.click("#prompt")
        await pilot.press(*list("Flow title"))
        await pilot.press("enter")
        await pilot.pause()

        assert pilot.app.store.title() == "Flow title"
        assert not pilot.app.query_one(CommandFlowPanel).display


@pytest.mark.asyncio
async def test_rewind_command_opens_checkpoint_picker_and_validates_scope(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        file_path = tmp_path / "hello.txt"
        file_path.write_text("before", encoding="utf-8")
        checkpoint_id = pilot.app.store.checkpoint("write_file:hello.txt", ["hello.txt"])
        file_path.write_text("after", encoding="utf-8")

        await pilot.app._cmd_rewind("latest invalid")
        await pilot.pause()
        assert file_path.read_text(encoding="utf-8") == "after"
        assert "unknown rewind scope: invalid" in transcript_system_text(pilot.app.query_one("#transcript", TranscriptView))

        await pilot.app._cmd_rewind("")
        await pilot.pause()
        panel = pilot.app.query_one(CommandFlowPanel)
        assert panel.display
        assert panel.flow is not None
        assert panel.flow.items[0].id == checkpoint_id

        await pilot.press("enter")
        await pilot.pause()
        assert file_path.read_text(encoding="utf-8") == "before"


@pytest.mark.asyncio
async def test_undo_command_restores_latest_apply_transaction(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "x"})]),
            FakeTurn(content="done"),
        ]
    )
    async with AgentLabApp(cwd=tmp_path, provider=provider, permission_mode=PermissionMode.AUTO).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("write"))
        await pilot.press("enter")
        await pilot.pause()
        assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x"

        await pilot.app._cmd_undo("latest")
        await pilot.pause()

        assert not (tmp_path / "hello.py").exists()
        text = transcript_system_text(pilot.app.query_one("#transcript", TranscriptView))
        assert "undone tx-" in text


def test_format_context_usage_compacts_token_counts() -> None:
    assert format_context_usage(30_000, 200_000) == "30k/200k (15%)"
    assert format_context_usage(842, 200_000) == "842/200k (0%)"


@pytest.mark.asyncio
async def test_status_bar_shows_context_token_usage(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        status = pilot.app.query_one(StatusBar)
        text = str(status.content)
        assert "ctx " in text
        assert "/" in text
        assert "%" in text


@pytest.mark.asyncio
async def test_compact_list_and_show_latest_display_summary(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        pilot.app.store.append_compaction(
            {
                "compaction_id": "cmp-test",
                "strategy": "local",
                "summary_markdown": "## Goal\n- visible summary",
                "summary": "visible summary",
                "trigger_reason": "auto",
                "before_tokens": 140_000,
                "after_tokens": 40_000,
                "target_tokens": 40_000,
            }
        )

        await pilot.app._cmd_compact("list")
        await pilot.app._cmd_compact("show latest")
        await pilot.pause()

        text = transcript_system_text(pilot.app.query_one("#transcript", TranscriptView))
        assert "cmp-test" in text
        assert "140000->40000" in text
        assert "## Goal\n- visible summary" in text


@pytest.mark.asyncio
async def test_runtime_events_restore_session(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="restored answer")])
    async with AgentLabApp(cwd=tmp_path, provider=provider).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("hi"))
        await pilot.press("enter")
        await pilot.pause()
        session_id = pilot.app.store.session_id

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([]), resume_session=session_id).run_test() as pilot:
        transcript = pilot.app.query_one("#transcript")
        assert transcript.runs
        run = next(iter(transcript.runs.values()))
        assert run.assistant_messages[-1] == "restored answer"


@pytest.mark.asyncio
async def test_plan_mode_task_create_renders_denied_tool_result(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("task-call", "task_create", {"subject": "Inspect auth"})]),
            FakeTurn(content="done"),
        ]
    )
    async with AgentLabApp(cwd=tmp_path, provider=provider, permission_mode=PermissionMode.PLAN).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("track task"))
        await pilot.press("enter")
        await pilot.pause()

        transcript = pilot.app.query_one("#transcript")
        run = next(iter(transcript.runs.values()))
        assert not run.todo_items
        assert any("Permission blocked task_create" in step.result for step in run.tool_steps.values())


@pytest.mark.asyncio
async def test_plan_command_starts_plan_mode_run(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="planned")])
    async with AgentLabApp(cwd=tmp_path, provider=provider).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press("/", "p", "l", "a", "n", " ", "d", "o")
        await pilot.press("enter")
        await pilot.pause()
        assert pilot.app.permission_mode == PermissionMode.PLAN
        assert provider.requests
        exposed = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
        assert "propose_plan" in exposed


@pytest.mark.asyncio
async def test_parallel_research_command_starts_explicit_parallel_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        prompts: list[str] = []

        async def capture(prompt: str) -> None:
            prompts.append(prompt)

        monkeypatch.setattr(pilot.app, "_start_agent_run", capture)

        await pilot.app._cmd_parallel('research task-a task-b --max 2 --focus "auth files"')

        assert prompts
        assert "explicitly requested parallel subagent research" in prompts[0]
        assert "Start multiple Agent calls with agent=explore and background=true" in prompts[0]
        assert "SendMessage(wait=true)" in prompts[0]
        assert "max_agents=2" in prompts[0]
        assert "task_ids=task-a, task-b" in prompts[0]
        assert "focus=auth files" in prompts[0]


@pytest.mark.asyncio
async def test_plan_review_card_can_continue_with_prompt_feedback(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("plan-1", "propose_plan", {"title": "Plan", "markdown": "Do it"})]),
            FakeTurn(content="revised"),
        ]
    )
    async with AgentLabApp(cwd=tmp_path, provider=provider, permission_mode=PermissionMode.PLAN).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("plan it"))
        await pilot.press("enter")
        await pilot.pause()
        assert pilot.app.pending_plan_review is not None
        assert pilot.app.query(PlanReviewPrompt)

        await pilot.click("#prompt")
        await pilot.press(*list("narrow scope"))
        await pilot.press("enter")
        await pilot.pause()

        latest = pilot.app.store.latest_plan()
        assert latest is not None
        assert latest.status.value == "feedback"
        assert latest.feedback == "narrow scope"


@pytest.mark.asyncio
async def test_plan_widgets_use_bordered_visual_classes(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        question = PlanQuestionPrompt(
            PlanQuestionViewModel(
                run_id="run",
                question="Choose?",
                options=["A", "B"],
            )
        )
        plan = PlanReviewPrompt(
            PlanReviewViewModel(
                plan_id="plan",
                run_id="run",
                prompt="plan",
                title="Plan",
                markdown="Do it",
            )
        )
        summary = PlanSummary(
            PlanReviewViewModel(
                plan_id="plan",
                run_id="run",
                prompt="plan",
                title="Plan",
                markdown="Do it",
                status=PlanCardStatus.APPROVED,
            )
        )
        await pilot.app.mount(question)
        await pilot.app.mount(plan)
        await pilot.app.mount(summary)
        await pilot.pause()

        assert question.has_class("plan-card")
        assert question.has_class("plan-question-card")
        assert plan.has_class("plan-review-card")
        assert summary.has_class("plan-summary-approved")


@pytest.mark.asyncio
async def test_plan_question_card_can_select_option(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("ask-1", "ask_user_question", {"question": "Choose?", "options": ["A", "B"]})]),
            FakeTurn(content="done"),
        ]
    )
    async with AgentLabApp(cwd=tmp_path, provider=provider, permission_mode=PermissionMode.PLAN).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("plan"))
        await pilot.press("enter")
        await pilot.pause()
        assert pilot.app.pending_plan_question is not None
        assert pilot.app.query(PlanQuestionPrompt)

        prompt = pilot.app.query_one(PlanQuestionPrompt)
        prompt.post_message(PlanQuestionPrompt.Resolved(pilot.app.pending_plan_question, "B", selected="B"))
        await pilot.pause()

        assert pilot.app.pending_plan_question is None
        assert "B" in provider.requests[1]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_resume_restores_plan_artifact(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        pilot.app.store.append_plan_event(
            {
                "plan_id": "plan-1",
                "run_id": "run-1",
                "prompt": "plan",
                "title": "Plan",
                "markdown": "Do it",
                "status": "proposed",
            }
        )
        session_id = pilot.app.store.session_id

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([]), resume_session=session_id).run_test() as pilot:
        transcript = pilot.app.query_one("#transcript", TranscriptView)
        run = transcript.runs["run-1"]
        assert run.plans
        assert run.plans[0].title == "Plan"


@pytest.mark.asyncio
async def test_plan_show_and_open_use_session_plan_file(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        pilot.app.store.append_plan_event(
            {
                "plan_id": "plan-1",
                "run_id": "run-1",
                "prompt": "plan",
                "title": "Plan",
                "markdown": "Do it",
                "status": "approved",
            }
        )

        await pilot.app._cmd_plan("show")
        await pilot.app._cmd_plan("open")
        await pilot.pause()

        transcript_text = transcript_system_text(pilot.app.query_one("#transcript", TranscriptView))
        assert "Plan: plan-1" in transcript_text
        assert "plans/plan-1.md" in transcript_text
        assert str(pilot.app.store.session_dir / "plans" / "plan-1.md") in transcript_text


@pytest.mark.asyncio
async def test_tasks_command_and_status_use_session_snapshot(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        pilot.app.store.append_task_event({"schema_version": 2, "id": "task-1", "subject": "Inspect", "status": "in_progress", "active_form": "Inspecting"})
        await pilot.app._cmd_tasks("")
        await pilot.pause()

        assert "task-1" in pilot.app._tasks

        await pilot.click("#prompt")
        await pilot.press("/", "s", "t", "a", "t", "u", "s")
        await pilot.press("enter")
        await pilot.pause()
        assert pilot.app._task_status_text().startswith("0/1 completed")


@pytest.mark.asyncio
async def test_task_dock_restores_and_updates_task_snapshot(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        pilot.app.store.append_task_event({"schema_version": 2, "id": "task-1", "subject": "Inspect", "status": "ready"})
        session_id = pilot.app.store.session_id

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([]), resume_session=session_id).run_test() as pilot:
        dock = pilot.app.query_one(TaskDock)
        assert dock.display
        assert [task.id for task in dock.tasks] == ["task-1"]
        assert dock.tasks[0].status == TaskItemStatus.PENDING

        await pilot.app._handle_agent_event(
            "subagent_task_updated",
            {
                "run_id": "run-1",
                "task_id": "task-1",
                "task": {"schema_version": 2, "id": "task-1", "subject": "Inspect", "status": "completed"},
            },
        )
        await pilot.pause()

        assert pilot.app._tasks["task-1"].status == TaskItemStatus.COMPLETED
        assert dock.tasks[0].status == TaskItemStatus.COMPLETED
        assert not dock.display


@pytest.mark.asyncio
async def test_task_events_render_todos_block_in_transcript(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "plan work"})
        for task_id, subject, status in [
            ("task-1", "调研 OpenAI 最新动态", "ready"),
            ("task-2", "调用 subagent", "in_progress"),
            ("task-3", "整理结论", "pending"),
        ]:
            await pilot.app._handle_agent_event(
                "task_updated",
                {
                    "run_id": "run-1",
                    "task": {
                        "schema_version": 2,
                        "id": task_id,
                        "subject": subject,
                        "status": status,
                        "active_form": f"正在{subject}" if status == "in_progress" else "",
                    },
                },
            )
        await pilot.pause()

        block = pilot.app.query_one(TaskBlockWidget)
        text = task_block_text(block)
        assert block.display
        assert "# Todos" in text
        assert "[ ] 调研 OpenAI 最新动态" in text
        assert "[•] 正在调用 subagent" in text
        assert "[ ] 整理结论" in text


@pytest.mark.asyncio
async def test_task_block_downgrades_legacy_failed_and_blocked_tasks(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "plan work"})
        for task_id, subject, status, reason in [
            ("task-1", "等待确认", "blocked", "need approval"),
            ("task-2", "跑测试", "failed", "pytest failed"),
        ]:
            await pilot.app._handle_agent_event(
                "task_updated",
                {
                    "run_id": "run-1",
                    "task": {
                        "schema_version": 2,
                        "id": task_id,
                        "subject": subject,
                        "status": status,
                        "blocker_reason": reason,
                    },
                },
            )
        await pilot.pause()

        block_text = task_block_text(pilot.app.query_one(TaskBlockWidget))
        assert "[ ] 等待确认" in block_text
        assert "need approval" in block_text
        assert "[ ] 跑测试" in block_text
        assert "pytest failed" in block_text


@pytest.mark.asyncio
async def test_subagent_dock_restores_updates_and_toggles(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        pilot.app.store.upsert_agent_record(
            {
                "sub_run_id": "subrun-1",
                "agent": "explore",
                "task": "Inspect auth",
                "status": "running",
                "mode": "background",
                "transcript_ref": "agents/subrun-1/transcript.jsonl",
                "result_ref": "agents/subrun-1/result.json",
                "last_event": "reading files",
            }
        )
        session_id = pilot.app.store.session_id

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([]), resume_session=session_id).run_test() as pilot:
        dock = pilot.app.query_one(SubagentDock)
        assert dock.display
        assert [item.sub_run_id for item in dock.subagents] == ["subrun-1"]
        assert dock.subagents[0].status == "paused"
        widget = dock.query_one(SubagentDockRow)
        assert widget.subagent.sub_run_id == "subrun-1"
        assert not dock.query(SubagentRunWidget)

        await pilot.app._handle_agent_event(
            "subagent_finished",
            {
                "run_id": "run-1",
                "sub_run_id": "subrun-1",
                "agent": "explore",
                "status": "ok",
                "summary": "Subagent explore ok: done",
                "result_ref": "agents/subrun-1/result.json",
            },
        )
        await pilot.pause()

        assert pilot.app._subagents["subrun-1"].status == "completed"
        assert not dock.display
        assert not dock.query(SubagentDockRow)
        await pilot.app._open_subagent_detail("subrun-1")
        await pilot.pause()
        assert pilot.app.query_one(SubagentDetailView).display
        assert pilot.app.query_one(SubagentDetailView).subagent.sub_run_id == "subrun-1"
        await pilot.app._cmd_dock("subagents")
        assert pilot.app._subagent_dock_collapsed is True
        await pilot.app._cmd_dock("none")
        assert pilot.app._workspace_dock_hidden is True


@pytest.mark.asyncio
async def test_task_block_reuses_keyed_rows_and_dock_hides_completed(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event(
            "subagent_task_updated",
            {
                "run_id": "run-1",
                "task": {"schema_version": 2, "id": "task-1", "subject": "Inspect", "status": "ready"},
            },
        )
        await pilot.pause()

        dock = pilot.app.query_one(TaskDock)
        row = dock.query_one(TaskDockRow)
        block = pilot.app.query_one(TaskBlockWidget)
        task_row = block._rows["task-1"]

        await pilot.app._handle_agent_event(
            "subagent_task_updated",
            {
                "run_id": "run-1",
                "task": {"schema_version": 2, "id": "task-1", "subject": "Inspect", "status": "completed"},
            },
        )
        await pilot.pause()

        assert dock.tasks[0].status == TaskItemStatus.COMPLETED
        assert not dock.display
        assert "task-1" in block._rows
        assert block._rows["task-1"] is task_row


@pytest.mark.asyncio
async def test_parallel_subagent_events_update_run_summary(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event(
            "run_started",
            {"run_id": "run-1", "user_text": "parallel"},
        )
        await pilot.app._handle_agent_event(
            "parallel_subagents_started",
            {"run_id": "run-1", "task_ids": ["task-a", "task-b"]},
        )
        await pilot.app._handle_agent_event(
            "parallel_subagents_finished",
            {
                "run_id": "run-1",
                "results": [
                    {"task_id": "task-a", "status": "ok", "open_questions": []},
                    {"task_id": "task-b", "status": "ok", "open_questions": ["Need input"]},
                ],
                "skipped": [],
            },
        )
        await pilot.pause()

        run = pilot.app.query_one("#transcript", TranscriptView).runs["run-1"]
        assert run.parallel_batches[-1] == "parallel research 2/2 finished, 1 blocked"


@pytest.mark.asyncio
async def test_subagent_internal_events_render_only_in_dock_stream(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "delegate"})
        await pilot.app._handle_agent_event(
            "subagent_started",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "task": "inspect readme", "tools": ["read_file"]},
        )
        await pilot.app._handle_agent_event(
            "subagent_model_started",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "model_call": 1, "model": "fake-model"},
        )
        await pilot.app._handle_agent_event(
            "subagent_assistant_message",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "content": "I will inspect README."},
        )
        await pilot.app._handle_agent_event(
            "subagent_tool_requested",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "tool_call_id": "read-1", "name": "read_file", "arguments": {"path": "README.md"}},
        )
        await pilot.app._handle_agent_event(
            "subagent_tool_finished",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "tool_call_id": "read-1", "name": "read_file", "arguments": {"path": "README.md"}, "status": "ok", "result": "hello"},
        )
        await pilot.pause()

        run = pilot.app.query_one("#transcript", TranscriptView).runs["run-1"]
        subagent = run.subagent_runs["subrun-1"]
        assert subagent.collapsed
        assert subagent.messages[-1].content == "I will inspect README."
        assert subagent.tool_steps["read-1"].result_excerpt == "hello"
        activity = pilot.app.query_one(ActivityPanel)
        assert not activity.query(SubagentRunWidget)
        dock_widget = pilot.app.query_one(SubagentDock).query_one(SubagentDockRow)
        assert dock_widget.subagent.sub_run_id == "subrun-1"
        assert not pilot.app.query_one(SubagentDock).query(SubagentRunWidget)


@pytest.mark.asyncio
async def test_subagent_lifecycle_collapses_into_group(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "delegate"})
        for index, name in enumerate(["Anthropic", "OpenAI", "DeepSeek"], start=1):
            await pilot.app._handle_agent_event(
                "subagent_started",
                {
                    "run_id": "run-1",
                    "agent": "explore",
                    "sub_run_id": f"subrun-{index}",
                    "task": f"Research {name} news today",
                    "mode": "background",
                    "tools": ["mcp__tavily__search"],
                },
            )
        await pilot.pause()

        activity = pilot.app.query_one(ActivityPanel)
        group = activity.query_one(SubagentGroupWidget)
        text = str(group.content.plain if hasattr(group.content, "plain") else group.content)
        assert "explore Task - Research Anthropic news today" in text
        assert "Research Anthropic news today" in text
        assert "ctrl+x view subagents" in text
        assert not activity.query(ActivityItemWidget)

        await pilot.app._handle_agent_event(
            "subagent_finished",
            {
                "run_id": "run-1",
                "agent": "explore",
                "sub_run_id": "subrun-2",
                "task": "Research OpenAI news today",
                "status": "ok",
                "summary": "OpenAI done",
                "result_ref": "agents/subrun-2/result.json",
            },
        )
        await pilot.pause()

        text = str(group.content.plain if hasattr(group.content, "plain") else group.content)
        assert "Research OpenAI news today" in text
        assert "result ready" in text
        assert not activity.query(ActivityItemWidget)


@pytest.mark.asyncio
async def test_subagent_artifact_polling_errors_are_aggregated(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "poll"})
        await pilot.app._handle_agent_event(
            "tool_requested",
            {
                "run_id": "run-1",
                "tool_call_id": "poll-1",
                "name": "read_file",
                "arguments": {"path": "agents/subrun-1/result.json"},
                "decision": "allow",
            },
        )
        await pilot.app._handle_agent_event(
            "tool_finished",
            {
                "run_id": "run-1",
                "tool_call_id": "poll-1",
                "name": "read_file",
                "arguments": {"path": "agents/subrun-1/result.json"},
                "status": "error",
                "result": "missing",
            },
        )
        await pilot.pause()

        activity = pilot.app.query_one(ActivityPanel)
        assert activity.query_one(ToolSummaryWidget)
        assert not activity.query(ToolStepWidget)
        run = pilot.app.query_one("#transcript", TranscriptView).runs["run-1"]
        assert run.tool_stats.subagent_artifact_polls == 1


@pytest.mark.asyncio
async def test_subagent_dock_row_shows_phase_elapsed_and_handoff(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "delegate"})
        await pilot.app._handle_agent_event(
            "subagent_started",
            {
                "run_id": "run-1",
                "agent": "explore",
                "sub_run_id": "subrun-1",
                "task": "Research Gemini news today",
                "started_at": "2026-06-30T00:00:00+00:00",
            },
        )
        await pilot.app._handle_agent_event(
            "subagent_tool_started",
            {
                "run_id": "run-1",
                "agent": "explore",
                "sub_run_id": "subrun-1",
                "tool_call_id": "search-1",
                "name": "mcp__tavily__search",
                "arguments": {"query": "Gemini news"},
            },
        )
        await pilot.pause()

        row = pilot.app.query_one(SubagentDock).query_one(SubagentDockRow)
        row_text = str(row.content.plain if hasattr(row.content, "plain") else row.content)
        assert "Research Gemini news today" in row_text
        assert "MCP tavily.search" in row_text
        assert "1 toolcall" in row_text

        await pilot.app._handle_agent_event(
            "subagent_finished",
            {
                "run_id": "run-1",
                "agent": "explore",
                "sub_run_id": "subrun-1",
                "task": "Research Gemini news today",
                "status": "ok",
                "summary": "done",
                "result_ref": "agents/subrun-1/result.json",
                "completed_at": "2026-06-30T00:00:21+00:00",
            },
        )
        await pilot.pause()

        assert not pilot.app.query_one(SubagentDock).display
        group = pilot.app.query_one(ActivityPanel).query_one(SubagentGroupWidget)
        group_text = str(group.content.plain if hasattr(group.content, "plain") else group.content)
        assert "1 toolcall" in group_text
        assert "result ready" in group_text


@pytest.mark.asyncio
async def test_subagent_group_updates_worker_phase_from_stream_events(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "delegate"})
        await pilot.app._handle_agent_event(
            "subagent_started",
            {
                "run_id": "run-1",
                "agent": "explore",
                "sub_run_id": "subrun-1",
                "task": "Research Claude Code TUI",
                "mode": "background",
            },
        )
        await pilot.app._handle_agent_event(
            "subagent_tool_started",
            {
                "run_id": "run-1",
                "agent": "explore",
                "sub_run_id": "subrun-1",
                "tool_call_id": "search-1",
                "name": "search_text",
                "arguments": {"query": "SubagentGroupWidget"},
            },
        )
        await pilot.pause()

        activity = pilot.app.query_one(ActivityPanel)
        group = activity.query_one(SubagentGroupWidget)
        text = str(group.content.plain if hasattr(group.content, "plain") else group.content)
        assert "Research Claude Code TUI" in text
        assert "Search" in text
        assert "1 toolcall" in text


@pytest.mark.asyncio
async def test_subagent_dock_row_opens_child_session_detail(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "delegate"})
        await pilot.app._handle_agent_event(
            "subagent_started",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "task": "inspect readme"},
        )
        await pilot.pause()

        dock = pilot.app.query_one(SubagentDock)
        row = dock.query_one(SubagentDockRow)
        assert not dock.query(SubagentRunWidget)

        await dock.on_click(type("ClickEvent", (), {"widget": row, "stop": lambda self: None})())
        await pilot.pause()

        detail = pilot.app.query_one(SubagentDetailView)
        assert detail.display
        assert detail.subagent.sub_run_id == "subrun-1"
        assert not pilot.app.query_one("#transcript", TranscriptView).display
        assert detail.query_one(RunBlock).model.user_text == "inspect readme"
        assert not detail.query(SubagentRunWidget)

        await pilot.press("escape")
        await pilot.pause()

        assert not detail.display
        assert pilot.app.query_one("#transcript", TranscriptView).display


@pytest.mark.asyncio
async def test_ctrl_x_and_arrows_navigate_subagent_detail(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "delegate"})
        for index, task in enumerate(["inspect readme", "inspect tests"], start=1):
            await pilot.app._handle_agent_event(
                "subagent_started",
                {"run_id": "run-1", "agent": "explore", "sub_run_id": f"subrun-{index}", "task": task},
            )
        await pilot.app._handle_agent_event(
            "subagent_tool_finished",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "tool_call_id": "read-1", "name": "read_file", "status": "ok", "result": "first child result"},
        )
        await pilot.app._handle_agent_event(
            "subagent_tool_finished",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-2", "tool_call_id": "search-2", "name": "search_text", "status": "ok", "result": "second child result"},
        )
        await pilot.pause()

        await pilot.press("ctrl+x")
        await pilot.pause()

        detail = pilot.app.query_one(SubagentDetailView)
        assert detail.display
        assert detail.subagent.sub_run_id == "subrun-1"
        assert subagent_detail_run(detail).model.user_text == "inspect readme"
        assert "first child result" in subagent_detail_text(detail)

        await pilot.press("right")
        await pilot.pause()
        assert detail.subagent.sub_run_id == "subrun-2"
        assert subagent_detail_run(detail).model.user_text == "inspect tests"
        text = subagent_detail_text(detail)
        assert "second child result" in text
        assert "first child result" not in text

        await pilot.press("left")
        await pilot.pause()
        assert detail.subagent.sub_run_id == "subrun-1"


@pytest.mark.asyncio
async def test_subagent_detail_uses_runblock_status_and_tool_presentation(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "delegate"})
        await pilot.app._handle_agent_event(
            "subagent_started",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "task": "inspect readme"},
        )
        await pilot.app._handle_agent_event(
            "subagent_model_started",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "model": "deepseek"},
        )
        await pilot.app._open_subagent_detail("subrun-1")
        await pilot.pause()

        detail = pilot.app.query_one(SubagentDetailView)
        block = detail.query_one(RunBlock)
        assert "Thinking" in str(block._agent_status_text()) or "Thought" in str(block._agent_status_text())
        assert block.model.user_text == "inspect readme"

        await pilot.app._handle_agent_event(
            "subagent_tool_started",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "tool_call_id": "shell-1", "name": "run_shell", "arguments": {"command": "pytest"}},
        )
        await pilot.pause()

        block = detail.query_one(RunBlock)
        assert "Running Shell" in str(block._agent_status_text())
        tool = detail.query_one(ToolStepWidget)
        assert "Shell" in widget_content_text(tool.query_one(".tool-summary"))


@pytest.mark.asyncio
async def test_agents_show_opens_child_session_detail(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        sub_dir = pilot.app.store.agents_dir / "agent-restored"
        sub_dir.mkdir(parents=True)
        events = [
            {"type": "message", "payload": {"role": "assistant", "content": "restored summary"}, "created_at": "now"},
            {"type": "message", "payload": {"role": "tool", "name": "read_file", "tool_call_id": "read-1", "content": "restored tool result"}, "created_at": "now"},
        ]
        (sub_dir / "transcript.jsonl").write_text("\n".join(json.dumps(item) for item in events), encoding="utf-8")
        pilot.app.store.upsert_agent_record(
            {
                "agent_id": "agent-restored",
                "agent_name": "explore",
                "task": "restore child",
                "status": "completed",
                "transcript_ref": "agents/agent-restored/transcript.jsonl",
                "result_ref": "agents/agent-restored/result.json",
            }
        )

        await pilot.app._cmd_agents("show agent-restored")
        await pilot.pause()

        detail = pilot.app.query_one(SubagentDetailView)
        assert detail.display
        assert detail.subagent.sub_run_id == "agent-restored"
        assert detail.subagent.task == "restore child"
        assert subagent_detail_run(detail).model.user_text == "restore child"
        assert not detail.query(SubagentRunWidget)
        text = subagent_detail_text(detail)
        assert "restored summary" in text
        assert "restored tool result" in text


@pytest.mark.asyncio
async def test_subagent_stream_does_not_refresh_main_transcript(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "delegate"})
        transcript = pilot.app.query_one("#transcript", TranscriptView)
        calls: list[str] = []
        original_refresh = transcript.refresh_run

        def spy_refresh(run_id: str) -> None:
            calls.append(run_id)
            original_refresh(run_id)

        transcript.refresh_run = spy_refresh  # type: ignore[method-assign]
        await pilot.app._handle_agent_event(
            "subagent_started",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "task": "inspect readme"},
        )
        await pilot.app._handle_agent_event(
            "subagent_assistant_message",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "content": "detail"},
        )
        await pilot.pause()

        assert calls == ["run-1"]
        assert pilot.app._subagents["subrun-1"].messages[-1].content == "detail"


@pytest.mark.asyncio
async def test_live_subagent_stream_refreshes_child_view_not_parent_transcript(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "delegate"})
        await pilot.app._handle_agent_event(
            "subagent_started",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "task": "inspect readme"},
        )
        await pilot.app._open_subagent_detail("subrun-1")
        await pilot.pause()

        await pilot.app._handle_agent_event(
            "subagent_assistant_message",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "content": "child says hi"},
        )
        await pilot.app._handle_agent_event(
            "subagent_tool_finished",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "tool_call_id": "read-1", "name": "read_file", "status": "ok", "result": "child tool result"},
        )
        await pilot.pause()

        detail = pilot.app.query_one(SubagentDetailView)
        text = subagent_detail_text(detail)
        assert not detail.query(SubagentRunWidget)
        assert detail.query_one(RunBlock).model.assistant_messages == ["child says hi"]
        assert "child says hi" in text
        assert "child tool result" in text
        assert not pilot.app.query_one("#transcript", TranscriptView).display
        assert not pilot.app.query_one(ActivityPanel).query(SubagentRunWidget)


@pytest.mark.asyncio
async def test_subagent_stream_does_not_force_open_after_manual_collapse(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "delegate"})
        await pilot.app._handle_agent_event(
            "subagent_started",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "task": "inspect readme"},
        )
        await pilot.pause()

        subagent = pilot.app.query_one("#transcript", TranscriptView).runs["run-1"].subagent_runs["subrun-1"]
        subagent.collapsed = True
        subagent.user_toggled = True
        await pilot.app._handle_agent_event(
            "subagent_assistant_message",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "content": "new detail"},
        )
        await pilot.pause()

        run = pilot.app.query_one("#transcript", TranscriptView).runs["run-1"]
        subagent = run.subagent_runs["subrun-1"]
        assert subagent.collapsed
        assert subagent.user_toggled


@pytest.mark.asyncio
async def test_subagent_dock_reuses_keyed_row_for_stream_updates(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "delegate"})
        await pilot.app._handle_agent_event(
            "subagent_started",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "task": "inspect readme"},
        )
        await pilot.pause()

        dock = pilot.app.query_one(SubagentDock)
        row = dock.query_one(SubagentDockRow)

        await pilot.app._handle_agent_event(
            "subagent_tool_finished",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "subrun-1", "tool_call_id": "read-1", "name": "read_file", "status": "ok", "result": "hello"},
        )
        await pilot.pause()

        assert dock.query_one(SubagentDockRow) is row
        assert row.subagent.tool_count == 1


@pytest.mark.asyncio
async def test_minor_successful_tools_roll_up_into_summary(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "inspect"})
        for tool_call_id, name, arguments in [
            ("list-1", "list_dir", {"path": "."}),
            ("glob-1", "glob_files", {"path": ".", "pattern": "*.py"}),
            ("read-1", "read_file", {"path": "README.md"}),
        ]:
            await pilot.app._handle_agent_event(
                "tool_requested",
                {"run_id": "run-1", "tool_call_id": tool_call_id, "name": name, "arguments": arguments, "decision": "allow"},
            )
            await pilot.app._handle_agent_event(
                "tool_finished",
                {"run_id": "run-1", "tool_call_id": tool_call_id, "name": name, "arguments": arguments, "status": "ok", "result": "ok"},
            )
        await pilot.pause()

        activity = pilot.app.query_one(ActivityPanel)
        assert activity.query_one(ToolSummaryWidget)
        assert not activity.query(ToolStepWidget)
        run = pilot.app.query_one("#transcript", TranscriptView).runs["run-1"]
        assert run.tool_stats.summary() == "Read 1 files · listed 1 dirs · globbed 1 patterns"


@pytest.mark.asyncio
async def test_minor_tool_widget_is_removed_after_successful_aggregation(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "inspect"})
        await pilot.app._handle_agent_event(
            "tool_requested",
            {"run_id": "run-1", "tool_call_id": "read-1", "name": "read_file", "arguments": {"path": "README.md"}, "decision": "allow"},
        )
        await pilot.pause()

        activity = pilot.app.query_one(ActivityPanel)
        assert activity.query_one(ToolStepWidget)

        await pilot.app._handle_agent_event(
            "tool_finished",
            {"run_id": "run-1", "tool_call_id": "read-1", "name": "read_file", "arguments": {"path": "README.md"}, "status": "ok", "result": "ok"},
        )
        await pilot.pause()

        assert activity.query_one(ToolSummaryWidget)
        assert not activity.query(ToolStepWidget)


@pytest.mark.asyncio
async def test_failed_read_tool_stays_visible(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "inspect"})
        await pilot.app._handle_agent_event(
            "tool_requested",
            {"run_id": "run-1", "tool_call_id": "read-1", "name": "read_file", "arguments": {"path": "missing.md"}, "decision": "allow"},
        )
        await pilot.app._handle_agent_event(
            "tool_finished",
            {"run_id": "run-1", "tool_call_id": "read-1", "name": "read_file", "arguments": {"path": "missing.md"}, "status": "error", "result": "missing"},
        )
        await pilot.pause()

        assert pilot.app.query_one(ActivityPanel).query_one(ToolStepWidget)


@pytest.mark.asyncio
async def test_subagent_panel_lazy_loads_agent_transcript(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        sub_dir = pilot.app.store.agents_dir / "agent-restored"
        sub_dir.mkdir(parents=True)
        events = [
            {"type": "message", "payload": {"role": "assistant", "content": "restored summary"}, "created_at": "now"},
            {"type": "message", "payload": {"role": "tool", "name": "read_file", "tool_call_id": "read-1", "content": "restored tool result"}, "created_at": "now"},
        ]
        (sub_dir / "transcript.jsonl").write_text("\n".join(json.dumps(item) for item in events), encoding="utf-8")
        await pilot.app._handle_agent_event("run_started", {"run_id": "run-1", "user_text": "restore"})
        await pilot.app._handle_agent_event(
            "subagent_started",
            {"run_id": "run-1", "agent": "explore", "sub_run_id": "agent-restored", "task": "restore"},
        )
        run = pilot.app.query_one("#transcript", TranscriptView).runs["run-1"]
        subagent = run.subagent_runs["agent-restored"]
        subagent.messages.clear()
        subagent.tool_steps.clear()
        subagent.tool_order.clear()

        await pilot.app._load_subagent_transcript(subagent)

        assert subagent.transcript_loaded
        assert subagent.messages[-1].content == "restored summary"
        assert subagent.tool_steps["read-1"].result_excerpt == "restored tool result"


@pytest.mark.asyncio
async def test_resume_restores_task_snapshot(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        pilot.app.store.append_task_event({"schema_version": 2, "id": "task-1", "subject": "Inspect", "status": "completed", "evidence": [{"type": "note", "summary": "done"}]})
        session_id = pilot.app.store.session_id

    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([]), resume_session=session_id).run_test() as pilot:
        assert "1/1 completed" in pilot.app._task_status_text()
