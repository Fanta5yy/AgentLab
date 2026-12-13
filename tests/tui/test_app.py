from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.cells import cell_len
from rich.console import Console
from textual.containers import VerticalScroll
from textual.widgets import Input, Static

from agentlab.core.models import AgentEvent
from agentlab.providers.base import ProviderResponse
from agentlab.providers.connections import OPENAI_PROVIDER_ID, CredentialResolution
from agentlab.runtime.dispatch import PromptSubmission, QueueItem
from agentlab.session.models import RewindCandidate, SessionEvent
from agentlab.session.session import SessionRuntime
from agentlab.shell.analysis import ShellParserDiagnostic
from agentlab.storage import PromptHistoryStore, StoragePaths
from agentlab.tui.adapters import Region
from agentlab.tui.app import AgentLabApp
from agentlab.tui.controllers import PromptHistoryNavigator
from agentlab.tui.decisions import DecisionKind
from agentlab.tui.handlers import jobs, rewind
from agentlab.tui.overlays import SecondaryOverlayHost
from agentlab.tui.palette import palette_for
from agentlab.tui.state import (
    AgentViewState,
    AppState,
    CompactionProgressState,
    ComposerMode,
    ThemeName,
    TranscriptKind,
)
from agentlab.tui.widgets.activity import ActivityPane
from agentlab.tui.widgets.composer import PromptEditor, PromptFrame
from agentlab.tui.widgets.panes import AgentPanel, CompletionMenu, TwoLineFooter, WorkspacePane
from agentlab.tui.widgets.transcript import (
    TranscriptEntryWidget,
    TranscriptView,
    _render_compaction_complete_divider,
    _render_compaction_progress_divider,
    compact_progress_for_state,
    compact_progress_percent,
)
from agentlab.workspace.diff import build_diff_set, build_file_diff
from tests.conftest import FakeProvider, FakeTurn


@pytest.mark.asyncio
async def test_app_mounts_kimi_ordered_shell_and_submits_prompt(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([FakeTurn(content="hello")]))
    async with app.run_test(size=(80, 24)) as pilot:
        assert [widget.id for widget in app.screen.children] == ["transcript", "lower-chrome", "completion-menu"]
        assert [widget.id for widget in app.query_one("#lower-chrome").children] == [
            "live-activity", "workspace-pane", "queue-pane", "composer-slot", "secondary-overlay", "agent-panel", "two-line-footer"
        ]
        editor = app.query_one(PromptEditor)
        editor.load_text("say hi")
        await pilot.press("enter")
        for _ in range(20):
            await pilot.pause(0.05)
            if app.current_task is None:
                break

        entries = list(app.state.transcript.entries.values())
        assert any(entry.kind == TranscriptKind.USER and entry.content == "say hi" for entry in entries)
        assert any(entry.kind == TranscriptKind.ASSISTANT and entry.content == "hello" for entry in entries)


@pytest.mark.asyncio
async def test_missing_provider_key_is_reported_inside_tui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "agentlab.runtime.engine.resolve_api_key",
        lambda *_args, **_kwargs: CredentialResolution(None, "missing"),
    )
    app = AgentLabApp(cwd=tmp_path)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        messages = [entry.content for entry in app.state.transcript.entries.values()]
        assert any("Provider is not configured" in message for message in messages)
        assert app.query_one(SecondaryOverlayHost).current is not None
        assert app.query_one(SecondaryOverlayHost).current.title == "Providers"


@pytest.mark.asyncio
async def test_model_picker_uses_global_search_and_plaintext_key_input(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test(size=(80, 24)) as pilot:
        app._open_model_picker()
        host = app.query_one(SecondaryOverlayHost)
        assert host.current is not None
        assert host.current.kind == "model_picker"
        assert any("Official OpenAI" in item.label for item in host.current.items)
        await pilot.pause()
        search = app.query_one("#secondary-overlay-filter", Input)
        assert search.has_focus
        await pilot.press("g", "p", "t")
        assert host.current.filter_text == "gpt"

        app._open_secret(OPENAI_PROVIDER_ID)
        await pilot.pause()
        assert host.current is not None
        assert host.current.title == "Configure OpenAI API key"
        key_input = app.query_one("#secondary-overlay-question", Input)
        assert key_input.password is False
        await pilot.press("a")
        assert key_input.value == "a"


@pytest.mark.asyncio
async def test_shell_parser_diagnostic_is_shown_at_startup_and_in_doctor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "agentlab.shell.analysis.shell_parser_diagnostic",
        lambda: ShellParserDiagnostic("tree_sitter_bash", False, "tree_sitter_unavailable"),
    )
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        footer = app.query_one(TwoLineFooter)
        secondary = footer.query_one("#footer-secondary", Static)
        assert "Shell AST parser unavailable" in secondary.render().plain
        assert not any("Shell AST parser is unavailable" in entry.content for entry in app.state.transcript.entries.values())

        assert await app.commands.execute("/doctor")
        doctor_messages = [entry.content for entry in app.state.transcript.entries.values()]
        assert any("shell AST parser: unavailable (tree_sitter_unavailable); run uv sync" in message for message in doctor_messages)
        assert any(
            "sandbox:" in message
            and "shell environment:" in message
            and "sandbox network:" in message
            and "ignored untrusted sandbox settings:" in message
            for message in doctor_messages
        )


@pytest.mark.asyncio
async def test_user_prompt_uses_a_full_width_role_surface_and_compact_marker(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(80, 24)) as pilot:
        await app._on_runtime_event("run_started", {"run_id": "run", "user_text": "Inspect the TUI"})
        await pilot.pause()

        entry = next(item for item in app.state.transcript.entries.values() if item.kind == TranscriptKind.USER)
        widget = app.query_one(TranscriptView).widgets[entry.id]
        colors = palette_for(app.state)
        console = Console(width=80, record=True, file=StringIO())
        console.print(widget.render()._renderable)

        assert widget.has_class("entry-user")
        assert widget.styles.background.hex == colors.user_surface
        assert console.export_text().lstrip().startswith("› Inspect the TUI")


@pytest.mark.asyncio
async def test_provider_failure_is_visible_in_the_mounted_transcript(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test(size=(80, 24)) as pilot:
        await app._on_runtime_event("run_started", {"run_id": "run", "user_text": "hello"})
        await app._on_runtime_event(
            "run_failed",
            {
                "run_id": "run",
                "error": "Error code: 402 - {'error': {'message': 'Insufficient Balance'}}",
            },
        )
        await pilot.pause()

        entry = app.state.transcript.entries["run:status:run_failed"]
        widget = app.query_one(TranscriptView).widgets[entry.id]
        console = Console(width=80, record=True, file=StringIO())
        console.print(widget._render_entry(entry))

        rendered = console.export_text()
        assert "✗ Run failed" in rendered
        assert "Provider balance is insufficient" in rendered


@pytest.mark.asyncio
async def test_expanded_activity_group_uses_execution_surface(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    payload = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "read-1",
        "name": "Read",
        "arguments": {"file_path": "README.md"},
        "status": "ok",
        "result": "first line",
    }
    async with app.run_test(size=(80, 24)):
        await app._on_runtime_event("run_started", {"run_id": "run", "user_text": "Inspect README"})
        await app._on_runtime_event("tool_requested", payload)
        await app._on_runtime_event("tool_finished", payload)
        group = next(entry for entry in app.state.transcript.entries.values() if entry.kind == TranscriptKind.ACTIVITY_GROUP)

        await app.action_toggle_details()

        widget = app.query_one(TranscriptView).widgets[group.id]
        assert widget.has_class("details-expanded")
        assert widget.styles.background.hex == palette_for(app.state).execution_surface


@pytest.mark.asyncio
async def test_fresh_session_renders_two_column_welcome_panel(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, model="test-model", provider=FakeProvider([]))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        console = Console(width=100, record=True, file=StringIO())
        console.print(app.query_one("#entry-welcome", TranscriptEntryWidget).render()._renderable)
        welcome = console.export_text()

        assert "Welcome back!" in welcome
        assert "█ ●  ● █" in welcome
        assert "Tips for getting started" in welcome
        assert "Run /init" in welcome
        assert "More controls" in welcome
        assert "Shift+Tab changes permission mode." in welcome
        assert "test-model" in welcome
        assert "auto mode" in welcome


@pytest.mark.asyncio
async def test_shift_tab_uses_claude_code_mode_labels_and_colors(tmp_path: Path) -> None:
    from agentlab.security.models import PermissionMode

    app = AgentLabApp(cwd=tmp_path, model="test-model", provider=FakeProvider([]), permission_mode=PermissionMode.DEFAULT)
    async with app.run_test(size=(100, 30)) as pilot:
        footer = app.query_one(TwoLineFooter)
        primary = footer.query_one("#footer-primary", Static)

        assert "default" not in primary.render().plain
        await pilot.press("shift+tab")
        assert app.state.footer.mode == "acceptEdits"
        assert "⏵⏵ accept edits on" in primary.render().plain
        assert "Color(184, 163, 230)" in str(primary.render().spans)

        await pilot.press("shift+tab")
        assert app.state.footer.mode == "plan"
        assert "⏸ plan mode on" in primary.render().plain
        assert "Color(127, 200, 169)" in str(primary.render().spans)

        await pilot.press("shift+tab")
        assert app.state.footer.mode == "auto"
        assert "⏵⏵ auto mode on" in primary.render().plain
        assert "Color(230, 184, 106)" in str(primary.render().spans)


@pytest.mark.asyncio
async def test_theme_picker_lists_named_themes_and_applies_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agentlab.tui.app.TuiConfig.save", lambda self: tmp_path / "tui.toml")
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test() as pilot:
        assert await app.commands.execute("/theme")
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        assert overlay.active
        assert overlay.current is not None and overlay.current.kind == "theme"
        assert [item.value for item in overlay.current.items] == [name.value for name in ThemeName]
        overlay.close_all(cancelled=True)
        await pilot.pause()

        for name in ThemeName:
            assert await app.commands.execute("/theme " + name.value)
            assert app.tui_config.theme == name
            assert app.state.theme.name == name
            assert app.theme == f"agentlab-{name.value}"


@pytest.mark.asyncio
async def test_theme_picker_previews_then_reverts_or_commits_every_theme_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agentlab.tui.app.TuiConfig.save", lambda self: tmp_path / "tui.toml")
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    original_theme = app.tui_config.theme
    original_syntax = app.tui_config.syntax_highlighting

    async with app.run_test() as pilot:
        assert await app.commands.execute("/theme")
        await pilot.press("down")
        await pilot.press("ctrl+t")
        await pilot.pause()
        assert app.state.theme.name != original_theme
        assert app.state.theme.syntax_highlighting != original_syntax
        assert app.tui_config.theme == original_theme
        assert app.tui_config.syntax_highlighting == original_syntax

        await pilot.press("escape")
        await pilot.pause()
        assert app.state.theme.name == original_theme
        assert app.state.theme.syntax_highlighting == original_syntax

        assert await app.commands.execute("/theme")
        await pilot.press("down")
        await pilot.press("ctrl+t")
        await pilot.press("enter")
        await pilot.pause()
        assert app.tui_config.theme == app.state.theme.name
        assert app.tui_config.syntax_highlighting == app.state.theme.syntax_highlighting


@pytest.mark.asyncio
async def test_config_syntax_toggle_persists_and_refreshes_theme_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agentlab.tui.app.TuiConfig.save", lambda self: tmp_path / "tui.toml")
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test():
        assert await app.commands.execute("/config syntax off")
        assert not app.tui_config.syntax_highlighting
        assert not app.state.theme.syntax_highlighting
        assert await app.commands.execute("/config syntax on")
        assert app.tui_config.syntax_highlighting
        assert app.state.theme.syntax_highlighting


@pytest.mark.asyncio
async def test_live_and_agent_panes_render_semantic_activity_without_workspace_duplication(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(40, 24)) as pilot:
        await app._on_runtime_event("run_started", {"run_id": "run", "user_text": "inspect"})
        await app._on_runtime_event(
            "tool_started",
            {"run_id": "run", "model_call": 1, "tool_call_id": "shell-1", "name": "Bash", "arguments": {"command": "pytest " + "x" * 120}},
        )
        await pilot.pause()

        activity = app.query_one(ActivityPane)
        activity.sync()
        assert activity.display
        assert "Running command" in activity.render().plain
        assert len(activity.render().plain) <= 40

        base = {
            "run_id": "run",
            "parent_tool_call_id": "shell-1",
            "agent_id": "agent-1",
            "agent_name": "explore",
            "task": "Inspect event flow",
            "background": True,
        }
        await app._on_runtime_event("agent_started", base)
        await app._on_runtime_event("agent_tool_started", {**base, "tool_call_id": "read-1", "name": "read_file", "arguments": {"path": "README.md"}})
        workspace = app.query_one(WorkspacePane)
        workspace.sync()
        assert not workspace.display

        panel = app.query_one(AgentPanel)
        panel.sync()
        assert panel.display
        assert "Reading README.md..." in panel.render().plain


@pytest.mark.asyncio
async def test_dock_agents_option_is_removed_and_task_options_still_work(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test():
        await jobs.cmd_dock(app, "agents")
        system_entries = [entry for entry in app.state.transcript.entries.values() if entry.id.startswith("system:")]
        assert system_entries[-1].content == "usage: /dock tasks|all|none|toggle"

        await jobs.cmd_dock(app, "all")
        assert app.state.workspace.pane_visible
        assert app.state.workspace.tasks_expanded


@pytest.mark.asyncio
async def test_agent_panel_navigates_routes_child_input_and_retains_viewed_terminal_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    sent: list[tuple[str, str]] = []

    async def send(agent_id: str, text: str) -> bool:
        sent.append((agent_id, text))
        return True

    monkeypatch.setattr(app.runtime, "send_subagent_message", send)
    app.store.upsert_agent_record(
        {
            "agent_id": "agent-1",
            "agent_name": "explore",
            "task": "Inspect event flow",
            "status": "running",
            "mode": "background",
            "transcript_ref": "subagents/agent-1.jsonl",
        }
    )
    base = {
        "run_id": "run",
        "agent_id": "agent-1",
        "agent_name": "explore",
        "task": "Inspect event flow",
        "background": True,
    }

    async with app.run_test(size=(100, 30)) as pilot:
        await app._on_runtime_event("agent_started", base)
        panel = app.query_one(AgentPanel)
        assert panel.display
        assert "↓ to manage" in panel.render().plain

        await pilot.press("down")
        assert app.state.navigation.agent_panel_active
        assert app.state.navigation.selected_subagent_id == ""
        await pilot.press("down")
        assert app.state.navigation.selected_subagent_id == "agent-1"
        await pilot.press("enter")
        assert app.state.navigation.view == "agent"
        assert app.state.navigation.viewed_subagent_id == "agent-1"

        editor = app.query_one(PromptEditor)
        editor.load_text("Prioritize README.md")
        await pilot.press("enter")
        assert sent == [("agent-1", "Prioritize README.md")]

        await app.runtime.emit("agent_finished", {**base, "status": "ok", "summary": "Done"})
        assert panel.display
        assert "completed" in panel.render().plain
        assert app.state.navigation.view == "agent"
        await pilot.press("escape")
        assert app.state.navigation.view == "main"


@pytest.mark.asyncio
async def test_bare_slash_opens_command_completions(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.press("/")
        await pilot.pause()

        assert app.state.composer.completion_kind == "slash"
        assert any(item["value"] == "/help " for item in app.state.composer.completion_items)
        menu = app.query_one(CompletionMenu)
        frame = app.query_one(PromptFrame)
        editor = app.query_one(PromptEditor)
        footer = app.query_one(TwoLineFooter)
        assert menu.parent is app.screen
        assert menu.region.height == CompletionMenu.VISIBLE_ITEMS
        assert menu.region.bottom == frame.region.y
        assert menu.region.bottom <= footer.region.y
        assert menu.region.y >= 0
        assert menu.region.right <= app.size.width
        assert frame.display
        assert editor.display
        assert editor.has_focus
        assert menu.display
        assert menu.render().plain.strip()
        assert len(menu.render().plain.splitlines()) == CompletionMenu.VISIBLE_ITEMS
        assert "/agents" in menu.render().plain

        for _ in range(CompletionMenu.VISIBLE_ITEMS - 1):
            await pilot.press("down")
        await pilot.pause()

        initial_window = menu.render().plain
        assert app.state.composer.completion_index == CompletionMenu.VISIBLE_ITEMS - 1
        assert app.state.composer.completion_items[0]["label"] in initial_window

        await pilot.press("down")
        await pilot.pause()

        selected = app.state.composer.completion_items[app.state.composer.completion_index]["label"]
        rendered = menu.render().plain
        assert f"❯ {selected}" in rendered
        assert app.state.composer.completion_items[0]["label"] not in rendered


@pytest.mark.asyncio
async def test_bare_slash_submission_ignores_selected_command_completion(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.press("/")
        await pilot.pause()

        app.state.composer.completion_index = next(
            index
            for index, item in enumerate(app.state.composer.completion_items)
            if item["command_name"] == "btw"
        )
        await pilot.press("enter")
        await pilot.pause()

        assert app.query_one(PromptEditor).text == "/"
        assert app.state.footer.notice == "Choose a command with Tab or continue typing"
        assert not app.query_one(SecondaryOverlayHost).active


@pytest.mark.asyncio
async def test_completion_overlay_reanchors_for_multiline_input_and_narrow_layout(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(80, 24)) as pilot:
        await app._on_runtime_event(
            "task_listed",
            {"tasks": [{"id": "task-1", "subject": "Inspect overlay", "status": "in_progress"}]},
        )
        app.state.queue.items.append(QueueItem(PromptSubmission("queued prompt", "queued prompt")))
        app.state.footer.busy = True
        await app._refresh_regions(Region.WORKSPACE | Region.QUEUE | Region.FOOTER)
        await pilot.press("/")
        await pilot.pause()

        editor = app.query_one(PromptEditor)
        menu = app.query_one(CompletionMenu)
        frame = app.query_one(PromptFrame)
        assert menu.region.bottom == frame.region.y

        await pilot.press("shift+enter")
        await pilot.pause()
        assert frame.region.height > 3
        assert menu.region.bottom == frame.region.y

        await pilot.resize_terminal(40, 16)
        await pilot.pause()
        assert menu.region.height == CompletionMenu.VISIBLE_ITEMS
        assert menu.region.y >= 0
        assert menu.region.bottom == frame.region.y
        assert editor.has_focus


@pytest.mark.asyncio
async def test_short_transcript_flows_and_long_transcript_preserves_lower_chrome(tmp_path: Path) -> None:
    short = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with short.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        transcript = short.query_one(TranscriptView)
        lower = short.query_one("#lower-chrome")
        assert lower.region.y == transcript.region.bottom
        assert lower.region.bottom == 24

    long = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with long.run_test(size=(80, 24)) as pilot:
        for index in range(40):
            await long._on_runtime_event("run_started", {"run_id": f"run-{index}", "user_text": f"message {index}"})
            await long._on_runtime_event("run_finished", {"run_id": f"run-{index}"})
        await pilot.pause()
        transcript = long.query_one(TranscriptView)
        lower = long.query_one("#lower-chrome")
        assert lower.region.y == transcript.region.bottom
        assert lower.region.bottom == 24
        assert transcript.max_scroll_y > 0


@pytest.mark.asyncio
async def test_layout_reflows_decision_queue_tasks_and_resize(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(80, 24)) as pilot:
        await app._on_runtime_event(
            "task_listed",
            {
                "tasks": [
                    {"id": "task-1", "subject": "Inspect", "status": "in_progress"},
                    {"id": "task-2", "subject": "Verify", "status": "pending"},
                ]
            },
        )
        app.state.queue.items.extend(
            [QueueItem(PromptSubmission("queued prompt", "queued prompt")), QueueItem(PromptSubmission("echo hi", "echo hi", shell=True))]
        )
        app.state.footer.busy = True
        await app._refresh_regions(Region.WORKSPACE | Region.QUEUE | Region.FOOTER)
        await pilot.pause()

        lower = app.query_one("#lower-chrome")
        footer = app.query_one("#two-line-footer")
        assert lower.region.y >= 0
        assert lower.region.bottom <= 24
        assert footer.region.bottom <= 24

        decision_task = asyncio.create_task(app.broker.request_user_input({"question": "Continue?"}))
        await pilot.pause()
        await pilot.resize_terminal(40, 16)
        await pilot.pause()

        assert lower.region.y >= 0
        assert lower.region.bottom <= 16
        assert footer.region.bottom <= 16
        await app.broker.cancel_all()
        await decision_task


def test_workspace_restore_keeps_replayed_agent_metrics(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    app.store.upsert_agent_record(
        {"agent_id": "agent-1", "agent_name": "explore", "task": "inspect", "status": "completed"}
    )
    app.state.workspace.agents["agent-1"] = AgentViewState(
        id="agent-1",
        name="explore",
        task="inspect",
        phase="completed",
        tool_count=3,
        input_tokens=120,
        output_tokens=30,
        duration_ms=4200,
    )
    app.state.workspace.agent_order.append("agent-1")

    app._restore_workspace()

    restored = app.state.workspace.agents["agent-1"]
    assert restored.tool_count == 3
    assert restored.tokens == 150
    assert restored.duration_ms == 4200
    assert app.state.workspace.agent_order == ["agent-1"]


@pytest.mark.asyncio
async def test_streaming_updates_existing_transcript_widget(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        await app._on_runtime_event("run_started", {"run_id": "run", "user_text": "hello"})
        await app._on_runtime_event("assistant_delta", {"run_id": "run", "model_call": 1, "delta": "a"})
        await pilot.pause(0.06)
        view = app.query_one(TranscriptView)
        widget = view.widgets["run:model:1:assistant"]

        await app._on_runtime_event("assistant_delta", {"run_id": "run", "model_call": 1, "delta": "b"})
        await pilot.pause(0.06)

        assert view.widgets["run:model:1:assistant"] is widget
        assert app.state.transcript.entries["run:model:1:assistant"].content == "ab"


@pytest.mark.asyncio
async def test_workspace_transaction_renders_one_inline_tool_diff(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    file = build_file_diff(path="example.py", before="value = old\n", after="value = new\n")
    review = build_diff_set(source="tool_preview", files=[file]).to_payload()
    tool = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "write-1",
        "name": "Write",
        "arguments": {"file_path": "example.py", "content": "value = new\n"},
        "diff_preview": review,
    }
    transaction = {
        "run_id": "run",
        "transaction_id": "transaction-1",
        "tool_call_id": "write-1",
        "name": "Write",
        "files_modified": ["example.py"],
        "diff_review": review,
    }

    async with app.run_test(size=(100, 30)) as pilot:
        await app._on_runtime_event("run_started", {"run_id": "run", "user_text": "Update the example"})
        await app._on_runtime_event("workspace_change_prepared", {k: v for k, v in transaction.items() if k != "transaction_id"})
        await app._on_runtime_event("tool_requested", tool)
        await app._on_runtime_event("tool_started", tool)
        await app._on_runtime_event("tool_finished", {**tool, "status": "ok", "result": "Updated file"})
        await app._on_runtime_event("workspace_change_committed", transaction)
        await app._on_runtime_event("workspace_change_committed", transaction)
        await pilot.pause()

        view = app.query_one(TranscriptView)
        tool_ids = [entry_id for entry_id in view.widgets if entry_id.endswith("tool:write-1")]
        assert tool_ids == ["run:model:1:tool:write-1"]
        assert not any(entry_id.startswith("run:workspace:") for entry_id in view.widgets)

        console = Console(width=100, record=True, file=StringIO())
        widget = view.widgets[tool_ids[0]]
        console.print(widget._render_entry(app.state.transcript.entries[tool_ids[0]]))
        rendered = console.export_text()
        assert rendered.count("Write (path: example.py) · +1 -1 lines") == 1
        assert "Update (example.py)" not in rendered
        assert "example.py  +1 -1" not in rendered
        assert "@@" not in rendered


@pytest.mark.asyncio
async def test_active_exploration_keeps_widget_identity_and_renders_live_child_hint(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        await app._on_runtime_event("run_started", {"run_id": "run", "user_text": "inspect"})
        await app._on_runtime_event(
            "assistant_progress",
            {"run_id": "run", "model_call": 1, "content": "I will inspect the project."},
        )
        payload = {
            "run_id": "run",
            "model_call": 1,
            "tool_call_id": "read",
            "name": "Read",
            "arguments": {"file_path": "README.md"},
        }
        await app._on_runtime_event("tool_requested", payload)
        await pilot.pause()
        view = app.query_one(TranscriptView)
        group_id = "run:model:1:activity:0"
        widget = view.widgets[group_id]
        await app._on_runtime_event(
            "tool_progress",
            {"run_id": "run", "tool_call_id": "read", "name": "Read", "progress": {"message": "README.md"}},
        )
        await pilot.pause(0.12)

        assert view.widgets[group_id] is widget
        assert not any(key.startswith("entry-run-model-0") for key in view.widgets)
        assert "⎿ README.md" in widget.render().plain


@pytest.mark.asyncio
async def test_approval_lifecycle_keeps_one_exploration_widget_for_later_tools(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        await app._on_runtime_event("run_started", {"run_id": "run", "user_text": "inspect"})
        await app._on_runtime_event(
            "assistant_progress",
            {"run_id": "run", "model_call": 1, "content": "I will inspect the project."},
        )
        shell = {
            "run_id": "run",
            "model_call": 1,
            "tool_call_id": "shell",
            "name": "Bash",
            "arguments": {"command": "ls"},
            "decision": "ask",
        }
        await app._on_runtime_event("tool_requested", shell)
        await pilot.pause()
        view = app.query_one(TranscriptView)
        group_id = "run:model:1:activity:0"
        widget = view.widgets[group_id]

        for event_type, payload in (
            ("permission_requested", shell),
            ("tool_started", shell),
            ("tool_finished", {**shell, "status": "ok"}),
            ("tool_requested", {"run_id": "run", "model_call": 1, "tool_call_id": "glob", "name": "Glob", "arguments": {"pattern": "**/*.py"}}),
            ("tool_requested", {"run_id": "run", "model_call": 1, "tool_call_id": "read", "name": "Read", "arguments": {"file_path": "README.md"}}),
        ):
            await app._on_runtime_event(event_type, payload)
            await pilot.pause()
            assert view.widgets[group_id] is widget

        assert [entry_id for entry_id in view.widgets if ":activity:" in entry_id] == [group_id]
        assert "run:model:1:tool:shell" not in view.widgets
        assert "run:model:1:tool:glob" not in view.widgets
        assert "run:model:1:tool:read" not in view.widgets


@pytest.mark.asyncio
async def test_ctrl_o_collapses_and_expands_read_group_members(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        await app._on_runtime_event("run_started", {"run_id": "run", "user_text": "read"})
        await app._on_runtime_event(
            "thinking_message",
            {"run_id": "run", "model_call": 1, "content": "I will inspect both files."},
        )
        for index, path in enumerate(("a.py", "b.py")):
            payload = {
                "run_id": "run",
                "model_call": 1,
                "tool_call_id": f"read-{index}",
                "name": "read_file",
                "arguments": {"path": path},
                "status": "ok",
                "result": path,
            }
            await app._on_runtime_event("tool_requested", payload)
            await app._on_runtime_event("tool_finished", payload)
        await pilot.pause()

        group_id = "run:model:1:activity:0"
        widget = app.query_one(TranscriptView).widgets[group_id]
        assert isinstance(widget, TranscriptEntryWidget)
        initial = widget._render_entry(app.state.transcript.entries[group_id]).plain
        assert "read 2 files" in initial
        assert "a.py" not in initial
        assert "ctrl+o to expand" not in initial
        assert "run:model:1:thinking" not in app.query_one(TranscriptView).widgets

        await app.action_toggle_details()
        expanded = widget._render_entry(app.state.transcript.entries[group_id])
        console = Console(width=100, record=True, file=StringIO())
        console.print(expanded)
        expanded_text = console.export_text()
        assert "I will inspect both files." in expanded_text
        assert "∴ Thinking" in expanded_text
        assert expanded_text.index("I will inspect both files.") < expanded_text.index("● Read")
        assert "a.py" in expanded_text

        await app.action_toggle_details()
        collapsed = widget._render_entry(app.state.transcript.entries[group_id])
        assert "ctrl+o to expand" not in collapsed.plain
        assert "a.py" not in collapsed.plain


@pytest.mark.asyncio
async def test_compaction_uses_execution_summary_and_markdown_details(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(100, 28)) as pilot:
        await app._on_runtime_event(
            "compaction_finished",
            {
                "run_id": "run",
                "compaction_id": "compact-1",
                "summary_markdown": "```markdown\n# Handoff\n\n- **Continue** with `tests`\n\n| Key | Value |\n| --- | --- |\n| status | ready |\n```",
                "duration_ms": 17_200,
                "messages_summarized": 12,
                "before_tokens": 14_000,
                "after_tokens": 1_600,
                "active_tokens_before": 14_000,
                "active_tokens_after": 1_600,
                "effective_context_window_tokens": 800_000,
                "tokens_freed": 12_400,
                "direction": "full",
            },
        )
        await pilot.pause()

        widget = app.query_one(TranscriptView).widgets["compaction:compact-1"]
        collapsed = widget._render_entry(app.state.transcript.entries["compaction:compact-1"]).plain
        assert "Compacted" in collapsed
        assert "13.7k / 781.2k (2%) → 1.6k / 781.2k (0%)" in collapsed
        assert "Replaced history" not in collapsed
        assert "previous compact summary" not in collapsed

        await pilot.press("ctrl+o")
        assert "details-expanded" in widget.classes
        assert widget.styles.background.hex == palette_for(app.state).execution_surface
        expanded_renderable = widget._render_entry(app.state.transcript.entries["compaction:compact-1"])
        console = Console(width=100, record=True, file=StringIO())
        console.print(expanded_renderable)
        expanded = console.export_text()
        assert "Summary" in expanded
        assert "Handoff" in expanded
        assert "Continue with tests" in expanded
        assert "status" in expanded
        assert "12 messages summarized" in expanded
        assert "completed in 17s" in expanded
        assert "freed 12.1k tokens" in expanded
        assert "Replaced history" not in expanded
        assert "previous compact summary" not in expanded

        # The expanded surface has horizontal padding. Its divider must fit
        # the resulting content box, and the summary remains a Rich Markdown
        # renderable rather than falling back to its source markers.
        rendered_lines = [widget.render_line(row).text for row in range(widget.size.height)]
        assert "Compacted" in rendered_lines[0]
        assert rendered_lines[1].lstrip().startswith("⎿ Summary")
        assert not any(line.lstrip().startswith(("# ", "## ", "- **")) for line in rendered_lines)


@pytest.mark.asyncio
async def test_compaction_click_and_partial_labels_share_execution_summary(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(100, 28)) as pilot:
        for compaction_id, direction, expected in (
            ("compact-from", "from", "Compacted from here"),
            ("compact-up-to", "up_to", "Compacted up to here"),
        ):
            await app._on_runtime_event(
                "compaction_finished",
                {
                    "run_id": "run",
                    "compaction_id": compaction_id,
                    "direction": direction,
                    "before_tokens": 2_600,
                    "after_tokens": 600,
                    "effective_context_window_tokens": 10_000,
                    "summary_markdown": "## Summary\n\n- Continue safely.",
                },
            )
            widget = app.query_one(TranscriptView).widgets[f"compaction:{compaction_id}"]
            assert expected in widget._render_entry(app.state.transcript.entries[f"compaction:{compaction_id}"]).plain

        first = app.query_one(TranscriptView).widgets["compaction:compact-from"]
        await first.on_click()
        await pilot.pause()
        assert app.state.transcript.entries["compaction:compact-from"].expanded
        assert "details-expanded" in first.classes


def test_compact_progress_curve_matches_claude_code() -> None:
    assert compact_progress_percent(0) == 0
    assert compact_progress_percent(7.5) == 8
    assert compact_progress_percent(90) == 63
    assert compact_progress_percent(9_000) == 95


def test_compact_completion_interpolates_to_100_percent() -> None:
    progress = CompactionProgressState(
        started_at=100.0,
        phase="completing",
        completion_started_at=107.5,
        completion_from_percent=8,
        completion_visible_until=107.98,
    )

    assert compact_progress_for_state(progress, 107.5) == 8
    assert compact_progress_for_state(progress, 107.66) == 54
    assert compact_progress_for_state(progress, 107.82) == 100


@pytest.mark.asyncio
async def test_compact_completion_stays_visible_through_the_100_percent_hold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(100, 28)) as pilot:
        await app._on_runtime_event("full_compact_start", {"run_id": "run", "compaction_id": "compact-1"})
        progress_widget = app.query_one(TranscriptView).widgets["compaction:compact-1"]
        await progress_widget.on_click()
        await pilot.pause()
        assert not app.state.transcript.entries["compaction:compact-1"].expanded
        await app._on_runtime_event("full_compact_end", {"run_id": "run"})
        await app._on_runtime_event(
            "context_compacted",
            {"run_id": "run", "compaction_id": "compact-1", "summary": "done", "before_tokens": 2_600, "after_tokens": 600},
        )
        assert [entry_id for entry_id in app.state.transcript.order if entry_id.startswith("compaction:")] == ["compaction:compact-1"]
        progress = app.state.live.compaction
        assert progress is not None
        widget = app.query_one(TranscriptView).widgets["compaction:compact-1"]

        monkeypatch.setattr(
            "agentlab.tui.widgets.transcript.monotonic",
            lambda: progress.completion_visible_until - 0.01,
        )
        widget._refresh_compaction_presentation()
        assert "100%" in widget._render_entry(app.state.transcript.entries["compaction:compact-1"]).plain

        monkeypatch.setattr(
            "agentlab.tui.widgets.transcript.monotonic",
            lambda: progress.completion_visible_until + 0.01,
        )
        widget._refresh_compaction_presentation()
        assert app.state.live.compaction is None
        assert not app.state.transcript.entries["compaction:compact-1"].streaming
        assert "Compacted" in widget._render_entry(app.state.transcript.entries["compaction:compact-1"]).plain
        await pilot.pause()


@pytest.mark.parametrize("theme", [ThemeName.CLAUDE, ThemeName.CODEX, ThemeName.KIMI])
def test_compact_dividers_fit_widths_and_use_theme_semantic_colors(theme: ThemeName) -> None:
    state = AppState()
    state.theme.name = theme
    colors = palette_for(state)
    metadata = {
        "before_tokens": 14_000,
        "after_tokens": 1_600,
        "effective_context_window_tokens": 800_000,
    }
    progress = CompactionProgressState(input_tokens=14_000, effective_context_window_tokens=800_000)

    wide = _render_compaction_complete_divider("Compacted", metadata, width=120, colors=colors)
    medium = _render_compaction_complete_divider("Compacted", metadata, width=80, colors=colors)
    narrow = _render_compaction_complete_divider("Compacted", metadata, width=40, colors=colors)
    progress_line = _render_compaction_progress_divider(progress, width=40, colors=colors)
    wide_progress_line = _render_compaction_progress_divider(progress, width=120, colors=colors)

    assert "/ 781.2k" in wide.plain
    assert "(2%) → 1.6k (0%)" in medium.plain
    assert "13.7k→1.6k · 2%→0%" in narrow.plain
    assert "Compacting conversation" in progress_line.plain
    assert all(cell_len(line.plain) <= width for line, width in ((wide, 120), (medium, 80), (narrow, 40), (progress_line, 40)))
    assert any(colors.primary in str(span.style) for span in wide.spans)
    assert any(colors.primary in str(span.style) for span in wide_progress_line.spans)
    assert any(colors.text_muted in str(span.style) for span in wide_progress_line.spans)


@pytest.mark.asyncio
async def test_manual_compact_runs_in_background_and_renders_claude_style_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class GatedCompactionProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__([])
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def complete_compaction(self, messages, *, model, run_config=None):
            self.compaction_requests.append({"messages": messages, "model": model, "run_config": run_config})
            self.entered.set()
            await self.release.wait()
            return ProviderResponse("## Summary\n- Continue the task.", [])

    provider = GatedCompactionProvider()
    app = AgentLabApp(cwd=tmp_path, provider=provider)
    monkeypatch.setattr("agentlab.tui.events.monotonic", lambda: 1_000.0)
    async with app.run_test(size=(100, 28)) as pilot:
        app.store.append_message({"role": "user", "content": "old request"})
        app.store.append_message({"role": "assistant", "content": "old response"})
        assert await app.commands.execute("/compact")
        await asyncio.wait_for(provider.entered.wait(), timeout=1)
        assert app.current_task is not None
        assert app.runtime.busy
        assert app.state.live.compaction is not None

        monkeypatch.setattr("agentlab.tui.widgets.transcript.monotonic", lambda: 1_007.5)
        compaction_id = app.state.live.compaction.compaction_id
        widget = app.query_one(TranscriptView).widgets[f"compaction:{compaction_id}"]
        rendered = widget._render_entry(app.state.transcript.entries[f"compaction:{compaction_id}"]).plain
        assert "Compacting conversation" in rendered
        assert "8%" in rendered
        assert rendered.startswith("━") or rendered.startswith("─")
        assert "compact_progress" not in [event.payload.get("event") for event in app.store.load() if event.type == "runtime_event"]

        provider.release.set()
        for _ in range(20):
            await pilot.pause(0.05)
            if app.current_task is None:
                break
        assert app.current_task is None
        assert any(entry.kind == TranscriptKind.COMPACTION for entry in app.state.transcript.entries.values())


@pytest.mark.asyncio
async def test_compact_progress_preserves_status_and_percent_in_narrow_terminal(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(40, 16)) as pilot:
        await app._on_runtime_event(
            "full_compact_start",
            {"run_id": "compact-run", "compaction_id": "compact-1", "before_tokens": 2_600},
        )
        await pilot.pause()
        widget = app.query_one(TranscriptView).widgets["compaction:compact-1"]
        rendered = widget._render_entry(app.state.transcript.entries["compaction:compact-1"]).plain

        assert "Compacting conversation" in rendered
        assert "%" in rendered
        assert "Tip:" not in rendered
        assert "\n" not in rendered


@pytest.mark.asyncio
async def test_decision_replaces_composer_and_restores_draft_focus(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        editor = app.query_one(PromptEditor)
        editor.load_text("draft to preserve")
        decision_task = asyncio.create_task(app.broker.request_user_input({"question": "Continue?"}))
        await pilot.pause()

        assert app.broker.current is not None
        assert app.broker.current.kind == DecisionKind.QUESTION
        assert not editor.display
        request_id = app.broker.current.id
        await app.broker.resolve(request_id, {"answer": "yes", "selected": "yes"})
        assert await decision_task == {"answer": "yes", "selected": "yes"}
        await pilot.pause()

        assert editor.display
        assert editor.text == "draft to preserve"
        assert editor.has_focus


@pytest.mark.asyncio
async def test_question_panel_renders_questions_array(tmp_path: Path) -> None:
    from agentlab.tui.decisions import DecisionRequest
    from agentlab.tui.widgets.decisions import DecisionPanel, _question_payloads

    payload = {
        "questions": [
            {"question": "Stack?", "header": "Stack", "options": [{"label": "Rust"}, {"label": "Go"}]},
            {"question": "Features?", "options": [{"label": "Auth"}, {"label": "Cache"}, {"label": "Logging"}], "multiSelect": True},
        ]
    }
    request = DecisionRequest(id="q1", kind=DecisionKind.QUESTION, payload=payload)
    assert len(_question_payloads(payload)) == 2

    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        del pilot
        panel = app.query_one(DecisionPanel)
        panel._questions = _question_payloads(payload)

        # First question is single-select: options are pick actions, no back.
        panel._q_index = 0
        panel._selections = {}
        title, body, actions = panel._question_view(request)
        assert title == "Question 1/2"
        assert "[Stack]" in body
        labels = [label for label, _ in actions]
        assert "Rust" in labels and "Go" in labels
        assert ("Rust", "pick") in actions
        assert not any(action == "toggle" for _, action in actions)
        assert not any(label == "← Previous question" for label, _ in actions)

        # Second question is multi-select: toggle actions, confirm, and back.
        panel._q_index = 1
        title, body, actions = panel._question_view(request)
        assert title == "Question 2/2"
        assert any(action == "toggle" for _, action in actions)
        assert ("Confirm selection", "confirm") in actions
        assert any(label == "← Previous question" for label, _ in actions)

        # Selections are reflected as toggle markers.
        panel._selections = {1: ["Auth"]}
        _, _, actions = panel._question_view(request)
        assert any(label == "✓ Auth" for label, _ in actions)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["1", "enter"])
async def test_question_keyboard_answers_all_questions_and_resumes_agent(tmp_path: Path, key: str) -> None:
    from agentlab.providers.base import ToolCall
    from agentlab.tui.widgets.decisions import DecisionPanel

    questions = [
        {"question": text, "options": [{"label": first}, {"label": "Other"}]}
        for text, first in [("Database?", "H2"), ("UI?", "Thymeleaf"), ("Entity?", "User")]
    ]
    provider = FakeProvider([
        FakeTurn(tool_calls=[ToolCall("ask", "AskUserQuestion", {"questions": questions})]),
        FakeTurn(tool_calls=[ToolCall("write", "Write", {"file_path": str(tmp_path / "done.txt"), "content": "confirmed"})]),
        FakeTurn(content="done"),
    ])
    app = AgentLabApp(cwd=tmp_path, provider=provider)
    async with app.run_test(size=(100, 35)) as pilot:
        app.query_one(PromptEditor).load_text("Create the project")
        await pilot.press("enter")
        for _ in range(30):
            await pilot.pause(0.02)
            if app.broker.current is not None:
                break
        panel = app.query_one(DecisionPanel)
        assert panel.has_focus
        for index in range(3):
            assert panel._q_index == index
            await pilot.press(key)
            await pilot.pause()
        for _ in range(30):
            await pilot.pause(0.02)
            if app.current_task is None:
                break
        assert app.broker.current is None
        assert (tmp_path / "done.txt").read_text() == "confirmed"
        answers = next(item for item in provider.requests[1]["messages"] if item.get("tool_call_id") == "ask")
        assert all(label in answers["content"] for label in ("H2", "Thymeleaf", "User"))
        assert app.query_one(PromptEditor).has_focus


@pytest.mark.asyncio
async def test_question_custom_answer_keeps_digits_and_continues_to_next_question(tmp_path: Path) -> None:
    from textual.widgets import TextArea

    from agentlab.tui.widgets.decisions import DecisionPanel

    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(100, 35)) as pilot:
        task = asyncio.create_task(app.broker.request_user_input({"questions": [
            {"question": "Port?", "options": [{"label": "8080"}, {"label": "8090"}]},
            {"question": "Database?", "options": [{"label": "H2"}, {"label": "MySQL"}]},
        ]}))
        await pilot.pause()
        await pilot.press("3")
        await pilot.pause()
        assert app.query_one("#decision-editor", TextArea).has_focus
        await pilot.press("8", "0", "8", "1", "enter")
        await pilot.pause()
        panel = app.query_one(DecisionPanel)
        assert panel._q_index == 1 and panel.has_focus
        assert not task.done()
        await pilot.press("enter")
        result = await asyncio.wait_for(task, 1)
        assert result["questions"] == [
            {"question": "Port?", "selected": [], "answer": "8081"},
            {"question": "Database?", "selected": ["H2"], "answer": "H2"},
        ]


@pytest.mark.asyncio
async def test_question_multiselect_and_back_preserve_answers(tmp_path: Path) -> None:
    from agentlab.tui.widgets.decisions import DecisionPanel

    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        task = asyncio.create_task(app.broker.request_user_input({"questions": [
            {"question": "Features?", "options": [{"label": "A"}, {"label": "B"}], "multiSelect": True},
            {"question": "Stack?", "options": [{"label": "Java"}, {"label": "Go"}]},
        ]}))
        await pilot.pause()
        await pilot.press("1", "2", "3")
        await pilot.pause()
        panel = app.query_one(DecisionPanel)
        assert panel._q_index == 1
        await pilot.press("4")  # Back is after options and custom input.
        await pilot.pause()
        assert panel._q_index == 0
        assert panel._selections[0] == ["A", "B"]
        await pilot.press("3", "enter")
        result = await asyncio.wait_for(task, 1)
        assert result["questions"][0]["selected"] == ["A", "B"]
        assert result["questions"][1]["answer"] == "Java"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_first", [False, True])
async def test_transcript_refresh_serializes_mounts_when_visible_rows_change(tmp_path: Path, monkeypatch, cancel_first: bool) -> None:
    from agentlab.tui.state import TranscriptEntry

    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        view = app.query_one(TranscriptView)
        transcript = app.state.transcript
        transcript.entries.clear()
        transcript.order.clear()
        transcript.presentation = type(transcript.presentation)()
        await view.sync()
        entered = asyncio.Event()
        release = asyncio.Event()
        mount = view.mount

        async def delayed_mount(*args, **kwargs):
            entered.set()
            await release.wait()
            return await mount(*args, **kwargs)

        monkeypatch.setattr(view, "mount", delayed_mount)
        transcript.upsert(TranscriptEntry(id="first", kind=TranscriptKind.ASSISTANT, content="first"))
        first = asyncio.create_task(view.sync())
        await asyncio.wait_for(entered.wait(), 1)
        if cancel_first:
            first.cancel()
        transcript.order.clear()
        transcript.upsert(TranscriptEntry(id="second", kind=TranscriptKind.ASSISTANT, content="second"))
        second = asyncio.create_task(view.sync())
        release.set()
        results = await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 2)
        assert (isinstance(results[0], asyncio.CancelledError) if cancel_first else results[0] is None)
        assert results[1] is None
        await pilot.pause()
        assert list(view.widgets) == ["second"]
        assert view.widgets["second"] in view.children


@pytest.mark.asyncio
async def test_model_entering_plan_updates_runtime_footer_and_can_switch_back_to_auto(tmp_path: Path) -> None:
    from agentlab.providers.base import ToolCall
    from agentlab.security.models import PermissionMode

    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([
        FakeTurn(tool_calls=[ToolCall("plan", "EnterPlanMode", {})]), FakeTurn(content="plan ready"),
    ]))
    async with app.run_test() as pilot:
        app.query_one(PromptEditor).load_text("Create a plan")
        await pilot.press("enter")
        for _ in range(30):
            await pilot.pause(0.02)
            if app.current_task is None:
                break
        assert app.runtime.permission_mode == app.agent.permission_mode == PermissionMode.PLAN
        assert app.state.footer.mode == "plan"
        await pilot.press("shift+tab")
        assert app.runtime.permission_mode == app.agent.permission_mode == PermissionMode.AUTO
        assert app.state.footer.mode == "auto"
        assert app.store.latest_plan().status == "suspended"


@pytest.mark.asyncio
async def test_external_editor_updates_draft_on_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        editor = app.query_one(PromptEditor)
        editor.load_text("before")
        app.tui_config.editor = "fake-editor --wait"
        monkeypatch.setattr(app, "suspend", lambda: nullcontext())

        def fake_run(argv, **_: object):
            Path(argv[-1]).write_text("after", encoding="utf-8")
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr("agentlab.tui.app.subprocess.run", fake_run)
        await app.action_external_editor()
        await pilot.pause()

        assert editor.text == "after"
        assert app.state.footer.notice == "Draft updated from editor"


@pytest.mark.asyncio
async def test_external_editor_failure_preserves_draft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        editor = app.query_one(PromptEditor)
        editor.load_text("keep this")
        app.tui_config.editor = "fake-editor"
        monkeypatch.setattr(app, "suspend", lambda: nullcontext())
        monkeypatch.setattr("agentlab.tui.app.subprocess.run", lambda *args, **kwargs: SimpleNamespace(returncode=1))

        await app.action_external_editor()
        await pilot.pause()

        assert editor.text == "keep this"
        assert "draft preserved" in app.state.footer.notice


@pytest.mark.asyncio
async def test_empty_ctrl_up_recalls_latest_queued_message(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        app.state.queue.items.extend(
            [
                QueueItem(PromptSubmission("first", "first")),
                QueueItem(PromptSubmission("second", "second")),
            ]
        )
        editor = app.query_one(PromptEditor)
        editor.focus()
        await pilot.press("ctrl+up")
        await pilot.pause()

        assert editor.text == "second"
        assert [item.submission.display_text for item in app.state.queue.items] == ["first"]


@pytest.mark.asyncio
async def test_background_completions_are_batched_without_creating_user_entries(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([FakeTurn(content="Processed completed workers.")]))
    async with app.run_test() as pilot:
        for agent_id in ("agent-1", "agent-2"):
            await app.runtime.emit(
                "agent_finished",
                {
                    "run_id": "parent",
                    "agent_id": agent_id,
                    "agent_name": "research",
                    "background": True,
                    "status": "ok",
                    "result": {"headline": f"{agent_id} done"},
                },
            )
        for _ in range(30):
            await pilot.pause(0.05)
            if app.current_task is None and not app.runtime.dispatch.pending:
                break

        notifications = [
            message
            for message in app.store.messages()
            if message.get("metadata", {}).get("source") == "background_agent_notification"
        ]
        assert len(notifications) == 1
        assert len(json.loads(notifications[0]["content"])["workers"]) == 2
        assert not [entry for entry in app.state.transcript.entries.values() if entry.kind == TranscriptKind.USER and not entry.content]


@pytest.mark.asyncio
async def test_only_background_shell_job_completion_adds_a_system_notification(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    payload = {
        "job_id": "bash-123",
        "status": "failed",
        "return_code": 1,
        "output_ref": "artifacts/log",
    }

    async with app.run_test() as pilot:
        await app._on_runtime_event("shell_job_completed", payload)
        await pilot.pause()
        assert not any(entry.content.startswith("Shell job bash-123") for entry in app.state.transcript.entries.values())

        await app._on_runtime_event("shell_job_completed", {**payload, "backgrounded": True})
        await pilot.pause()
        assert [
            entry.content
            for entry in app.state.transcript.entries.values()
            if entry.content.startswith("Shell job bash-123")
        ] == ["Shell job bash-123 failed; exit=1; output=artifacts/log"]


@pytest.mark.asyncio
async def test_background_completion_debounce_includes_late_same_burst_worker(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([FakeTurn(content="Processed completed workers.")]))
    async with app.run_test() as pilot:
        for agent_id in ("agent-1", "agent-2"):
            await app.runtime.emit(
                "agent_finished",
                {"agent_id": agent_id, "agent_name": "research", "background": True, "status": "ok"},
            )
            if agent_id == "agent-1":
                await pilot.pause(0.35)

        await pilot.pause(0.25)
        assert not [
            message
            for message in app.store.messages()
            if message.get("metadata", {}).get("source") == "background_agent_notification"
        ]

        for _ in range(20):
            await pilot.pause(0.05)
            if app.current_task is None and not app.runtime.dispatch.pending:
                break

        notification = next(
            message
            for message in app.store.messages()
            if message.get("metadata", {}).get("source") == "background_agent_notification"
        )
        assert {worker["agent_id"] for worker in json.loads(notification["content"])["workers"]} == {"agent-1", "agent-2"}


@pytest.mark.asyncio
async def test_background_completion_waits_for_queued_user_submission(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([FakeTurn(content="User request handled."), FakeTurn(content="Background handled.")]))
    async with app.run_test() as pilot:
        async with app.runtime.turn():
            assert await app.submissions.submit("user request") == "queued"
            await app.runtime.emit("agent_finished", {
                "agent_id": "agent-1", "agent_name": "research", "background": True,
                "status": "ok", "result": {"headline": "done"},
            })
            await pilot.pause(0.55)
            assert app.runtime.dispatch.pending
            assert not app.store.messages()
        for _ in range(30):
            await pilot.pause(0.05)
            if app.current_task is None and not app.runtime.dispatch.pending:
                break
        assert app.store.messages()[0]["content"] == "user request"

        assert any(
            message.get("metadata", {}).get("source") == "background_agent_notification"
            for message in app.store.messages()
        )


@pytest.mark.asyncio
async def test_session_switch_clears_old_background_completion_mailbox(tmp_path: Path) -> None:
    target = SessionRuntime(tmp_path)
    target.append_message({"role": "user", "content": "target session"})
    target.close()
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        await app.runtime.emit(
            "agent_finished",
            {"agent_id": "agent-1", "agent_name": "research", "background": True, "status": "ok"},
        )
        assert await app.commands.execute("/resume " + target.session_id)
        await pilot.pause()

        assert app.store.session_id == target.session_id
        assert not app.runtime.dispatch.pending
        assert app.runtime.dispatch._timer is None


@pytest.mark.asyncio
async def test_resume_panel_switches_to_selected_session_and_replays_its_history(tmp_path: Path) -> None:
    previous = SessionRuntime(tmp_path)
    previous.append_message({"role": "user", "content": "previous work"})
    previous.append_message({"role": "assistant", "content": "previous answer"})
    previous.close()
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test() as pilot:
        app.store.append_message({"role": "user", "content": "current work"})
        editor = app.query_one(PromptEditor)
        editor.load_text("/resume")
        await pilot.press("enter")
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        assert overlay.active
        assert overlay.current is not None and overlay.current.kind == "resume"
        assert app.query_one(TranscriptView).is_mounted

        await pilot.press("enter")
        for _ in range(20):
            await pilot.pause(0.05)
            if app.store.session_id == previous.session_id:
                break

        entries = list(app.state.transcript.entries.values())
        assert app.store.session_id == previous.session_id
        assert any(entry.kind == TranscriptKind.USER and entry.content == "previous work" for entry in entries)
        assert any(entry.kind == TranscriptKind.ASSISTANT and entry.content == "previous answer" for entry in entries)
        assert not any(entry.kind == TranscriptKind.USER and entry.content == "current work" for entry in entries)


@pytest.mark.asyncio
async def test_new_alias_creates_a_fresh_session_without_completion_enter(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test() as pilot:
        old_session_id = app.store.session_id
        app.store.append_message({"role": "user", "content": "old conversation"})
        editor = app.query_one(PromptEditor)
        editor.load_text("/new")
        await pilot.press("enter")
        for _ in range(20):
            await pilot.pause(0.05)
            if app.store.session_id != old_session_id:
                break

        assert app.store.session_id != old_session_id
        assert not any(entry.kind == TranscriptKind.USER and entry.content == "old conversation" for entry in app.state.transcript.entries.values())


@pytest.mark.asyncio
async def test_rename_without_title_returns_focus_to_command_input(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        assert await app.commands.execute("/rename")
        await pilot.pause()
        assert app.query_one(PromptEditor).text == "/rename "
        assert app.query_one(PromptEditor).has_focus


@pytest.mark.asyncio
async def test_double_escape_opens_rewind_screen_when_idle_and_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    candidate = RewindCandidate("cp-1", "m-1", "e-1", "make change", "2026-01-01T00:00:00Z", 1, 1, 0, 0, True)
    monkeypatch.setattr(app.runtime, "list_rewind_candidates", lambda: [candidate])
    async with app.run_test() as pilot:
        await pilot.press("escape")
        assert "Press Esc again" in app.state.footer.notice
        await pilot.press("escape")
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        assert overlay.active
        assert overlay.current is not None and overlay.current.kind == "rewind"
        await pilot.press("escape")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("replay_input", "mode", "expected_mode"),
    [
        ("retry @src/config.py", "conversation", ComposerMode.PROMPT),
        ("/review auth", "conversation", ComposerMode.PROMPT),
        ("!git status --short", "both", ComposerMode.SHELL),
    ],
)
async def test_conversation_rewind_prefills_the_composer_without_submitting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replay_input: str,
    mode: str,
    expected_mode: ComposerMode,
) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    calls: list[tuple[str, str]] = []

    async def fake_rewind(target: str, *, mode: str) -> dict[str, object]:
        calls.append((target, mode))
        return {"checkpoint_id": target, "transaction_id": "", "replay_input": replay_input}

    monkeypatch.setattr(app.runtime, "rewind", fake_rewind)
    async with app.run_test() as pilot:
        await rewind.run_rewind(app, "checkpoint-1", mode)
        await pilot.pause()

        editor = app.query_one(PromptEditor)
        assert editor.text == replay_input
        assert editor.has_focus
        assert app.state.composer.mode == expected_mode
        assert app.current_task is None

    assert calls == [("checkpoint-1", mode)]


@pytest.mark.asyncio
async def test_code_only_rewind_does_not_prefill_the_composer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async def fake_rewind(target: str, *, mode: str) -> dict[str, object]:
        return {"checkpoint_id": target, "transaction_id": "", "replay_input": "must stay hidden"}

    monkeypatch.setattr(app.runtime, "rewind", fake_rewind)
    async with app.run_test() as pilot:
        await rewind.run_rewind(app, "checkpoint-1", "code")
        await pilot.pause()

        assert app.query_one(PromptEditor).text == ""
        assert app.state.composer.draft == ""


@pytest.mark.asyncio
async def test_rewind_candidates_and_scope_match_claude_code_menu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    candidate = RewindCandidate("cp-1", "m-1", "e-1", "make change", "2026-01-01T00:00:00Z", 1, 1, 0, 0, True)
    calls: list[tuple[str, str]] = []

    async def compact(*, direction: str, pivot_message_id: str, **_: object) -> SessionEvent:
        calls.append((direction, pivot_message_id))
        return SessionEvent(
            "compact_boundary",
            {"compaction_id": f"partial-{direction}", "direction": direction, "summary": "partial summary"},
            "2026-01-01T00:00:00Z",
        )

    monkeypatch.setattr(app.runtime, "list_rewind_candidates", lambda: [candidate])
    monkeypatch.setattr(app.runtime, "compact", compact)
    async with app.run_test() as pilot:
        await pilot.press("escape")
        await pilot.press("escape")
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        assert overlay.current is not None and overlay.current.kind == "rewind"
        assert overlay.current.selected == 1
        assert overlay.current.candidates[-1].checkpoint_id == ""
        await pilot.press("up")
        await pilot.press("enter")
        await pilot.pause()
        assert overlay.current is not None and overlay.current.kind == "rewind_confirm"
        assert [item.label for item in overlay.current.items] == [
            "Restore code and conversation",
            "Restore conversation",
            "Restore code",
            "Summarize from here",
            "Never mind",
        ]

        await rewind.select_rewind_action(app, "summarize")
        for _ in range(20):
            await pilot.pause(0.05)
            if app.current_task is None:
                break

    assert calls == [("from", "m-1")]


@pytest.mark.asyncio
async def test_rewind_without_code_changes_hides_code_scopes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    candidate = RewindCandidate("cp-1", "m-1", "e-1", "inspect", "2026-01-01T00:00:00Z", 0, 0, 0, 0, False)
    monkeypatch.setattr(app.runtime, "list_rewind_candidates", lambda: [candidate])
    async with app.run_test() as pilot:
        await rewind.open_rewind_candidates(app)
        overlay = app.query_one(SecondaryOverlayHost)
        assert overlay.current is not None and overlay.current.kind == "rewind"
        assert overlay.current.selected == 1
        await pilot.press("up")
        await pilot.press("enter")
        await pilot.pause()

        assert overlay.current is not None and overlay.current.kind == "rewind_confirm"
        assert [item.label for item in overlay.current.items] == [
            "Restore conversation",
            "Summarize from here",
            "Never mind",
        ]
        assert not any(item.disabled for item in overlay.current.items)
        await pilot.press("escape")
        await pilot.pause()
        assert overlay.current is not None and overlay.current.kind == "rewind"


@pytest.mark.asyncio
async def test_rewind_overlay_restores_a_draft_without_a_duplicate_or_automatic_run(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="retried")])
    app = AgentLabApp(cwd=tmp_path, provider=provider)
    async with app.run_test() as pilot:
        message = app.store.append_message(
            {"role": "user", "content": "expanded @config.py", "metadata": {"display_text": "retry @config.py"}}
        )
        checkpoint = app.store.create_checkpoint(message, permission_mode="default")
        app.store.append_message({"role": "assistant", "content": "old result"})
        app.store.finalize_checkpoint(checkpoint.checkpoint_id)
        await app._reset_session_projection(announce_restore=False)

        await rewind.open_rewind_candidates(app)
        await pilot.pause()
        await pilot.press("up")
        await pilot.press("enter")
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        assert overlay.current is not None and overlay.current.kind == "rewind_confirm"
        await pilot.press("enter")
        await pilot.pause()

        editor = app.query_one(PromptEditor)
        assert not overlay.active
        assert editor.text == "retry @config.py"
        assert editor.has_focus
        assert app.current_task is None
        assert not app.state.live.visible
        assert not app.store.messages()
        entries = list(app.state.transcript.entries.values())
        assert not any(entry.kind == TranscriptKind.USER and entry.content == "retry @config.py" for entry in entries)
        assert not any(entry.title in {"Rewind", "AgentLab"} for entry in entries)
        assert not provider.requests

        await pilot.press("enter")
        for _ in range(20):
            await pilot.pause(0.05)
            if app.current_task is None:
                break

        assert provider.requests
        assert any(message["content"] == "retry @config.py" for message in app.store.messages())


@pytest.mark.asyncio
async def test_rewind_with_run_started_discards_ghost_header_and_busy_footer(tmp_path: Path) -> None:
    """A real run parents the user message to its run_started header. Rewinding
    past that message must drop the whole run from the active lineage so the
    restore does not replay a ghost user row or a stuck busy footer."""
    provider = FakeProvider([FakeTurn(content="retried")])
    app = AgentLabApp(cwd=tmp_path, provider=provider)
    async with app.run_test() as pilot:
        app.store.append_runtime_event(
            AgentEvent(event="run_started", run_id="run-1", payload={"user_text": "make change", "model": "test-model"})
        )
        message = app.store.append_message({"role": "user", "content": "make change"})
        checkpoint = app.store.create_checkpoint(message, permission_mode="default")
        app.store.append_message({"role": "assistant", "content": "old result"})
        app.store.append_runtime_event(
            AgentEvent(
                event="run_finished",
                run_id="run-1",
                payload={"final_text": "old result", "tool_steps": 0, "model_calls": 1, "verifications": 0, "stop_reason": "success", "usage": {}},
            )
        )
        app.store.finalize_checkpoint(checkpoint.checkpoint_id)
        await app._reset_session_projection(announce_restore=False)
        assert any(
            entry.kind == TranscriptKind.USER and entry.content == "make change"
            for entry in app.state.transcript.entries.values()
        )

        await rewind.open_rewind_candidates(app)
        await pilot.pause()
        await pilot.press("up")
        await pilot.press("enter")
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        assert overlay.current is not None and overlay.current.kind == "rewind_confirm"
        await pilot.press("enter")
        await pilot.pause()

        editor = app.query_one(PromptEditor)
        assert not overlay.active
        assert editor.text == "make change"
        assert editor.has_focus
        assert app.current_task is None
        assert not app.state.live.visible
        assert not app.state.footer.busy
        assert not app.store.messages()
        assert not any(
            event.type == "runtime_event" and event.payload.get("event") == "run_started"
            for event in app.store.load()
        )
        entries = list(app.state.transcript.entries.values())
        assert not any(entry.kind == TranscriptKind.USER and entry.content == "make change" for entry in entries)

        await pilot.press("enter")
        for _ in range(20):
            await pilot.pause(0.05)
            if app.current_task is None:
                break
        assert provider.requests


@pytest.mark.asyncio
async def test_double_escape_saves_draft_and_up_recovers_it(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    history = PromptHistoryStore(StoragePaths(tmp_path, home=tmp_path / "home"))
    app.submissions.prompt_history = history
    app.submissions.history = PromptHistoryNavigator(history)
    async with app.run_test() as pilot:
        editor = app.query_one(PromptEditor)
        editor.load_text("draft with  spaces")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.press("escape")
        await pilot.pause()
        assert editor.text == ""
        assert history.read()[-1].text == "draft with  spaces"
        await pilot.press("up")
        await pilot.pause()
        assert editor.text == "draft with  spaces"


@pytest.mark.asyncio
async def test_tab_accepts_completion_without_executing_and_stash_restores_draft(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        editor = app.query_one(PromptEditor)
        editor.load_text("/resume")
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        assert editor.text == "/resume "
        assert not app.query_one(SecondaryOverlayHost).active

        editor.load_text("draft")
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert editor.text == ""
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert editor.text == "draft"


@pytest.mark.asyncio
async def test_history_search_and_btw_remain_outside_main_transcript(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([FakeTurn(content="side answer")]))
    history = PromptHistoryStore(StoragePaths(tmp_path, home=tmp_path / "home"))
    history.append("recalled", mode="prompt", session_id="old")
    app.submissions.prompt_history = history
    app.submissions.history = PromptHistoryNavigator(history)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+r")
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        assert overlay.active
        assert overlay.current is not None and overlay.current.kind == "history"
        await pilot.press("tab")
        await pilot.pause()
        assert app.query_one(PromptEditor).text == "recalled"

        app.query_one(PromptEditor).load_text("/btw explain state")
        await pilot.pause()
        await pilot.press("enter")
        for _ in range(20):
            await pilot.pause(0.03)
            overlay = app.query_one(SecondaryOverlayHost)
            if overlay.active and overlay.current is not None and overlay.current.kind == "btw" and not overlay.current.data["busy"]:
                break
        overlay = app.query_one(SecondaryOverlayHost)
        assert overlay.active and overlay.current is not None and overlay.current.kind == "btw"
        assert "side answer" in overlay.query_one("#secondary-overlay-body").render().plain
        assert not app.store.messages()


@pytest.mark.asyncio
async def test_inline_overlay_preserves_a_transcript_row_on_narrow_terminal(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(40, 16)) as pilot:
        assert await app.commands.execute("/theme")
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        transcript = app.query_one(TranscriptView)
        assert overlay.display
        assert transcript.display
        assert transcript.region.height >= 1
        for widget in app.screen.walk_children():
            if widget.region.width == 0 or widget.region.height == 0:
                continue
            if any(isinstance(parent, VerticalScroll) for parent in widget.ancestors):
                continue
            assert widget.region.x >= 0
            assert widget.region.y >= 0
            assert widget.region.right <= 40
            assert widget.region.bottom <= 16


@pytest.mark.asyncio
async def test_vim_mode_uses_normal_keys_until_insert_mode(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        editor = app.query_one(PromptEditor)
        editor.load_text("/vim on")
        await pilot.pause()
        await pilot.press("enter")
        assert app.state.composer.vim_enabled
        assert app.state.composer.vim_mode.value == "normal"

        editor.load_text("abc")
        await pilot.press("h")
        assert editor.text == "abc"
        await pilot.press("i")
        await pilot.press("x")
        assert editor.text == "abxc"


@pytest.mark.asyncio
async def test_busy_double_escape_dispatches_force_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    calls: list[str] = []

    async def cancel() -> None:
        calls.append("cancel")

    monkeypatch.setattr(app, "action_cancel_run", cancel)
    await app.runtime._run_lock.acquire()
    try:
        async with app.run_test() as pilot:
            await pilot.press("escape")
            assert "interrupt" in app.state.footer.notice.lower()
            await pilot.press("escape")
            await pilot.pause()
            assert calls == ["cancel"]
    finally:
        app.runtime._run_lock.release()
