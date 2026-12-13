from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from textual.containers import VerticalScroll
from textual.widgets import TextArea

from agentlab.runtime.dispatch import PromptSubmission, QueueItem
from agentlab.session.models import RewindCandidate
from agentlab.tui.adapters import Region
from agentlab.tui.app import AgentLabApp
from agentlab.tui.decisions import DecisionKind, DecisionRequest
from agentlab.tui.overlays import CommandPanelItem, InlineDiff, OverlayRoute, SecondaryOverlayHost
from agentlab.tui.screens import SubagentScreen
from agentlab.tui.state import (
    AgentViewState,
    ComposerMode,
    SubagentDetail,
    ThemeMode,
    ThemeName,
    TranscriptEntry,
    TranscriptKind,
    TranscriptState,
)
from agentlab.tui.widgets.activity import ActivityPane
from agentlab.tui.widgets.composer import ComposerSlot, PromptEditor
from agentlab.tui.widgets.panes import WorkspacePane
from agentlab.tui.widgets.transcript import TranscriptView
from agentlab.workspace.diff import build_diff_set, build_file_diff
from tests.conftest import FakeProvider

SNAPSHOT_CASES = [
    ("welcome-dark-80x24", (80, 24), "agentlab-absolutely", "welcome"),
    ("welcome-light-40x16", (40, 16), "agentlab-absolutely-light", "welcome"),
    ("slash-completion-dark-120x40", (120, 40), "agentlab-absolutely", "slash_completion"),
    ("approval-light-40x16", (40, 16), "agentlab-absolutely-light", "approval"),
    ("streaming-dark-80x24", (80, 24), "agentlab-absolutely", "streaming"),
    ("plan-light-80x24", (80, 24), "agentlab-absolutely-light", "plan"),
    ("tools-dark-120x40", (120, 40), "agentlab-absolutely", "tools"),
    ("exploration-flow-dark-120x40", (120, 40), "agentlab-absolutely", "exploration_flow"),
    ("expanded-execution-dark-120x40", (120, 40), "agentlab-absolutely", "expanded_execution"),
    ("expanded-execution-light-120x40", (120, 40), "agentlab-absolutely-light", "expanded_execution"),
    ("tool-narrow-light-40x16", (40, 16), "agentlab-absolutely-light", "narrow_tool"),
    ("queue-tasks-dark-80x24", (80, 24), "agentlab-absolutely", "queue_tasks"),
    ("single-agent-dark-80x24", (80, 24), "agentlab-absolutely", "single_agent"),
    ("agent-group-light-120x40", (120, 40), "agentlab-absolutely-light", "agent_group"),
    ("agent-panel-dark-80x24", (80, 24), "agentlab-absolutely", "agent_panel"),
    ("agent-panel-light-40x16", (40, 16), "agentlab-absolutely-light", "agent_panel"),
    ("subagent-detail-light-120x40", (120, 40), "agentlab-absolutely-light", "subagent_detail"),
    ("inline-diff-dark-120x40", (120, 40), "agentlab-absolutely", "inline_diff"),
    ("inline-diff-light-120x40", (120, 40), "agentlab-absolutely-light", "inline_diff"),
    ("inline-diff-narrow-dark-40x16", (40, 16), "agentlab-absolutely", "inline_diff"),
    ("theme-picker-dark-120x40", (120, 40), "agentlab-absolutely", "theme_picker"),
    ("rewind-pane-dark-120x40", (120, 40), "agentlab-absolutely", "rewind_pane"),
    ("rewind-confirm-dark-120x40", (120, 40), "agentlab-absolutely", "rewind_confirm"),
    ("btw-pane-dark-120x40", (120, 40), "agentlab-absolutely", "btw_pane"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "size", "theme", "scenario"), SNAPSHOT_CASES)
async def test_tui_svg_snapshot(
    tmp_path: Path,
    name: str,
    size: tuple[int, int],
    theme: str,
    scenario: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for widget in ("transcript", "activity", "panes"):
        monkeypatch.setattr(f"agentlab.tui.widgets.{widget}.monotonic", lambda: 10.0)
    for reducer in ("events", "reducers.activity", "reducers.agents"):
        monkeypatch.setattr(f"agentlab.tui.{reducer}.monotonic", lambda: 10.0)
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    monkeypatch.setattr(
        app.runtime,
        "context_details",
        lambda: {
            "active_tokens": 24_000,
            "effective_window": 200_000,
            "remaining_tokens": 176_000,
            "auto_compact_threshold": 180_000,
            "last_compact_type": "none",
        },
    )
    # Slash completion normally incorporates user-local recency. Snapshots
    # must describe a stable base command catalog; ordering itself is
    # covered by command-registry tests.
    app.tui_config.recent_commands = []
    # Rewind relative timestamps depend on wall-clock time; pin them so the
    # confirm-page snapshot is deterministic.
    monkeypatch.setattr("agentlab.tui.overlays._relative_time", lambda iso: "(2 minutes ago)")
    async with app.run_test(size=size) as pilot:
        for editor in app.query(TextArea):
            editor.cursor_blink = False
        app.theme = theme
        app.state.theme.name = ThemeName.CLAUDE
        app.state.theme.resolved = ThemeMode.LIGHT if theme == "agentlab-absolutely-light" else ThemeMode.DARK
        app.state.footer.cwd = "/workspace/AgentLab"
        app.state.footer.git_branch = "main"
        app.state.footer.model = "deepseek-v4"
        app.state.footer.context_tokens = 24_000
        app.state.footer.context_window = 200_000
        welcome = app.state.transcript.entries.get("welcome")
        if welcome is not None:
            welcome.metadata.update(
                cwd="/workspace/AgentLab",
                session_id="session-fixed",
                model="deepseek-v4",
                version="0.1.0",
                mcp_summary="filesystem, docs",
            )
            welcome.touch()
        await app._refresh_regions(Region.TRANSCRIPT | Region.LIVE | Region.WORKSPACE | Region.QUEUE | Region.COMPOSER | Region.FOOTER)
        await _populate(app, scenario)
        # Drain coalesced deltas before measuring the final layout.
        await app.streaming.flush_all()
        if scenario in {"single_agent", "agent_group", "agent_panel"}:
            await pilot.pause()
            await app._refresh_regions(Region.TRANSCRIPT | Region.AGENT_PANEL | Region.LIVE)
        # 活动行的 token 追帧值依赖 sync 被调用的次数（有状态），而快照只把
        # monotonic patch 成常量。强制多跑几次让 _displayed_tokens 收敛到 target，
        # 使快照结果与 sync 次数解耦（gap<=0 后恒等）。
        pane = app.query_one(ActivityPane)
        for _ in range(50):
            pane.sync()
        await pilot.pause()
        # Snapshot the product's normal follow mode, rather than whichever
        # position Textual's deferred scroll callback happened to reach.
        app.query_one(TranscriptView).scroll_end(animate=False)
        await pilot.pause()

        for widget in app.screen.walk_children():
            if widget.region.width == 0 or widget.region.height == 0:
                continue
            if any(isinstance(parent, VerticalScroll) for parent in widget.ancestors):
                continue
            assert widget.region.x >= 0
            assert widget.region.y >= 0
            assert widget.region.right <= size[0]
            assert widget.region.bottom <= size[1]

        svg = _normalize_svg(app.export_screenshot(title=f"AgentLab {scenario}", simplify=True))

    snapshot = Path(__file__).parents[1] / "snapshots" / "tui_v2" / f"{name}.svg"
    if os.getenv("UPDATE_TUI_SNAPSHOTS") == "1":
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(svg, encoding="utf-8")
    assert snapshot.exists(), f"Missing snapshot: {snapshot}"
    assert svg == _normalize_svg(snapshot.read_text(encoding="utf-8"))


def _normalize_svg(svg: str) -> str:
    """Keep snapshots stable across whitespace and Textual's process-specific IDs."""

    svg = re.sub(r"terminal-\d+", "terminal-stable", svg)
    # Rich adds a styled newline cell to every terminal row. Its style is not
    # visible, but comes from the process-global console cache.
    svg = re.sub(
        r'<text class="terminal-stable-(?:r|style-)\d+"([^>]*)>\s*</text>',
        r'<text class="terminal-empty"\1></text>',
        svg,
    )
    # Rich allocates rN CSS classes in first-use order. Different prior
    # snapshots can change that allocation without changing any visible style.
    # Canonicalize the class names by their declarations before comparison.
    pattern = r"\.(terminal-stable-(?:r|style-)\d+) \{ ([^}]*) \}"
    declarations = {match.group(1): match.group(2) for match in re.finditer(pattern, svg)}
    # Rich's shared console can retain styles from a previous screenshot. They
    # are emitted in CSS even when no element references them, so omit them
    # before deriving the stable names.
    used_names = {
        name
        for classes in re.findall(r'class="([^"]+)"', svg)
        for name in classes.split()
        if name in declarations
    }
    used_declarations = {name: declarations[name] for name in used_names}
    styles = {
        style: f"terminal-stable-style-{index}"
        for index, style in enumerate(sorted(set(used_declarations.values())))
    }
    names = {name: styles[style] for name, style in used_declarations.items()}

    svg = re.sub(
        pattern,
        lambda match: match.group(0) if match.group(1) in used_names else "",
        svg,
    )
    svg = re.sub(
        r"terminal-stable-(?:r|style-)\d+",
        lambda match: names.get(match.group(0), match.group(0)),
        svg,
    )
    # Class references above now encode the visible style deterministically;
    # the declaration ordering itself is a Rich implementation detail.
    svg = re.sub(r"\.terminal-stable-style-\d+ \{ [^}]* \}\n?", "", svg)
    svg = _merge_terminal_background_rects(svg)
    return "\n".join(line.rstrip() for line in svg.splitlines() if line.strip()) + "\n"


_BACKGROUND_RECT = re.compile(
    r'<rect fill="([^"]+)" x="([^"]+)" y="([^"]+)" '
    r'width="([^"]+)" height="([^"]+)" shape-rendering="crispEdges"/>'
)


def _merge_terminal_background_rects(svg: str) -> str:
    """Canonicalize equivalent Rich background runs split at text boundaries."""

    def merge_run(match: re.Match[str]) -> str:
        rects = [
            (fill, float(x), float(y), float(width), float(height))
            for fill, x, y, width, height in _BACKGROUND_RECT.findall(match.group(0))
        ]
        merged: list[list[float | str]] = []
        for fill, x, y, width, height in rects:
            if merged:
                previous = merged[-1]
                if previous[0] == fill and previous[2] == y and previous[4] == height and abs(float(previous[1]) + float(previous[3]) - x) < 0.001:
                    previous[3] = float(previous[3]) + width
                    continue
            merged.append([fill, x, y, width, height])
        return "".join(
            '<rect fill="{}" x="{}" y="{}" width="{}" height="{}" shape-rendering="crispEdges"/>'.format(
                fill,
                _format_svg_number(float(x)),
                _format_svg_number(float(y)),
                _format_svg_number(float(width)),
                _format_svg_number(float(height)),
            )
            for fill, x, y, width, height in merged
        )

    return re.sub(r"(?:" + _BACKGROUND_RECT.pattern + r")+", merge_run, svg)


def _format_svg_number(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".")


async def _populate(app: AgentLabApp, scenario: str) -> None:
    if scenario == "welcome":
        return
    if scenario == "slash_completion":
        editor = app.query_one(PromptEditor)
        editor.load_text("/")
        app._update_completions("/")
        await app._refresh_regions(Region.COMPOSER)
        return
    if scenario == "streaming":
        await app._on_runtime_event("run_started", {"run_id": "run-stream", "user_text": "Explain the event flow"})
        await app._on_runtime_event("thinking_delta", {"run_id": "run-stream", "model_call": 1, "delta": "Tracing runtime events."})
        await app._on_runtime_event("assistant_delta", {"run_id": "run-stream", "model_call": 1, "delta": "The runtime emits stable events while the reducer updates one entry."})
        await app.streaming.flush_all()
        return
    if scenario == "tools":
        await app._on_runtime_event("run_started", {"run_id": "run-tools", "user_text": "Inspect the TUI implementation"})
        for index, path in enumerate(("agentlab/tui/app.py", "agentlab/tui/events.py")):
            payload = {
                "run_id": "run-tools",
                "model_call": 1,
                "tool_index": index,
                "tool_call_id": f"read-{index}",
                "name": "read_file",
                "arguments": {"path": path},
                "status": "ok",
                "result": f"Read {path}",
            }
            await app._on_runtime_event("tool_requested", payload)
            await app._on_runtime_event("tool_finished", payload)
        tasks = [
            {"id": "task-1", "subject": "Inspect layout", "status": "pending", "schema_version": 2},
            {"id": "task-2", "subject": "Summarize tools", "status": "pending", "schema_version": 2},
            {"id": "task-3", "subject": "Run tests", "status": "pending", "schema_version": 2},
        ]
        task = {
            "run_id": "run-tools",
            "model_call": 2,
            "tool_call_id": "task-1",
            "name": "TaskCreate",
            "arguments": {"tasks": tasks},
            "status": "ok",
            "result": '{"tasks": [{"schema_version": 2}], "task": {"schema_version": 2}}',
            "metadata": {"tasks": tasks, "task": tasks[0]},
        }
        await app._on_runtime_event("tool_requested", task)
        await app._on_runtime_event("tool_finished", task)
        shell = {
            "run_id": "run-tools",
            "model_call": 3,
            "tool_call_id": "shell-1",
            "name": "Bash",
            "arguments": {"command": "uv run pytest tests/tui -q"},
            "status": "running",
        }
        await app._on_runtime_event("tool_started", shell)
        return
    if scenario == "inline_diff":
        await app._on_runtime_event("run_started", {"run_id": "run-diff", "user_text": "Update the diff renderer"})
        file = build_file_diff(
            path="agentlab/tui/diff_render.py",
            before="def format_line(value):\n    return value\n\nlabel = 'old'\n",
            after="def format_line(value):\n    return value.strip()\n\nlabel = 'new'\n",
        )
        review = build_diff_set(source="tool_preview", files=[file]).to_payload()
        payload = {
            "run_id": "run-diff",
            "model_call": 1,
            "tool_call_id": "write-diff",
            "name": "write_file",
            "arguments": {"file_path": "agentlab/tui/diff_render.py"},
            "diff_preview": review,
        }
        transaction = {
            "run_id": "run-diff",
            "transaction_id": "transaction-diff",
            "tool_call_id": "write-diff",
            "name": "write_file",
            "files_modified": ["agentlab/tui/diff_render.py"],
            "diff_review": review,
        }
        await app._on_runtime_event("workspace_change_prepared", {k: v for k, v in transaction.items() if k != "transaction_id"})
        await app._on_runtime_event("tool_requested", payload)
        await app._on_runtime_event("tool_finished", {**payload, "status": "ok", "result": ""})
        await app._on_runtime_event("workspace_change_committed", transaction)
        await app._on_runtime_event("workspace_change_committed", transaction)
        app._open_inline_overlay(
            OverlayRoute("diff", "Diff review", data={"diff": InlineDiff(review, title="Diff review")})
        )
        return
    if scenario == "narrow_tool":
        await app._on_runtime_event("run_started", {"run_id": "run-narrow", "user_text": "Update one file"})
        file = build_file_diff(
            path="agentlab/tui/renderers.py",
            before="label = 'old'\n",
            after="label = 'new'\n",
        )
        review = build_diff_set(source="tool_preview", files=[file]).to_payload()
        payload = {
            "run_id": "run-narrow",
            "model_call": 1,
            "tool_call_id": "write-narrow",
            "name": "Write",
            "arguments": {"file_path": "agentlab/tui/renderers.py"},
            "diff_preview": review,
        }
        await app._on_runtime_event("tool_requested", payload)
        await app._on_runtime_event("tool_finished", {**payload, "status": "ok", "result": ""})
        return
    if scenario == "theme_picker":
        assert await app.commands.execute("/theme")
        return
    if scenario == "rewind_pane":
        app._open_inline_overlay(
            OverlayRoute(
                "rewind",
                "Rewind",
                candidates=[
                    RewindCandidate("checkpoint-new", "message-new", "event-new", "Refine the inline pane styling", "2026-07-29T10:30:00Z", 2, 14, 5, 0, True),
                    RewindCandidate("checkpoint-old", "message-old", "event-old", "Inspect session recovery", "2026-07-29T09:15:00Z", 0, 0, 0, 0, False),
                ],
            )
        )
        return
    if scenario == "rewind_confirm":
        app._open_inline_overlay(
            OverlayRoute(
                "rewind_confirm",
                "Rewind",
                items=[
                    CommandPanelItem("Restore code and conversation", value="both"),
                    CommandPanelItem("Restore conversation", value="conversation"),
                    CommandPanelItem("Restore code", value="code"),
                    CommandPanelItem("Summarize from here", value="summarize"),
                    CommandPanelItem("Never mind", value="nevermind"),
                ],
                data={
                    "candidate": RewindCandidate(
                        "checkpoint-new", "message-new", "event-new", "Refine the inline pane styling", "2026-07-29T10:30:00Z", 2, 14, 5, 0, True
                    ),
                    "checkpoint_id": "checkpoint-new",
                },
            )
        )
        return
    if scenario == "btw_pane":
        app._open_btw()
        host = app.query_one(SecondaryOverlayHost)
        host.begin_btw("Why does this pane stay outside the transcript?")
        host.append_btw_delta("It is a temporary side conversation, so its messages never enter session history or model context.")
        host.finish_btw()
        return
    if scenario == "exploration_flow":
        await app._on_runtime_event("run_started", {"run_id": "run-flow", "user_text": "Inspect the repository"})
        await app._on_runtime_event("model_completed", {"run_id": "run-flow", "model_call": 1, "duration_ms": 1200})
        await app._on_runtime_event(
            "thinking_message",
            {"run_id": "run-flow", "model_call": 1, "content": "I will inspect the repository structure before summarizing it."},
        )
        await app._on_runtime_event(
            "assistant_progress",
            {"run_id": "run-flow", "model_call": 1, "content": "I will inspect the repository structure first."},
        )
        first_tools = (
            ("shell-1", "Bash", {"command": "ls -la"}, "ok", ""),
            ("glob-1", "Glob", {"pattern": "**/*.py"}, "ok", "agentlab/tui/events.py"),
            ("read-1", "Read", {"file_path": "README.md"}, "ok", "AgentLab README"),
        )
        for index, (call_id, name, arguments, status, result) in enumerate(first_tools):
            payload = {
                "run_id": "run-flow",
                "model_call": 1,
                "tool_index": index,
                "tool_call_id": call_id,
                "name": name,
                "arguments": arguments,
                "decision": "ask" if name == "Bash" else "allow",
            }
            await app._on_runtime_event("tool_requested", payload)
            if name == "Bash":
                await app._on_runtime_event("permission_requested", payload)
            await app._on_runtime_event("tool_started", payload)
            await app._on_runtime_event("tool_finished", {**payload, "status": status, "result": result})

        await app._on_runtime_event(
            "assistant_progress",
            {"run_id": "run-flow", "model_call": 2, "content": "Now I will inspect the execution flow."},
        )
        await app._on_runtime_event("model_completed", {"run_id": "run-flow", "model_call": 2, "duration_ms": 2500})
        await app._on_runtime_event(
            "thinking_message",
            {"run_id": "run-flow", "model_call": 2, "content": "I will inspect the execution events and record any failed reads."},
        )
        second_tools = (
            ("shell-2", "Bash", {"command": "find agentlab -type f | sort"}, "ok", ""),
            ("read-2", "Read", {"file_path": "notes/missing.md"}, "error", "File not found"),
            ("read-3", "Read", {"file_path": "agentlab/tui/events.py"}, "ok", "event reducer"),
        )
        for index, (call_id, name, arguments, status, result) in enumerate(second_tools):
            payload = {
                "run_id": "run-flow",
                "model_call": 2,
                "tool_index": index,
                "tool_call_id": call_id,
                "name": name,
                "arguments": arguments,
                "decision": "ask" if name == "Bash" else "allow",
            }
            await app._on_runtime_event("tool_requested", payload)
            if name == "Bash":
                await app._on_runtime_event("permission_requested", payload)
            await app._on_runtime_event("tool_started", payload)
            await app._on_runtime_event("tool_finished", {**payload, "status": status, "result": result})
        return
    if scenario == "expanded_execution":
        await _populate(app, "exploration_flow")
        await app.action_toggle_details()
        return
    if scenario == "approval":
        await app._on_runtime_event("run_started", {"run_id": "run-approval", "user_text": "Run the focused tests"})
        request = DecisionRequest(
            "decision-fixed",
            DecisionKind.APPROVAL,
            {"tool_name": "Bash", "arguments": {"command": "uv run pytest -q", "description": "Run tests"}},
        )
        app.state.composer.mode = ComposerMode.APPROVAL
        app.query_one(ActivityPane).sync()
        app.query_one(ComposerSlot).sync(request)
        return
    if scenario == "plan":
        await app._on_runtime_event("run_started", {"run_id": "run-plan", "user_text": "Plan the TUI rewrite"})
        await app._on_runtime_event(
            "plan_proposed",
            {"run_id": "run-plan", "slug": "plan-fixed", "title": "TUI V2", "markdown": "1. Runtime boundary\n2. Pure reducer\n3. Keyed widgets"},
        )
        request = DecisionRequest(
            "plan-decision-fixed",
            DecisionKind.PLAN_REVIEW,
            {"slug": "plan-fixed", "title": "TUI V2", "markdown": "Runtime, reducer, components, verification"},
        )
        app.state.composer.mode = ComposerMode.PLAN_REVIEW
        app.query_one(ActivityPane).sync()
        app.query_one(ComposerSlot).sync(request)
        return
    if scenario == "queue_tasks":
        await app._on_runtime_event(
            "task_listed",
            {
                "tasks": [
                    {"id": "task-1", "subject": "Inspect event flow", "status": "in_progress"},
                    {"id": "task-2", "subject": "Update renderers", "status": "pending"},
                    {"id": "task-3", "subject": "Run focused tests", "status": "completed"},
                ]
            },
        )
        app.state.queue.items.extend(
            [
                QueueItem(PromptSubmission("Also inspect narrow terminals", "Also inspect narrow terminals")),
                QueueItem(PromptSubmission("uv run pytest tests/tui -q", "uv run pytest tests/tui -q", shell=True)),
            ]
        )
        app.state.footer.busy = True
        app.query_one(WorkspacePane).sync()
        await app._refresh_regions(Region.QUEUE | Region.FOOTER)
        return
    if scenario in {"single_agent", "agent_group"}:
        await app._on_runtime_event("run_started", {"run_id": "run-agents", "user_text": "Delegate the investigation"})
        count = 1 if scenario == "single_agent" else 2
        for index in range(count):
            call_id = f"agent-call-{index}"
            agent_id = f"agent-{index}"
            await app._on_runtime_event(
                "tool_requested",
                {
                    "run_id": "run-agents",
                    "model_call": 1,
                    "tool_call_id": call_id,
                    "name": "Agent",
                    "arguments": {"agent": "explore", "task": f"Inspect module {index + 1}"},
                },
            )
            base = {
                "run_id": "run-agents",
                "parent_tool_call_id": call_id,
                "agent_id": agent_id,
                "agent_name": "explore",
                "task": f"Inspect module {index + 1}",
            }
            await app._on_runtime_event("agent_started", base)
            await app._on_runtime_event(
                "agent_tool_started",
                {**base, "tool_call_id": f"read-{index}", "name": "read_file", "arguments": {"path": f"module_{index}.py"}},
            )
            await app._on_runtime_event(
                "agent_assistant_message",
                {**base, "content": f"Reviewing module_{index}.py", "model_call": 1, "usage": {"input_tokens": 400, "output_tokens": 40}},
            )
            if scenario == "agent_group" and index == 0:
                await app._on_runtime_event(
                    "agent_finished",
                    {**base, "status": "ok", "summary": "Module is stable", "tool_steps": 1, "duration_ms": 3200},
                )
        return
    if scenario == "agent_panel":
        await app._on_runtime_event("run_started", {"run_id": "run-panel", "user_text": "Delegate the investigation"})
        payload = {
            "run_id": "run-panel",
            "model_call": 1,
            "tool_call_id": "agent-panel-call",
            "name": "Agent",
            "arguments": {"agent": "explore", "task": "Inspect the event reducer"},
        }
        await app._on_runtime_event("tool_requested", payload)
        base = {
            "run_id": "run-panel",
            "parent_tool_call_id": "agent-panel-call",
            "agent_id": "agent-panel",
            "agent_name": "explore",
            "task": "Inspect the event reducer",
            "background": True,
        }
        await app._on_runtime_event("agent_started", base)
        await app._on_runtime_event(
            "agent_tool_started",
            {**base, "model_call": 1, "tool_call_id": "read-panel", "name": "read_file", "arguments": {"path": "agentlab/tui/events.py"}},
        )
        return
    if scenario == "subagent_detail":
        transcript = TranscriptState()
        transcript.upsert(TranscriptEntry("agent-fixed:user", TranscriptKind.USER, run_id="agent-fixed", content="Inspect the renderer"))
        transcript.upsert(
            TranscriptEntry(
                "agent-fixed:assistant",
                TranscriptKind.ASSISTANT,
                run_id="agent-fixed",
                content="The renderer keeps stable entry IDs and bounded previews.",
            )
        )
        detail = SubagentDetail(
            agent=AgentViewState(
                id="agent-fixed",
                name="explore",
                task="Inspect the renderer",
                phase="completed",
                tool_count=3,
                duration_ms=4200,
                input_tokens=1800,
                output_tokens=220,
                result="Renderer projection is stable.",
            ),
            transcript=transcript,
            result={"headline": "Renderer projection is stable.", "findings": ["Entries update in place."]},
        )
        app.push_screen(SubagentScreen(detail))
