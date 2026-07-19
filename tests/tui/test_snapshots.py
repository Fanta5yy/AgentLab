from __future__ import annotations

import os
from pathlib import Path

import pytest

from agentlab.tui.app import AgentLabApp
from agentlab.tui.components import ComposerSlot, WorkspacePane
from agentlab.tui.decisions import DecisionKind, DecisionRequest
from agentlab.tui.events import Region
from agentlab.tui.state import ComposerMode
from tests.conftest import FakeProvider


SNAPSHOT_CASES = [
    ("welcome-dark-40x16", (40, 16), "agentlab-dark", "welcome"),
    ("approval-light-40x16", (40, 16), "agentlab-light", "approval"),
    ("streaming-dark-80x24", (80, 24), "agentlab-dark", "streaming"),
    ("plan-light-80x24", (80, 24), "agentlab-light", "plan"),
    ("tools-dark-120x40", (120, 40), "agentlab-dark", "tools"),
    ("subagent-light-120x40", (120, 40), "agentlab-light", "subagent"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "size", "theme", "scenario"), SNAPSHOT_CASES)
async def test_tui_svg_snapshot(tmp_path: Path, name: str, size: tuple[int, int], theme: str, scenario: str) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=size) as pilot:
        app.theme = theme
        app.state.footer.cwd = "/workspace/AgentLab"
        app.state.footer.git_branch = "main"
        app.state.footer.model = "deepseek-v4"
        app.state.footer.context_tokens = 24_000
        app.state.footer.context_window = 200_000
        await app._refresh_regions(Region.TRANSCRIPT | Region.LIVE | Region.WORKSPACE | Region.QUEUE | Region.COMPOSER | Region.FOOTER)
        await _populate(app, scenario)
        await pilot.pause()

        for widget in app.screen.walk_children():
            if widget.region.width == 0 or widget.region.height == 0:
                continue
            assert widget.region.x >= 0
            assert widget.region.y >= 0
            assert widget.region.right <= size[0]
            assert widget.region.bottom <= size[1]

        svg = app.export_screenshot(title=f"AgentLab {scenario}", simplify=True)

    snapshot = Path(__file__).parents[1] / "snapshots" / "tui_v2" / f"{name}.svg"
    if os.getenv("UPDATE_TUI_SNAPSHOTS") == "1":
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(svg, encoding="utf-8")
    assert snapshot.exists(), f"Missing snapshot: {snapshot}"
    assert svg == snapshot.read_text(encoding="utf-8")


async def _populate(app: AgentLabApp, scenario: str) -> None:
    if scenario == "welcome":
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
        shell = {
            "run_id": "run-tools",
            "model_call": 2,
            "tool_call_id": "shell-1",
            "name": "run_shell",
            "arguments": {"command": "uv run pytest tests/tui -q"},
            "status": "running",
        }
        await app._on_runtime_event("tool_started", shell)
        return
    if scenario == "approval":
        await app._on_runtime_event("run_started", {"run_id": "run-approval", "user_text": "Run the focused tests"})
        request = DecisionRequest(
            "decision-fixed",
            DecisionKind.APPROVAL,
            {"tool_name": "run_shell", "arguments": {"command": "uv run pytest -q", "purpose": "Run tests"}},
        )
        app.state.composer.mode = ComposerMode.APPROVAL
        app.query_one(ComposerSlot).sync(request)
        return
    if scenario == "plan":
        await app._on_runtime_event("run_started", {"run_id": "run-plan", "user_text": "Plan the TUI rewrite"})
        await app._on_runtime_event(
            "plan_proposed",
            {"run_id": "run-plan", "plan_id": "plan-fixed", "title": "TUI V2", "markdown": "1. Runtime boundary\n2. Pure reducer\n3. Keyed widgets"},
        )
        request = DecisionRequest(
            "plan-decision-fixed",
            DecisionKind.PLAN_REVIEW,
            {"plan_id": "plan-fixed", "title": "TUI V2", "markdown": "Runtime, reducer, components, verification"},
        )
        app.state.composer.mode = ComposerMode.PLAN_REVIEW
        app.query_one(ComposerSlot).sync(request)
        return
    app.state.workspace.agents["agent-fixed"] = {
        "agent_id": "agent-fixed",
        "agent_name": "research",
        "task": "Compare Kimi Code streaming and grouping behavior",
        "status": "running",
    }
    app.state.workspace.agent_order.append("agent-fixed")
    app.state.footer.active_agents = 1
    app.query_one(WorkspacePane).sync()
