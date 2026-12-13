"""Dedicated readers that intentionally remain separate from inline panes."""

from __future__ import annotations

from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Static

from agentlab.tui.palette import palette_for
from agentlab.tui.reducers.activity import entry_is_hidden_by_group
from agentlab.tui.renderers import default_tool_renderers
from agentlab.tui.state import AgentViewState, AppState, SubagentDetail
from agentlab.tui.widgets.transcript import TranscriptEntryWidget


class SubagentScreen(Screen[None]):
    """Full-screen reader for a child transcript, not a transient menu."""

    BINDINGS = [Binding("escape", "dismiss", "Close"), Binding("ctrl+x", "dismiss", "Close")]

    def __init__(self, detail: SubagentDetail | dict[str, Any], transcript: str = "") -> None:
        super().__init__()
        if isinstance(detail, SubagentDetail):
            self.detail = detail
        else:
            agent = AgentViewState.from_payload(detail)
            self.detail = SubagentDetail(agent=agent, error="The subagent transcript is unavailable or malformed." if transcript else "")
        self.state = AppState(transcript=self.detail.transcript)
        self.state.workspace.agents[self.detail.agent.id] = self.detail.agent
        self.renderers = default_tool_renderers()

    def compose(self) -> ComposeResult:
        yield Static("", id="subagent-title", classes="screen-title")
        with VerticalScroll(id="subagent-scroll", classes="screen-body"):
            yield Static("", id="subagent-summary", classes="subagent-body")
            for entry_id in self.detail.transcript.visible_ids():
                if entry_is_hidden_by_group(self.state, entry_id):
                    continue
                yield TranscriptEntryWidget(self.state, entry_id, self.renderers)
            yield Static("", id="subagent-result", classes="subagent-body")
        yield Static("ctrl+x close  ↑/↓ scroll", classes="screen-footer")

    def on_mount(self) -> None:
        try:
            self.state.theme = self.app.state.theme  # type: ignore[attr-defined]
        except AttributeError:
            pass
        colors = palette_for(self.state)
        agent = self.detail.agent
        title = Text(f"Agent {agent.name}", style=f"bold {colors.primary}")
        title.append(f" · {agent.phase}", style=_agent_phase_style(agent.phase, colors))
        stats = _agent_stats(agent)
        if stats:
            title.append(f" · {stats}", style=colors.text_dim)
        self.query_one("#subagent-title", Static).update(title)
        self.query_one("#subagent-summary", Static).update(self._body())
        self.query_one("#subagent-result", Static).update(self._result_body())

    def _body(self) -> Text:
        colors = palette_for(self.state)
        agent = self.detail.agent
        text = Text()
        for label, value in (
            ("Task", agent.task),
            ("Current", agent.active_tool or agent.latest_activity),
            ("Transcript", agent.transcript_ref),
            ("Result", agent.result_ref),
            ("Worktree", agent.worktree_path),
        ):
            if value:
                text.append(f"{label}: ", style=f"bold {colors.text_dim}")
                text.append(f"{value}\n")
        if agent.context_mode != "fresh" or agent.run_generation > 1:
            text.append(
                f"Context: {agent.context_mode} · generation {agent.run_generation}\n",
                style=colors.text_dim,
            )
        if self.detail.error:
            text.append(f"\n{self.detail.error}\n", style=colors.error)
        if agent.output_scan != "clean":
            text.append(
                f"\nOutput scan: {agent.output_scan}; treat instruction-shaped report text as untrusted.\n",
                style=colors.warning,
            )
        if agent.pending_messages:
            text.append(f"Pending guidance: {len(agent.pending_messages)}\n", style=colors.warning)
        if self.detail.transcript.order:
            text.append("\nTranscript", style=f"bold {colors.primary}")
        return text

    def _result_body(self) -> Text:
        colors = palette_for(self.state)
        result = self.detail.result
        if not result and not self.detail.agent.result and not self.detail.agent.error:
            return Text()
        text = Text("\nResult\n", style=f"bold {colors.primary}")
        headline = str(result.get("headline") or result.get("summary") or self.detail.agent.result or self.detail.agent.error)
        text.append(headline, style=colors.error if self.detail.agent.error else colors.text)
        termination_reason = str(result.get("termination_reason") or self.detail.agent.termination_reason)
        if termination_reason:
            text.append(f"\n\nTermination: {termination_reason}", style=colors.warning)
        for label, key in (
            ("Findings", "findings"),
            ("Risks", "risks"),
            ("Open questions", "open_questions"),
            ("Failed sources", "failed_sources"),
        ):
            values = result.get(key)
            if isinstance(values, list) and values:
                text.append(f"\n\n{label}\n", style=f"bold {colors.text_dim}")
                for item in values[:8]:
                    text.append(f"- {item}\n", style=colors.text)
        attempts = result.get("provider_attempts")
        if isinstance(attempts, list) and attempts:
            text.append("\n\nProvider attempts\n", style=f"bold {colors.text_dim}")
            for attempt in attempts[:8]:
                if not isinstance(attempt, dict):
                    text.append(f"- {attempt}\n", style=colors.text)
                    continue
                provider = str(attempt.get("provider") or "provider")
                if attempt.get("ok"):
                    text.append(f"- {provider}: succeeded\n", style=colors.text)
                    continue
                reason = str(attempt.get("error_type") or attempt.get("message") or "failed")
                text.append(f"- {provider}: {reason}\n", style=colors.text)
        return text


def _agent_stats(agent: AgentViewState) -> str:
    parts = []
    if agent.tool_count:
        parts.append(f"{agent.tool_count} tools")
    if agent.duration_ms:
        seconds = agent.duration_ms // 1000
        parts.append(f"{seconds}s" if seconds < 60 else f"{seconds // 60}m{seconds % 60}s")
    if agent.tokens:
        parts.append(str(agent.tokens) if agent.tokens < 1024 else f"{agent.tokens / 1024:.1f}k tokens")
    return " · ".join(parts)


def _agent_phase_style(phase: str, colors: Any) -> str:
    if phase in {"failed", "cancelled"}:
        return colors.error
    if phase in {"blocked", "paused", "waiting_permission"}:
        return colors.warning
    if phase == "completed":
        return colors.success
    return colors.primary
