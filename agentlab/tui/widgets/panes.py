"""Workspace, queue, completion menu, agent list and footer."""

from __future__ import annotations

from time import monotonic
from typing import Any

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.message import Message
from textual.widgets import Static

from agentlab.tui.palette import palette_for
from agentlab.tui.state import IDLE_AGENTS_ROW, AppState
from agentlab.tui.widgets.activity import _agent_stats, _format_tokens
from agentlab.tui.widgets.common import _one_line

FOOTER_TIPS = (
    "shift+tab mode",
    "ctrl+o expand",
    "ctrl+s stash",
    "ctrl+g editor",
    "ctrl+r history",
    "? shortcuts",
)


class WorkspacePane(Static):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__("", id="workspace-pane", **kwargs)
        self.state = state

    def sync(self) -> None:
        workspace = self.state.workspace
        tasks = [workspace.tasks[item_id] for item_id in workspace.task_order if item_id in workspace.tasks]
        self.display = workspace.pane_visible and bool(tasks)
        if not self.display:
            self.update("")
            return
        colors = palette_for(self.state)
        self.styles.background = colors.utility_surface
        width = max(1, self.size.width or self.app.size.width)
        text = Text("─" * width, style=colors.border)
        if tasks:
            text.append("\n  Todo", style=f"bold {colors.primary}")
            if workspace.tasks_expanded:
                for task in _visible_tasks(tasks):
                    status = str(task.get("status") or "pending")
                    label = str(
                        task.get("activeForm")
                        or task.get("active_form")
                        or task.get("subject")
                        or task.get("id")
                        or "Task"
                    )
                    owner = str(task.get("owner") or "")
                    blocked = [str(item) for item in task.get("blockedBy", []) if item]
                    marker, style = _task_marker(status, self.state)
                    text.append(f"\n  {marker} {label}", style=style)
                    detail = " · ".join(
                        item
                        for item in (owner and f"owner {owner}", blocked and f"blocked by {','.join(blocked)}")
                        if item
                    )
                    if detail:
                        text.append(f" ({detail})", style=colors.text_dim)
                if len(tasks) > 5:
                    text.append(f"\n  … +{len(tasks) - 5} more · ctrl+t to expand", style=colors.text_dim)
        self.update(text)


class QueuePane(Static):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__("", id="queue-pane", **kwargs)
        self.state = state

    def sync(self) -> None:
        items = self.state.queue.items
        self.display = bool(items)
        if not items:
            self.update("")
            return
        colors = palette_for(self.state)
        self.styles.background = colors.utility_surface
        text = Text("─" * max(1, self.size.width or self.app.size.width), style=colors.border)
        for item in items[:4]:
            if item.submission.shell:
                text.append(f"\n  ❯ $ {_one_line(item.submission.display_text, 140)}", style=colors.shell_mode)
            else:
                text.append(f"\n  ❯ {_one_line(item.submission.display_text, 140)}", style=colors.accent)
        has_steerable = any(not item.submission.shell for item in items)
        hint = (
            "↑ to edit · ctrl+s to steer immediately"
            if self.state.footer.busy and has_steerable
            else "↑ to edit · will send after current task"
        )
        text.append(f"\n  {hint}", style=colors.text_dim)
        self.update(text)


class CompletionMenu(Static):
    VISIBLE_ITEMS = 3

    class Selected(Message):
        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__("", id="completion-menu", **kwargs)
        self.state = state
        self.visible_items = self.VISIBLE_ITEMS

    def sync(self, *, visible_items: int | None = None) -> None:
        if visible_items is not None:
            self.visible_items = max(0, min(self.VISIBLE_ITEMS, visible_items))
        items = self.state.composer.completion_items
        self.display = bool(items) and self.visible_items > 0
        if not self.display:
            self.update("")
            return
        colors = palette_for(self.state)
        text = Text()
        selected_index = min(self.state.composer.completion_index, len(items) - 1)
        start = _completion_window_start(selected_index, len(items), self.visible_items)
        # Textual may dispatch the first text-change before this menu has a layout size.
        available_width = max(1, (self.size.width or self.app.size.width) - 2)
        command_width = min(34, max(18, available_width - 12))
        for index in range(start, min(len(items), start + self.visible_items)):
            if text:
                text.append("\n")
            item = items[index]
            selected = index == self.state.composer.completion_index
            line = Text("❯ " if selected else "  ", style=colors.accent)
            label = _one_line(str(item.get("label") or ""), command_width).ljust(command_width)
            line.append(label, style=f"bold {colors.primary}" if selected else colors.text)
            detail = str(item.get("detail") or "")
            if detail:
                line.append(f"  {detail}", style=colors.text_dim)
            line.truncate(available_width, overflow="ellipsis")
            text.append_text(line)
        self.update(text)

    def on_mouse_up(self, event: events.MouseUp) -> None:
        items = self.state.composer.completion_items
        if not items or not self.display:
            return
        selected = min(self.state.composer.completion_index, len(items) - 1)
        start = _completion_window_start(selected, len(items), self.visible_items)
        row = event.y - self.region.y
        index = start + row
        if 0 <= index < min(len(items), start + self.visible_items):
            event.stop()
            self.post_message(self.Selected(index))


class AgentPanel(Static):
    """Compact in-process navigator for active background subagents."""

    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__("", id="agent-panel", **kwargs)
        self.state = state

    def sync(self) -> None:
        agent_ids = self.state.panel_background_agent_ids()
        team = self.state.workspace.team
        self.display = bool(agent_ids) or bool(team and team.get("enabled"))
        if not self.display:
            self.update("")
            return
        colors = palette_for(self.state)
        self.styles.background = colors.utility_surface
        navigation = self.state.navigation
        selected = navigation.selected_subagent_id
        text = Text()
        hint = "Enter view · x stop · ↑/↓ navigate" if navigation.agent_panel_active else "↓ to manage"
        text.append(hint, style=colors.text_dim)
        if team and team.get("enabled"):
            team_id = str(team.get("team_id") or "team")
            status = str(team.get("team_status") or "active")
            text.append(f"\nTeam {team_id} [{status}]", style=f"bold {colors.primary}")
            member_ids = [str(item) for item in team.get("member_ids") or []]
            member_names = dict(team.get("member_names") or {})
            for member_id in member_ids:
                member = self.state.workspace.agents.get(member_id)
                phase = (
                    member.phase
                    if member is not None
                    else ("leader" if member_id == team.get("leader_agent_id") else "idle")
                )
                name = member.name if member is not None else (str(member_names.get(member_id) or member_id))
                text.append(f"\n  ○ {name} [{phase}]", style=colors.text_dim)
        rows: list[tuple[str, str, str]] = [("", "main", "")]
        rows.extend(
            (
                agent_id,
                f"{self.state.collapsed_idle_agent_count()} idle agents"
                if agent_id == IDLE_AGENTS_ROW
                else self.state.workspace.agents[agent_id].name,
                "Enter to expand" if agent_id == IDLE_AGENTS_ROW else self.state.workspace.agents[agent_id].task,
            )
            for agent_id in agent_ids
        )
        for agent_id, name, task in rows:
            active = navigation.agent_panel_active and agent_id == selected
            marker = "›" if active else "○"
            style = f"bold {colors.primary}" if active else colors.text_dim
            phase = ""
            if agent_id and agent_id != IDLE_AGENTS_ROW:
                phase = f" [{self.state.workspace.agents[agent_id].phase}]"
            text.append(f"\n{marker} {name}{phase}", style=style)
            if not agent_id:
                continue
            if agent_id == IDLE_AGENTS_ROW:
                text.append(f"  {task}", style=colors.text_muted)
                continue
            agent = self.state.workspace.agents[agent_id]
            detail = agent.error or agent.latest_activity or task
            if agent.output_scan == "warning":
                detail = "Output scan warning: " + detail
            text.append(f"  {_one_line(detail, 100)}", style=colors.text_dim)
            stats = _agent_stats(agent).removeprefix(" · ")
            if stats:
                text.append(f"  {stats}", style=colors.text_muted)
            if agent.worktree_path and agent.phase in {"completed", "blocked", "failed", "paused"}:
                text.append(f"  worktree: {_one_line(agent.worktree_path, 100)}", style=colors.text_muted)
        self.update(text)


class TwoLineFooter(Vertical):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__(id="two-line-footer", **kwargs)
        self.state = state

    def compose(self) -> ComposeResult:
        yield Static("", id="footer-primary")
        yield Static("", id="footer-secondary")

    def on_mount(self) -> None:
        self.set_interval(1.0, self.sync)

    def sync(self) -> None:
        footer = self.state.footer
        colors = palette_for(self.state)
        self.styles.background = colors.utility_surface
        width = max(1, self.size.width or self.app.size.width)
        first = Text()
        mode_label, mode_style = _mode_indicator(footer.mode, colors)
        if mode_label:
            first.append(mode_label, style=mode_style)
        model = footer.model + (f" thinking: {footer.thinking}" if footer.thinking else "")
        _append_segment(first, model, f"bold {colors.text}")
        if footer.active_tasks:
            _append_segment(first, f"[{footer.active_tasks} tasks running]", colors.primary)
        if footer.active_agents:
            _append_segment(first, f"[{footer.active_agents} agents running]", colors.primary)
        _append_segment(first, _shorten_cwd(footer.cwd), colors.text_dim)
        if footer.git_branch not in {"", "no-git"}:
            _append_segment(first, footer.git_branch, colors.text_dim)
        tip_index = int(monotonic() // 10) % len(FOOTER_TIPS)
        primary_tip = "(shift+tab to cycle)" if mode_label else FOOTER_TIPS[tip_index]
        pair = primary_tip + " | " + FOOTER_TIPS[(tip_index + 1) % len(FOOTER_TIPS)]
        tip = pair if first.cell_len + len(pair) + 2 <= width else primary_tip
        if first.cell_len + len(tip) + 2 <= width:
            first.append(" " * (width - first.cell_len - len(tip)))
            first.append(tip, style=colors.text_muted)
        first.truncate(width, overflow="ellipsis")

        context = ""
        if footer.context_window:
            percentage = min(100, round(footer.context_tokens / footer.context_window * 100))
            context = (
                f"context: {percentage}% ({_format_tokens(footer.context_tokens)}/{_format_tokens(footer.context_window)})"
                f" left {_format_tokens(footer.context_remaining)}"
            )
            if footer.context_auto_threshold:
                context += f" auto@{_format_tokens(footer.context_auto_threshold)}"
            if footer.context_last_compact != "none":
                context += f" last:{footer.context_last_compact}"
        budget = ""
        if footer.main_model_calls or footer.auxiliary_model_calls:
            budget = f"calls: {footer.main_model_calls}+{footer.auxiliary_model_calls}"
            if footer.budget_continuations:
                budget += f" | continued: {footer.budget_continuations}"
        notice = footer.notice
        if notice:
            second = Text(_one_line(notice, width), style=f"bold {colors.warning}")
        elif context:
            second = Text(context, style=colors.text)
        else:
            second = Text(budget, style=colors.text_dim)
        second.truncate(width, overflow="ellipsis")
        self.query_one("#footer-primary", Static).update(first)
        self.query_one("#footer-secondary", Static).update(second)


def _task_marker(status: str, state: AppState) -> tuple[str, str]:
    colors = palette_for(state)
    if status in {"completed", "done"}:
        return "✓", f"strike {colors.text_dim}"
    if status in {"in_progress", "running"}:
        return "●", f"bold {colors.text}"
    if status in {"failed", "blocked", "cancelled"}:
        return "✗", colors.error
    return "○", colors.text


def _visible_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    active = [item for item in tasks if str(item.get("status") or "") in {"in_progress", "running"}]
    pending = [item for item in tasks if str(item.get("status") or "pending") == "pending"]
    done = [item for item in tasks if item not in active and item not in pending]
    selected = [*active[:5]]
    selected.extend(pending[: max(0, 4 - len(selected))])
    if len(selected) < 5 and done:
        selected.append(done[-1])
    return selected[:5]


def _mode_indicator(mode: str, colors) -> tuple[str, str]:
    """Keep the visible permission-mode treatment aligned with Claude Code."""

    indicators = {
        "acceptEdits": ("⏵⏵ accept edits on", f"bold {colors.mode_accept_edits}"),
        "plan": ("⏸ plan mode on", f"bold {colors.mode_plan}"),
        "auto": ("⏵⏵ auto mode on", f"bold {colors.warning}"),
    }
    return indicators.get(mode, ("", ""))


def _shorten_cwd(path: str) -> str:
    if not path:
        return ""
    parts = path.rstrip("/").split("/")
    if len(parts) <= 3:
        return path
    return "…/" + "/".join(parts[-3:])


def _append_segment(text: Text, value: str, style: str) -> None:
    if not value:
        return
    if text:
        text.append("  ")
    text.append(value, style=style)


def _completion_window_start(selected: int, total: int, visible: int) -> int:
    """Advance only after selection moves past the last visible completion."""
    if total <= visible:
        return 0
    return min(max(0, selected - visible + 1), total - visible)
