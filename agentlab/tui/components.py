"""Textual widgets for the AgentLab TUI V2 shell."""

from __future__ import annotations

from typing import Any

from rich.markdown import Markdown
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Static, TextArea

from agentlab.tui.decisions import DecisionKind, DecisionRequest
from agentlab.tui.events import entry_is_hidden_by_group
from agentlab.tui.renderers import ToolRendererRegistry, default_tool_renderers
from agentlab.tui.state import AppState, ComposerMode, TranscriptEntry, TranscriptKind


class TranscriptEntryWidget(Static):
    class Toggled(Message):
        def __init__(self, entry_id: str) -> None:
            super().__init__()
            self.entry_id = entry_id

    def __init__(self, state: AppState, entry_id: str, renderers: ToolRendererRegistry, **kwargs: Any) -> None:
        super().__init__("", id=_widget_id(entry_id), classes="transcript-entry", **kwargs)
        self.state = state
        self.entry_id = entry_id
        self.renderers = renderers
        self.rendered_revision = -1

    def on_mount(self) -> None:
        self.refresh_entry(force=True)

    async def on_click(self) -> None:
        entry = self.state.transcript.entries[self.entry_id]
        if entry.kind in {TranscriptKind.TOOL, TranscriptKind.TOOL_GROUP, TranscriptKind.THINKING, TranscriptKind.COMPACTION}:
            self.post_message(self.Toggled(self.entry_id))

    def refresh_entry(self, *, force: bool = False) -> None:
        entry = self.state.transcript.entries[self.entry_id]
        if not force and self.rendered_revision == entry.revision:
            return
        self.rendered_revision = entry.revision
        self.set_classes(f"transcript-entry entry-{entry.kind.value} status-{_css_name(entry.status)}")
        self.update(self._render_entry(entry))

    def _render_entry(self, entry: TranscriptEntry):
        if entry.kind == TranscriptKind.USER:
            line = Text("› ", style="bold cyan")
            line.append(entry.content, style="bold bold")
            return line
        if entry.kind == TranscriptKind.ASSISTANT:
            if not entry.content and entry.streaming:
                return Text("Responding…", style="dim")
            return Markdown(entry.content or "")
        if entry.kind == TranscriptKind.THINKING:
            marker = "▾" if entry.expanded else "▸"
            if not entry.expanded:
                return Text(f"{marker} Thinking", style="dim italic")
            text = Text(f"{marker} Thinking\n", style="dim italic")
            text.append(entry.content, style="dim")
            return text
        if entry.kind == TranscriptKind.TOOL:
            return self._render_tool(entry)
        if entry.kind == TranscriptKind.TOOL_GROUP:
            marker = "▾" if entry.expanded else "▸"
            text = Text(f"{marker} {entry.title}  {entry.content}", style=_status_style(entry.status))
            if entry.expanded:
                for member_id in entry.member_ids:
                    member = self.state.transcript.entries.get(member_id)
                    if member is None:
                        continue
                    presentation = self.renderers.render(member)
                    text.append(f"\n   {presentation.icon} {presentation.title}", style=_status_style(member.status))
                    if presentation.detail:
                        text.append(f"  {presentation.detail}", style="dim")
            return text
        if entry.kind == TranscriptKind.PLAN:
            text = Text(f"Plan · {entry.title}\n", style="bold magenta")
            text.append(entry.content, style="bold")
            return text
        if entry.kind == TranscriptKind.COMPACTION:
            marker = "▾" if entry.expanded else "▸"
            text = Text(f"{marker} {entry.title}", style="dim")
            if entry.expanded and entry.content:
                text.append(f"\n{entry.content}", style="dim")
            return text
        if entry.kind == TranscriptKind.TASKS:
            return Text(entry.content, style="dim")
        if entry.kind == TranscriptKind.SUBAGENT:
            return Text(entry.content, style="magenta")
        title = f"{entry.title}: " if entry.title else ""
        return Text(title + entry.content, style="dim")

    def _render_tool(self, entry: TranscriptEntry) -> Text:
        presentation = self.renderers.render(entry)
        marker = "▾" if entry.expanded else "▸"
        text = Text(f"{marker} {presentation.icon} {presentation.title}", style=_status_style(entry.status))
        if presentation.detail:
            text.append(f"  {presentation.detail}", style="dim")
        if presentation.body:
            text.append(f"\n{presentation.body}", style="dim")
        return text


class TranscriptView(VerticalScroll):
    class LoadOlder(Message):
        pass

    def __init__(self, state: AppState, *, renderers: ToolRendererRegistry | None = None, **kwargs: Any) -> None:
        super().__init__(id="transcript", **kwargs)
        self.state = state
        self.renderers = renderers or default_tool_renderers()
        self.widgets: dict[str, TranscriptEntryWidget] = {}
        self._visible_order: list[str] = []

    async def sync(self, *, follow: bool | None = None) -> None:
        desired = [
            entry_id
            for entry_id in self.state.transcript.visible_ids()
            if not entry_is_hidden_by_group(self.state, entry_id)
        ]
        desired_set = set(desired)
        for entry_id in list(self.widgets):
            if entry_id not in desired_set:
                await self.widgets.pop(entry_id).remove()
        for index, entry_id in enumerate(desired):
            widget = self.widgets.get(entry_id)
            if widget is None:
                widget = TranscriptEntryWidget(self.state, entry_id, self.renderers)
                self.widgets[entry_id] = widget
                before = next((self.widgets[item] for item in desired[index + 1 :] if item in self.widgets), None)
                await self.mount(widget, before=before)
            widget.refresh_entry()
        if desired != self._visible_order:
            for index, entry_id in enumerate(desired):
                widget = self.widgets[entry_id]
                if index < len(self.children) and self.children[index] is not widget:
                    self.move_child(widget, before=index)
            self._visible_order = desired
        should_follow = self.state.transcript.follow if follow is None else follow
        if should_follow:
            self.call_after_refresh(self.scroll_end, animate=False)

    async def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        if self.scroll_y <= 0:
            self.post_message(self.LoadOlder())
        self.state.transcript.follow = False

    async def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        if self.scroll_y >= self.max_scroll_y - 1:
            self.state.transcript.follow = True


class ActivityPane(Static):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__("", id="live-activity", **kwargs)
        self.state = state

    def sync(self) -> None:
        self.display = self.state.live.visible
        if not self.display:
            self.update("")
            return
        lines = Text()
        active_statuses = {"running", "requested", "preparing", "review_ready", "awaiting_approval"}
        visible = [
            self.state.live.items[item_id]
            for item_id in self.state.live.order
            if item_id in self.state.live.items and self.state.live.items[item_id].status in active_statuses
        ]
        for index, item in enumerate(visible[-6:]):
            if index:
                lines.append("\n")
            marker = "●" if item.status in {"running", "requested", "preparing"} else "·"
            lines.append(f"{marker} {item.label}", style=_status_style(item.status))
            if item.detail:
                lines.append(f"  {item.detail}", style="dim")
        self.update(lines)


class WorkspacePane(Static):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__("", id="workspace-pane", **kwargs)
        self.state = state

    def sync(self) -> None:
        workspace = self.state.workspace
        active_tasks = [
            workspace.tasks[item_id]
            for item_id in workspace.task_order
            if item_id in workspace.tasks and str(workspace.tasks[item_id].get("status") or "") not in {"completed", "cancelled"}
        ]
        active_agents = [
            workspace.agents[item_id]
            for item_id in workspace.agent_order
            if item_id in workspace.agents and str(workspace.agents[item_id].get("status") or "") not in {"completed", "cancelled", "dismissed"}
        ]
        self.display = workspace.pane_visible and bool(active_tasks or active_agents)
        if not self.display:
            self.update("")
            return
        text = Text()
        if active_tasks:
            marker = "▾" if workspace.tasks_expanded else "▸"
            text.append(f"{marker} Tasks {len(active_tasks)}", style="bold green")
            if workspace.tasks_expanded:
                for task in active_tasks[:5]:
                    status = str(task.get("status") or "pending")
                    label = str(task.get("active_form") or task.get("subject") or task.get("id") or "Task")
                    text.append(f"\n  {_status_marker(status)} {label}", style=_status_style(status))
        if active_agents:
            if text:
                text.append("\n")
            marker = "▾" if workspace.agents_expanded else "▸"
            text.append(f"{marker} Agents {len(active_agents)}", style="bold magenta")
            if workspace.agents_expanded:
                for agent in active_agents[:5]:
                    status = str(agent.get("status") or "running")
                    label = str(agent.get("task") or agent.get("agent_name") or agent.get("agent_id") or "Agent")
                    text.append(f"\n  {_status_marker(status)} {label[:120]}", style=_status_style(status))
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
        text = Text(f"Queued {len(items)}", style="bold blue")
        for item in items[:4]:
            prefix = "$" if item.submission.shell else "›"
            text.append(f"\n  {prefix} {item.submission.display_text[:140]}", style="dim")
        self.update(text)


class CompletionMenu(Static):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__("", id="completion-menu", **kwargs)
        self.state = state

    def sync(self) -> None:
        items = self.state.composer.completion_items
        self.display = bool(items)
        if not items:
            self.update("")
            return
        text = Text()
        for index, item in enumerate(items[:8]):
            if index:
                text.append("\n")
            selected = index == self.state.composer.completion_index
            style = "reverse" if selected else "bold"
            text.append(str(item.get("label") or ""), style=style)
            detail = str(item.get("detail") or "")
            if detail:
                text.append(f"  {detail}", style=("reverse dim" if selected else "dim"))
        self.update(text)


class PromptEditor(TextArea):
    class Submitted(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class ShellCancelled(Message):
        pass

    class RecallRequested(Message):
        pass

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            "",
            id="prompt-editor",
            soft_wrap=True,
            show_line_numbers=False,
            compact=True,
            placeholder="Ask AgentLab, type / for commands",
            **kwargs,
        )

    async def on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted(self.text))
            return
        if event.key in {"shift+enter", "ctrl+j"}:
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        if event.key in {"escape", "backspace"} and not self.text and self.has_class("shell-mode"):
            event.stop()
            event.prevent_default()
            self.post_message(self.ShellCancelled())
            return
        if event.key == "up" and not self.text:
            event.stop()
            event.prevent_default()
            self.post_message(self.RecallRequested())

    def on_text_area_changed(self, _: TextArea.Changed) -> None:
        lines = max(1, self.text.count("\n") + 1)
        self.styles.height = min(10, max(3, lines + 2))


class DecisionPanel(Vertical):
    class Resolved(Message):
        def __init__(self, request_id: str, action: str, text: str = "") -> None:
            super().__init__()
            self.request_id = request_id
            self.action = action
            self.text = text

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(id="decision-panel", **kwargs)
        self.request: DecisionRequest | None = None
        self._actions: dict[str, str] = {}

    def compose(self) -> ComposeResult:
        yield Static("", id="decision-title")
        yield Static("", id="decision-body")
        yield TextArea("", id="decision-editor", compact=True, soft_wrap=True, show_line_numbers=False)
        with Horizontal(id="decision-actions"):
            yield Button("Approve", id="decision-primary", variant="success")
            yield Button("Reject", id="decision-secondary", variant="error")
            yield Button("More", id="decision-tertiary")
            yield Button("More", id="decision-quaternary")

    def sync(self, request: DecisionRequest | None) -> None:
        self.request = request
        self.display = request is not None
        if request is None or not self.is_mounted:
            return
        title, body, actions, show_editor = _decision_content(request)
        self.query_one("#decision-title", Static).update(Text(title, style="bold"))
        self.query_one("#decision-body", Static).update(body)
        editor = self.query_one("#decision-editor", TextArea)
        editor.display = show_editor
        editor.placeholder = {
            DecisionKind.APPROVAL: "Optional guidance",
            DecisionKind.QUESTION: "Your answer",
            DecisionKind.PLAN_REVIEW: "Optional feedback",
            DecisionKind.SANDBOX_REVIEW: "",
        }[request.kind]
        editor.load_text("")
        buttons = [
            self.query_one("#decision-primary", Button),
            self.query_one("#decision-secondary", Button),
            self.query_one("#decision-tertiary", Button),
            self.query_one("#decision-quaternary", Button),
        ]
        self._actions.clear()
        for button, (label, action) in zip(buttons, actions, strict=True):
            button.label = label
            self._actions[button.id or ""] = action
            button.display = bool(label)

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if self.request is None:
            return
        editor = self.query_one("#decision-editor", TextArea)
        self.post_message(self.Resolved(self.request.id, self._actions.get(event.button.id or "", ""), editor.text.strip()))


class ComposerSlot(Vertical):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__(id="composer-slot", **kwargs)
        self.state = state

    def compose(self) -> ComposeResult:
        yield CompletionMenu(self.state)
        yield PromptEditor()
        yield DecisionPanel()

    def sync(self, request: DecisionRequest | None = None) -> None:
        editor = self.query_one(PromptEditor)
        decision = self.query_one(DecisionPanel)
        editor.display = self.state.composer.mode in {ComposerMode.PROMPT, ComposerMode.SHELL}
        editor.set_class(self.state.composer.mode == ComposerMode.SHELL, "shell-mode")
        editor.placeholder = self.state.composer.placeholder
        decision.sync(request)
        self.query_one(CompletionMenu).sync()


class TwoLineFooter(Vertical):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__(id="two-line-footer", **kwargs)
        self.state = state

    def compose(self) -> ComposeResult:
        yield Static("", id="footer-primary")
        yield Static("", id="footer-secondary")

    def sync(self) -> None:
        footer = self.state.footer
        first = Text()
        first.append(f" {footer.mode} ", style="bold black on cyan")
        first.append(f" {footer.model}", style="bold")
        cwd_label = footer.cwd.rstrip("/").rsplit("/", 1)[-1] or footer.cwd
        first.append(f"  {cwd_label}", style="dim")
        first.append(f"  git:{footer.git_branch}", style="dim")
        if footer.active_tasks:
            first.append(f"  tasks:{footer.active_tasks}", style="green")
        if footer.active_agents:
            first.append(f"  agents:{footer.active_agents}", style="magenta")
        first.append("  ⇧tab mode  ^O details  ^S steer", style="dim")
        second = Text(" " + (footer.notice or ("working" if footer.busy else "ready")), style="dim")
        if footer.context_window:
            percentage = min(100, round(footer.context_tokens / footer.context_window * 100))
            second.append(f"  context {footer.context_tokens:,}/{footer.context_window:,} ({percentage}%)", style="dim")
        self.query_one("#footer-primary", Static).update(first)
        self.query_one("#footer-secondary", Static).update(second)


def _decision_content(request: DecisionRequest) -> tuple[str, str, list[tuple[str, str]], bool]:
    payload = request.payload
    if request.kind == DecisionKind.APPROVAL:
        tool = str(payload.get("tool_name") or "tool").replace("_", " ")
        arguments = payload.get("arguments") or {}
        return (
            f"Approve {tool}?",
            _compact_mapping(arguments),
            [("Yes", "approve"), ("Trust", "approve_session"), ("No", "deny"), ("Guide", "guidance")],
            True,
        )
    if request.kind == DecisionKind.QUESTION:
        options = [str(item) for item in payload.get("options", [])]
        body = str(payload.get("question") or "")
        if options:
            body += "\n" + "  ".join(f"{index + 1}. {option}" for index, option in enumerate(options))
        return ("Question", body, [("Send", "submit"), ("Cancel", "cancel"), ("", ""), ("", "")], True)
    if request.kind == DecisionKind.PLAN_REVIEW:
        body = str(payload.get("markdown") or payload.get("title") or "Review the proposed plan.")
        return (
            "Review plan",
            body,
            [("Run", "approve_default"), ("Edits", "approve_accept_edits"), ("Auto", "approve_auto"), ("Redo", "continue_planning")],
            True,
        )
    files = payload.get("changed_files") or []
    body = f"Apply {len(files)} changed files?"
    return ("Apply sandbox diff?", body, [("Apply", "approve"), ("Drop", "deny"), ("Diff", "diff"), ("", "")], False)


def _compact_mapping(value: Any) -> str:
    if not isinstance(value, dict):
        return str(value)
    lines = []
    for key, item in list(value.items())[:8]:
        text = str(item)
        lines.append(f"{key}: {text[:240]}")
    return "\n".join(lines)


def _status_style(status: str) -> str:
    if status in {"error", "failed", "denied", "blocked"}:
        return "red"
    if status in {"awaiting_approval", "cancelled", "paused"}:
        return "yellow"
    if status in {"ok", "completed", "done"}:
        return "green"
    return "cyan"


def _status_marker(status: str) -> str:
    if status in {"ok", "completed", "done"}:
        return "✓"
    if status in {"failed", "error", "blocked"}:
        return "×"
    if status in {"waiting_permission", "awaiting_approval"}:
        return "?"
    return "·"


def _widget_id(entry_id: str) -> str:
    return "entry-" + "".join(character if character.isalnum() or character in "_-" else "-" for character in entry_id)


def _css_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "_-" else "-" for character in value) or "none"
