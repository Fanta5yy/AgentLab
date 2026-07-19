"""Focused diff and subagent detail screens."""

from __future__ import annotations

from typing import Any

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Static

from agentlab.core.diff import DiffFile, DiffSet, unified_file
from agentlab.tui.clipboard import copy_to_system_clipboard


class DiffScreen(Screen[None]):
    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("ctrl+e", "dismiss", "Close"),
        Binding("left", "previous_file", "Previous file"),
        Binding("right", "next_file", "Next file"),
        Binding("left_square_bracket", "previous_hunk", "Previous hunk"),
        Binding("right_square_bracket", "next_hunk", "Next hunk"),
        Binding("c", "copy_patch", "Copy patch"),
    ]

    def __init__(self, review: dict[str, Any], *, title: str = "Latest diff") -> None:
        super().__init__()
        self.review = review
        self.title_text = title
        self.parsed = DiffSet.from_payload(review)
        self.selected_file = 0
        self.selected_hunk = 0

    def compose(self) -> ComposeResult:
        yield Static("", id="diff-title", classes="screen-title")
        with Horizontal(id="diff-layout", classes="screen-body"):
            with VerticalScroll(id="diff-files-scroll"):
                yield Static("", id="diff-files")
            with VerticalScroll(id="diff-patch-scroll"):
                yield Static("", id="diff-patch", classes="diff-body")
        yield Static("", id="diff-footer", classes="screen-footer")

    def on_mount(self) -> None:
        self._sync()
        self._sync_responsive()

    def on_resize(self, _: events.Resize) -> None:
        self._sync_responsive()

    @property
    def current_file(self) -> DiffFile | None:
        if self.parsed is None or not self.parsed.files:
            return None
        return self.parsed.files[self.selected_file]

    def action_previous_file(self) -> None:
        self._select_file(self.selected_file - 1)

    def action_next_file(self) -> None:
        self._select_file(self.selected_file + 1)

    def action_previous_hunk(self) -> None:
        self._select_hunk(-1)

    def action_next_hunk(self) -> None:
        self._select_hunk(1)

    def action_copy_patch(self) -> None:
        patch = unified_file(self.current_file) if self.current_file is not None else str(self.review.get("diff") or "")
        copied = copy_to_system_clipboard(patch)
        self.query_one("#diff-footer", Static).update("Copied current patch" if copied else "Clipboard unavailable")

    def _select_file(self, index: int) -> None:
        if self.parsed is None or not self.parsed.files:
            return
        self.selected_file = max(0, min(index, len(self.parsed.files) - 1))
        self.selected_hunk = 0
        self._sync()

    def _select_hunk(self, delta: int) -> None:
        file = self.current_file
        if file is None or not file.hunks:
            return
        self.selected_hunk = (self.selected_hunk + delta) % len(file.hunks)
        self._sync()
        offset = sum(len(hunk.lines) + 1 for hunk in file.hunks[: self.selected_hunk])
        self.query_one("#diff-patch-scroll", VerticalScroll).scroll_to(y=offset, animate=False)

    def _sync(self) -> None:
        parsed = self.parsed
        title = Text(self.title_text, style="bold cyan")
        if parsed is not None:
            title.append(f"  {len(parsed.files)} files", style="dim")
            title.append(f"  +{parsed.additions}", style="green")
            title.append(f" -{parsed.deletions}", style="red")
        self.query_one("#diff-title", Static).update(title)
        if parsed is None or not parsed.files:
            raw = str(self.review.get("diff") or self.review.get("patch") or "")
            files = self.review.get("changed_files") or []
            body = raw or ("No textual diff available.\n" + "\n".join(str(item) for item in files))
            self.query_one("#diff-files", Static).update("")
            self.query_one("#diff-patch", Static).update(Text(body, style="dim"))
            self.query_one("#diff-footer", Static).update(Text("Esc close  c copy", style="dim"))
            return
        files_text = Text()
        for index, file in enumerate(parsed.files):
            if index:
                files_text.append("\n")
            marker = {"added": "A", "deleted": "D", "modified": "M", "moved": "R"}[file.status]
            style = "reverse" if index == self.selected_file else ""
            files_text.append(f"{marker} {file.path}", style=style)
            files_text.append(f"  +{file.additions} -{file.deletions}", style="dim")
        file = parsed.files[self.selected_file]
        self.query_one("#diff-files", Static).update(files_text)
        self.query_one("#diff-patch", Static).update(self._render_file(file))
        hunk_count = len(file.hunks)
        self.query_one("#diff-footer", Static).update(
            Text(
                f"{file.path}  hunk {self.selected_hunk + 1 if hunk_count else 0}/{hunk_count}  ←/→ files  [/] hunks  c copy  Esc close",
                style="dim",
            )
        )

    def _render_file(self, file: DiffFile) -> Text:
        old_width = max(1, len(str(max((line.old_line or 0 for hunk in file.hunks for line in hunk.lines), default=0))))
        new_width = max(1, len(str(max((line.new_line or 0 for hunk in file.hunks for line in hunk.lines), default=0))))
        text = Text()
        if file.old_path and file.old_path != file.path:
            text.append(f"{file.old_path} -> {file.path}\n", style="bold magenta")
        for index, hunk in enumerate(file.hunks):
            style = "bold magenta reverse" if index == self.selected_hunk else "bold magenta"
            text.append(f"@@ -{hunk.old_start},{hunk.old_count} +{hunk.new_start},{hunk.new_count} @@\n", style=style)
            for line in hunk.lines:
                old = "" if line.old_line is None else str(line.old_line)
                new = "" if line.new_line is None else str(line.new_line)
                prefix = {"context": " ", "added": "+", "deleted": "-"}[line.kind]
                row_style = {"context": "", "added": "green", "deleted": "red"}[line.kind]
                text.append(f"{old:>{old_width}} {new:>{new_width}} {prefix} {line.text}\n", style=row_style)
                if line.no_newline:
                    text.append("     \\ No newline at end of file\n", style="dim")
        if not file.hunks:
            text.append("File moved without content changes.\n", style="dim")
        return text

    def _sync_responsive(self) -> None:
        try:
            files = self.query_one("#diff-files-scroll", VerticalScroll)
        except Exception:
            return
        files.display = self.size.width >= 60


class SubagentScreen(Screen[None]):
    BINDINGS = [Binding("escape", "dismiss", "Close"), Binding("ctrl+x", "dismiss", "Close")]

    def __init__(self, payload: dict[str, Any], transcript: str = "") -> None:
        super().__init__()
        self.payload = payload
        self.transcript = transcript

    def compose(self) -> ComposeResult:
        agent_id = str(self.payload.get("agent_id") or self.payload.get("sub_run_id") or "subagent")
        status = str(self.payload.get("status") or "unknown")
        yield Static(Text(f"Agent {agent_id} · {status}", style="bold magenta"), classes="screen-title")
        with VerticalScroll(classes="screen-body"):
            yield Static(self._body(), classes="subagent-body")
        yield Static("Esc close  ↑/↓ scroll", classes="screen-footer")

    def _body(self) -> Text:
        text = Text()
        for key in ("agent_name", "task", "phase", "last_event", "waiting_for", "result_ref"):
            value = self.payload.get(key)
            if value:
                text.append(f"{key}: ", style="bold")
                text.append(f"{value}\n")
        if self.transcript:
            text.append("\nTranscript\n", style="bold cyan")
            text.append(self.transcript)
        return text
