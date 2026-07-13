"""Structured unified-diff widgets for the terminal review flow."""

from __future__ import annotations

from typing import Any

from rich.text import Text
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Click
from textual.message import Message
from textual.widgets import Static

from agentlab.core.diff import DiffFile, DiffSet, unified_file


class DiffPreviewSummary(Static):
    """Compact transcript entry that opens its full review on click."""

    class Requested(Message):
        def __init__(self, review: dict[str, Any], title: str) -> None:
            super().__init__()
            self.review = review
            self.title = title

    def __init__(self, review: dict[str, Any], title: str, **kwargs: Any) -> None:
        self.review = dict(review)
        self.title = title
        super().__init__(self._summary_text(), classes="diff-preview-summary", **kwargs)

    def _summary_text(self) -> Text:
        parsed = DiffSet.from_payload(self.review)
        if parsed is None:
            path = str(self.review.get("path") or "legacy patch")
            return Text(f"Diff {path}  legacy patch", style="dim")
        if parsed.error:
            return Text(f"Diff unavailable: {parsed.error}", style="bold #FFB86C")
        if not parsed.files:
            return Text("Diff no changes", style="dim")
        first = parsed.files[0]
        text = Text()
        text.append(f"Diff {first.path}", style="bold #F8F8F2")
        text.append(f"  {first.status}", style="#6272A4")
        text.append(f"  +{first.additions}", style="#50FA7B")
        text.append(f" -{first.deletions}", style="#FF5555")
        if len(parsed.files) > 1:
            text.append(f"  + {len(parsed.files) - 1} files", style="dim")
        if first.hunks:
            hunk = first.hunks[0]
            text.append(f"\n@@ -{hunk.old_start},{hunk.old_count} +{hunk.new_start},{hunk.new_count} @@", style="#BD93F9")
            for line in hunk.lines[:5]:
                prefix = {"context": " ", "added": "+", "deleted": "-"}[line.kind]
                style = {"context": "dim", "added": "#50FA7B", "deleted": "#FF5555"}[line.kind]
                text.append(f"\n{prefix}{line.text}", style=style)
            if len(hunk.lines) > 5 or len(first.hunks) > 1:
                text.append("\n...", style="dim")
        return text

    def on_click(self, event: Click) -> None:
        event.stop()
        self.post_message(self.Requested(self.review, self.title))


class DiffFileRow(Static):
    class Selected(Message):
        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

    def __init__(self, file: DiffFile, index: int, selected: bool, **kwargs: Any) -> None:
        self.index = index
        marker = {"added": "A", "deleted": "D", "modified": "M", "moved": "R"}[file.status]
        text = Text()
        text.append(f"{marker} ", style={"added": "#50FA7B", "deleted": "#FF5555", "modified": "#FFB86C", "moved": "#BD93F9"}[file.status])
        text.append(file.path, style="reverse" if selected else "")
        text.append(f"  +{file.additions} -{file.deletions}", style="dim")
        super().__init__(text, classes="diff-review-file-row", **kwargs)

    def on_click(self, event: Click) -> None:
        event.stop()
        self.post_message(self.Selected(self.index))


class DiffReviewView(Vertical):
    """Fullscreen-style in-app review surface for a single diff set."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(id="diff-review-view", **kwargs)
        self.review_payload: dict[str, Any] = {}
        self.review: DiffSet | None = None
        self.title = "Diff review"
        self.selected_file = 0
        self.selected_hunk = 0
        self.display = False

    def compose(self):
        yield Static("", classes="diff-review-title")
        with Horizontal(classes="diff-review-body"):
            with VerticalScroll(classes="diff-review-file-scroll"):
                yield Vertical(classes="diff-review-files")
            with VerticalScroll(classes="diff-review-patch-scroll"):
                yield Static("", classes="diff-review-patch")
        yield Static("", classes="diff-review-footer")

    def show_review(self, review: dict[str, Any], title: str) -> None:
        self.review_payload = dict(review)
        self.review = DiffSet.from_payload(self.review_payload)
        self.title = title
        self.selected_file = 0
        self.selected_hunk = 0
        self.display = True
        self.refresh_from_model()

    def hide_review(self) -> None:
        self.display = False

    def select_file(self, index: int) -> None:
        if self.review is None or not self.review.files:
            return
        self.selected_file = max(0, min(index, len(self.review.files) - 1))
        self.selected_hunk = 0
        self.refresh_from_model()

    def select_file_delta(self, delta: int) -> None:
        self.select_file(self.selected_file + delta)

    def jump_hunk(self, delta: int) -> None:
        file = self.current_file
        if file is None or not file.hunks:
            return
        self.selected_hunk = (self.selected_hunk + delta) % len(file.hunks)
        self.refresh_from_model(scroll_to_hunk=True)

    @property
    def current_file(self) -> DiffFile | None:
        if self.review is None or not self.review.files:
            return None
        return self.review.files[self.selected_file]

    def current_patch(self) -> str:
        file = self.current_file
        if file is not None:
            return unified_file(file)
        return str(self.review_payload.get("diff") or "")

    def refresh_from_model(self, *, scroll_to_hunk: bool = False) -> None:
        try:
            title = self.query_one(".diff-review-title", Static)
            files = self.query_one(".diff-review-files", Vertical)
            patch = self.query_one(".diff-review-patch", Static)
            footer = self.query_one(".diff-review-footer", Static)
        except Exception:
            return
        parsed = self.review
        title.update(self._title_text(parsed))
        files.remove_children()
        if parsed is not None and parsed.files:
            for index, file in enumerate(parsed.files):
                files.mount(DiffFileRow(file, index, index == self.selected_file))
            patch.update(self._render_file(parsed.files[self.selected_file]))
            footer.update(self._footer_text(parsed.files[self.selected_file]))
        else:
            raw = str(self.review_payload.get("diff") or "")
            patch.update(Text(raw or "No diff available.", style="dim"))
            footer.update(Text("Esc back", style="dim"))
        if scroll_to_hunk:
            self.call_after_refresh(self._scroll_to_selected_hunk)

    def on_diff_file_row_selected(self, event: DiffFileRow.Selected) -> None:
        event.stop()
        self.select_file(event.index)

    def _title_text(self, parsed: DiffSet | None) -> Text:
        text = Text(self.title, style="bold #F8F8F2")
        if parsed is not None:
            text.append(f"  {len(parsed.files)} files", style="dim")
            text.append(f"  +{parsed.additions}", style="#50FA7B")
            text.append(f" -{parsed.deletions}", style="#FF5555")
        return text

    def _footer_text(self, file: DiffFile) -> Text:
        hunk_count = len(file.hunks)
        return Text(
            f"{file.path}  hunk {self.selected_hunk + 1 if hunk_count else 0}/{hunk_count}  left/right files  [/][ ] hunks  c copy  Esc back",
            style="dim",
        )

    def _render_file(self, file: DiffFile) -> Text:
        old_width = max(1, len(str(max((line.old_line or 0 for hunk in file.hunks for line in hunk.lines), default=0))))
        new_width = max(1, len(str(max((line.new_line or 0 for hunk in file.hunks for line in hunk.lines), default=0))))
        text = Text()
        if file.old_path and file.old_path != file.path:
            text.append(f"{file.old_path} -> {file.path}\n", style="bold #BD93F9")
        for index, hunk in enumerate(file.hunks):
            style = "bold #BD93F9 reverse" if index == self.selected_hunk else "bold #BD93F9"
            text.append(f"@@ -{hunk.old_start},{hunk.old_count} +{hunk.new_start},{hunk.new_count} @@\n", style=style)
            for line in hunk.lines:
                old = "" if line.old_line is None else str(line.old_line)
                new = "" if line.new_line is None else str(line.new_line)
                prefix = {"context": " ", "added": "+", "deleted": "-"}[line.kind]
                row_style = {
                    "context": "#F8F8F2",
                    "added": "#F8F8F2 on #244836",
                    "deleted": "#F8F8F2 on #5A2731",
                }[line.kind]
                text.append(f"{old:>{old_width}} {new:>{new_width}} {prefix} {line.text}\n", style=row_style)
                if line.no_newline:
                    text.append("       \\ No newline at end of file\n", style="dim")
        if not file.hunks:
            text.append("File moved without content changes.\n", style="dim")
        return text

    def _scroll_to_selected_hunk(self) -> None:
        file = self.current_file
        if file is None:
            return
        try:
            scroll = self.query_one(".diff-review-patch-scroll", VerticalScroll)
        except Exception:
            return
        offset = sum(len(hunk.lines) + 1 for hunk in file.hunks[: self.selected_hunk])
        scroll.scroll_to(y=offset, animate=False)
