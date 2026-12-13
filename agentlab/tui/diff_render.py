"""Rich renderables shared by inline tool diffs and the full review screen."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable

from pygments.lexers import ClassNotFound, get_lexer_for_filename
from rich.cells import cell_len
from rich.console import Console, Group
from rich.text import Text

from agentlab.tui.palette import SemanticPalette
from agentlab.workspace.diff import DiffFile, DiffLine, DiffSet

INLINE_ROWS = 60
EXPANDED_ROWS = 400
WORD_DIFF_MAX_LENGTH = 512
WORD_DIFF_MAX_RATIO = 0.60
# CJK ideographs deliberately remain individual tokens. A whitespace-delimited
# tokenizer would treat an entire Chinese sentence as one replacement span.
_TOKENS = re.compile(r"\s+|[A-Za-z0-9_]+|[\u3400-\u9fff]|[^\w\s]", re.UNICODE)


@dataclass(frozen=True, slots=True)
class DiffRenderOptions:
    width: int
    syntax_highlighting: bool = True
    max_rows: int | None = None
    show_file_headers: bool = True


def render_diff_set(review: DiffSet, palette: SemanticPalette, options: DiffRenderOptions) -> Group:
    rows: list[Text] = []
    for file_index, file in enumerate(review.files):
        if file_index:
            rows.append(Text())
        rows.extend(render_file(file, palette, options, include_header=options.show_file_headers))
    if not rows:
        rows.append(Text(review.error or "No textual diff available.", style=palette.text_dim))
    return Group(*_limit_rows(rows, options.max_rows, palette))


def render_file(file: DiffFile, palette: SemanticPalette, options: DiffRenderOptions, *, include_header: bool = True) -> list[Text]:
    rows: list[Text] = []
    if include_header:
        header = Text()
        if file.old_path and file.old_path != file.path:
            header.append(f"{file.old_path} -> ", style=palette.text_dim)
        header.append(file.path, style=f"bold {palette.text_strong}")
        header.append(f"  +{file.additions}", style=palette.success)
        header.append(f" -{file.deletions}", style=palette.error)
        rows.extend(_wrap_text(header, max(12, options.width)))
    line_width = max(12, options.width)
    gutter_width = _gutter_width(file)
    for hunk_index, hunk in enumerate(file.hunks):
        if hunk_index:
            # Claude Code keeps hunk boundaries out of the conversation flow;
            # a small ellipsis says that the unchanged middle is omitted.
            rows.extend(_wrap_text(Text("...", style=palette.text_dim), line_width))
        rows.extend(_render_hunk(hunk.lines, file.path, gutter_width, line_width, palette, options.syntax_highlighting))
    if not file.hunks:
        rows.append(Text("File moved without textual changes.", style=palette.text_dim))
    return _limit_rows(rows, options.max_rows, palette)


def _render_hunk(
    lines: Iterable[DiffLine],
    path: str,
    gutter_width: int,
    width: int,
    palette: SemanticPalette,
    syntax_highlighting: bool,
) -> list[Text]:
    rows: list[Text] = []
    materialized = list(lines)
    pairs = _replacement_pairs(materialized)
    for index, line in enumerate(materialized):
        word_spans = _word_spans(line, pairs.get(index))
        rows.extend(_render_line(line, path, gutter_width, width, palette, syntax_highlighting, word_spans))
        if line.no_newline:
            rows.extend(
                _wrap_text(
                    Text(" " * (gutter_width + 3) + "\\ No newline at end of file", style=palette.text_dim),
                    width,
                )
            )
    return rows


def _replacement_pairs(lines: list[DiffLine]) -> dict[int, DiffLine]:
    pairs: dict[int, DiffLine] = {}
    index = 0
    while index < len(lines):
        if lines[index].kind != "deleted":
            index += 1
            continue
        deleted_start = index
        while index < len(lines) and lines[index].kind == "deleted":
            index += 1
        added_start = index
        while index < len(lines) and lines[index].kind == "added":
            index += 1
        for offset in range(min(added_start - deleted_start, index - added_start)):
            deleted = lines[deleted_start + offset]
            added = lines[added_start + offset]
            if len(deleted.text) <= WORD_DIFF_MAX_LENGTH and len(added.text) <= WORD_DIFF_MAX_LENGTH:
                pairs[deleted_start + offset] = added
                pairs[added_start + offset] = deleted
    return pairs


def _word_spans(line: DiffLine, paired: DiffLine | None) -> list[tuple[int, int]]:
    if paired is None:
        return []
    old, new = (line.text, paired.text) if line.kind == "deleted" else (paired.text, line.text)
    old_tokens = _TOKENS.findall(old)
    new_tokens = _TOKENS.findall(new)
    matcher = SequenceMatcher(None, old_tokens, new_tokens, autojunk=False)
    changed = sum(
        sum(bool(token.strip()) for token in old_tokens[i1:i2]) + sum(bool(token.strip()) for token in new_tokens[j1:j2])
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    )
    total = sum(bool(token.strip()) for token in old_tokens) + sum(bool(token.strip()) for token in new_tokens)
    if (not old_tokens and not new_tokens) or changed / max(1, total) > WORD_DIFF_MAX_RATIO:
        return []
    target_tokens = old_tokens if line.kind == "deleted" else new_tokens
    target_ranges: list[tuple[int, int]] = []
    cursor = 0
    for token in target_tokens:
        target_ranges.append((cursor, cursor + len(token)))
        cursor += len(token)
    spans: list[tuple[int, int]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        start_index, end_index = (i1, i2) if line.kind == "deleted" else (j1, j2)
        if start_index < end_index:
            spans.append((target_ranges[start_index][0], target_ranges[end_index - 1][1]))
    return spans


def _render_line(
    line: DiffLine,
    path: str,
    gutter_width: int,
    width: int,
    palette: SemanticPalette,
    syntax_highlighting: bool,
    word_spans: list[tuple[int, int]],
) -> list[Text]:
    line_number = line.old_line if line.kind == "deleted" else line.new_line
    number = "" if line_number is None else str(line_number)
    marker = {"context": " ", "added": "+", "deleted": "-"}[line.kind]
    prefix = f"{number:>{gutter_width}} {marker} "
    content_width = max(1, width - cell_len(prefix))
    content = _highlight(line.text, path, palette, syntax_highlighting)
    background = {"added": palette.diff_added_bg, "deleted": palette.diff_deleted_bg}.get(line.kind)
    if background:
        # Apply the full-row base color before the more specific word spans.
        # Rich resolves overlapping spans in append order, so this preserves
        # the stronger replacement color below.
        content.stylize(f"on {background}")
    for start, end in word_spans:
        content.stylize(f"on {palette.diff_added_word_bg if line.kind == 'added' else palette.diff_deleted_word_bg}", start, end)
    segments = _wrap_text(content, content_width)
    output: list[Text] = []
    for index, segment in enumerate(segments):
        row_prefix = prefix if index == 0 else " " * cell_len(prefix)
        row = Text(row_prefix, style=f"on {background}" if background else "")
        row.stylize(palette.diff_gutter, 0, len(row_prefix))
        row.append_text(segment)
        if background:
            padding = max(0, width - cell_len(row.plain))
            row.append(" " * padding, style=f"on {background}")
        output.append(row)
    return output


def _highlight(value: str, path: str, palette: SemanticPalette, enabled: bool) -> Text:
    text = Text(value, style=palette.text)
    if not enabled or not value:
        return text
    try:
        lexer = get_lexer_for_filename(Path(path).name, stripall=False)
    except ClassNotFound:
        return text
    for start, token, token_value in lexer.get_tokens_unprocessed(value):
        end = start + len(token_value)
        name = str(token)
        if "Comment" in name:
            text.stylize(palette.text_muted, start, end)
        elif "String" in name:
            text.stylize(palette.accent, start, end)
        elif "Keyword" in name:
            text.stylize(palette.primary, start, end)
        elif "Number" in name:
            text.stylize(palette.warning, start, end)
    return text


def _wrap_text(text: Text, width: int) -> list[Text]:
    if cell_len(text.plain) <= width:
        return [text]
    # Text.wrap preserves style spans and handles double-width CJK cells.
    console = Console(width=width, force_terminal=False, color_system=None)
    return list(text.wrap(console, width, overflow="fold")) or [Text("")]


def _gutter_width(file: DiffFile) -> int:
    line_numbers = [line.old_line or line.new_line or 0 for hunk in file.hunks for line in hunk.lines]
    return max(1, len(str(max(line_numbers, default=0))))


def _limit_rows(rows: list[Text], maximum: int | None, palette: SemanticPalette) -> list[Text]:
    if maximum is None or len(rows) <= maximum:
        return rows
    omitted = len(rows) - maximum
    return [*rows[:maximum], Text(f"... {omitted} diff rows omitted ...", style=palette.text_dim)]
