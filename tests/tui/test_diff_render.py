from __future__ import annotations

from rich.cells import cell_len

from agentlab.tui.diff_render import DiffRenderOptions, render_diff_set, render_file
from agentlab.tui.palette import CLAUDE_PALETTE
from agentlab.workspace.diff import build_diff_set, build_file_diff, unified_file


def _rows(before: str, after: str, *, path: str = "example.py", width: int = 56):
    file = build_file_diff(path=path, before=before, after=after)
    assert file is not None
    return render_file(file, CLAUDE_PALETTE, DiffRenderOptions(width=width), include_header=False)


def _styles(row) -> list[str]:
    return [str(span.style) for span in row.spans]


def test_renderer_marks_full_rows_and_replacement_words() -> None:
    rows = _rows("value = old\n", "value = new\n")

    assert any(f"on {CLAUDE_PALETTE.diff_deleted_bg}" in style for style in _styles(rows[0]))
    assert any(f"on {CLAUDE_PALETTE.diff_added_bg}" in style for style in _styles(rows[1]))
    assert any(f"on {CLAUDE_PALETTE.diff_deleted_word_bg}" in style for style in _styles(rows[0]))
    assert any(f"on {CLAUDE_PALETTE.diff_added_word_bg}" in style for style in _styles(rows[1]))
    assert all(cell_len(row.plain) == 56 for row in rows)


def test_renderer_skips_word_highlights_for_major_replacement() -> None:
    rows = _rows("alpha beta gamma delta epsilon\n", "one two three four five\n")

    assert not any(CLAUDE_PALETTE.diff_deleted_word_bg in style for style in _styles(rows[0]))
    assert not any(CLAUDE_PALETTE.diff_added_word_bg in style for style in _styles(rows[1]))


def test_renderer_uses_syntax_when_available_and_plain_text_when_not() -> None:
    python_rows = _rows("def old():\n", "def new():\n")
    unknown_rows = _rows("def old():\n", "def new():\n", path="example.unknown")

    assert any(CLAUDE_PALETTE.primary in style for style in _styles(python_rows[0]))
    assert not any(CLAUDE_PALETTE.primary in style for style in _styles(unknown_rows[0]))


def test_renderer_wraps_cjk_long_lines_and_shows_missing_newline() -> None:
    rows = _rows("中文内容很长很长很长很长很长\n", "中文内容很长很长已经修改很长很长", width=16)

    assert len(rows) > 3
    assert all(cell_len(row.plain) <= 16 for row in rows)
    assert "No newline\nat end of file" in "\n".join(row.plain.rstrip() for row in rows)


def test_renderer_uses_ellipsis_between_hunks_without_showing_patch_headers() -> None:
    before = "".join(f"line {index}\n" for index in range(10))
    after = before.replace("line 0\n", "first changed\n").replace("line 9\n", "last changed\n")
    file = build_file_diff(path="example.py", before=before, after=after, context_lines=1)
    assert file is not None
    assert len(file.hunks) == 2

    rows = render_file(file, CLAUDE_PALETTE, DiffRenderOptions(width=56), include_header=False)
    rendered = "\n".join(row.plain.rstrip() for row in rows)

    assert "@@" not in rendered
    assert "\n...\n" in rendered
    assert "@@" in unified_file(file)


def test_inline_single_file_uses_the_tool_title_instead_of_a_second_file_header() -> None:
    file = build_file_diff(path="example.py", before="old\n", after="new\n")
    review = build_diff_set(source="tool_preview", files=[file])

    inline = render_diff_set(
        review,
        CLAUDE_PALETTE,
        DiffRenderOptions(width=72, show_file_headers=False),
    )
    rendered = "\n".join(row.plain.rstrip() for row in inline.renderables)

    assert "example.py  +1 -1" not in rendered
    assert "@@" not in rendered


def test_renderer_limits_inline_and_expanded_rows() -> None:
    before = "".join(f"before {index}\n" for index in range(230))
    after = "".join(f"after {index}\n" for index in range(230))
    file = build_file_diff(path="many.txt", before=before, after=after, context_lines=0)
    review = build_diff_set(source="tool_preview", files=[file])

    inline = render_diff_set(review, CLAUDE_PALETTE, DiffRenderOptions(width=72, max_rows=60))
    expanded = render_diff_set(review, CLAUDE_PALETTE, DiffRenderOptions(width=72, max_rows=400))

    assert len(inline.renderables) == 61
    assert "omitted" in inline.renderables[-1].plain
    assert len(expanded.renderables) == 401
    assert "omitted" in expanded.renderables[-1].plain
