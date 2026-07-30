from __future__ import annotations

from io import StringIO

from rich.console import Console

from agentlab.tui.markdown import ThemedMarkdown, unwrap_markdown_document
from agentlab.tui.palette import palette_for_name
from agentlab.tui.state import ThemeName


def test_themed_markdown_uses_dracula_semantic_roles_instead_of_rich_defaults() -> None:
    console = Console(width=80, record=True, file=StringIO(), force_terminal=True, color_system="truecolor")
    console.print(
        ThemedMarkdown(
            "# Main\n\n## Summary\n\n`inline` **strong**\n\n| Key | Value |\n| --- | --- |\n| x | `y` |",
            palette_for_name(ThemeName.DRACULA),
        )
    )
    svg = console.export_svg().lower()

    assert "#c9a8f7" in svg  # heading and table header
    assert "#e7b6d2" in svg  # secondary heading
    assert "#a9e4ed" in svg  # inline code


def test_every_theme_defines_distinct_message_and_execution_surfaces() -> None:
    for name in ThemeName:
        palette = palette_for_name(name)
        assert palette.user_surface != palette.background
        assert palette.execution_surface != palette.background
        assert palette.execution_gutter not in {palette.background, palette.execution_surface}
        assert palette.utility_surface != palette.background


def test_unwrap_markdown_document_removes_only_an_outer_markdown_fence() -> None:
    markup = "```markdown\n## Summary\n\n- Keep this\n\n```python\nprint('code')\n```\n```"

    assert unwrap_markdown_document(markup) == "## Summary\n\n- Keep this\n\n```python\nprint('code')\n```"
    assert unwrap_markdown_document("```python\n## Not a document\n```").startswith("```python")
