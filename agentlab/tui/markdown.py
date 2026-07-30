"""Theme-aware Rich Markdown rendering for the conversation transcript."""

from __future__ import annotations

from collections.abc import Iterable
import re

from pygments.token import Comment, Keyword, Name, Number, Operator, String, Token
from rich.console import Console, ConsoleOptions, RenderResult
from rich.markdown import Markdown
from rich.style import Style
from rich.syntax import SyntaxTheme
from rich.theme import Theme

from agentlab.tui.palette import SemanticPalette


_DOCUMENT_MARKDOWN_FENCE = re.compile(r"\A```(?:markdown|md)\s*\n(.*)\n```\s*\Z", re.IGNORECASE | re.DOTALL)


def unwrap_markdown_document(markup: str) -> str:
    """Remove a provider-added fence around an entire Markdown document."""

    match = _DOCUMENT_MARKDOWN_FENCE.match(markup.strip())
    return match.group(1) if match is not None else markup


class PaletteSyntaxTheme(SyntaxTheme):
    """Keep code samples expressive without falling back to ANSI primaries."""

    def __init__(self, colors: SemanticPalette) -> None:
        self.colors = colors

    def get_background_style(self) -> Style:
        return Style(bgcolor=self.colors.surface)

    def get_style_for_token(self, token_type: tuple[str, ...]) -> Style:
        if token_type in Comment:
            return Style(color=self.colors.text_muted, italic=True)
        if token_type in Keyword:
            return Style(color=self.colors.primary, bold=True)
        if token_type in String:
            return Style(color=self.colors.role_user)
        if token_type in Number:
            return Style(color=self.colors.mode_accept_edits)
        if token_type in Name.Function or token_type in Name.Class:
            return Style(color=self.colors.accent)
        if token_type in Name.Builtin or token_type in Name.Decorator:
            return Style(color=self.colors.shell_mode)
        if token_type in Operator:
            return Style(color=self.colors.text_dim)
        if token_type in Token:
            return Style(color=self.colors.text)
        return Style(color=self.colors.text)


def markdown_theme(colors: SemanticPalette) -> Theme:
    """Replace Rich's bright default Markdown styles with semantic colors."""

    return Theme(
        {
            "markdown.paragraph": colors.text,
            "markdown.text": colors.text,
            "markdown.em": f"italic {colors.text_dim}",
            "markdown.strong": f"bold {colors.text_strong}",
            "markdown.code": f"bold {colors.accent} on {colors.surface}",
            "markdown.code_block": f"{colors.text} on {colors.surface}",
            "markdown.block_quote": f"italic {colors.shell_mode}",
            "markdown.list": colors.text,
            "markdown.item": colors.text,
            "markdown.item.bullet": colors.text_dim,
            "markdown.item.number": colors.text_dim,
            "markdown.hr": colors.border,
            "markdown.h1": f"bold {colors.primary}",
            "markdown.h2": f"bold {colors.shell_mode}",
            "markdown.h3": f"bold {colors.mode_accept_edits}",
            "markdown.h4": f"italic {colors.accent}",
            "markdown.h5": f"bold {colors.text_strong}",
            "markdown.h6": colors.text_dim,
            "markdown.h7": f"italic {colors.text_dim}",
            "markdown.link": colors.accent,
            "markdown.link_url": f"underline {colors.accent}",
            "markdown.s": f"strike {colors.text_dim}",
            "markdown.table.border": colors.border,
            "markdown.table.header": f"bold {colors.primary}",
            "markdown.kbd": f"bold {colors.role_user} on {colors.surface}",
        }
    )


class ThemedMarkdown(Markdown):
    """Markdown whose syntax roles are scoped to one transcript entry."""

    def __init__(self, markup: str, colors: SemanticPalette) -> None:
        super().__init__(
            markup,
            code_theme=PaletteSyntaxTheme(colors),
            style=colors.text,
        )
        self._theme = markdown_theme(colors)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> Iterable[RenderResult]:
        with console.use_theme(self._theme):
            yield from super().__rich_console__(console, options)
