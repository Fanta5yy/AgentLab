"""Semantic colors shared by Textual CSS themes and Rich renderables."""

from __future__ import annotations

from dataclasses import dataclass

from agentlab.tui.state import AppState, ThemeMode, ThemeName


@dataclass(frozen=True, slots=True)
class SemanticPalette:
    primary: str
    accent: str
    text: str
    text_strong: str
    text_dim: str
    text_muted: str
    background: str
    surface: str
    user_surface: str
    execution_surface: str
    execution_gutter: str
    utility_surface: str
    border: str
    border_focus: str
    success: str
    warning: str
    error: str
    role_user: str
    shell_mode: str
    mode_accept_edits: str
    mode_plan: str
    diff_added_bg: str
    diff_deleted_bg: str
    diff_added_word_bg: str
    diff_deleted_word_bg: str
    diff_gutter: str


CLAUDE_PALETTE = SemanticPalette(
    primary="#D97757", accent="#7FC8A9", text="#E8E4DD", text_strong="#FFFDF8", text_dim="#A6A09A", text_muted="#77716A",
    background="#1C1B18", surface="#282620", user_surface="#33302B", execution_surface="#24231F", execution_gutter="#8E877E", utility_surface="#211F1B", border="#615C54", border_focus="#D97757", success="#88B97A", warning="#E6B86A",
    error="#E47B72", role_user="#E6B86A", shell_mode="#A8A0E8", mode_accept_edits="#B8A3E6", mode_plan="#7FC8A9",
    diff_added_bg="#005F00", diff_deleted_bg="#5F0000", diff_added_word_bg="#5FD75F", diff_deleted_word_bg="#FF5F5F", diff_gutter="#B8B0A7",
)

CLAUDE_LIGHT_PALETTE = SemanticPalette(
    primary="#A95236", accent="#28795C", text="#292522", text_strong="#181512", text_dim="#625C56", text_muted="#837B73",
    background="#FCFAF6", surface="#F1ECE4", user_surface="#F1ECE4", execution_surface="#F7F3ED", execution_gutter="#7A746E", utility_surface="#F6F1E9", border="#A99E91", border_focus="#A95236", success="#477B3F", warning="#916819",
    error="#B94B42", role_user="#9A6614", shell_mode="#695CBB", mode_accept_edits="#7654AA", mode_plan="#28795C",
    diff_added_bg="#5FBF5F", diff_deleted_bg="#BF5F5F", diff_added_word_bg="#87D700", diff_deleted_word_bg="#FF5F5F", diff_gutter="#6A625C",
)

CODEX_PALETTE = SemanticPalette(
    primary="#10A37F", accent="#5BD6B2", text="#E7EEE9", text_strong="#FFFFFF", text_dim="#A2ADA7", text_muted="#6F7B74",
    background="#101211", surface="#1A1E1B", user_surface="#222824", execution_surface="#171B18", execution_gutter="#87948B", utility_surface="#151815", border="#4C5850", border_focus="#10A37F", success="#74C69D", warning="#E9B44C",
    error="#E07A72", role_user="#7FD7C1", shell_mode="#A7B8FF", mode_accept_edits="#A7B8FF", mode_plan="#5BD6B2",
    diff_added_bg="#173B2C", diff_deleted_bg="#442627", diff_added_word_bg="#256047", diff_deleted_word_bg="#703334", diff_gutter="#AAB6AF",
)

OPENCODE_PALETTE = SemanticPalette(
    primary="#E7A85C", accent="#72B7FF", text="#E6E4E0", text_strong="#FFFFFF", text_dim="#AAA7A1", text_muted="#73716C",
    background="#161616", surface="#212121", user_surface="#292929", execution_surface="#1C1C1C", execution_gutter="#8A8882", utility_surface="#1A1A1A", border="#55524C", border_focus="#E7A85C", success="#8FBE77", warning="#E7A85C",
    error="#E68379", role_user="#72B7FF", shell_mode="#C2A7F6", mode_accept_edits="#C2A7F6", mode_plan="#72B7FF",
    diff_added_bg="#1B382A", diff_deleted_bg="#432627", diff_added_word_bg="#2C5C40", diff_deleted_word_bg="#6B3433", diff_gutter="#B3B0A8",
)

DRACULA_PALETTE = SemanticPalette(
    primary="#C9A8F7", accent="#A9E4ED", text="#F8F8F2", text_strong="#FFFFFF", text_dim="#B7B7C5", text_muted="#7C7C92",
    background="#282A36", surface="#343746", user_surface="#3A3D4E", execution_surface="#303340", execution_gutter="#A8A9B8", utility_surface="#2D2F3C", border="#6272A4", border_focus="#C9A8F7", success="#92D6A6", warning="#E7C38D",
    error="#E89A98", role_user="#DCE6A0", shell_mode="#E7B6D2", mode_accept_edits="#CDBCF4", mode_plan="#A9E4ED",
    diff_added_bg="#254539", diff_deleted_bg="#563139", diff_added_word_bg="#38705A", diff_deleted_word_bg="#7B4650", diff_gutter="#C0C0CA",
)

KIMI_PALETTE = SemanticPalette(
    primary="#6EAEFF", accent="#74D4C8", text="#E7ECF5", text_strong="#FFFFFF", text_dim="#A5B0C2", text_muted="#718096",
    background="#151923", surface="#202735", user_surface="#293142", execution_surface="#1B202C", execution_gutter="#94A2B5", utility_surface="#191E29", border="#536174", border_focus="#6EAEFF", success="#76C893", warning="#E9B872",
    error="#E9847E", role_user="#74D4C8", shell_mode="#B69CFF", mode_accept_edits="#B69CFF", mode_plan="#74D4C8",
    diff_added_bg="#1C4038", diff_deleted_bg="#4A2D31", diff_added_word_bg="#2F6A59", diff_deleted_word_bg="#75434A", diff_gutter="#B1BBCB",
)

PALETTES: dict[ThemeName, SemanticPalette] = {
    ThemeName.CLAUDE: CLAUDE_PALETTE,
    ThemeName.CODEX: CODEX_PALETTE,
    ThemeName.OPENCODE: OPENCODE_PALETTE,
    ThemeName.DRACULA: DRACULA_PALETTE,
    ThemeName.KIMI: KIMI_PALETTE,
}


def palette_for_name(name: ThemeName, resolved: ThemeMode = ThemeMode.DARK) -> SemanticPalette:
    if name == ThemeName.CLAUDE and resolved == ThemeMode.LIGHT:
        return CLAUDE_LIGHT_PALETTE
    return PALETTES[name]


def palette_for(state: AppState) -> SemanticPalette:
    return palette_for_name(state.theme.name, state.theme.resolved)


THEME_DETAILS: dict[ThemeName, tuple[str, str]] = {
    ThemeName.CLAUDE: ("Absolutely", "warm graphite with a restrained terracotta accent"),
    ThemeName.CODEX: ("Gippity", "near-black with OpenAI green"),
    ThemeName.OPENCODE: ("Sesame", "neutral charcoal with amber and blue"),
    ThemeName.DRACULA: ("Dracula", "the familiar violet, cyan, and pink palette"),
    ThemeName.KIMI: ("Moonlit", "midnight blue with cool cyan highlights"),
}
