"""Semantic colors shared by Textual CSS themes and Rich renderables."""

from __future__ import annotations

from dataclasses import dataclass

from agentlab.tui.state import AppState, ThemeMode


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
    border: str
    border_focus: str
    success: str
    warning: str
    error: str
    role_user: str
    shell_mode: str
    mode_accept_edits: str
    mode_plan: str


DARK_PALETTE = SemanticPalette(
    primary="#4FA8FF",
    accent="#5BC0BE",
    text="#E0E0E0",
    text_strong="#F5F5F5",
    text_dim="#888888",
    text_muted="#6B6B6B",
    background="#17191D",
    surface="#202329",
    border="#5A5A5A",
    border_focus="#E8A838",
    success="#4EC87E",
    warning="#E8A838",
    error="#E85454",
    role_user="#FFCB6B",
    shell_mode="#BD93F9",
    mode_accept_edits="#AF87FF",
    mode_plan="#48968C",
)

LIGHT_PALETTE = SemanticPalette(
    primary="#1565C0",
    accent="#00838F",
    text="#1A1A1A",
    text_strong="#1A1A1A",
    text_dim="#454545",
    text_muted="#5F5F5F",
    background="#FAFAF9",
    surface="#F1F2F3",
    border="#737373",
    border_focus="#92660A",
    success="#0E7A38",
    warning="#92660A",
    error="#B91C1C",
    role_user="#9A4A00",
    shell_mode="#7C3AED",
    mode_accept_edits="#8700FF",
    mode_plan="#006666",
)


def palette_for(state: AppState) -> SemanticPalette:
    return LIGHT_PALETTE if state.theme.resolved == ThemeMode.LIGHT else DARK_PALETTE
