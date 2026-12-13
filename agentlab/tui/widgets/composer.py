"""Prompt editor and input area layout."""

from __future__ import annotations

from typing import Any

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Static, TextArea

from agentlab.tui.config import DEFAULT_KEYBINDINGS
from agentlab.tui.decisions import DecisionRequest
from agentlab.tui.palette import palette_for
from agentlab.tui.state import AppState, ComposerMode, VimMode
from agentlab.tui.widgets.decisions import DecisionPanel


class PromptEditor(TextArea):
    class LayoutChanged(Message):
        pass

    class Submitted(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class CompletionAccepted(Message):
        pass

    class HistorySearchRequested(Message):
        pass

    class HelpRequested(Message):
        pass

    class StashRequested(Message):
        pass

    class ExternalEditorRequested(Message):
        pass

    class ShellCancelled(Message):
        pass

    class HistoryNavigationRequested(Message):
        def __init__(self, direction: str) -> None:
            super().__init__()
            self.direction = direction

    class RecallLatestRequested(Message):
        pass

    class AgentNavigationRequested(Message):
        def __init__(self, direction: str) -> None:
            super().__init__()
            self.direction = direction

    class StopSelectedAgentRequested(Message):
        pass

    class OpenSelectedAgentRequested(Message):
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

    def load_text(self, text: str) -> None:
        """Programmatic recalls behave like a user-pasted draft: cursor at end."""

        super().load_text(text)
        self.cursor_location = (text.count("\n"), len(text.rsplit("\n", 1)[-1]))

    def _is_binding(self, action: str, key: str) -> bool:
        config = getattr(self.app, "tui_config", None)
        bindings = config.effective_keybindings() if config is not None else DEFAULT_KEYBINDINGS
        return key in bindings.get(action, ())

    def _vim_state(self):
        return getattr(getattr(self.app, "state", None), "composer", None)

    def _set_vim_mode(self, mode: VimMode) -> None:
        state = self._vim_state()
        if state is None:
            return
        state.vim_mode = mode
        self.set_class(mode == VimMode.NORMAL, "vim-normal")

    def _handle_vim_normal_key(self, event: events.Key) -> bool:
        state = self._vim_state()
        if state is None or not state.vim_enabled or state.vim_mode == VimMode.INSERT:
            return False
        key = event.key
        if state.vim_mode == VimMode.VISUAL:
            if key == "escape":
                self.selection = type(self.selection).cursor(self.cursor_location)
                self._set_vim_mode(VimMode.NORMAL)
            elif key in {"h", "left"}:
                self.action_cursor_left(select=True)
            elif key in {"l", "right"}:
                self.action_cursor_right(select=True)
            elif key in {"j", "down"}:
                self.action_cursor_down(select=True)
            elif key in {"k", "up"}:
                self.action_cursor_up(select=True)
            elif key in {"d", "x"}:
                self.action_delete_right()
                self._set_vim_mode(VimMode.NORMAL)
            elif key == "y":
                state.kill_ring = self.selected_text
                self._set_vim_mode(VimMode.NORMAL)
            else:
                return False
            event.stop()
            event.prevent_default()
            return True
        actions: dict[str, tuple[str, bool]] = {
            "h": ("action_cursor_left", False),
            "left": ("action_cursor_left", False),
            "l": ("action_cursor_right", False),
            "right": ("action_cursor_right", False),
            "j": ("action_cursor_down", False),
            "down": ("action_cursor_down", False),
            "k": ("action_cursor_up", False),
            "up": ("action_cursor_up", False),
            "w": ("action_cursor_word_right", False),
            "b": ("action_cursor_word_left", False),
            "0": ("action_cursor_line_start", False),
            "$": ("action_cursor_line_end", False),
        }
        if key in actions:
            getattr(self, actions[key][0])()
        elif key == "i":
            self._set_vim_mode(VimMode.INSERT)
        elif key == "a":
            self.action_cursor_right()
            self._set_vim_mode(VimMode.INSERT)
        elif key == "I":
            self.action_cursor_line_start()
            self._set_vim_mode(VimMode.INSERT)
        elif key == "A":
            self.action_cursor_line_end()
            self._set_vim_mode(VimMode.INSERT)
        elif key == "o":
            self.action_cursor_line_end()
            self.insert("\n")
            self._set_vim_mode(VimMode.INSERT)
        elif key == "O":
            self.action_cursor_line_start()
            self.insert("\n")
            self.action_cursor_up()
            self._set_vim_mode(VimMode.INSERT)
        elif key == "v":
            self._set_vim_mode(VimMode.VISUAL)
        elif key == "x":
            self.action_delete_right()
        elif key == "d":
            self.action_delete_line()
        elif key == "u":
            self.action_undo()
        elif key == "ctrl+r":
            self.action_redo()
        elif key in {"p", "P"} and state.kill_ring:
            self.insert(state.kill_ring)
        else:
            return False
        event.stop()
        event.prevent_default()
        return True

    async def on_key(self, event: events.Key) -> None:
        state = self._vim_state()
        if state is not None and state.vim_enabled and state.vim_mode == VimMode.INSERT and event.key == "escape":
            event.stop()
            event.prevent_default()
            self._set_vim_mode(VimMode.NORMAL)
            return
        if self._handle_vim_normal_key(event):
            return
        if self._is_binding("submit", event.key):
            event.stop()
            event.prevent_default()
            row, column = self.cursor_location
            if column and self.document.get_line(row)[:column].endswith("\\"):
                self.action_delete_left()
                self.insert("\n")
                return
            self.post_message(self.Submitted(self.text))
            return
        if self._is_binding("newline", event.key):
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        if self._is_binding("accept_completion", event.key):
            event.stop()
            event.prevent_default()
            self.post_message(self.CompletionAccepted())
            return
        if self._is_binding("history_search", event.key):
            event.stop()
            event.prevent_default()
            self.post_message(self.HistorySearchRequested())
            return
        if self._is_binding("stash", event.key):
            event.stop()
            event.prevent_default()
            self.post_message(self.StashRequested())
            return
        if self._is_binding("external_editor", event.key):
            event.stop()
            event.prevent_default()
            self.post_message(self.ExternalEditorRequested())
            return
        if self._is_binding("help", event.key) and not self.text:
            event.stop()
            event.prevent_default()
            self.post_message(self.HelpRequested())
            return
        if event.key == "ctrl+u":
            event.stop()
            event.prevent_default()
            self.action_delete_to_start_of_line()
            return
        if event.key == "ctrl+k":
            event.stop()
            event.prevent_default()
            self.action_delete_to_end_of_line()
            return
        if event.key == "ctrl+w":
            event.stop()
            event.prevent_default()
            self.action_delete_word_left()
            return
        if self._is_binding("undo", event.key):
            event.stop()
            event.prevent_default()
            self.action_undo()
            return
        if event.key in {"shift+up", "shift+down"} and not self.text:
            event.stop()
            event.prevent_default()
            self.post_message(self.AgentNavigationRequested("up" if event.key == "shift+up" else "down"))
            return
        if event.key == "backspace" and not self.text and self.has_class("shell-mode"):
            event.stop()
            event.prevent_default()
            self.post_message(self.ShellCancelled())
            return
        if event.key == "ctrl+up" and not self.text:
            event.stop()
            event.prevent_default()
            self.post_message(self.RecallLatestRequested())
            return
        completion_active = bool(
            getattr(getattr(self.app, "state", None), "composer", None) and self.app.state.composer.completion_items
        )
        if (
            not completion_active
            and event.key in self._history_keys()
            and (not self.text or self.has_class("history-navigation") or self._at_history_boundary(event.key))
        ):
            event.stop()
            event.prevent_default()
            self.post_message(
                self.HistoryNavigationRequested("up" if event.key in self._previous_history_keys() else "down")
            )
            return
        if event.key == "k" and not self.text and self.has_class("agent-panel-active"):
            event.stop()
            event.prevent_default()
            self.post_message(self.StopSelectedAgentRequested())
            return
        if event.key == "f" and not self.text and self.has_class("agent-panel-active"):
            event.stop()
            event.prevent_default()
            self.post_message(self.OpenSelectedAgentRequested())

    def _previous_history_keys(self) -> tuple[str, ...]:
        return tuple(self._binding_keys("history_previous"))

    def _history_keys(self) -> tuple[str, ...]:
        return (*self._previous_history_keys(), *self._binding_keys("history_next"))

    def _binding_keys(self, action: str) -> tuple[str, ...]:
        config = getattr(self.app, "tui_config", None)
        bindings = config.effective_keybindings() if config is not None else DEFAULT_KEYBINDINGS
        return tuple(bindings.get(action, ()))

    def _at_history_boundary(self, key: str) -> bool:
        return self.cursor_at_first_line if key in self._previous_history_keys() else self.cursor_at_last_line

    def on_text_area_changed(self, _: TextArea.Changed) -> None:
        lines = max(1, self.text.count("\n") + 1)
        self.styles.height = min(8, lines)
        if isinstance(self.parent, PromptFrame):
            height = min(10, max(3, lines + 2))
            if self.parent.styles.height != height:
                self.parent.styles.height = height
                self.post_message(self.LayoutChanged())


class PromptFrame(Horizontal):
    def compose(self) -> ComposeResult:
        yield Static(">", id="prompt-marker")
        yield PromptEditor()

    def sync(self, state: AppState) -> None:
        shell = state.composer.mode == ComposerMode.SHELL
        self.set_class(shell, "shell-mode")
        self.styles.background = palette_for(state).surface
        marker = self.query_one("#prompt-marker", Static)
        marker.update("!" if shell else ">")
        self.border_title = " ! shell mode " if shell else ""
        editor = self.query_one(PromptEditor)
        editor.set_class(state.composer.vim_enabled, "vim-enabled")
        editor.set_class(state.composer.vim_mode == VimMode.NORMAL, "vim-normal")


class ComposerSlot(Vertical):
    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__(id="composer-slot", **kwargs)
        self.state = state

    def compose(self) -> ComposeResult:
        yield PromptFrame(id="prompt-frame")
        yield DecisionPanel(self.state)

    def sync(self, request: DecisionRequest | None = None) -> None:
        frame = self.query_one(PromptFrame)
        editor = self.query_one(PromptEditor)
        decision = self.query_one(DecisionPanel)
        overlay_active = bool(getattr(self.app, "secondary_overlay_active", False))
        self.display = not overlay_active
        prompt_visible = not overlay_active and self.state.composer.mode in {ComposerMode.PROMPT, ComposerMode.SHELL}
        frame.display = prompt_visible
        editor.display = prompt_visible
        editor.set_class(self.state.composer.mode == ComposerMode.SHELL, "shell-mode")
        editor.set_class(self.state.navigation.agent_panel_active, "agent-panel-active")
        editor.placeholder = self.state.composer.placeholder
        frame.sync(self.state)
        decision.state = self.state
        decision.sync(None if overlay_active else request)
        if overlay_active:
            decision.display = False
            self.styles.height = 0
            self.styles.max_height = 0
            return
        if decision.display:
            # A fixed composer height from the preceding prompt must not cap
            # the decision panel's intrinsic measurement.
            # Reserve the panel's final row as well as its content so a
            # short approval prompt does not grow a distracting scrollbar.
            desired_height = 2 + decision.get_content_height(self.app.size, self.app.size, self.app.size.width)
        else:
            desired_height = self.get_content_height(self.app.size, self.app.size, self.app.size.width)
        desired_height = max(3, min(18, desired_height))
        self.styles.height = desired_height
        # The parent lower-chrome has an explicit height budget. Recompute it
        # now instead of waiting for a later Textual layout message.
        if self.is_mounted:
            self.app._sync_flow_layout()
