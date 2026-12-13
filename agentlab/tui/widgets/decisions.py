"""Approval and question panels."""

from __future__ import annotations

import json
from typing import Any

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.message import Message
from textual.widgets import Static, TextArea

from agentlab.tui.decisions import DecisionKind, DecisionRequest
from agentlab.tui.palette import palette_for
from agentlab.tui.state import AppState


class DecisionEditor(TextArea):
    class Submitted(Message):
        pass

    async def on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted())


class DecisionPanel(Vertical):
    can_focus = True

    class Resolved(Message):
        def __init__(self, request_id: str, action: str, text: str = "") -> None:
            super().__init__()
            self.request_id = request_id
            self.action = action
            self.text = text

    def __init__(self, state: AppState, **kwargs: Any) -> None:
        super().__init__(id="decision-panel", **kwargs)
        self.state = state
        self.request: DecisionRequest | None = None
        self._actions: list[tuple[str, str]] = []
        # Multi-question AskUserQuestion state: which question is shown and the
        # per-question selections gathered so far.
        self._questions: list[dict[str, Any]] = []
        self._q_index: int = 0
        self._selections: dict[int, list[str]] = {}
        self._custom_answers: dict[int, str] = {}

    def compose(self) -> ComposeResult:
        yield Static("", id="decision-title")
        yield Static("", id="decision-body")
        yield Static("", id="decision-options")
        yield DecisionEditor("", id="decision-editor", compact=True, soft_wrap=True, show_line_numbers=False)
        yield Static("", id="decision-hint")

    def sync(self, request: DecisionRequest | None) -> None:
        previous_id = self.request.id if self.request is not None else ""
        self.request = request
        self.display = request is not None
        if request is None or not self.is_mounted:
            return
        if previous_id != request.id:
            self.state.composer.decision_index = 0
            self.state.composer.decision_feedback = False
            self.query_one("#decision-editor", TextArea).load_text("")
            self._questions = _question_payloads(request.payload) if request.kind == DecisionKind.QUESTION else []
            self._q_index = 0
            self._selections = {}
            self._custom_answers = {}
        if request.kind == DecisionKind.QUESTION:
            title, body, self._actions = self._question_view(request)
        else:
            title, body, self._actions = _decision_content(request)
        # Short terminals retain the established four-action approval layout;
        # persistent scope choices remain available once there is room to show
        # their intent without pushing the composer off-screen.
        if request.kind == DecisionKind.APPROVAL and self.app.size.height < 22:
            self._actions = [
                ("Allow once", "approve"),
                ("Allow for session", "approve_session"),
                ("Deny", "deny"),
                ("Give guidance", "guidance"),
            ]
        colors = palette_for(self.state)
        self.query_one("#decision-title", Static).update(Text(f"▶ {title}", style=f"bold {colors.warning}"))
        self.query_one("#decision-body", Static).update(
            Text(body, style=colors.text) if isinstance(body, str) else body
        )
        self._sync_options()
        if previous_id != request.id:
            self.call_after_refresh(self.focus)

    def _sync_options(self) -> None:
        colors = palette_for(self.state)
        selected = min(self.state.composer.decision_index, max(0, len(self._actions) - 1))
        self.state.composer.decision_index = selected
        text = Text()
        for index, (label, _) in enumerate(self._actions):
            if index:
                text.append("\n")
            active = index == selected
            text.append("  ▶ " if active else "    ", style=colors.accent)
            text.append(f"{index + 1}. {label}", style=f"bold {colors.accent}" if active else colors.text_strong)
        self.query_one("#decision-options", Static).update(text)
        editor = self.query_one("#decision-editor", TextArea)
        action = self._actions[selected][1] if self._actions else ""
        editor.display = self.state.composer.decision_feedback or self._always_needs_text(action)
        editor.placeholder = "Type feedback or an answer"
        hint = "↑/↓ select · number choose · enter confirm"
        if editor.display:
            hint += " · type text before confirming"
        self.query_one("#decision-hint", Static).update(Text(hint, style=colors.text_dim))

    async def on_key(self, event: events.Key) -> None:
        if self.request is None or not self._actions:
            return
        if self.query_one("#decision-editor", TextArea).has_focus:
            return
        if event.key in {"up", "down"}:
            event.stop()
            delta = -1 if event.key == "up" else 1
            self.state.composer.decision_index = (self.state.composer.decision_index + delta) % len(self._actions)
            self.state.composer.decision_feedback = False
            self._sync_options()
            return
        if len(event.character or "") == 1 and (event.character or "").isdigit():
            index = int(event.character or "0") - 1
            if 0 <= index < len(self._actions):
                event.stop()
                event.prevent_default()
                self.state.composer.decision_index = index
                await self._choose()
            return
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            await self._choose()

    async def on_decision_editor_submitted(self, message: DecisionEditor.Submitted) -> None:
        message.stop()
        await self._choose()

    async def on_click(self, event: events.Click) -> None:
        if self.request is None or not self._actions:
            return
        options = self.query_one("#decision-options", Static)
        index = event.screen_y - options.region.y
        if 0 <= index < len(self._actions):
            self.state.composer.decision_index = index
            await self._choose()

    async def _choose(self) -> None:
        if self.request is None or not self._actions:
            return
        label, action = self._actions[self.state.composer.decision_index]
        editor = self.query_one("#decision-editor", TextArea)
        if self._needs_feedback(action) and not editor.has_focus:
            self.state.composer.decision_feedback = True
            self._sync_options()
            self.call_after_refresh(editor.focus)
            return
        if self.request.kind == DecisionKind.QUESTION:
            self._question_choose(label, action, editor.text.strip())
            return
        value = editor.text.strip()
        self.post_message(self.Resolved(self.request.id, "submit" if action == "submit_custom" else action, value))

    def _question_choose(self, label: str, action: str, value: str) -> None:
        """Handle an AskUserQuestion interaction inside the panel.

        Single-select options advance to the next question (or finish the last);
        multi-select options toggle in-place and need an explicit confirm. Only
        the final submission posts a Resolved message, carrying a JSON payload
        of per-question answers.
        """
        assert self.request is not None
        if action == "cancel":
            self.post_message(self.Resolved(self.request.id, "cancel", ""))
            return
        if action == "back":
            self._q_index = max(0, self._q_index - 1)
            self._reload_question()
            return
        if action in {"pick", "toggle"}:
            self._custom_answers.pop(self._q_index, None)
            clean = label[2:] if label.startswith("✓ ") else label
            question = self._questions[self._q_index] if self._questions else {}
            if question.get("multiSelect"):
                current = set(self._selections.get(self._q_index, []))
                if clean in current:
                    current.discard(clean)
                else:
                    current.add(clean)
                self._selections[self._q_index] = sorted(current)
                self._reload_question()
            else:
                self._selections[self._q_index] = [clean]
                self._advance_question()
            return
        if action in {"confirm", "next"}:
            self._advance_question()
            return
        if action == "finish":
            self._finish_question()
            return
        if action == "submit_custom":
            if value:
                self._custom_answers[self._q_index] = value
                self._selections.pop(self._q_index, None)
                self._advance_question()
            return

    def _question_view(self, request: DecisionRequest) -> tuple[str, str, list[tuple[str, str]]]:
        questions = self._questions
        if not questions:
            return ("Question", "No questions.", [("Cancel", "cancel")])
        index = min(self._q_index, len(questions) - 1)
        question = questions[index]
        options = [str(item.get("label") if isinstance(item, dict) else item) for item in question.get("options", [])]
        multi = bool(question.get("multiSelect"))
        selected = set(self._selections.get(index, []))
        actions: list[tuple[str, str]] = []
        for option in options:
            if multi:
                actions.append((("✓ " if option in selected else "") + option, "toggle"))
            else:
                actions.append((option, "pick"))
        if multi:
            actions.append(("Confirm selection", "confirm"))
        actions.append(("Type another answer", "submit_custom"))
        if index > 0:
            actions.append(("← Previous question", "back"))
        actions.append(("Cancel", "cancel"))
        header = str(question.get("header") or "")
        body = f"[{header}] {question.get('question', '')}" if header else str(question.get("question", ""))
        return (f"Question {index + 1}/{len(questions)}", body, actions)

    def _reload_question(self) -> None:
        if self.request is None or not self.is_mounted:
            return
        title, body, self._actions = self._question_view(self.request)
        colors = palette_for(self.state)
        self.query_one("#decision-title", Static).update(Text(f"▶ {title}", style=f"bold {colors.warning}"))
        self.query_one("#decision-body", Static).update(Text(body, style=colors.text))
        self.state.composer.decision_index = 0
        self.state.composer.decision_feedback = False
        self.query_one("#decision-editor", TextArea).load_text(self._custom_answers.get(self._q_index, ""))
        self._sync_options()
        self.call_after_refresh(self.focus)

    def _advance_question(self) -> None:
        if self._q_index + 1 >= len(self._questions):
            self._finish_question()
            return
        self._q_index += 1
        self._reload_question()

    def _finish_question(self) -> None:
        if self.request is None:
            return
        answers: list[dict[str, Any]] = []
        for index, question in enumerate(self._questions):
            if index in self._custom_answers:
                selected: list[str] = []
                answer = self._custom_answers[index]
            else:
                selected = self._selections.get(index, [])
                answer = ", ".join(selected)
            answers.append({"question": str(question.get("question", "")), "selected": selected, "answer": answer})
        self.post_message(
            self.Resolved(self.request.id, "submit", json.dumps({"questions": answers}, ensure_ascii=False))
        )

    def _needs_feedback(self, action: str) -> bool:
        return action in {"guidance", "continue_planning", "submit_custom"} or self._always_needs_text(action)

    def _always_needs_text(self, action: str) -> bool:
        return bool(
            self.request is not None and self.request.kind == DecisionKind.QUESTION and action == "submit_custom"
        )


def _question_payloads(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract the questions array from an AskUserQuestion decision payload.

    The tool now sends a Claude Code style `questions` array. A legacy flat
    {question, options: [...]} payload is wrapped into a single question so
    direct callers and old transcripts keep rendering.
    """
    questions = payload.get("questions")
    if isinstance(questions, list) and questions:
        return questions
    question = payload.get("question")
    options = payload.get("options")
    if question and isinstance(options, list) and len(options) >= 2:
        return [
            {
                "question": str(question),
                "header": "",
                "options": [{"label": str(item)} for item in options],
                "multiSelect": False,
            }
        ]
    return []


def _decision_content(request: DecisionRequest) -> tuple[str, str, list[tuple[str, str]]]:
    payload = request.payload
    if request.kind == DecisionKind.APPROVAL:
        tool = str(payload.get("tool_name") or "tool").replace("_", " ")
        if payload.get("shell_domain_approval"):
            host = str(payload.get("shell_host") or "this hostname")
            return (
                f"Allow Bash to connect to {host}?",
                "The foreground command is paused at the local domain proxy. Approval lasts for this session.",
                [("Allow for session", "approve_session"), ("Deny", "deny")],
            )
        if payload.get("web_domain_approval"):
            host = str(payload.get("web_host") or "this hostname")
            return (
                f"Allow {host}?",
                f"AgentLab will fetch this public hostname. Permanent approval stores exactly {host} in your user configuration.",
                [
                    ("Always allow this host", "approve_user_web_host"),
                    ("Allow for session", "approve_session"),
                    ("Deny", "deny"),
                    ("Give guidance", "guidance"),
                ],
            )
        return (
            f"Approve {tool}?",
            _approval_body(payload),
            [
                ("Allow once", "approve"),
                ("Allow for session", "approve_session"),
                ("Always allow for AgentLab user", "approve_user"),
                ("Always allow for this project", "approve_project"),
                ("Always allow locally", "approve_local"),
                ("Deny", "deny"),
                ("Give guidance", "guidance"),
            ],
        )
    if request.kind == DecisionKind.QUESTION:
        # The interactive DecisionPanel renders AskUserQuestion via
        # _question_view(); this flat branch only backs the legacy single
        # question payload for callers that bypass the panel.
        question = _question_payloads(payload)
        if not question:
            return ("Question", "", [("Cancel", "cancel")])
        options = [
            str(item.get("label") if isinstance(item, dict) else item) for item in question[0].get("options", [])
        ]
        actions = [(option, "submit") for option in options]
        actions.append(("Type another answer", "submit_custom"))
        actions.append(("Cancel", "cancel"))
        return ("Question", str(question[0].get("question") or ""), actions)
    if request.kind == DecisionKind.PLAN_REVIEW:
        return (
            "Ready to build with this plan?",
            str(payload.get("markdown") or payload.get("title") or "Review the proposed plan."),
            [
                ("Run with default permissions", "approve_default"),
                ("Accept edits", "approve_accept_edits"),
                ("Run automatically", "approve_auto"),
                ("Keep planning", "continue_planning"),
            ],
        )
    if request.kind == DecisionKind.PROJECT_TRUST:
        digest = str(payload.get("settings_digest") or "")[:16]
        ignored = payload.get("ignored_fields") or []
        restricted = f" Restricted fields: {', '.join(str(item) for item in ignored[:6])}." if ignored else ""
        return (
            "Trust workspace settings?",
            f"Trust is bound to this workspace, its Git identity, and settings digest {digest}. Any settings change requires a new decision.{restricted}",
            [("Trust this version", "trust"), ("Keep restricted", "deny")],
        )
    files = payload.get("changed_files") or []
    return (
        "Apply sandbox diff?",
        f"Apply {len(files)} changed files?",
        [("Apply", "approve"), ("Discard", "deny"), ("Preview diff", "diff")],
    )


def _compact_mapping(value: Any) -> str:
    if not isinstance(value, dict):
        return str(value)
    return "\n".join(f"{key}: {str(item)[:240]}" for key, item in list(value.items())[:8])


def _approval_body(payload: dict[str, Any]) -> str:
    lines = [_compact_mapping(payload.get("arguments") or {})]
    for label, key in (
        ("Reason", "permission_reason"),
        ("Rule", "matched_rule"),
        ("Mode", "matched_mode"),
        ("Risk", "permission_risk"),
        ("Sandbox", "shell_sandbox_backend"),
        ("Subcommands", "shell_subcommands"),
        ("Redirects", "shell_redirects"),
        ("Hosts", "shell_hosts"),
        ("Workspace write", "shell_workspace_write"),
        ("Rewindable", "rewindable"),
        ("Snapshot", "snapshot_error"),
        ("Allow write", "shell_filesystem_allow_write"),
        ("Deny write", "shell_filesystem_deny_write"),
        ("Deny read", "shell_filesystem_deny_read"),
    ):
        value = payload.get(key)
        if value:
            lines.append(f"{label}: {value}")
    subagent = payload.get("subagent") or {}
    if isinstance(subagent, dict) and subagent:
        lines.append(
            f"Agent: {subagent.get('agent_name') or subagent.get('agent') or subagent.get('agent_id') or 'subagent'}"
        )
    return "\n".join(line for line in lines if line)
