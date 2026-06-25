"""Terminal UI for AgentLab."""

from __future__ import annotations

import asyncio
import os
import re
import shlex
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Key
from textual.widgets import Button, Collapsible, Footer, Input, Static

from agentlab.config import DEFAULT_MODEL
from agentlab.core.agent import CodingAgent
from agentlab.env import load_agentlab_env
from agentlab.permissions import PermissionDecision, PermissionMode, decide_tool_permission
from agentlab.providers import DeepSeekProvider, LLMProvider, ToolCall
from agentlab.session import SessionStore
from agentlab.tools import ToolStatus, create_default_registry
from agentlab.tui.models import ApprovalViewModel, RunViewModel, ToolStepStatus, ToolStepViewModel


def _now() -> datetime:
    return datetime.now()


def _excerpt(text: str, max_chars: int = 4000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[truncated]"


def _status_from_tool_status(status: ToolStatus | str) -> ToolStepStatus:
    value = str(status)
    if value == ToolStatus.OK:
        return ToolStepStatus.OK
    if value == ToolStatus.DENIED:
        return ToolStepStatus.DENIED
    return ToolStepStatus.ERROR


def _style_for_status(status: ToolStepStatus) -> str:
    match status:
        case ToolStepStatus.OK:
            return "green"
        case ToolStepStatus.ERROR:
            return "red"
        case ToolStepStatus.DENIED:
            return "dim"
        case ToolStepStatus.AWAITING_APPROVAL:
            return "yellow"
        case ToolStepStatus.RUNNING:
            return "cyan"
        case _:
            return "yellow"


class StatusBar(Static):
    """Compact session status."""

    def update_status(
        self,
        *,
        cwd: Path,
        model: str,
        session_id: str,
        mode: PermissionMode,
        busy: bool,
    ) -> None:
        state = "busy" if busy else "idle"
        self.update(f" {cwd.name}  |  {model}  |  {session_id}  |  {mode}  |  {state}")


class UserMessage(Static):
    def __init__(self, text: str) -> None:
        super().__init__(Panel(text, title="you", border_style="cyan"), classes="message user-message")


class AssistantMessage(Static):
    def __init__(self, text: str) -> None:
        super().__init__(Panel(text or "[empty]", title="agentlab", border_style="green"), classes="message assistant-message")


class SystemMessage(Static):
    def __init__(self, text: str) -> None:
        super().__init__(Text(text, style="dim"), classes="message system-message")


class ApprovalPrompt(Vertical):
    """Inline approval controls for a tool step."""

    BINDINGS = [
        Binding("y", "approve", "Approve", show=False),
        Binding("n", "deny", "Deny", show=False),
        Binding("escape", "deny", "Deny", show=False),
    ]

    can_focus = True

    def __init__(self, step: ToolStepViewModel) -> None:
        super().__init__(classes="approval")
        self.step = step

    def compose(self) -> ComposeResult:
        yield Static(self._summary(), classes="approval-summary")
        with Horizontal(classes="approval-actions"):
            yield Button("Approve", id=f"approve-{self.step.tool_call_id}", variant="success", compact=True)
            yield Button("Deny", id=f"deny-{self.step.tool_call_id}", variant="error", compact=True)
            yield Static("y approve  n/esc deny", classes="approval-hint")

    def _summary(self) -> str:
        if self.step.name == "run_shell":
            command = self.step.arguments.get("command", "")
            timeout = self.step.arguments.get("timeout_seconds", 30)
            return f"Approval required: run shell `{command}` timeout={timeout}s"
        if self.step.name in {"write_file", "edit_file"}:
            path = self.step.arguments.get("path", "")
            return f"Approval required: {self.step.name} `{path}`"
        return f"Approval required: {self.step.name}"

    async def on_mount(self) -> None:
        self.focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id and event.button.id.startswith("approve-"):
            self._resolve(True)
        elif event.button.id and event.button.id.startswith("deny-"):
            self._resolve(False)

    def action_approve(self) -> None:
        self._resolve(True)

    def action_deny(self) -> None:
        self._resolve(False)

    def _resolve(self, value: bool) -> None:
        if self.step.approval and not self.step.approval.future.done():
            self.step.approval.future.set_result(value)


class ToolStepWidget(Collapsible):
    """A collapsible, updateable tool step."""

    def __init__(self, step: ToolStepViewModel) -> None:
        self.step = step
        super().__init__(title="", collapsed=True, classes=f"tool-step {step.status}")

    def compose(self) -> ComposeResult:
        yield Static("", classes="tool-args")
        yield Vertical(classes="tool-diff")
        yield Static("", classes="tool-result")
        yield Vertical(classes="tool-approval")

    async def on_mount(self) -> None:
        self.refresh_from_model()

    def refresh_from_model(self) -> None:
        if not self.is_mounted:
            return
        self.title = self._step_title()
        self.set_classes(f"tool-step {self.step.status}")
        args = self.query_one(".tool-args", Static)
        args.update(self._argument_panel())

        diff_container = self.query_one(".tool-diff", Vertical)
        diff_container.remove_children()
        if self.step.diff_preview:
            diff = str(self.step.diff_preview.get("diff") or "")
            error = self.step.diff_preview.get("error")
            if diff:
                diff_container.mount(
                    Static(
                        Panel(
                            Syntax(diff, "diff", word_wrap=True),
                            title=f"diff {self.step.diff_preview.get('path', '')}",
                            border_style="yellow",
                        )
                    )
                )
            elif error:
                diff_container.mount(Static(Text(f"diff preview unavailable: {error}", style="yellow")))

        result = self.query_one(".tool-result", Static)
        if self.step.result_excerpt:
            result.update(Panel(self._result_renderable(), title="result", border_style=_style_for_status(self.step.status)))
        else:
            result.update("")

        approval = self.query_one(".tool-approval", Vertical)
        approval.remove_children()
        if self.step.status == ToolStepStatus.AWAITING_APPROVAL and self.step.approval:
            approval.mount(ApprovalPrompt(self.step))

        self.collapsed = self.step.status not in {
            ToolStepStatus.AWAITING_APPROVAL,
            ToolStepStatus.RUNNING,
            ToolStepStatus.ERROR,
        }
        if self.step.diff_preview and self.step.status in {ToolStepStatus.AWAITING_APPROVAL, ToolStepStatus.OK}:
            self.collapsed = False

    def _step_title(self) -> str:
        subject = f" {self.step.subject}" if self.step.subject else ""
        elapsed = f" {self.step.elapsed_ms}ms" if self.step.elapsed_ms is not None else ""
        return f"{self.step.name}{subject} {self.step.status}{elapsed}"

    def _argument_panel(self) -> Panel:
        lines = []
        for key, value in self.step.arguments.items():
            rendered = str(value)
            if len(rendered) > 500:
                rendered = rendered[:500] + "... [truncated]"
            lines.append(f"{key}: {rendered}")
        content = "\n".join(lines) or "[no arguments]"
        return Panel(content, title="arguments", border_style="dim")

    def _result_renderable(self) -> object:
        if self.step.name == "read_file" and self.step.arguments.get("path"):
            suffix = Path(str(self.step.arguments["path"])).suffix.lstrip(".") or "text"
            return Syntax(self.step.result_excerpt, suffix, word_wrap=True)
        return self.step.result_excerpt


class RunBlock(Vertical):
    """A structured block for one user request and its agent activity."""

    def __init__(self, run: RunViewModel) -> None:
        super().__init__(classes="run-block", id=f"run-{run.run_id}")
        self.run = run

    def compose(self) -> ComposeResult:
        yield UserMessage(self.run.user_text)
        yield Vertical(classes="run-messages")
        yield Vertical(classes="run-tools")

    async def on_mount(self) -> None:
        self.refresh_from_model()

    def refresh_from_model(self) -> None:
        messages = self.query_one(".run-messages", Vertical)
        messages.remove_children()
        for message in self.run.assistant_messages:
            messages.mount(AssistantMessage(message))

        tools = self.query_one(".run-tools", Vertical)
        existing = {widget.id: widget for widget in tools.query(ToolStepWidget)}
        for step in self.run.tool_steps.values():
            widget_id = f"tool-{step.tool_call_id}"
            widget = existing.get(widget_id)
            if widget is None:
                widget = ToolStepWidget(step)
                widget.id = widget_id
                tools.mount(widget)
            else:
                widget.refresh_from_model()


class TranscriptView(VerticalScroll):
    """Transcript container that owns run blocks."""

    def __init__(self) -> None:
        super().__init__(id="transcript")
        self.runs: dict[str, RunViewModel] = {}
        self.run_blocks: dict[str, RunBlock] = {}

    async def add_system(self, text: str) -> None:
        await self.mount(SystemMessage(text))
        self.scroll_end(animate=False)

    async def add_run(self, run_id: str, user_text: str) -> RunViewModel:
        run = RunViewModel(run_id=run_id, user_text=user_text)
        self.runs[run_id] = run
        block = RunBlock(run)
        self.run_blocks[run_id] = block
        await self.mount(block)
        self.scroll_end(animate=False)
        return run

    async def add_restored_message(self, role: str, content: str) -> None:
        if role == "user":
            await self.mount(UserMessage(content))
        elif role == "assistant":
            await self.mount(AssistantMessage(content))
        elif role == "tool":
            await self.mount(Static(Panel(_excerpt(content), title="tool", border_style="yellow")))
        self.scroll_end(animate=False)

    async def clear_transcript(self) -> None:
        self.runs.clear()
        self.run_blocks.clear()
        await self.remove_children()

    def get_or_create_run(self, run_id: str, user_text: str = "[restored run]") -> RunViewModel:
        if run_id in self.runs:
            return self.runs[run_id]
        run = RunViewModel(run_id=run_id, user_text=user_text)
        self.runs[run_id] = run
        block = RunBlock(run)
        self.run_blocks[run_id] = block
        self.mount(block)
        return run

    def refresh_run(self, run_id: str) -> None:
        block = self.run_blocks.get(run_id)
        if block:
            block.refresh_from_model()
        self.scroll_end(animate=False)


class AgentLabApp(App):
    """Claude Code-inspired terminal coding UI."""

    CSS = """
    Screen {
        layout: vertical;
    }

    #transcript {
        height: 1fr;
        border: solid $panel;
        padding: 0 1;
    }

    .run-block {
        margin: 1 0;
    }

    .message {
        margin-bottom: 1;
    }

    .tool-step {
        margin-bottom: 1;
        border-left: thick $panel;
        padding-left: 1;
    }

    .tool-step.awaiting_approval {
        border-left: thick $warning;
    }

    .tool-step.running {
        border-left: thick $accent;
    }

    .tool-step.ok {
        border-left: thick $success;
    }

    .tool-step.error {
        border-left: thick $error;
    }

    .approval {
        border: round $warning;
        padding: 0 1;
        margin-top: 1;
    }

    .approval-actions {
        height: auto;
    }

    .approval-hint {
        color: $text-muted;
        padding-left: 1;
    }

    #status {
        height: 1;
        background: $boost;
        color: $text;
    }

    #prompt {
        height: 3;
    }
    """

    BINDINGS = [
        Binding("shift+tab", "cycle_mode", "Mode", priority=True),
        Binding("alt+m", "cycle_mode", "Mode", priority=True),
        Binding("y", "approve_pending", "Approve", show=False, priority=True),
        Binding("n", "deny_pending", "Deny", show=False, priority=True),
        Binding("escape", "deny_pending", "Deny", show=False, priority=True),
        Binding("ctrl+c", "quit", "Quit"),
    ]

    def __init__(
        self,
        *,
        cwd: Path,
        model: str = DEFAULT_MODEL,
        permission_mode: PermissionMode = PermissionMode.DEFAULT,
        resume_session: str | None = None,
        debug: bool = False,
        provider: LLMProvider | None = None,
    ) -> None:
        super().__init__()
        self.cwd = cwd.resolve()
        load_agentlab_env(self.cwd)
        self.model = model
        self.permission_mode = permission_mode
        self.debug_enabled = debug
        self.store = SessionStore(self.cwd, resume_session)
        self.registry = create_default_registry(self.cwd)
        self.provider = provider
        self.agent: CodingAgent | None = None
        self.busy = False
        self.current_run_id: str | None = None
        self.pending_display_text: str | None = None
        self.pending_approvals: dict[str, asyncio.Future[bool]] = {}

    def compose(self) -> ComposeResult:
        yield TranscriptView()
        yield StatusBar(id="status")
        yield Input(placeholder="Ask AgentLab...", id="prompt")
        yield Footer()

    async def on_mount(self) -> None:
        self._refresh_status()
        await self._log_system("AgentLab ready")
        await self._restore_transcript()
        self.query_one("#prompt", Input).focus()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text or self.busy:
            return
        if text.startswith("/"):
            await self._handle_slash_command(text)
            return
        if text.startswith("!"):
            self._run_bang_command(text[1:].strip())
            return
        expanded = await self._expand_file_references(text)
        self._submit_to_agent(expanded, display_text=text)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action in {"approve_pending", "deny_pending"}:
            return any(not future.done() for future in self.pending_approvals.values())
        return True

    def on_key(self, event: Key) -> None:
        if not self.pending_approvals:
            return
        if event.key == "y":
            self._resolve_pending_approval(True)
            event.stop()
        elif event.key in {"n", "escape"}:
            self._resolve_pending_approval(False)
            event.stop()

    def action_cycle_mode(self) -> None:
        self.permission_mode = self.permission_mode.next_interactive()
        if self.agent:
            self.agent.set_permission_mode(self.permission_mode)
        self._refresh_status()
        self.call_later(self._log_system, f"permission mode: {self.permission_mode}")

    def action_approve_pending(self) -> None:
        self._resolve_pending_approval(True)

    def action_deny_pending(self) -> None:
        self._resolve_pending_approval(False)

    async def _handle_slash_command(self, text: str) -> None:
        parts = shlex.split(text)
        command = parts[0][1:] if parts else ""
        args = parts[1:]
        match command:
            case "help":
                await self._log_system("/help /mode /model /clear /resume /sessions /init /exit")
            case "mode":
                await self._slash_mode(args)
            case "model":
                if args:
                    self.model = args[0]
                    await self._log_system(f"model: {self.model}")
                    self._refresh_status()
                else:
                    await self._log_system(f"model: {self.model}")
            case "clear":
                await self.query_one("#transcript", TranscriptView).clear_transcript()
            case "sessions":
                sessions = SessionStore.list_sessions(self.cwd)
                await self._log_system("\n".join(sessions) or "[no sessions]")
            case "resume":
                if not args:
                    await self._log_system("usage: /resume SESSION_ID")
                    return
                try:
                    self.store = SessionStore(self.cwd, args[0])
                except FileNotFoundError as exc:
                    await self._log_system(str(exc))
                    return
                self.agent = None
                await self.query_one("#transcript", TranscriptView).clear_transcript()
                await self._restore_transcript()
                self._refresh_status()
            case "init":
                self._submit_to_agent(
                    "Inspect this workspace and create a concise AGENTS.md with project usage notes.",
                    display_text="/init",
                )
            case "exit" | "quit":
                self.exit()
            case _:
                await self._log_system(f"unknown command: /{command}")

    async def _slash_mode(self, args: list[str]) -> None:
        if not args or args[0] == "next":
            self.action_cycle_mode()
            return
        try:
            self.permission_mode = PermissionMode(args[0])
        except ValueError:
            await self._log_system("mode must be default, acceptEdits, plan, auto, or bypassPermissions")
            return
        if self.permission_mode == PermissionMode.BYPASS:
            await self._log_system("bypassPermissions can only be selected at startup with --permission-mode")
            self.permission_mode = PermissionMode.DEFAULT
            return
        if self.agent:
            self.agent.set_permission_mode(self.permission_mode)
        self._refresh_status()
        await self._log_system(f"permission mode: {self.permission_mode}")

    @work(exclusive=True)
    async def _run_bang_command(self, command: str) -> None:
        if not command:
            return
        decision = decide_tool_permission(
            mode=self.permission_mode,
            tool_name="run_shell",
            arguments={"command": command},
            cwd=self.cwd,
        )
        run_id = f"manual-{uuid4().hex}"
        tool_call = ToolCall(id=f"{run_id}-shell", name="run_shell", arguments={"command": command})
        if decision == PermissionDecision.DENY:
            await self._log_system(f"denied: {command}")
            return
        transcript = self.query_one("#transcript", TranscriptView)
        run = await transcript.add_run(run_id, f"!{command}")
        if decision == PermissionDecision.ASK:
            future = asyncio.get_running_loop().create_future()
            self.pending_approvals[tool_call.id] = future
            step = ToolStepViewModel(
                run_id=run_id,
                tool_call_id=tool_call.id,
                name="run_shell",
                arguments={"command": command},
                status=ToolStepStatus.AWAITING_APPROVAL,
                approval=ApprovalViewModel(tool_call_id=tool_call.id, future=future),
            )
            run.tool_steps[step.tool_call_id] = step
            self.query_one("#prompt", Input).disabled = True
            transcript.refresh_run(run_id)
            approved = await self._approve_tool(tool_call, decision)
            self.query_one("#prompt", Input).disabled = False
            if not approved:
                step.status = ToolStepStatus.DENIED
                step.approval = None
                step.result_excerpt = f"User denied shell command: {command}"
                transcript.refresh_run(run_id)
                await self._log_system(f"denied by user: {command}")
                return
        started_at = _now()
        result = await self.registry.run_validated("run_shell", {"command": command})
        step = ToolStepViewModel(
            run_id=run_id,
            tool_call_id=tool_call.id,
            name="run_shell",
            arguments={"command": command},
            status=_status_from_tool_status(result.status),
            started_at=started_at,
            ended_at=_now(),
            result_excerpt=_excerpt(result.content),
        )
        run.tool_steps[step.tool_call_id] = step
        transcript.refresh_run(run_id)
        self.store.append("message", {"role": "user", "content": f"Ran shell command: {command}"})
        self.store.append("message", {"role": "tool", "name": "run_shell", "content": result.to_model_content()})

    async def _expand_file_references(self, text: str) -> str:
        refs = re.findall(r"(?<!\\)@([^\s]+)", text)
        if not refs:
            return text
        blocks = []
        for ref in refs[:5]:
            result = await self.registry.run_validated("read_file", {"path": ref, "max_bytes": 20_000})
            blocks.append(f"\n\n--- @{ref} ---\n{result.content}")
        return text + "".join(blocks)

    @work(exclusive=True)
    async def _submit_to_agent(self, text: str, *, display_text: str) -> None:
        self.busy = True
        self.pending_display_text = display_text
        self._refresh_status()
        try:
            agent = self._get_agent()
            await agent.run(text)
        except Exception as exc:  # noqa: BLE001 - surface provider/runtime errors in the UI
            await self._log_system(f"error: {exc}")
        finally:
            self.busy = False
            self.current_run_id = None
            self.pending_display_text = None
            self._refresh_status()

    def _get_agent(self) -> CodingAgent:
        if self.agent:
            return self.agent
        provider = self.provider or DeepSeekProvider()
        self.provider = provider
        self.agent = CodingAgent(
            cwd=self.cwd,
            model=self.model,
            provider=provider,
            registry=self.registry,
            session=self.store,
            permission_mode=self.permission_mode,
            approve=self._approve_tool,
            emit=self._handle_agent_event,
            debug=self.debug_enabled,
        )
        return self.agent

    async def _approve_tool(self, tool_call: ToolCall, _: PermissionDecision) -> bool:
        existing = self.pending_approvals.get(tool_call.id)
        if existing is None:
            existing = asyncio.get_running_loop().create_future()
            self.pending_approvals[tool_call.id] = existing
        try:
            return await existing
        finally:
            self.pending_approvals.pop(tool_call.id, None)

    def _resolve_pending_approval(self, value: bool) -> None:
        for future in list(self.pending_approvals.values()):
            if not future.done():
                future.set_result(value)
                return

    async def _handle_agent_event(self, event_type: str, payload: dict[str, Any]) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        run_id = str(payload.get("run_id") or self.current_run_id or "")
        if event_type == "model_start":
            self.current_run_id = run_id
            if run_id and run_id not in transcript.runs:
                user_text = self.pending_display_text or str(payload.get("user_text", "[pending]"))
                await transcript.add_run(run_id, user_text)
            return
        if not run_id:
            if self.debug_enabled:
                await self._log_system(f"{event_type}: {payload}")
            return

        run = transcript.get_or_create_run(run_id)
        if run.user_text == "[pending]":
            messages = self.store.messages()
            users = [message for message in messages if message.get("role") == "user"]
            if users:
                run.user_text = str(users[-1].get("content", "[pending]"))

        if event_type == "assistant_message":
            run.assistant_messages.append(str(payload["content"]))
            transcript.refresh_run(run_id)
        elif event_type == "tool_requested":
            step = ToolStepViewModel(
                run_id=run_id,
                tool_call_id=str(payload["tool_call_id"]),
                name=str(payload["name"]),
                arguments=dict(payload.get("arguments", {})),
                status=ToolStepStatus.REQUESTED,
                diff_preview=payload.get("diff_preview"),
            )
            run.tool_steps[step.tool_call_id] = step
            transcript.refresh_run(run_id)
        elif event_type == "approval_requested":
            step = self._ensure_step(run, payload)
            step.status = ToolStepStatus.AWAITING_APPROVAL
            step.diff_preview = payload.get("diff_preview")
            future = self.pending_approvals.get(step.tool_call_id)
            if future is None:
                future = asyncio.get_running_loop().create_future()
                self.pending_approvals[step.tool_call_id] = future
            step.approval = ApprovalViewModel(tool_call_id=step.tool_call_id, future=future)
            self.query_one("#prompt", Input).disabled = True
            transcript.refresh_run(run_id)
        elif event_type == "tool_started":
            step = self._ensure_step(run, payload)
            step.status = ToolStepStatus.RUNNING
            step.started_at = _now()
            step.approval = None
            self.query_one("#prompt", Input).disabled = False
            transcript.refresh_run(run_id)
        elif event_type == "tool_finished":
            step = self._ensure_step(run, payload)
            step.status = _status_from_tool_status(payload["status"])
            if step.started_at is None:
                step.started_at = _now()
            step.ended_at = _now()
            step.result_excerpt = _excerpt(str(payload.get("result", "")))
            step.approval = None
            prompt = self.query_one("#prompt", Input)
            prompt.disabled = False
            prompt.focus()
            transcript.refresh_run(run_id)
        elif self.debug_enabled:
            await self._log_system(f"{event_type}: {payload}")

    def _ensure_step(self, run: RunViewModel, payload: dict[str, Any]) -> ToolStepViewModel:
        tool_call_id = str(payload["tool_call_id"])
        step = run.tool_steps.get(tool_call_id)
        if step is not None:
            return step
        step = ToolStepViewModel(
            run_id=run.run_id,
            tool_call_id=tool_call_id,
            name=str(payload["name"]),
            arguments=dict(payload.get("arguments", {})),
            diff_preview=payload.get("diff_preview"),
        )
        run.tool_steps[tool_call_id] = step
        return step

    async def _restore_transcript(self) -> None:
        events = self.store.load()
        transcript = self.query_one("#transcript", TranscriptView)
        has_ui_events = any(event.type == "ui_event" for event in events)
        if has_ui_events:
            for event in events[-120:]:
                if event.type != "ui_event":
                    continue
                payload = event.payload
                event_name = str(payload.get("event", ""))
                run_id = str(payload.get("run_id", ""))
                if not run_id:
                    continue
                if event_name == "run_started":
                    await transcript.add_run(run_id, str(payload.get("user_text", "[restored run]")))
                elif event_name == "assistant_message":
                    run = transcript.get_or_create_run(run_id)
                    run.assistant_messages.append(str(payload.get("content", "")))
                    transcript.refresh_run(run_id)
                elif event_name == "tool_requested":
                    run = transcript.get_or_create_run(run_id)
                    step = ToolStepViewModel(
                        run_id=run_id,
                        tool_call_id=str(payload.get("tool_call_id", "")),
                        name=str(payload.get("name", "tool")),
                        arguments=dict(payload.get("arguments", {})),
                        diff_preview=payload.get("diff_preview"),
                    )
                    run.tool_steps[step.tool_call_id] = step
                    transcript.refresh_run(run_id)
                elif event_name == "tool_finished":
                    run = transcript.get_or_create_run(run_id)
                    step = self._ensure_step(run, payload)
                    step.status = _status_from_tool_status(payload.get("status", ToolStatus.OK))
                    step.result_excerpt = _excerpt(str(payload.get("result", "")))
                    transcript.refresh_run(run_id)
            return

        for event in events[-40:]:
            if event.type != "message":
                continue
            role = event.payload.get("role")
            content = str(event.payload.get("content", ""))
            await transcript.add_restored_message(str(role), content)

    def _refresh_status(self) -> None:
        self.query_one("#status", StatusBar).update_status(
            cwd=self.cwd,
            model=self.model,
            session_id=self.store.session_id,
            mode=self.permission_mode,
            busy=self.busy,
        )

    async def _log_system(self, text: str) -> None:
        await self.query_one("#transcript", TranscriptView).add_system(text)


def has_deepseek_key() -> bool:
    return bool(os.getenv("DEEPSEEK_API_KEY"))
