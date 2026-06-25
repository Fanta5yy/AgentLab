"""Terminal UI for AgentLab."""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import Any

from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.screen import ModalScreen
from textual.widgets import Footer, Input, RichLog, Static

from agentlab.config import DEFAULT_MODEL
from agentlab.core.agent import CodingAgent
from agentlab.env import load_agentlab_env
from agentlab.permissions import PermissionDecision, PermissionMode, decide_tool_permission
from agentlab.providers import DeepSeekProvider, LLMProvider, ToolCall
from agentlab.session import SessionStore
from agentlab.tools import ToolStatus, create_default_registry


class PermissionScreen(ModalScreen[bool]):
    """Modal approval prompt for tool execution."""

    CSS = """
    PermissionScreen {
        align: center middle;
    }

    #permission-dialog {
        width: 80;
        max-width: 90%;
        height: auto;
        border: thick $warning;
        background: $surface;
        padding: 1 2;
    }

    #permission-title {
        text-style: bold;
        color: $warning;
        margin-bottom: 1;
    }

    #permission-actions {
        margin-top: 1;
        color: $text-muted;
    }
    """

    BINDINGS = [
        Binding("y", "approve", "Approve"),
        Binding("n", "deny", "Deny"),
        Binding("escape", "deny", "Deny"),
    ]

    def __init__(self, tool_call: ToolCall) -> None:
        super().__init__()
        self.tool_call = tool_call

    def compose(self) -> ComposeResult:
        args = "\n".join(f"{key}: {value}" for key, value in self.tool_call.arguments.items()) or "[no arguments]"
        with Horizontal(id="permission-dialog"):
            yield Static(
                f"Tool approval required\n\n{self.tool_call.name}\n\n{args}\n\nPress y to approve, n to deny.",
                id="permission-title",
            )

    def action_approve(self) -> None:
        self.dismiss(True)

    def action_deny(self) -> None:
        self.dismiss(False)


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

    def compose(self) -> ComposeResult:
        yield RichLog(id="transcript", wrap=True, markup=True, highlight=True)
        yield StatusBar(id="status")
        yield Input(placeholder="Ask AgentLab...", id="prompt")
        yield Footer()

    def on_mount(self) -> None:
        self._refresh_status()
        transcript = self.query_one("#transcript", RichLog)
        transcript.write(Panel.fit("AgentLab ready", title="session"))
        self._restore_transcript()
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
            await self._handle_bang_command(text[1:].strip())
            return
        expanded = await self._expand_file_references(text)
        self._submit_to_agent(expanded, display_text=text)

    def action_cycle_mode(self) -> None:
        self.permission_mode = self.permission_mode.next_interactive()
        if self.agent:
            self.agent.set_permission_mode(self.permission_mode)
        self._refresh_status()
        self._log_system(f"permission mode: {self.permission_mode}")

    async def _handle_slash_command(self, text: str) -> None:
        parts = shlex.split(text)
        command = parts[0][1:] if parts else ""
        args = parts[1:]
        match command:
            case "help":
                self._log_system("/help /mode /model /clear /resume /sessions /init /exit")
            case "mode":
                await self._slash_mode(args)
            case "model":
                if args:
                    self.model = args[0]
                    self._log_system(f"model: {self.model}")
                    self._refresh_status()
                else:
                    self._log_system(f"model: {self.model}")
            case "clear":
                self.query_one("#transcript", RichLog).clear()
            case "sessions":
                sessions = SessionStore.list_sessions(self.cwd)
                self._log_system("\n".join(sessions) or "[no sessions]")
            case "resume":
                if not args:
                    self._log_system("usage: /resume SESSION_ID")
                    return
                try:
                    self.store = SessionStore(self.cwd, args[0])
                except FileNotFoundError as exc:
                    self._log_system(str(exc))
                    return
                self.agent = None
                self.query_one("#transcript", RichLog).clear()
                self._restore_transcript()
                self._refresh_status()
            case "init":
                self._submit_to_agent(
                    "Inspect this workspace and create a concise AGENTS.md with project usage notes.",
                    display_text="/init",
                )
            case "exit" | "quit":
                self.exit()
            case _:
                self._log_system(f"unknown command: /{command}")

    async def _slash_mode(self, args: list[str]) -> None:
        if not args or args[0] == "next":
            self.action_cycle_mode()
            return
        try:
            self.permission_mode = PermissionMode(args[0])
        except ValueError:
            self._log_system("mode must be default, acceptEdits, plan, auto, or bypassPermissions")
            return
        if self.permission_mode == PermissionMode.BYPASS:
            self._log_system("bypassPermissions can only be selected at startup with --permission-mode")
            self.permission_mode = PermissionMode.DEFAULT
            return
        if self.agent:
            self.agent.set_permission_mode(self.permission_mode)
        self._refresh_status()
        self._log_system(f"permission mode: {self.permission_mode}")

    async def _handle_bang_command(self, command: str) -> None:
        if not command:
            return
        decision = decide_tool_permission(
            mode=self.permission_mode,
            tool_name="run_shell",
            arguments={"command": command},
            cwd=self.cwd,
        )
        tool_call = ToolCall(id="manual-shell", name="run_shell", arguments={"command": command})
        if decision == PermissionDecision.DENY:
            self._log_system(f"denied: {command}")
            return
        if decision == PermissionDecision.ASK and not await self.push_screen_wait(PermissionScreen(tool_call)):
            self._log_system(f"denied by user: {command}")
            return
        self._log_user(f"!{command}")
        result = await self.registry.run_validated("run_shell", {"command": command})
        self._log_tool("run_shell", {"command": command}, result.content, result.status)
        self.store.append("message", {"role": "user", "content": f"Ran shell command: {command}"})
        self.store.append("message", {"role": "tool", "name": "run_shell", "content": result.to_model_content()})

    async def _expand_file_references(self, text: str) -> str:
        refs = re.findall(r"(?<!\\)@([^\s]+)", text)
        if not refs:
            return text
        blocks = []
        for ref in refs[:5]:
            result = await self.registry.run_validated("read_file", {"path": ref, "max_bytes": 20_000})
            if result.status == ToolStatus.OK:
                blocks.append(f"\n\n--- @{ref} ---\n{result.content}")
            else:
                blocks.append(f"\n\n--- @{ref} ---\n{result.content}")
        return text + "".join(blocks)

    @work(exclusive=True)
    async def _submit_to_agent(self, text: str, *, display_text: str) -> None:
        self.busy = True
        self._refresh_status()
        self._log_user(display_text)
        try:
            agent = self._get_agent()
            await agent.run(text)
        except Exception as exc:  # noqa: BLE001 - surface provider/runtime errors in the UI
            self._log_system(f"error: {exc}")
        finally:
            self.busy = False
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
        return await self.push_screen_wait(PermissionScreen(tool_call))

    async def _handle_agent_event(self, event_type: str, payload: dict[str, Any]) -> None:
        if event_type == "assistant_message":
            self._log_assistant(payload["content"])
        elif event_type == "tool_requested":
            self._log_tool_request(payload["name"], payload["arguments"])
        elif event_type == "tool_finished":
            self._log_tool(payload["name"], payload.get("arguments", {}), payload["result"], payload["status"])
        elif self.debug_enabled:
            self._log_system(f"{event_type}: {payload}")

    def _restore_transcript(self) -> None:
        events = self.store.load()
        for event in events[-40:]:
            if event.type != "message":
                continue
            role = event.payload.get("role")
            content = str(event.payload.get("content", ""))
            if role == "user":
                self._log_user(content)
            elif role == "assistant":
                self._log_assistant(content)
            elif role == "tool":
                self._log_tool(event.payload.get("name", "tool"), {}, content, ToolStatus.OK)

    def _refresh_status(self) -> None:
        self.query_one("#status", StatusBar).update_status(
            cwd=self.cwd,
            model=self.model,
            session_id=self.store.session_id,
            mode=self.permission_mode,
            busy=self.busy,
        )

    def _log_user(self, text: str) -> None:
        self.query_one("#transcript", RichLog).write(Panel(text, title="you", border_style="cyan"))

    def _log_assistant(self, text: str) -> None:
        self.query_one("#transcript", RichLog).write(Panel(text or "[empty]", title="agentlab", border_style="green"))

    def _log_system(self, text: str) -> None:
        self.query_one("#transcript", RichLog).write(Text(text, style="dim"))

    def _log_tool_request(self, name: str, arguments: dict[str, Any]) -> None:
        if not self.debug:
            self.query_one("#transcript", RichLog).write(Text(f"tool: {name}", style="yellow"))
            return
        self.query_one("#transcript", RichLog).write(Panel(str(arguments), title=f"tool: {name}", border_style="yellow"))

    def _log_tool(self, name: str, arguments: dict[str, Any], result: str, status: ToolStatus | str) -> None:
        title = f"{name} [{status}]"
        if name in {"read_file", "write_file", "edit_file"} and arguments.get("path"):
            title += f" {arguments['path']}"
        content = result if len(result) < 4000 else result[:4000] + "\n[truncated]"
        if name == "read_file" and arguments.get("path"):
            suffix = Path(str(arguments["path"])).suffix.lstrip(".") or "text"
            renderable = Syntax(content, suffix, word_wrap=True)
        else:
            renderable = content
        self.query_one("#transcript", RichLog).write(Panel(renderable, title=title, border_style="yellow"))


def has_deepseek_key() -> bool:
    return bool(os.getenv("DEEPSEEK_API_KEY"))
