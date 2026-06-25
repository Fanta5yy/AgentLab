"""Agentic loop orchestration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable

from agentlab.config import MAX_TOOL_STEPS
from agentlab.permissions import PermissionDecision, PermissionMode, decide_tool_permission
from agentlab.providers.base import LLMProvider, ToolCall
from agentlab.session import SessionStore
from agentlab.tools import ToolRegistry, ToolResult, ToolStatus

SYSTEM_PROMPT = """You are AgentLab, a terminal coding assistant inspired by public Claude Code behavior.
Work inside the current workspace. Prefer reading context before editing. Use tools when they help.
When permission mode is plan, do not modify files or run commands; provide a clear implementation plan.
Keep final answers concise and include verification steps when relevant."""


ApprovalCallback = Callable[[ToolCall, PermissionDecision], Awaitable[bool]]
EventCallback = Callable[[str, dict], Awaitable[None]]


@dataclass(slots=True)
class AgentRunResult:
    final_text: str
    tool_steps: int


class CodingAgent:
    def __init__(
        self,
        *,
        cwd: Path,
        model: str,
        provider: LLMProvider,
        registry: ToolRegistry,
        session: SessionStore,
        permission_mode: PermissionMode,
        approve: ApprovalCallback,
        emit: EventCallback,
        debug: bool = False,
        max_tool_steps: int = MAX_TOOL_STEPS,
    ) -> None:
        self.cwd = cwd.resolve()
        self.model = model
        self.provider = provider
        self.registry = registry
        self.session = session
        self.permission_mode = permission_mode
        self.approve = approve
        self.emit = emit
        self.debug = debug
        self.max_tool_steps = max_tool_steps

    def set_permission_mode(self, mode: PermissionMode) -> None:
        self.permission_mode = mode

    async def run(self, user_text: str) -> AgentRunResult:
        messages = self._build_messages(user_text)
        self.session.append("message", {"role": "user", "content": user_text})
        tool_steps = 0

        while tool_steps <= self.max_tool_steps:
            await self.emit("model_start", {"model": self.model})
            response = await self.provider.complete(
                messages=messages,
                tools=self.registry.schemas(self.permission_mode),
                model=self.model,
            )
            assistant_message = {"role": "assistant", "content": response.content}
            if response.tool_calls:
                assistant_message["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                    }
                    for call in response.tool_calls
                ]
            messages.append(assistant_message)
            self.session.append("message", assistant_message)

            if response.content:
                await self.emit("assistant_message", {"content": response.content})

            if not response.tool_calls:
                return AgentRunResult(response.content, tool_steps)

            for tool_call in response.tool_calls:
                tool_steps += 1
                if tool_steps > self.max_tool_steps:
                    final_text = f"Stopped after reaching max tool steps ({self.max_tool_steps})."
                    await self.emit("assistant_message", {"content": final_text})
                    return AgentRunResult(final_text, tool_steps)
                result = await self._handle_tool_call(tool_call)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.name,
                        "content": result.to_model_content(),
                    }
                )
                self.session.append(
                    "message",
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.name,
                        "content": result.to_model_content(),
                    },
                )

        return AgentRunResult("Stopped unexpectedly.", tool_steps)

    def _build_messages(self, user_text: str) -> list[dict]:
        history = self.session.messages()
        if history and history[0].get("role") == "system":
            messages = history
        else:
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history]
        messages.append({"role": "user", "content": user_text})
        return messages

    async def _handle_tool_call(self, tool_call: ToolCall) -> ToolResult:
        await self.emit("tool_requested", {"name": tool_call.name, "arguments": tool_call.arguments})
        if "_invalid_json" in tool_call.arguments:
            result = ToolResult(ToolStatus.ERROR, f"Invalid tool JSON: {tool_call.arguments['_invalid_json']}")
            await self.emit("tool_finished", {"name": tool_call.name, "result": result.content, "status": result.status})
            return result

        decision = decide_tool_permission(
            mode=self.permission_mode,
            tool_name=tool_call.name,
            arguments=tool_call.arguments,
            cwd=self.cwd,
        )
        if decision == PermissionDecision.DENY:
            result = ToolResult(ToolStatus.DENIED, f"Permission denied for tool: {tool_call.name}")
        elif decision == PermissionDecision.ASK and not await self.approve(tool_call, decision):
            result = ToolResult(ToolStatus.DENIED, f"User denied tool: {tool_call.name}")
        else:
            result = await self.registry.run_validated(tool_call.name, tool_call.arguments)
            if result.status == ToolStatus.OK and tool_call.name in {"edit_file", "write_file"}:
                path = str(tool_call.arguments.get("path", ""))
                self.session.checkpoint(f"{tool_call.name}:{path}", [path])

        await self.emit(
            "tool_finished",
            {
                "name": tool_call.name,
                "arguments": tool_call.arguments,
                "result": result.content,
                "status": result.status,
            },
        )
        return result
