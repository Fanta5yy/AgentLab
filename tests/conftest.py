from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from agentlab.core.models import UsageInfo
from agentlab.mcp import McpToolInfo
from agentlab.providers.base import LLMProvider, ProviderCompaction, ProviderEvent, ProviderResponse, ToolCall


@pytest.fixture(autouse=True)
def isolate_agentlab_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test session out of the developer's real ~/.agentlab."""

    monkeypatch.setenv("HOME", str(tmp_path / "home"))


@pytest.fixture
def deepseek_web(monkeypatch):
    """测试只截获 HTTP 传输，保留实际的凭据解析、请求构造与响应处理。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-web-key")
    requests = []
    responses = []

    async def send(_transport, request):
        assert request.url.host == "api.deepseek.com"
        requests.append(request)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            return await response(request)
        return response

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)

    def enqueue(status=200, **payload):
        responses.append(httpx.Response(status, json=payload))

    return SimpleNamespace(requests=requests, responses=responses, enqueue=enqueue)


@dataclass
class FakeTurn:
    content: str = ""
    tool_calls: list[ToolCall] | None = None
    usage: UsageInfo | None = None


class FakeStreamError(RuntimeError):
    pass


class FakeProvider(LLMProvider):
    def __init__(
        self,
        turns: list[FakeTurn],
        *,
        verification_turns: list[FakeTurn] | None = None,
        fail_before_first_event: bool = False,
        fail_after_delta: bool = False,
    ) -> None:
        self.turns = turns
        self.verification_turns = verification_turns
        self.requests: list[dict[str, Any]] = []
        self.verification_requests: list[dict[str, Any]] = []
        self.compaction_requests: list[dict[str, Any]] = []
        self.compaction_result: ProviderCompaction | None = None
        self.fail_before_first_event = fail_before_first_event
        self.fail_after_delta = fail_after_delta
        self.fail_next_context_overflow = False

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
    ) -> ProviderResponse:
        if not tools and self._is_verification(messages):
            self.verification_requests.append({"messages": messages, "tools": tools, "model": model})
            if self.verification_turns:
                turn = self.verification_turns.pop(0)
                return ProviderResponse(turn.content, turn.tool_calls or [], usage=turn.usage)
            return ProviderResponse('{"status":"complete","reason":"done","final_text":"","next_action":""}', [])
        self.requests.append({"messages": messages, "tools": tools, "model": model})
        if self.fail_next_context_overflow:
            self.fail_next_context_overflow = False
            raise RuntimeError("context_length_exceeded: maximum context window exceeded")
        if not self.turns:
            return ProviderResponse("done", [])
        turn = self.turns.pop(0)
        return ProviderResponse(turn.content, turn.tool_calls or [], usage=turn.usage)

    def _is_verification(self, messages: list[dict[str, Any]]) -> bool:
        return any("AgentLab's verifier" in str(message.get("content", "")) for message in messages)

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        run_config: Any | None = None,
    ):
        self.requests.append({"messages": messages, "tools": tools, "model": model, "stream": True})
        if self.fail_next_context_overflow:
            self.fail_next_context_overflow = False
            raise RuntimeError("context_length_exceeded: maximum context window exceeded")
        if self.fail_before_first_event:
            raise FakeStreamError("stream failed before first event")
        if not self.turns:
            yield ProviderEvent("message_done", content="done")
            return
        turn = self.turns.pop(0)
        if turn.content:
            half = max(1, len(turn.content) // 2)
            yield ProviderEvent("content_delta", content=turn.content[:half])
            if self.fail_after_delta:
                raise FakeStreamError("stream failed after delta")
            yield ProviderEvent("content_delta", content=turn.content[half:])
        yield ProviderEvent("message_done", content=turn.content, tool_calls=turn.tool_calls or [], usage=turn.usage)

    async def compact_context(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        focus: str = "",
        run_config: Any | None = None,
    ) -> ProviderCompaction | None:
        self.compaction_requests.append({"messages": messages, "model": model, "focus": focus, "run_config": run_config})
        return self.compaction_result


class FakeMcpManager:
    def __init__(
        self,
        tools: list[McpToolInfo] | None = None,
        *,
        call_result: dict[str, Any] | None = None,
        statuses: list[dict[str, Any]] | None = None,
    ) -> None:
        self.tools = tools or []
        self.call_result = call_result or {"content": [{"type": "text", "text": "mcp result"}], "structuredContent": None, "isError": False}
        self.statuses = statuses
        self.refresh_calls: list[str] = []
        self.list_calls: list[str] = []
        self.preload_calls = 0
        self.call_tool_calls: list[tuple[str, str, dict[str, Any]]] = []
        self.closed = False

    def server_statuses(self) -> list[dict[str, Any]]:
        if self.statuses is not None:
            return self.statuses
        servers = sorted({tool.server for tool in self.tools})
        return [
            {
                "name": server,
                "scope": next((tool.scope for tool in self.tools if tool.server == server), "") or "project",
                "transport": "stdio",
                "disabled": False,
                "cached_tools": len([tool for tool in self.tools if tool.server == server]),
                "error": "",
            }
            for server in servers
        ]

    def snapshot_text(self) -> str:
        statuses = self.server_statuses()
        if not statuses:
            return "Available MCP servers: none configured."
        lines = ["Available MCP servers:"]
        for item in statuses:
            if item.get("name") == "config":
                continue
            lines.append(
                f"- {item.get('name')}: enabled, scope={item.get('scope', 'project')}, "
                f"transport={item.get('transport', 'stdio')}, cached_tools={item.get('cached_tools', 0)}"
            )
        return "\n".join(lines)

    async def preload_always_load(self) -> list[McpToolInfo]:
        self.preload_calls += 1
        return self.tools

    def cached_tools(self, server: str = "") -> list[McpToolInfo]:
        return [tool for tool in self.tools if not server or tool.server == server]

    def cached_tool_by_direct_name(self, direct_name: str) -> McpToolInfo | None:
        return next((tool for tool in self.tools if tool.direct_name == direct_name), None)

    def cached_tool(self, server: str, name: str) -> McpToolInfo | None:
        return next((tool for tool in self.tools if tool.server == server and tool.name == name), None)

    async def list_tools(self, server: str = "") -> list[McpToolInfo]:
        self.list_calls.append(server)
        return self.cached_tools(server)

    async def refresh(self, server: str = "") -> list[McpToolInfo]:
        self.refresh_calls.append(server)
        return self.cached_tools(server)

    async def tool_by_direct_name(self, direct_name: str) -> McpToolInfo | None:
        return self.cached_tool_by_direct_name(direct_name)

    async def call_tool(self, server: str, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        self.call_tool_calls.append((server, name, dict(arguments or {})))
        return self.call_result

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_provider_factory():
    return FakeProvider


def init_git_repo(path: Path) -> None:
    subprocess.run(["git", "init"], cwd=path, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=path, check=True)
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(["git", "commit", "--allow-empty", "-m", "initial"], cwd=path, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
