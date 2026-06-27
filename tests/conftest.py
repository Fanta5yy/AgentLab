from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Any

import pytest

from agentlab.core.models import UsageInfo
from agentlab.providers import LLMProvider, ProviderCompaction, ProviderEvent, ProviderResponse, ToolCall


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


@pytest.fixture
def fake_provider_factory():
    return FakeProvider


def init_git_repo(path: Path) -> None:
    subprocess.run(["git", "init"], cwd=path, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=path, check=True)
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(["git", "commit", "--allow-empty", "-m", "initial"], cwd=path, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
