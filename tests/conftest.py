from __future__ import annotations

from dataclasses import dataclass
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
    def __init__(self, turns: list[FakeTurn], *, fail_before_first_event: bool = False, fail_after_delta: bool = False) -> None:
        self.turns = turns
        self.requests: list[dict[str, Any]] = []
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
        self.requests.append({"messages": messages, "tools": tools, "model": model})
        if self.fail_next_context_overflow:
            self.fail_next_context_overflow = False
            raise RuntimeError("context_length_exceeded: maximum context window exceeded")
        if not self.turns:
            return ProviderResponse("done", [])
        turn = self.turns.pop(0)
        return ProviderResponse(turn.content, turn.tool_calls or [], usage=turn.usage)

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
