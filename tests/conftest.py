from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from agentlab.providers import LLMProvider, ProviderResponse, ToolCall


@dataclass
class FakeTurn:
    content: str = ""
    tool_calls: list[ToolCall] | None = None


class FakeProvider(LLMProvider):
    def __init__(self, turns: list[FakeTurn]) -> None:
        self.turns = turns
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
    ) -> ProviderResponse:
        self.requests.append({"messages": messages, "tools": tools, "model": model})
        if not self.turns:
            return ProviderResponse("done", [])
        turn = self.turns.pop(0)
        return ProviderResponse(turn.content, turn.tool_calls or [])


@pytest.fixture
def fake_provider_factory():
    return FakeProvider

