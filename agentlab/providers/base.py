"""Provider abstractions used by the agent loop."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from agentlab.core.models import UsageInfo


@dataclass(slots=True)
class ToolCall:
    """A model-requested tool call after provider-specific normalization."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class ProviderResponse:
    """Normalized provider response."""

    content: str
    tool_calls: list[ToolCall]
    raw: Any | None = None
    usage: UsageInfo | None = None


@dataclass(slots=True)
class ProviderEvent:
    """Streaming provider event normalized for the runtime."""

    type: str
    content: str = ""
    tool_calls: list[ToolCall] | None = None
    usage: UsageInfo | None = None
    raw: Any | None = None


class LLMProvider(ABC):
    """Smallest interface the core agent needs from a chat model."""

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        run_config: Any | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        """Yield normalized provider events.

        Providers that do not support native streaming inherit this adapter,
        which emits any content as one delta and then a final message event.
        """

        response = await self.complete(messages=messages, tools=tools, model=model)
        if response.content:
            yield ProviderEvent("content_delta", content=response.content, raw=response.raw)
        yield ProviderEvent(
            "message_done",
            content=response.content,
            tool_calls=response.tool_calls,
            usage=response.usage,
            raw=response.raw,
        )

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
    ) -> ProviderResponse:
        """Return one assistant turn, possibly with tool calls."""
