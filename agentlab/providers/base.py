"""Provider abstractions used by the agent loop."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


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


class LLMProvider(ABC):
    """Smallest interface the core agent needs from a chat model."""

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
    ) -> ProviderResponse:
        """Return one assistant turn, possibly with tool calls."""

