"""Provider abstractions used by the agent loop."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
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
    protocol_error: str = ""
    native_assistant_fields: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProviderEvent:
    """Streaming provider event normalized for the runtime."""

    type: str
    content: str = ""
    tool_calls: list[ToolCall] | None = None
    usage: UsageInfo | None = None
    raw: Any | None = None
    thinking: str = ""
    tool_call_index: int | None = None
    tool_call_id: str = ""
    tool_name: str = ""
    arguments_delta: str = ""
    protocol_error: str = ""
    native_assistant_fields: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProviderCompaction:
    """Optional provider-native compaction result."""

    messages: list[dict[str, Any]]
    summary: str
    usage: UsageInfo | None = None
    provider_items: list[dict[str, Any]] | None = None
    opaque_state: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ProviderCacheCapabilities:
    automatic_prefix_cache: bool = False
    explicit_cache_breakpoints: bool = False
    server_side_segment_delete: bool = False


@dataclass(frozen=True, slots=True)
class ProviderCompactionCapabilities:
    """Provider features that affect a compact request, not transcript shape."""

    context_management: bool = False
    preserve_thinking: bool = False
    media_policy: str = "placeholder"
    token_counting: bool = False


@dataclass(slots=True)
class ModelContextProfile:
    """Provider/model context limits in tokens."""

    model: str
    provider_max_context_tokens: int
    effective_context_window_tokens: int
    max_output_tokens: int | None = None
    tokenizer: str = "estimated"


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

        response = await self.complete_with_config(messages=messages, tools=tools, model=model, run_config=run_config)
        if response.content:
            yield ProviderEvent("content_delta", content=response.content, raw=response.raw)
        yield ProviderEvent(
            "message_done",
            content=response.content,
            tool_calls=response.tool_calls,
            usage=response.usage,
            raw=response.raw,
            protocol_error=response.protocol_error,
            native_assistant_fields=response.native_assistant_fields,
        )

    def context_management_request(self, run_config: Any | None = None) -> dict[str, Any]:
        """Return provider-specific context-management request fields, if supported."""

        return {}

    def model_context_profile(self, model: str, run_config: Any | None = None) -> ModelContextProfile:
        """Return provider/model token limits used by the context manager."""

        configured = int(getattr(run_config, "model_context_window_tokens", 200_000) or 200_000)
        return ModelContextProfile(
            model=model,
            provider_max_context_tokens=configured,
            effective_context_window_tokens=configured,
        )

    def cache_capabilities(self, model: str, run_config: Any | None = None) -> ProviderCacheCapabilities:
        """Describe cache behavior without coupling core compaction to a provider protocol."""

        return ProviderCacheCapabilities()

    def compaction_capabilities(self, model: str, run_config: Any | None = None) -> ProviderCompactionCapabilities:
        """Describe optional compact protocol support.

        Core always has a local, observable summary fallback.  A provider may
        later opt into an Anthropic-style protocol without leaking that format
        into sessions or other providers.
        """

        return ProviderCompactionCapabilities()

    def count_tokens(self, messages: list[dict[str, Any]], model: str) -> int | None:
        """Return provider/tokenizer-specific prompt tokens when available."""

        return None

    async def compact_context(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        focus: str = "",
        run_config: Any | None = None,
    ) -> ProviderCompaction | None:
        """Provider-native manual compaction hook.

        Most chat-completion providers do not support this. The default
        AgentLab chain deliberately ignores this extension and uses a normal,
        tool-free model handoff summary instead.
        """

        return None

    async def complete_compaction(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        run_config: Any | None = None,
    ) -> ProviderResponse:
        """Perform a tool-free summary call while retaining run configuration.

        The default is intentionally ordinary chat completion.  This separate
        method is the capability boundary for providers that can carry
        thinking or native context-management fields.
        """

        return await self.complete_with_config(messages=messages, tools=[], model=model, run_config=run_config)

    async def complete_with_config(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        run_config: Any | None = None,
    ) -> ProviderResponse:
        """Complete one request while preserving provider-neutral runtime options.

        Existing providers only need to implement ``complete``. Providers with
        model-specific request controls override this hook instead of leaking
        their protocol fields into the agent loop.
        """

        return await self.complete(messages=messages, tools=tools, model=model)

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
    ) -> ProviderResponse:
        """Return one assistant turn, possibly with tool calls."""
