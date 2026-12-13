"""Provider abstractions used by the agent loop."""

from __future__ import annotations

import asyncio
import random
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from agentlab.config.defaults import (
    PROVIDER_RETRY_AFTER_MAX_SECONDS,
    PROVIDER_RETRY_ATTEMPTS,
    PROVIDER_RETRY_BASE_SECONDS,
    PROVIDER_RETRY_MAX_SECONDS,
)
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


@dataclass(frozen=True, slots=True)
class ProviderAttempt:
    """One logical provider request attempt for the v11 run ledger."""

    attempt: int
    retry: bool = False
    duration_ms: int = 0
    status: str = "success"
    error_type: str = ""
    retry_after_seconds: float | None = None


class ProviderRetryExhausted(RuntimeError):
    """Raised after retryable provider failures consume the attempt budget."""

    def __init__(self, message: str, *, attempts: int, last_error: BaseException) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.last_error = last_error


class ProviderDeadlineExceeded(TimeoutError):
    """A retry delay or provider attempt crossed the run deadline."""


def provider_status_code(exc: BaseException) -> int | None:
    for source in (exc, getattr(exc, "response", None)):
        if source is None:
            continue
        for name in ("status_code", "status", "http_status"):
            value = getattr(source, name, None)
            try:
                if value is not None:
                    return int(value)
            except (TypeError, ValueError):
                continue
    return None


def is_retryable_provider_error(exc: BaseException) -> bool:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError, OSError)):
        return True
    code = provider_status_code(exc)
    if code == 429 or (code is not None and 500 <= code <= 599):
        return True
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "rate limit",
            "temporarily unavailable",
            "connection reset",
            "service unavailable",
            "timeout",
        )
    )


def retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") if hasattr(headers, "get") else None
    if raw is None and hasattr(headers, "get"):
        raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, min(float(raw), PROVIDER_RETRY_AFTER_MAX_SECONDS))
    except (TypeError, ValueError):
        try:
            target = parsedate_to_datetime(str(raw))
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            return max(0.0, min((target - datetime.now(timezone.utc)).total_seconds(), PROVIDER_RETRY_AFTER_MAX_SECONDS))
        except (TypeError, ValueError, OverflowError):
            return None


def retry_backoff_seconds(attempt: int, exc: BaseException) -> float:
    requested = retry_after_seconds(exc)
    if requested is not None:
        return requested
    base = min(PROVIDER_RETRY_MAX_SECONDS, PROVIDER_RETRY_BASE_SECONDS * (2 ** max(0, attempt - 1)))
    return max(0.0, min(PROVIDER_RETRY_MAX_SECONDS, base * (0.8 + random.random() * 0.4)))


async def complete_with_retry(
    operation,
    *,
    max_attempts: int = PROVIDER_RETRY_ATTEMPTS,
    on_attempt=None,
    on_retry=None,
    deadline_monotonic: float | None = None,
):
    """Retry a provider completion before any durable content is emitted."""

    last_error: BaseException | None = None
    limit = max(1, int(max_attempts))
    for attempt in range(1, limit + 1):
        loop = asyncio.get_running_loop()
        if deadline_monotonic is not None and loop.time() >= deadline_monotonic:
            raise ProviderDeadlineExceeded("provider retry exceeded the run deadline")
        if on_attempt is not None:
            await on_attempt(ProviderAttempt(attempt=attempt, retry=attempt > 1, status="started"))
        started = loop.time()
        try:
            if deadline_monotonic is None:
                result = await operation()
            else:
                remaining = deadline_monotonic - loop.time()
                if remaining <= 0:
                    raise ProviderDeadlineExceeded("provider retry exceeded the run deadline")
                async with asyncio.timeout(remaining):
                    result = await operation()
        except Exception as exc:
            last_error = exc
            elapsed = max(0, round((loop.time() - started) * 1000))
            retryable = is_retryable_provider_error(exc)
            if not retryable or attempt >= limit:
                if on_attempt is not None:
                    await on_attempt(ProviderAttempt(attempt=attempt, retry=attempt > 1, duration_ms=elapsed, status="failed", error_type=type(exc).__name__))
                if retryable:
                    raise ProviderRetryExhausted("provider retry attempts exhausted", attempts=attempt, last_error=exc) from exc
                raise
            delay = retry_backoff_seconds(attempt, exc)
            if on_attempt is not None:
                await on_attempt(ProviderAttempt(attempt=attempt, retry=attempt > 1, duration_ms=elapsed, status="retrying", error_type=type(exc).__name__, retry_after_seconds=delay))
            if on_retry is not None:
                await on_retry(attempt, exc, delay)
            if deadline_monotonic is not None:
                remaining = deadline_monotonic - loop.time()
                if remaining <= 0:
                    raise ProviderDeadlineExceeded("provider retry exceeded the run deadline")
                delay = min(delay, remaining)
            await asyncio.sleep(delay)
            continue
        if on_attempt is not None:
            await on_attempt(ProviderAttempt(attempt=attempt, retry=attempt > 1, duration_ms=max(0, round((loop.time() - started) * 1000)), status="success"))
        return result
    assert last_error is not None
    raise ProviderRetryExhausted("provider retry attempts exhausted", attempts=limit, last_error=last_error) from last_error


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

    async def aclose(self) -> None:
        """释放自有客户端，纯计算和测试 Provider 无需额外资源。"""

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
