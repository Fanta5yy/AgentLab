"""Consume a provider stream and apply retry and overflow policies."""

from __future__ import annotations

import asyncio
from time import monotonic
from typing import TYPE_CHECKING

from agentlab.config.defaults import PROVIDER_RETRY_ATTEMPTS
from agentlab.core import context_control
from agentlab.core.models import RunState, UsageInfo
from agentlab.providers.base import (
    ProviderEvent,
    ProviderRetryExhausted,
    ToolCall,
    is_retryable_provider_error,
    retry_backoff_seconds,
)

if TYPE_CHECKING:
    from agentlab.core.agent import CodingAgent


async def consume_provider_stream(
    agent: CodingAgent,
    run_id: str,
    messages: list[dict],
    *,
    model_call: int = 0,
    tools_enabled: bool = True,
) -> ProviderEvent:
    """Consume one logical provider call with bounded retry attempts."""

    last_error: Exception | None = None
    for attempt in range(1, max(1, PROVIDER_RETRY_ATTEMPTS) + 1):
        agent._active_provider_attempts = attempt
        agent._active_provider_emitted = False
        started = monotonic()
        await agent._emit_event(
            "provider_attempt_started",
            None,
            {
                "run_id": run_id,
                "model_call": model_call,
                "attempt": attempt,
                "component": "main",
                "retry": attempt > 1,
            },
        )
        try:
            result = await consume_provider_stream_once(
                agent,
                run_id,
                messages,
                model_call=model_call,
                tools_enabled=tools_enabled,
            )
        except Exception as exc:
            last_error = exc
            duration_ms = max(0, round((monotonic() - started) * 1000))
            agent._active_provider_duration_ms = duration_ms
            retryable = is_retryable_provider_error(exc)
            if not retryable or agent._active_provider_emitted or attempt >= max(1, PROVIDER_RETRY_ATTEMPTS):
                await agent._emit_event(
                    "provider_attempt_finished",
                    None,
                    {
                        "run_id": run_id,
                        "model_call": model_call,
                        "attempt": attempt,
                        "component": "main",
                        "status": "failed",
                        "retryable": retryable,
                        "partial": agent._active_provider_emitted,
                        "duration_ms": duration_ms,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:500],
                    },
                )
                if retryable and not agent._active_provider_emitted:
                    raise ProviderRetryExhausted(
                        "provider retry attempts exhausted",
                        attempts=attempt,
                        last_error=exc,
                    ) from exc
                raise
            delay = retry_backoff_seconds(attempt, exc)
            await agent._emit_event(
                "provider_attempt_finished",
                None,
                {
                    "run_id": run_id,
                    "model_call": model_call,
                    "attempt": attempt,
                    "component": "main",
                    "status": "retrying",
                    "retryable": True,
                    "partial": False,
                    "duration_ms": duration_ms,
                    "error_type": type(exc).__name__,
                    "retry_after_seconds": delay,
                },
            )
            await agent._emit_event(
                "provider_retry",
                None,
                {
                    "run_id": run_id,
                    "model_call": model_call,
                    "attempt": attempt,
                    "delay_seconds": delay,
                    "error_type": type(exc).__name__,
                },
            )
            agent._raise_if_cancelled()
            await asyncio.sleep(delay)
            continue
        duration_ms = max(0, round((monotonic() - started) * 1000))
        await agent._emit_event(
            "provider_attempt_finished",
            None,
            {
                "run_id": run_id,
                "model_call": model_call,
                "attempt": attempt,
                "component": "main",
                "status": "success",
                "duration_ms": duration_ms,
                "usage": result.usage.to_dict() if result.usage else None,
            },
        )
        agent._active_provider_attempts = attempt
        agent._active_provider_duration_ms = duration_ms
        return result
    assert last_error is not None
    raise ProviderRetryExhausted(
        "provider retry attempts exhausted", attempts=PROVIDER_RETRY_ATTEMPTS, last_error=last_error
    )


async def consume_provider_stream_once(
    agent: CodingAgent,
    run_id: str,
    messages: list[dict],
    *,
    model_call: int = 0,
    tools_enabled: bool = True,
) -> ProviderEvent:
    tools = agent.registry.schemas(agent.permission_mode, run_config=agent.run_config) if tools_enabled else []
    content_parts: list[str] = []
    agent._active_stream_content = ""
    thinking_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    usage = UsageInfo()
    emitted = False
    agent._active_provider_emitted = False
    try:
        agent._raise_if_cancelled()
        async for event in agent.provider.stream(
            messages=messages, tools=tools, model=agent.model, run_config=agent.run_config
        ):
            agent._raise_if_cancelled()
            if event.type == "content_delta" and event.content:
                emitted = True
                agent._active_provider_emitted = True
                content_parts.append(event.content)
                agent._active_stream_content = "".join(content_parts)
                await agent._emit_event(
                    "assistant_delta",
                    None,
                    {"run_id": run_id, "delta": event.content, "final": False, "model_call": model_call},
                )
                continue
            if event.type == "thinking_delta" and event.content:
                emitted = True
                agent._active_provider_emitted = True
                thinking_parts.append(event.content)
                await agent._emit_transient_event(
                    "thinking_delta",
                    None,
                    {"run_id": run_id, "delta": event.content, "model_call": model_call},
                )
                continue
            if event.type == "tool_call_delta":
                emitted = True
                agent._active_provider_emitted = True
                await agent._emit_transient_event(
                    "tool_call_delta",
                    None,
                    {
                        "run_id": run_id,
                        "model_call": model_call,
                        "tool_call_index": event.tool_call_index,
                        "tool_call_id": event.tool_call_id,
                        "name": event.tool_name,
                        "arguments_delta": event.arguments_delta,
                    },
                )
                continue
            if event.usage:
                usage.merge(event.usage)
            if event.tool_calls:
                emitted = True
                agent._active_provider_emitted = True
                tool_calls = event.tool_calls
            if event.type == "message_done":
                agent._active_stream_content = event.content or "".join(content_parts)
                return ProviderEvent(
                    type="message_done",
                    content=event.content or "".join(content_parts),
                    tool_calls=tool_calls or (event.tool_calls or []),
                    usage=usage if usage.input_tokens or usage.output_tokens or usage.cost_usd else event.usage,
                    raw=event.raw,
                    thinking=event.thinking or "".join(thinking_parts),
                    protocol_error=event.protocol_error,
                    native_assistant_fields=event.native_assistant_fields,
                )
    except Exception as exc:
        if context_control.is_context_overflow(exc):
            raise
        if emitted or is_retryable_provider_error(exc):
            raise
        agent._raise_if_cancelled()
        response = await agent.provider.complete_with_config(
            messages=messages, tools=tools, model=agent.model, run_config=agent.run_config
        )
        if response.content:
            agent._active_stream_content = response.content
            await agent._emit_event(
                "assistant_delta",
                None,
                {"run_id": run_id, "delta": response.content, "final": False, "model_call": model_call},
            )
        return ProviderEvent(
            type="message_done",
            content=response.content,
            tool_calls=response.tool_calls,
            usage=response.usage,
            raw=response.raw,
            protocol_error=response.protocol_error,
            native_assistant_fields=response.native_assistant_fields,
        )
    agent._active_stream_content = "".join(content_parts)
    return ProviderEvent(
        type="message_done",
        content="".join(content_parts),
        thinking="".join(thinking_parts),
        tool_calls=tool_calls,
        usage=usage,
        native_assistant_fields={},
    )


async def consume_with_context_retry(
    agent: CodingAgent,
    run_id: str,
    run_state: RunState,
    messages: list[dict],
    usage: UsageInfo,
    *,
    tools_enabled: bool = True,
) -> ProviderEvent:
    try:
        return await consume_provider_stream(
            agent,
            run_id,
            messages,
            model_call=run_state.model_calls,
            tools_enabled=tools_enabled,
        )
    except Exception as exc:
        if not context_control.is_context_overflow(exc):
            raise
        agent._raise_if_cancelled()
        compacted = await context_control.compact_context(
            agent,
            focus="context overflow retry",
            messages=messages,
            initiation="auto",
            cause="overflow",
            phase="on_context_overflow",
        )
        agent._merge_last_compaction_usage(usage)
        await context_control.record_compaction(agent, run_id, run_state, compacted)
        retry_messages = agent.context.build_messages()
        usage.merge(context_control.request_context_status(agent, retry_messages, tools_enabled=tools_enabled).usage())
        return await consume_provider_stream(
            agent,
            run_id,
            retry_messages,
            model_call=run_state.model_calls,
            tools_enabled=tools_enabled,
        )
