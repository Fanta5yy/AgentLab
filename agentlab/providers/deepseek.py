"""DeepSeek provider backed by the OpenAI-compatible Python SDK."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from agentlab.config import DEFAULT_BASE_URL
from agentlab.core.models import AgentRunConfig, UsageInfo
from agentlab.env import load_agentlab_env
from agentlab.providers.base import LLMProvider, ModelContextProfile, ProviderEvent, ProviderResponse, ToolCall


MAX_TOOL_CALL_DELTA_BYTES = 64 * 1024


class DeepSeekProvider(LLMProvider):
    """OpenAI-compatible DeepSeek chat completions provider."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
    ) -> None:
        load_agentlab_env()
        key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY is required to use the DeepSeek provider.")
        self._client = AsyncOpenAI(api_key=key, base_url=base_url)

    def model_context_profile(self, model: str, run_config: AgentRunConfig | None = None) -> ModelContextProfile:
        effective = int(getattr(run_config, "model_context_window_tokens", 200_000) or 200_000)
        if model.startswith("deepseek-v4"):
            provider_max = 1_000_000
            max_output = 384_000
        else:
            provider_max = max(effective, 200_000)
            max_output = None
        return ModelContextProfile(
            model=model,
            provider_max_context_tokens=provider_max,
            effective_context_window_tokens=min(effective, provider_max),
            max_output_tokens=max_output,
            tokenizer="estimated",
        )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
    ) -> ProviderResponse:
        request: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        request.update(self.context_management_request())
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        response = await self._client.chat.completions.create(**request)
        message = response.choices[0].message
        normalized_tool_calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            raw_args = call.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"_invalid_json": raw_args}
            normalized_tool_calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=args,
                )
            )
        return ProviderResponse(
            content=message.content or "",
            tool_calls=normalized_tool_calls,
            raw=response,
            usage=_usage_from_response(response),
        )

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        run_config: AgentRunConfig | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        request: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        request.update(self.context_management_request(run_config))
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        emitted = False
        try:
            stream = await self._client.chat.completions.create(**request)
            content_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_buffers: dict[int, dict[str, Any]] = {}
            tool_preview_bytes: dict[int, int] = {}
            async for chunk in stream:
                choice = chunk.choices[0] if chunk.choices else None
                if choice is None:
                    continue
                delta = choice.delta
                reasoning = str(getattr(delta, "reasoning_content", "") or "")
                if reasoning:
                    emitted = True
                    thinking_parts.append(reasoning)
                    yield ProviderEvent("thinking_delta", content=reasoning, raw=chunk)
                if delta.content:
                    emitted = True
                    content_parts.append(delta.content)
                    yield ProviderEvent("content_delta", content=delta.content, raw=chunk)
                for tool_delta in delta.tool_calls or []:
                    emitted = True
                    index = tool_delta.index
                    buffer = tool_buffers.setdefault(index, {"id": "", "name": "", "arguments": ""})
                    if tool_delta.id:
                        buffer["id"] += tool_delta.id
                    if tool_delta.function:
                        if tool_delta.function.name:
                            buffer["name"] += tool_delta.function.name
                        if tool_delta.function.arguments:
                            buffer["arguments"] += tool_delta.function.arguments
                    arguments_delta = str(getattr(tool_delta.function, "arguments", "") or "")
                    preview_delta, used_bytes = _bounded_utf8_delta(
                        arguments_delta,
                        used_bytes=tool_preview_bytes.get(index, 0),
                        limit=MAX_TOOL_CALL_DELTA_BYTES,
                    )
                    tool_preview_bytes[index] = used_bytes
                    yield ProviderEvent(
                        "tool_call_delta",
                        raw=chunk,
                        tool_call_index=index,
                        tool_call_id=buffer["id"],
                        tool_name=buffer["name"],
                        arguments_delta=preview_delta,
                    )
            tool_calls: list[ToolCall] = []
            for index in sorted(tool_buffers):
                raw = tool_buffers[index]
                raw_args = raw["arguments"] or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {"_invalid_json": raw_args}
                tool_calls.append(
                    ToolCall(
                        id=raw["id"] or f"call-{index}",
                        name=raw["name"],
                        arguments=args,
                    )
                )
            yield ProviderEvent(
                "message_done",
                content="".join(content_parts),
                thinking="".join(thinking_parts),
                tool_calls=tool_calls,
            )
        except Exception:
            if emitted:
                raise
            response = await self.complete(messages=messages, tools=tools, model=model)
            if response.content:
                yield ProviderEvent("content_delta", content=response.content, raw=response.raw)
            yield ProviderEvent("message_done", content=response.content, tool_calls=response.tool_calls, usage=response.usage, raw=response.raw)


def _usage_from_response(response: Any) -> UsageInfo | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    return UsageInfo(
        input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
    )


def _bounded_utf8_delta(value: str, *, used_bytes: int, limit: int) -> tuple[str, int]:
    remaining = max(0, limit - used_bytes)
    if not value or remaining == 0:
        return "", used_bytes
    encoded = value.encode("utf-8")
    if len(encoded) <= remaining:
        return value, used_bytes + len(encoded)
    preview = encoded[:remaining].decode("utf-8", errors="ignore")
    return preview, used_bytes + len(preview.encode("utf-8"))
