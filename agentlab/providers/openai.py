"""OpenAI Responses API provider.

The core agent speaks a small chat-shaped protocol. This adapter converts it
to Responses input items and retains output items so reasoning and function
calls can be replayed locally with ``store=False``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from agentlab.config.defaults import OPENAI_BASE_URL
from agentlab.core.models import AgentRunConfig, UsageInfo
from agentlab.providers.base import (
    LLMProvider,
    ModelContextProfile,
    ProviderCacheCapabilities,
    ProviderCompactionCapabilities,
    ProviderEvent,
    ProviderResponse,
    ToolCall,
)
from agentlab.providers.catalog import resolve_model
from agentlab.providers.connections import CUSTOM_PROVIDER_ID, OPENAI_PROVIDER_ID


class ResponsesProvider(LLMProvider):
    """OpenAI Responses-compatible provider with locally replayed state."""

    def __init__(self, api_key: str, *, provider_id: str, base_url: str, connection_id: str = "") -> None:
        key = api_key.strip()
        if not key:
            raise RuntimeError(f"{provider_id.title()} API key is required.")
        self.provider_id = provider_id
        self.connection_id = connection_id
        self._client = AsyncOpenAI(api_key=key, base_url=base_url)

    async def aclose(self) -> None:
        await self._client.close()

    async def list_models(self) -> list[dict[str, object]]:
        """Return API-visible models without probing model capabilities."""

        page = await self._client.models.list()
        output: list[dict[str, object]] = []
        for item in _value(page, "data", []) or []:
            model_id = str(_value(item, "id", "") or "").strip()
            if model_id:
                output.append({"id": model_id, "created": _int(_value(item, "created", 0)), "owned_by": str(_value(item, "owned_by", "") or "")})
        return output

    def model_context_profile(self, model: str, run_config: AgentRunConfig | None = None) -> ModelContextProfile:
        effective = int(getattr(run_config, "model_context_window_tokens", 200_000) or 200_000)
        try:
            selection = getattr(run_config, "model_selection", None)
            profile_id = getattr(selection, "custom_profile_id", None) if self.provider_id == CUSTOM_PROVIDER_ID else None
            if self.provider_id == CUSTOM_PROVIDER_ID and not profile_id and not self.connection_id:
                spec = resolve_model(model, OPENAI_PROVIDER_ID)
            else:
                spec = resolve_model(model, self.provider_id, custom_profile_id=profile_id)
            provider_max, max_output = spec.context_window_tokens, spec.max_output_tokens
        except ValueError:
            provider_max, max_output = max(effective, 200_000), None
        return ModelContextProfile(model, provider_max, min(effective, provider_max), max_output_tokens=max_output, tokenizer="estimated")

    def cache_capabilities(self, model: str, run_config: AgentRunConfig | None = None) -> ProviderCacheCapabilities:
        return ProviderCacheCapabilities(automatic_prefix_cache=True)

    def compaction_capabilities(self, model: str, run_config: AgentRunConfig | None = None) -> ProviderCompactionCapabilities:
        return ProviderCompactionCapabilities(preserve_thinking=True, media_policy="placeholder")

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], model: str) -> ProviderResponse:
        return await self.complete_with_config(messages, tools, model)

    async def complete_with_config(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        run_config: AgentRunConfig | None = None,
    ) -> ProviderResponse:
        response = await self._client.responses.create(**self._request(messages, tools, model, run_config))
        return _normalize_response(response)

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        run_config: AgentRunConfig | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        request = self._request(messages, tools, model, run_config)
        request["stream"] = True
        emitted = False
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        item_by_index: dict[int, dict[str, Any]] = {}
        function_call_ids_by_index: dict[int, str] = {}
        tool_buffers: dict[str, dict[str, str]] = {}
        completed_response: Any | None = None
        try:
            stream = await self._client.responses.create(**request)
            async for event in stream:
                event_type = str(_value(event, "type", "") or "")
                if event_type == "response.output_text.delta":
                    delta = str(_value(event, "delta", "") or "")
                    if delta:
                        emitted = True
                        content_parts.append(delta)
                        yield ProviderEvent("content_delta", content=delta, raw=event)
                elif event_type in {"response.reasoning_summary_text.delta", "response.reasoning_text.delta"}:
                    delta = str(_value(event, "delta", "") or "")
                    if delta:
                        emitted = True
                        thinking_parts.append(delta)
                        yield ProviderEvent("thinking_delta", content=delta, raw=event)
                elif event_type in {"response.output_item.added", "response.output_item.done"}:
                    index = _int(_value(event, "output_index", len(item_by_index)))
                    item = _jsonable(_value(event, "item", {}))
                    item_by_index[index] = item
                    _remember_function_item(item, tool_buffers)
                    call_id = _function_call_id(item)
                    if call_id:
                        function_call_ids_by_index[index] = call_id
                elif event_type == "response.function_call_arguments.delta":
                    output_index = _int(_value(event, "output_index", 0))
                    # The Responses event supplies ``output_index`` and
                    # ``item_id``, rather than a call ID. The preceding output
                    # item contains the call ID required by AgentLab's tool
                    # executor.
                    call_id = str(_value(event, "call_id", "") or function_call_ids_by_index.get(output_index, ""))
                    if call_id:
                        buffer = tool_buffers.setdefault(call_id, {"id": call_id, "name": "", "arguments": ""})
                        delta = str(_value(event, "delta", "") or "")
                        buffer["arguments"] += delta
                        emitted = True
                        yield ProviderEvent(
                            "tool_call_delta",
                            raw=event,
                            tool_call_index=output_index,
                            tool_call_id=call_id,
                            tool_name=buffer["name"],
                            arguments_delta=delta,
                        )
                elif event_type == "response.function_call_arguments.done":
                    output_index = _int(_value(event, "output_index", 0))
                    call_id = function_call_ids_by_index.get(output_index, "")
                    if call_id:
                        buffer = tool_buffers.setdefault(call_id, {"id": call_id, "name": "", "arguments": ""})
                        buffer["name"] = str(_value(event, "name", "") or buffer["name"])
                        buffer["arguments"] = str(_value(event, "arguments", "") or buffer["arguments"])
                elif event_type == "response.completed":
                    completed_response = _value(event, "response", None)
                elif event_type in {"response.failed", "error"}:
                    error = _value(event, "error", {})
                    raise RuntimeError(str(_value(error, "message", "OpenAI Responses stream failed") or "OpenAI Responses stream failed"))

            normalized = _normalize_response(completed_response, fallback_items=list(item_by_index.values()))
            content = normalized.content or "".join(content_parts)
            thinking = "".join(thinking_parts)
            if not normalized.tool_calls and tool_buffers:
                normalized.tool_calls = _tool_calls_from_buffers(tool_buffers)
            yield ProviderEvent(
                "message_done",
                content=content,
                thinking=thinking,
                tool_calls=normalized.tool_calls,
                usage=normalized.usage,
                raw=completed_response,
                protocol_error=normalized.protocol_error,
                native_assistant_fields=normalized.native_assistant_fields,
            )
        except Exception:
            if emitted or not getattr(run_config, "allow_stream_fallback", True):
                raise
            response = await self.complete_with_config(messages, tools, model, run_config)
            if response.content:
                yield ProviderEvent("content_delta", content=response.content, raw=response.raw)
            yield ProviderEvent("message_done", content=response.content, tool_calls=response.tool_calls, usage=response.usage, raw=response.raw, protocol_error=response.protocol_error, native_assistant_fields=response.native_assistant_fields)

    def _request(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], model: str, run_config: AgentRunConfig | None) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": model,
            "input": _responses_input(messages, model, self.provider_id, self.connection_id),
            "store": False,
        }
        cap = getattr(run_config, "request_max_output_tokens", None)
        if cap is not None:
            request["max_output_tokens"] = max(1, int(cap))
        response_tools = _responses_tools(tools)
        if response_tools:
            request["tools"] = response_tools
        selection = getattr(run_config, "model_selection", None)
        if (
            selection is not None
            and getattr(selection, "provider_id", "") == self.provider_id
            and getattr(selection, "model_id", "") == model
            and getattr(selection, "native_connection_id", "") == self.connection_id
        ):
            try:
                profile_id = getattr(selection, "custom_profile_id", None)
                spec = (
                    resolve_model(model, OPENAI_PROVIDER_ID)
                    if self.provider_id == CUSTOM_PROVIDER_ID and not profile_id and not self.connection_id
                    else resolve_model(model, self.provider_id, custom_profile_id=profile_id)
                )
                option = spec.effort(getattr(selection, "effort", None))
            except ValueError:
                option = None
            if option is not None and option.request_effort:
                request["reasoning"] = {"effort": option.request_effort}
        return request


class OpenAIProvider(ResponsesProvider):
    """Official OpenAI provider backed by the Responses API."""

    def __init__(self, api_key: str, base_url: str = OPENAI_BASE_URL) -> None:
        super().__init__(api_key, provider_id=OPENAI_PROVIDER_ID, base_url=base_url)


class CustomResponsesProvider(ResponsesProvider):
    """User-configured third-party endpoint that implements the Responses API."""

    def __init__(self, api_key: str, base_url: str, *, connection_id: str = "") -> None:
        super().__init__(api_key, provider_id=CUSTOM_PROVIDER_ID, base_url=base_url, connection_id=connection_id)


def _responses_input(
    messages: list[dict[str, Any]],
    model: str,
    provider_id: str = OPENAI_PROVIDER_ID,
    connection_id: str = "",
) -> list[dict[str, Any]]:
    """Convert persisted AgentLab messages into portable Responses input."""

    items: list[dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role") or "user")
        if role == "assistant":
            native = _matching_native_items(message, model, provider_id, connection_id)
            if native:
                items.extend(native)
                continue
            content = str(message.get("content") or "")
            if content:
                items.append({"role": "assistant", "content": content})
            for call in message.get("tool_calls") or []:
                function = dict(call.get("function") or {}) if isinstance(call, dict) else {}
                call_id = str(call.get("id") or "") if isinstance(call, dict) else ""
                name = str(function.get("name") or "")
                if call_id and name:
                    items.append({"type": "function_call", "call_id": call_id, "name": name, "arguments": str(function.get("arguments") or "{}")})
        elif role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            if call_id:
                items.append({"type": "function_call_output", "call_id": call_id, "output": str(message.get("content") or "")})
        else:
            content = str(message.get("content") or "")
            if content:
                items.append({"role": "developer" if role == "system" else role, "content": content})
    return items


def _matching_native_items(message: dict[str, Any], model: str, provider_id: str, connection_id: str = "") -> list[dict[str, Any]]:
    metadata = message.get("metadata") or {}
    if (
        not isinstance(metadata, dict)
        or metadata.get("native_provider") != provider_id
        or metadata.get("native_model") != model
        or str(metadata.get("native_connection_id") or "") != connection_id
    ):
        return []
    native = metadata.get("native_assistant_fields")
    raw_items = native.get("responses_output") if isinstance(native, dict) else None
    return [dict(item) for item in raw_items if isinstance(item, dict)] if isinstance(raw_items, list) else []


def _responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for raw in tools:
        function = raw.get("function") if isinstance(raw, dict) else None
        source = function if isinstance(function, dict) else raw
        if not isinstance(source, dict) or not source.get("name"):
            continue
        item: dict[str, Any] = {"type": "function", "name": str(source["name"]), "parameters": dict(source.get("parameters") or {})}
        if source.get("description"):
            item["description"] = str(source["description"])
        output.append(item)
    return output


def _normalize_response(response: Any | None, *, fallback_items: list[dict[str, Any]] | None = None) -> ProviderResponse:
    items = _response_items(response) if response is not None else list(fallback_items or [])
    content = str(_value(response, "output_text", "") or "") if response is not None else ""
    if not content:
        content = _output_text(items)
    tool_calls: list[ToolCall] = []
    protocol_error = ""
    for item in items:
        if item.get("type") != "function_call":
            continue
        call_id = str(item.get("call_id") or item.get("id") or "")
        name = str(item.get("name") or "")
        arguments = item.get("arguments") or "{}"
        if not call_id or not name:
            protocol_error = "OpenAI Responses returned a function call without call_id or name."
            continue
        try:
            decoded = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
        except (TypeError, ValueError, json.JSONDecodeError):
            decoded = {"_invalid_json": str(arguments)}
        tool_calls.append(ToolCall(call_id, name, decoded if isinstance(decoded, dict) else {"value": decoded}))
    native = {"responses_output": items} if items else {}
    return ProviderResponse(content, tool_calls, raw=response, usage=_usage_from_response(response), protocol_error=protocol_error, native_assistant_fields=native)


def _response_items(response: Any) -> list[dict[str, Any]]:
    return [_jsonable(item) for item in (_value(response, "output", []) or [])]


def _output_text(items: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in items:
        if item.get("type") == "message":
            for content in item.get("content") or []:
                if isinstance(content, dict) and content.get("type") == "output_text":
                    parts.append(str(content.get("text") or ""))
    return "".join(parts)


def _remember_function_item(item: dict[str, Any], buffers: dict[str, dict[str, str]]) -> None:
    if item.get("type") == "function_call":
        call_id = _function_call_id(item)
        if call_id:
            buffer = buffers.setdefault(call_id, {"id": call_id, "name": "", "arguments": ""})
            buffer["name"] = str(item.get("name") or buffer["name"])
            buffer["arguments"] = str(item.get("arguments") or buffer["arguments"])


def _function_call_id(item: dict[str, Any]) -> str:
    return str(item.get("call_id") or item.get("id") or "") if item.get("type") == "function_call" else ""


def _tool_calls_from_buffers(buffers: dict[str, dict[str, str]]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for buffer in buffers.values():
        if not buffer["id"] or not buffer["name"]:
            continue
        try:
            arguments = json.loads(buffer["arguments"] or "{}")
        except json.JSONDecodeError:
            arguments = {"_invalid_json": buffer["arguments"]}
        calls.append(ToolCall(buffer["id"], buffer["name"], arguments if isinstance(arguments, dict) else {"value": arguments}))
    return calls


def _usage_from_response(response: Any | None) -> UsageInfo | None:
    usage = _value(response, "usage", None)
    if usage is None:
        return None
    details = _value(usage, "input_tokens_details", {})
    return UsageInfo(input_tokens=_int(_value(usage, "input_tokens", 0)), output_tokens=_int(_value(usage, "output_tokens", 0)), cache_hit_tokens=_int(_value(details, "cached_tokens", 0)))


def _value(source: Any, name: str, default: Any = None) -> Any:
    return source.get(name, default) if isinstance(source, dict) else getattr(source, name, default)


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        try:
            return _jsonable(value.model_dump(mode="json"))
        except TypeError:
            return _jsonable(value.model_dump())
    if hasattr(value, "__dict__"):
        return {str(key): _jsonable(item) for key, item in vars(value).items() if not key.startswith("_")}
    return value
