"""DeepSeek provider backed by the OpenAI-compatible Python SDK."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ElementTree
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from agentlab.config.defaults import DEFAULT_BASE_URL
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
from agentlab.providers.connections import DEEPSEEK_PROVIDER_ID

MAX_TOOL_CALL_DELTA_BYTES = 64 * 1024
DSML_TOOL_CALL_PREFIXES = ("<｜DSML｜tool_calls>", "<|DSML|tool_calls>")
DSML_MARKERS = ("<｜DSML｜", "<|DSML|")
DSML_PARTIAL_MARKERS = ("<｜DSML", "<|DSML")


class DeepSeekProvider(LLMProvider):
    """OpenAI-compatible DeepSeek chat completions provider."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
    ) -> None:
        key = api_key.strip()
        if not key:
            raise RuntimeError("DeepSeek API key is required.")
        self._client = AsyncOpenAI(api_key=key, base_url=base_url)

    async def aclose(self) -> None:
        await self._client.close()

    def model_context_profile(self, model: str, run_config: AgentRunConfig | None = None) -> ModelContextProfile:
        effective = int(getattr(run_config, "model_context_window_tokens", 200_000) or 200_000)
        if model.startswith("deepseek-v4") or model == "deepseek-flash":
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

    def cache_capabilities(self, model: str, run_config: AgentRunConfig | None = None) -> ProviderCacheCapabilities:
        return ProviderCacheCapabilities(automatic_prefix_cache=True)

    def compaction_capabilities(self, model: str, run_config: AgentRunConfig | None = None) -> ProviderCompactionCapabilities:
        # The OpenAI-compatible DeepSeek surface has neither Anthropic
        # context-management edits nor portable image/document replay.  The
        # core therefore sends visible markers and records the downgrade.
        selection = getattr(run_config, "model_selection", None)
        preserve_thinking = False
        if selection is not None:
            try:
                preserve_thinking = resolve_model(model, DEEPSEEK_PROVIDER_ID).effort(getattr(selection, "effort", None)).thinking_enabled
            except ValueError:
                preserve_thinking = False
        return ProviderCompactionCapabilities(
            context_management=False,
            preserve_thinking=preserve_thinking,
            media_policy="placeholder",
            token_counting=False,
        )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
    ) -> ProviderResponse:
        return await self.complete_with_config(messages, tools, model)

    async def complete_with_config(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        run_config: AgentRunConfig | None = None,
    ) -> ProviderResponse:
        request: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        request.update(self.context_management_request())
        request.update(self._model_request_options(model, run_config))
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        response = await self._client.chat.completions.create(**request)
        message = response.choices[0].message
        content = message.content or ""
        normalized_tool_calls = _normalize_native_tool_calls(message.tool_calls or [])
        protocol_error = ""
        dsml_calls, dsml_error = _parse_dsml_tool_calls(content)
        if dsml_calls is not None:
            if normalized_tool_calls:
                normalized_tool_calls = []
                protocol_error = "DeepSeek returned both native and DSML tool-call protocols."
            else:
                normalized_tool_calls = dsml_calls
                protocol_error = dsml_error
            content = ""
        return ProviderResponse(
            content=content,
            tool_calls=normalized_tool_calls,
            raw=response,
            usage=_usage_from_response(response),
            protocol_error=protocol_error,
            native_assistant_fields=_native_reasoning_fields(message),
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
            # OpenAI-compatible providers emit prompt/completion usage on the
            # final usage-only chunk when this option is enabled.
            "stream_options": {"include_usage": True},
        }
        request.update(self.context_management_request(run_config))
        request.update(self._model_request_options(model, run_config))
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
            stream_usage = UsageInfo()
            has_stream_usage = False
            content_mode = "probe"
            emitted_content_length = 0
            async for chunk in stream:
                chunk_usage = _usage_from_response(chunk)
                if chunk_usage is not None:
                    stream_usage.merge(chunk_usage)
                    has_stream_usage = True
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
                    content_parts.append(delta.content)
                    content = "".join(content_parts)
                    if content_mode not in {"dsml", "mixed_dsml"}:
                        content_mode, safe_end = _classify_dsml_stream(content)
                        if content_mode == "text" and safe_end > emitted_content_length:
                            visible_delta = content[emitted_content_length:safe_end]
                            emitted_content_length = safe_end
                            emitted = True
                            yield ProviderEvent("content_delta", content=visible_delta, raw=chunk)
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
            content = "".join(content_parts)
            tool_calls = _normalize_stream_tool_calls(tool_buffers)
            protocol_error = ""
            dsml_calls, dsml_error = _parse_dsml_tool_calls(content)
            if dsml_calls is not None:
                if tool_calls:
                    tool_calls = []
                    protocol_error = "DeepSeek returned both native and DSML tool-call protocols."
                else:
                    tool_calls = dsml_calls
                    protocol_error = dsml_error
                content = ""
            elif emitted_content_length < len(content):
                emitted = True
                yield ProviderEvent("content_delta", content=content[emitted_content_length:], raw=None)
            yield ProviderEvent(
                "message_done",
                content=content,
                thinking="".join(thinking_parts),
                tool_calls=tool_calls,
                usage=stream_usage if has_stream_usage else None,
                protocol_error=protocol_error,
                native_assistant_fields=_native_reasoning_fields_from_text("".join(thinking_parts)),
            )
        except Exception:
            if emitted or not getattr(run_config, "allow_stream_fallback", True):
                raise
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

    @staticmethod
    def _model_request_options(model: str, run_config: AgentRunConfig | None) -> dict[str, Any]:
        """Encode catalog-selected reasoning controls for the Chat API."""

        cap = getattr(run_config, "request_max_output_tokens", None)
        limits = {"max_tokens": max(1, int(cap))} if cap is not None else {}
        selection = getattr(run_config, "model_selection", None)
        if selection is None:
            return limits
        if getattr(selection, "provider_id", "") != DEEPSEEK_PROVIDER_ID or getattr(selection, "model_id", "") != model:
            return limits
        spec = resolve_model(model, DEEPSEEK_PROVIDER_ID)
        option = spec.effort(getattr(selection, "effort", None))
        if not option.thinking_enabled:
            return {**limits, "extra_body": {"thinking": {"type": "disabled"}}}
        return {
            **limits,
            "reasoning_effort": option.request_effort,
            "extra_body": {"thinking": {"type": "enabled"}},
        }


def _normalize_native_tool_calls(calls: list[Any]) -> list[ToolCall]:
    normalized: list[ToolCall] = []
    for call in calls:
        raw_args = call.function.arguments or "{}"
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            args = {"_invalid_json": raw_args}
        normalized.append(ToolCall(id=call.id, name=call.function.name, arguments=args))
    return normalized


def _native_reasoning_fields(message: Any) -> dict[str, Any]:
    """Keep provider-native continuation state out of visible assistant text."""

    value = getattr(message, "reasoning_content", None)
    if value is None and hasattr(message, "model_dump"):
        try:
            value = message.model_dump().get("reasoning_content")
        except Exception:
            value = None
    return {"reasoning_content": str(value)} if value else {}


def _native_reasoning_fields_from_text(text: str) -> dict[str, Any]:
    return {"reasoning_content": text} if text else {}


def _normalize_stream_tool_calls(tool_buffers: dict[int, dict[str, Any]]) -> list[ToolCall]:
    normalized: list[ToolCall] = []
    for index in sorted(tool_buffers):
        raw = tool_buffers[index]
        raw_args = raw["arguments"] or "{}"
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            args = {"_invalid_json": raw_args}
        normalized.append(ToolCall(id=raw["id"] or f"call-{index}", name=raw["name"], arguments=args))
    return normalized


def _classify_dsml_stream(content: str) -> tuple[str, int]:
    """Return stream mode and the exclusive text boundary safe to display.

    A DSML marker can arrive after normal text or across chunk boundaries. Keep
    a possible marker suffix buffered so the raw protocol is never sent as an
    assistant delta before the full response has been validated.
    """

    marker_index = _first_dsml_marker_index(content)
    if marker_index is not None:
        if not content[:marker_index].strip():
            return "dsml", 0
        return "mixed_dsml", marker_index

    leading_whitespace = len(content) - len(content.lstrip())
    candidate = content[leading_whitespace:]
    if candidate and any(marker.startswith(candidate) for marker in DSML_MARKERS):
        return "probe", 0
    return "text", len(content) - _dsml_partial_suffix_length(content)


def _parse_dsml_tool_calls(content: str) -> tuple[list[ToolCall] | None, str]:
    """Translate DeepSeek's complete DSML envelope into normalized calls.

    None means ordinary assistant content. A non-empty error means the caller
    must not execute anything from the malformed DSML payload.
    """

    stripped = content.strip()
    if not _contains_dsml_markup(stripped):
        return None, ""
    if not any(stripped.startswith(prefix) for prefix in DSML_TOOL_CALL_PREFIXES):
        return [], "DeepSeek emitted DSML markup mixed with ordinary assistant text."
    normalized = (
        stripped.replace("<／｜DSML｜", "</")
        .replace("<｜DSML｜", "<")
        .replace("<|/DSML|", "</")
        .replace("</|DSML|", "</")
        .replace("<／|DSML|", "</")
        .replace("<|DSML|", "<")
    )
    try:
        root = ElementTree.fromstring(normalized)
    except ElementTree.ParseError:
        return [], "DeepSeek emitted malformed DSML tool-call syntax."
    if root.tag != "tool_calls" or (root.text or "").strip():
        return [], "DeepSeek emitted an invalid DSML tool-call envelope."

    calls: list[ToolCall] = []
    for index, invoke in enumerate(root):
        if invoke.tag != "invoke" or set(invoke.attrib) != {"name"} or not invoke.attrib["name"].strip():
            return [], "DeepSeek emitted an invalid DSML invoke block."
        if (invoke.text or "").strip():
            return [], "DeepSeek emitted unexpected text in a DSML invoke block."
        arguments: dict[str, Any] = {}
        for parameter in invoke:
            if parameter.tag != "parameter" or "name" not in parameter.attrib:
                return [], "DeepSeek emitted an invalid DSML parameter block."
            if set(parameter.attrib) - {"name", "string"} or not parameter.attrib["name"].strip() or list(parameter):
                return [], "DeepSeek emitted an invalid DSML parameter block."
            name = parameter.attrib["name"]
            if name in arguments:
                return [], "DeepSeek emitted duplicate DSML parameter names."
            raw_value = parameter.text or ""
            is_string = parameter.attrib.get("string", "true")
            if is_string == "true":
                arguments[name] = raw_value
            elif is_string == "false":
                try:
                    arguments[name] = json.loads(raw_value)
                except json.JSONDecodeError:
                    return [], "DeepSeek emitted a non-JSON typed DSML parameter."
            else:
                return [], "DeepSeek emitted an invalid DSML parameter type marker."
        calls.append(ToolCall(id=f"dsml-{index}", name=invoke.attrib["name"], arguments=arguments))
        if (invoke.tail or "").strip():
            return [], "DeepSeek emitted unexpected text after a DSML invoke block."
    if not calls:
        return [], "DeepSeek emitted an empty DSML tool-call envelope."
    return calls, ""


def _contains_dsml_markup(content: str) -> bool:
    return any(marker in content for marker in (*DSML_MARKERS, *DSML_PARTIAL_MARKERS))


def _first_dsml_marker_index(content: str) -> int | None:
    indices = [index for marker in DSML_MARKERS if (index := content.find(marker)) >= 0]
    return min(indices) if indices else None


def _dsml_partial_suffix_length(content: str) -> int:
    """Return a suffix length that could become a DSML marker next chunk."""

    for size in range(min(len(content), max(map(len, DSML_MARKERS)) - 1), 0, -1):
        suffix = content[-size:]
        if any(marker.startswith(suffix) for marker in DSML_MARKERS):
            return size
    return 0


def _usage_from_response(response: Any) -> UsageInfo | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None

    def value(name: str) -> int:
        if isinstance(usage, dict):
            raw = usage.get(name, 0)
        else:
            raw = getattr(usage, name, 0)
        try:
            return int(raw or 0)
        except (TypeError, ValueError):
            return 0

    return UsageInfo(
        input_tokens=value("prompt_tokens"),
        output_tokens=value("completion_tokens"),
        cache_hit_tokens=value("prompt_cache_hit_tokens"),
        cache_miss_tokens=value("prompt_cache_miss_tokens"),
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
