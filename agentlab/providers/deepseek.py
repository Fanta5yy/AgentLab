"""DeepSeek provider backed by the OpenAI-compatible Python SDK."""

from __future__ import annotations

import json
import os
from typing import Any

from openai import AsyncOpenAI

from agentlab.config import DEFAULT_BASE_URL
from agentlab.env import load_agentlab_env
from agentlab.providers.base import LLMProvider, ProviderResponse, ToolCall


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
        )
