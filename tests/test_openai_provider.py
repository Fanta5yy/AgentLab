from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentlab.core.agent import CodingAgent
from agentlab.core.models import AgentRunConfig
from agentlab.providers.base import LLMProvider, ProviderResponse
from agentlab.providers.connections import ModelSelection
from agentlab.providers.openai import CustomResponsesProvider, OpenAIProvider, _responses_input
from agentlab.security.models import PermissionMode
from agentlab.session.session import SessionRuntime
from agentlab.tools import create_default_registry


class _Responses:
    def __init__(self, result) -> None:
        self.result = result
        self.requests: list[dict] = []

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.result


def _provider(result) -> tuple[OpenAIProvider, _Responses]:
    provider = OpenAIProvider("test-key")
    responses = _Responses(result)
    provider._client = SimpleNamespace(responses=responses)
    return provider, responses


@pytest.mark.asyncio
async def test_responses_request_and_function_result_are_normalized() -> None:
    raw = {
        "output": [
            {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"},
            {"type": "function_call", "call_id": "call_1", "name": "Read", "arguments": '{"file_path":"README.md"}'},
        ],
        "usage": {"input_tokens": 11, "output_tokens": 7, "input_tokens_details": {"cached_tokens": 3}},
    }
    provider, responses = _provider(raw)
    run_config = AgentRunConfig(model_selection=ModelSelection("openai", "gpt-5.6-terra", "high"))

    result = await provider.complete_with_config(
        messages=[{"role": "system", "content": "System"}, {"role": "user", "content": "Read the README"}],
        tools=[{"type": "function", "function": {"name": "Read", "description": "Read a file", "parameters": {"type": "object"}}}],
        model="gpt-5.6-terra",
        run_config=run_config,
    )

    request = responses.requests[0]
    assert request["store"] is False
    assert request["input"] == [{"role": "developer", "content": "System"}, {"role": "user", "content": "Read the README"}]
    assert request["tools"] == [{"type": "function", "name": "Read", "description": "Read a file", "parameters": {"type": "object"}}]
    assert request["reasoning"] == {"effort": "high"}
    assert result.tool_calls[0].id == "call_1"
    assert result.tool_calls[0].arguments == {"file_path": "README.md"}
    assert result.usage is not None and result.usage.cache_hit_tokens == 3
    assert result.native_assistant_fields["responses_output"] == raw["output"]


@pytest.mark.asyncio
async def test_custom_responses_provider_isolates_native_state_and_uses_known_effort() -> None:
    raw = {"output": [{"type": "message", "id": "msg_1", "content": [{"type": "output_text", "text": "done"}]}]}
    provider = CustomResponsesProvider("relay-key", "https://relay.example/v1")
    responses = _Responses(raw)
    provider._client = SimpleNamespace(responses=responses)
    result = await provider.complete_with_config(
        messages=[{"role": "user", "content": "hello"}],
        tools=[],
        model="gpt-5.6-terra",
        run_config=AgentRunConfig(model_selection=ModelSelection("custom", "gpt-5.6-terra", "high")),
    )

    assert provider.provider_id == "custom"
    assert responses.requests[0]["store"] is False
    assert responses.requests[0]["reasoning"] == {"effort": "high"}
    assert result.native_assistant_fields["responses_output"] == raw["output"]
    message = {
        "role": "assistant",
        "content": "done",
        "metadata": {"native_provider": "custom", "native_model": "gpt-5.6-terra", "native_assistant_fields": result.native_assistant_fields},
    }
    assert _responses_input([message], "gpt-5.6-terra", "custom") == raw["output"]
    assert _responses_input([message], "gpt-5.6-terra", "openai") == [{"role": "assistant", "content": "done"}]


def test_responses_replay_preserves_native_items_and_tool_results() -> None:
    native = [
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"},
        {"type": "function_call", "call_id": "call_1", "name": "Read", "arguments": "{}"},
    ]
    messages = [
        {"role": "user", "content": "inspect"},
        {
            "role": "assistant",
            "content": "",
            "metadata": {"native_provider": "openai", "native_model": "gpt-5.6-terra", "native_assistant_fields": {"responses_output": native}},
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "README contents"},
        {"role": "user", "content": "continue"},
    ]

    assert _responses_input(messages, "gpt-5.6-terra") == [
        {"role": "user", "content": "inspect"},
        *native,
        {"type": "function_call_output", "call_id": "call_1", "output": "README contents"},
        {"role": "user", "content": "continue"},
    ]
    switched = _responses_input(messages, "gpt-5.6-sol")
    assert native[0] not in switched
    assert {"type": "function_call_output", "call_id": "call_1", "output": "README contents"} in switched


def test_custom_responses_replay_requires_the_same_connection() -> None:
    native = [{"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"}]
    message = {
        "role": "assistant",
        "content": "portable fallback",
        "metadata": {
            "native_provider": "custom",
            "native_model": "shared-model",
            "native_connection_id": "custom-a",
            "native_assistant_fields": {"responses_output": native},
        },
    }

    assert _responses_input([message], "shared-model", "custom", "custom-a") == native
    assert _responses_input([message], "shared-model", "custom", "custom-b") == [
        {"role": "assistant", "content": "portable fallback"}
    ]


@pytest.mark.asyncio
async def test_responses_stream_emits_tool_delta_and_final_native_items() -> None:
    async def events():
        yield {"type": "response.output_item.added", "output_index": 0, "item": {"type": "function_call", "call_id": "call_1", "name": "Read", "arguments": ""}}
        # Real Responses argument events identify their matching function item
        # with output_index, not call_id.
        yield {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": '{"file_path":"README.md"}'}
        yield {"type": "response.function_call_arguments.done", "output_index": 0, "name": "Read", "arguments": '{"file_path":"README.md"}'}
        yield {"type": "response.output_item.done", "output_index": 0, "item": {"type": "function_call", "call_id": "call_1", "name": "Read", "arguments": '{"file_path":"README.md"}'}}
        yield {"type": "response.completed", "response": {"output": [{"type": "function_call", "call_id": "call_1", "name": "Read", "arguments": '{"file_path":"README.md"}'}]}}

    provider, responses = _provider(events())
    output = [event async for event in provider.stream([], [], "gpt-5.6-terra")]

    assert responses.requests[0]["stream"] is True
    assert output[0].type == "tool_call_delta"
    assert output[-1].type == "message_done"
    assert output[-1].tool_calls is not None
    assert output[-1].tool_calls[0].arguments == {"file_path": "README.md"}
    assert output[-1].native_assistant_fields["responses_output"][0]["call_id"] == "call_1"


@pytest.mark.asyncio
async def test_agent_persists_openai_native_output_items(tmp_path) -> None:
    class NativeProvider(LLMProvider):
        async def complete(self, messages, tools, model):
            return ProviderResponse(
                "done",
                [],
                native_assistant_fields={"responses_output": [{"type": "message", "id": "msg_1", "content": [{"type": "output_text", "text": "done"}]}]},
            )

    async def approve(*_args):
        return None

    async def emit(*_args):
        return None

    session = SessionRuntime(tmp_path)
    agent = CodingAgent(
        cwd=tmp_path,
        model="gpt-5.6-terra",
        provider=NativeProvider(),
        registry=create_default_registry(tmp_path),
        session=session,
        permission_mode=PermissionMode.DEFAULT,
        approve=approve,
        emit=emit,
        run_config=AgentRunConfig(model_selection=ModelSelection("openai", "gpt-5.6-terra")),
    )

    result = await agent.run("say done")

    assert result.final_text == "done"
    assistant = next(message for message in session.messages() if message.get("role") == "assistant")
    assert assistant["metadata"]["native_provider"] == "openai"
    assert assistant["metadata"]["native_connection_id"] == ""
    assert assistant["metadata"]["native_assistant_fields"]["responses_output"][0]["id"] == "msg_1"
