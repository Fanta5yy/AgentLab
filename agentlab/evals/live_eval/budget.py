"""A transparent, shared budget boundary around a real production provider.

All calls (including children and auxiliary requests) share one lock. Unknown
usage freezes the run rather than retrying an ambiguously billed request.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from time import monotonic

from agentlab.core.models import AgentRunConfig
from agentlab.evals.live_eval.models import LiveConfig
from agentlab.providers.base import LLMProvider


class BudgetStopped(RuntimeError):
    pass


class MeteredProvider(LLMProvider):
    def __init__(self, inner: LLMProvider, config: LiveConfig, model: str, log, unsafe: asyncio.Event):
        self.inner, self.config, self.model, self.log, self.unsafe = inner, config, model, log, unsafe
        self.lock = asyncio.Lock()
        self.calls = self.input_tokens = self.output_tokens = self.cache_tokens = 0
        self.cost = self.reserved_cost = 0.0
        self.usage_complete = True
        self.stopped = ""
        self.deadline = monotonic() + config.max_seconds

    def model_context_profile(self, model, run_config=None):
        return self.inner.model_context_profile(model, run_config)

    def cache_capabilities(self, model, run_config=None):
        return self.inner.cache_capabilities(model, run_config)

    def compaction_capabilities(self, model, run_config=None):
        return self.inner.compaction_capabilities(model, run_config)

    def _reserve(self, messages, tools, model, run_config):
        if self.unsafe.is_set() or not self.usage_complete:
            raise BudgetStopped("用量不完整，停止后续付费调用")
        if model != self.model:
            raise BudgetStopped("评测禁止切换到未配置价格的子模型")
        if monotonic() >= self.deadline or self.calls >= self.config.max_model_calls:
            self.stopped = "时间或模型调用预算耗尽"
            raise BudgetStopped(self.stopped)
        # Byte count deliberately overestimates text tokens. Include ample
        # framing/schema overhead; no extra API call is made to count tokens.
        inputs = len(json.dumps([messages, tools], ensure_ascii=False).encode()) + 8192
        cap = self.config.request_max_output_tokens
        reserved = (inputs * self.config.input_price + cap * self.config.output_price) / 1_000_000
        if self.input_tokens + self.output_tokens + inputs + cap > self.config.max_total_tokens or self.cost + reserved > self.config.max_cost:
            self.stopped = "下次请求的保守预留超过 Token 或费用预算"
            raise BudgetStopped(self.stopped)
        self.calls += 1
        self.reserved_cost = self.cost + reserved
        self.log({"event": "request_started", "call": self.calls, "input_token_upper_bound": inputs,
                  "output_token_cap": cap, "reserved_cost": reserved, "model": model})
        return replace(run_config or AgentRunConfig(), request_max_output_tokens=cap, allow_stream_fallback=False), inputs, cap

    def _record(self, usage, inputs, cap):
        if usage is None or not usage.usage_known or usage.input_tokens + usage.output_tokens <= 0:
            self._unknown("Provider 未返回完整用量")
            raise BudgetStopped("Provider 未返回完整用量，停止付费调用")
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        cached = min(usage.input_tokens, max(usage.cache_hit_tokens, usage.cache_read_tokens))
        self.cache_tokens += cached
        rate = self.config.cache_price if self.config.cache_price is not None else self.config.input_price
        self.cost += ((usage.input_tokens - cached) * self.config.input_price + cached * rate
                      + usage.output_tokens * self.config.output_price) / 1_000_000
        self.reserved_cost = self.cost
        self.log({"event": "request_finished", "call": self.calls, "usage": usage.to_dict(), "estimated_cost": self.cost})
        if usage.input_tokens > inputs or usage.output_tokens > cap:
            self._unknown("Provider 用量超过请求保守边界")
            raise BudgetStopped("Provider 用量超过请求保守边界")

    def _unknown(self, reason):
        self.usage_complete = False
        self.unsafe.set()
        self.log({"event": "usage_unknown", "reason": reason})

    async def complete(self, messages, tools, model):
        return await self.complete_with_config(messages, tools, model)

    async def complete_with_config(self, messages, tools, model, run_config=None):
        async with self.lock:
            config, inputs, cap = self._reserve(messages, tools, model, run_config)
            try:
                response = await self.inner.complete_with_config(messages, tools, model, config)
                self._record(response.usage, inputs, cap)
                return response
            except BaseException:
                if self.reserved_cost > self.cost:
                    self._unknown("请求中断或失败，可能已计费")
                raise

    async def stream(self, messages, tools, model, run_config=None):
        async with self.lock:
            config, inputs, cap = self._reserve(messages, tools, model, run_config)
            completed = False
            try:
                async for event in self.inner.stream(messages, tools, model, config):
                    if event.type == "message_done":
                        self._record(event.usage, inputs, cap)
                        completed = True
                    yield event
                if not completed:
                    raise RuntimeError("Provider 流未正常结束")
            finally:
                if not completed:
                    self._unknown("流式请求中断或失败，可能已计费")
