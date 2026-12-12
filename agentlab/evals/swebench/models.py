"""Persisted contracts; credentials and reference patches never enter requests."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DATASET = "princeton-nlp/SWE-bench_Lite"
REVISION = "6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2"
HARNESS_VERSION = "4.1.0"


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Task(Contract):
    instance_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    repo: str = Field(pattern=r"^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$")
    base_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    problem_statement: str = Field(min_length=1)

    @classmethod
    def from_row(cls, row: dict) -> "Task":
        return cls.model_validate({key: row[key] for key in cls.model_fields})


class RunConfig(Contract):
    schema_version: Literal[1] = 1
    dataset: Literal[DATASET] = DATASET
    revision: Literal[REVISION] = REVISION
    split: Literal["dev"] = "dev"
    harness_version: Literal[HARNESS_VERSION] = HARNESS_VERSION
    provider: Literal["deepseek", "openai"] = "deepseek"
    model: str = "deepseek-flash"
    effort: str = "high"
    arch: Literal["x86_64", "arm64"] = "x86_64"
    instance_ids: list[str] = Field(default_factory=list)
    max_model_calls: int = Field(default=60, ge=1)
    max_tool_steps: int = Field(default=200, ge=1)
    max_total_tokens: int = Field(default=1_000_000, ge=1)
    max_output_tokens: int = Field(default=60_000, ge=1)
    agent_timeout: int = Field(default=1200, ge=1)
    test_timeout: int = Field(default=1800, ge=1)
    # Selected currency per million tokens; never assumed to be a bill.
    input_price: float | None = Field(default=None, ge=0)
    cache_price: float | None = Field(default=None, ge=0)
    output_price: float | None = Field(default=None, ge=0)
    currency: Literal["USD", "CNY"] = "USD"
    max_cost: float | None = Field(default=None, gt=0)
    max_run_cost: float | None = Field(default=None, gt=0)
    request_max_output_tokens: int = Field(default=8192, ge=1, le=32768)
    price_source: str = ""
    max_new_attempts: int | None = Field(default=None, ge=1, le=23)
    stop_on_failure: bool = False
    verification_mode: Literal["auto", "always", "off"] = "always"
    model_context_window_tokens: int = Field(default=128_000, ge=32_000)
    max_subagents: int = Field(default=4, ge=0, le=20)
    max_parallel_subagents: int = Field(default=2, ge=1, le=3)
    max_subagent_depth: int = Field(default=1, ge=0, le=3)

    @model_validator(mode="after")
    def validate_prices(self) -> "RunConfig":
        if any(price is not None for price in (self.input_price, self.cache_price, self.output_price)):
            if self.input_price is None or self.output_price is None:
                raise ValueError("费用估算需要同时提供 --input-price 和 --output-price。")
        if self.max_cost is not None or self.max_run_cost is not None:
            if self.max_cost is None or self.max_run_cost is None or self.max_cost > self.max_run_cost:
                raise ValueError("费用封顶需要同时提供单题和整场上限，且单题上限不能超过整场。")
            if not self.input_price or not self.output_price or not self.price_source.strip():
                raise ValueError("费用封顶需要正数输入/输出单价以及价格来源。")
            if self.cache_price is not None and self.cache_price > self.input_price:
                raise ValueError("缓存单价不能超过输入单价。")
            if self.max_model_calls > 100 or self.max_tool_steps > 200 or self.agent_timeout > 1800:
                raise ValueError("费用封顶模式最多支持 100 次模型调用、200 工具步和 1800 秒。")
        return self


class WorkerRequest(Contract):
    task: Task
    config: RunConfig
    check_only: bool = False


class GenerationResult(Contract):
    instance_id: str
    status: Literal["generated", "error", "timeout", "interrupted", "check"]
    stop_reason: str = ""
    checkout_commit: str = ""
    error: str = ""
    final_text: str = ""
    model_calls: int = 0
    tool_steps: int = 0
    duration_seconds: float = 0
    usage: dict = Field(default_factory=lambda: {"usage_known": False})
    reserved_cost_upper_bound: float | None = Field(default=None, ge=0)
    patch: str = ""
    transcript_path: str = ""
    behavior: dict = Field(default_factory=dict)


def estimated_cost(usage: dict, config: RunConfig) -> float | None:
    if config.input_price is None or config.output_price is None or not usage.get("usage_known", True):
        return None
    inputs = int(usage.get("input_tokens", 0))
    cached = min(inputs, max(int(usage.get("cache_hit_tokens", 0)), int(usage.get("cache_read_tokens", 0))))
    cache_rate = config.input_price if config.cache_price is None else config.cache_price
    return ((inputs - cached) * config.input_price + cached * cache_rate + int(usage.get("output_tokens", 0)) * config.output_price) / 1_000_000
