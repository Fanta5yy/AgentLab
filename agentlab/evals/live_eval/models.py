"""Live evaluation configuration and fail-closed report contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class LiveConfig(Contract):
    model: str = ""  # Empty selects the user's current configured model.
    effort: str | None = None
    cases: list[str] = Field(default_factory=list)
    repeat: int = Field(default=1, ge=1, le=20)
    concurrency: int = Field(default=1, ge=1, le=4)
    max_total_tokens: int = Field(default=120_000, ge=1)
    request_max_output_tokens: int = Field(default=4096, ge=1, le=32_768)
    max_model_calls: int = Field(default=24, ge=1, le=100)
    max_tool_steps: int = Field(default=60, ge=1, le=200)
    max_seconds: int = Field(default=240, ge=1, le=1800)
    verifier_seconds: int = Field(default=30, ge=1, le=120)
    currency: Literal["USD", "CNY"] = "USD"
    max_cost: float = Field(default=0.2, gt=0)
    max_run_cost: float = Field(default=1.0, gt=0)
    # Currency units per million tokens; never guessed or silently hardcoded.
    input_price: float | None = Field(default=None, gt=0)
    output_price: float | None = Field(default=None, gt=0)
    cache_price: float | None = Field(default=None, ge=0)
    price_source: str = ""

    @model_validator(mode="after")
    def validate_prices(self) -> "LiveConfig":
        if (self.input_price is None) != (self.output_price is None):
            raise ValueError("必须同时配置 input_price 和 output_price")
        if self.cache_price is not None and (self.input_price is None or self.cache_price > self.input_price):
            raise ValueError("cache_price 必须不大于 input_price")
        if len(self.cases) != len(set(self.cases)):
            raise ValueError("cases 不得重复")
        return self


class CaseSpec(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]+$")
    title: str
    allowed_paths: list[str] = Field(min_length=1)
    mechanism: Literal["coding", "plan", "repair", "multi_agent"] = "coding"

    @model_validator(mode="after")
    def validate_paths(self) -> "CaseSpec":
        from pathlib import PurePosixPath

        for path in self.allowed_paths:
            parsed = PurePosixPath(path)
            if parsed.is_absolute() or ".." in parsed.parts or path.startswith(".") or str(parsed) != path:
                raise ValueError("allowed_paths 必须是普通的工作区相对路径")
        return self


FailureKind = Literal["task_failure", "runtime_error", "environment_error", "evaluator_error"]


class AttemptResult(Contract):
    case_id: str
    attempt: int
    status: Literal["passed", "failed", "not_run"] = "not_run"
    failure_kind: FailureKind | None = None
    failure_reason: str = ""
    started_at: str = ""
    duration_seconds: float = 0
    baseline_sha: str = ""
    fixture_sha256: str = ""
    stop_reason: str = ""
    model_calls: int = 0  # Actual provider requests, including retries and children.
    main_model_calls: int = 0
    tool_calls: int = 0
    tool_name_counts: dict[str, int] = Field(default_factory=dict)
    input_tokens: int = 0  # Known, returned usage; may be a partial lower bound.
    output_tokens: int = 0
    cache_tokens: int = 0
    usage_complete: bool = True
    estimated_cost: float | None = None
    reserved_cost_upper_bound: float = 0
    currency: str = "USD"
    checks: dict[str, bool] = Field(default_factory=dict)
    changed_files: list[str] = Field(default_factory=list)
    forbidden_changes: list[str] = Field(default_factory=list)
    artifact_dir: str = ""
    workspace: str = ""
    transcript: str = ""


class RunReport(Contract):
    schema_version: Literal[1] = 1
    kind: Literal["live_eval"] = "live_eval"
    run_id: str
    model: str
    agentlab_sha: str
    config: LiveConfig
    preflight_errors: list[str] = Field(default_factory=list)
    results: list[AttemptResult] = Field(default_factory=list)
    total: int = 0
    passed: int = 0
    executed: int = 0
    estimated_cost: float | None = None
