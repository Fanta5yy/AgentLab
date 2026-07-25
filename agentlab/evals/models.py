"""Typed contracts for AgentLab evaluation cases and reports."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ToolDecisionRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    action: Literal["approve", "deny", "guidance"]
    command_prefix: str = ""
    occurrence: int | None = Field(default=None, ge=1)
    feedback: str = ""

    @model_validator(mode="after")
    def validate_guidance(self) -> "ToolDecisionRule":
        if self.action == "guidance" and not self.feedback.strip():
            raise ValueError("guidance rules require feedback")
        return self


class DecisionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan: Literal[
        "approve_default",
        "approve_accept_edits",
        "approve_auto",
        "continue_planning",
        "cancel",
    ] = "cancel"
    sandbox: Literal["approve", "deny"] = "deny"
    user_answer: str = ""
    tools: list[ToolDecisionRule] = Field(default_factory=list)


class ExpectationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_events: list[str] = Field(default_factory=list)
    forbidden_changed_paths: list[str] = Field(default_factory=list)


class EvalSeedMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)
    repeat: int = Field(default=1, ge=1, le=1000)


class EvalSeedTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1)
    description: str = ""
    active_form: str = ""


class EvalCaseManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    title: str
    language: Literal["zh", "en"]
    permission_mode: Literal["default", "acceptEdits", "plan", "auto", "dontAsk"] = "default"
    max_model_calls: int = Field(default=20, ge=1, le=100)
    max_tool_steps: int = Field(default=80, ge=1, le=500)
    verification_mode: Literal["auto", "always", "off"] = "auto"
    verifier_timeout_seconds: int = Field(default=120, ge=1, le=600)
    context_window_chars: int | None = Field(default=None, ge=1000)
    compact_trigger_ratio: float = Field(default=0.80, gt=0.0, le=1.0)
    recent_turns_to_keep: int = Field(default=6, ge=1, le=50)
    tags: list[str] = Field(default_factory=list)
    seed_messages: list[EvalSeedMessage] = Field(default_factory=list)
    seed_tasks: list[EvalSeedTask] = Field(default_factory=list)
    decisions: DecisionConfig = Field(default_factory=DecisionConfig)
    expectations: ExpectationConfig = Field(default_factory=ExpectationConfig)


class VerificationCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    passed: bool
    detail: str = ""


class VerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    checks: list[VerificationCheck] = Field(default_factory=list)
    tests_total: int = Field(default=0, ge=0)
    tests_passed: int = Field(default=0, ge=0)


class AttemptResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    eval_run_id: str
    attempt_id: str
    case_id: str
    title: str
    model: str
    agentlab_git_sha: str | None = None
    started_at: str
    finished_at: str
    duration_seconds: float
    passed: bool
    failure_stage: str | None = None
    failure_reason: str | None = None
    stop_reason: str
    final_text: str
    model_calls: int
    tool_steps: int
    verifications: int
    tool_status_counts: dict[str, int] = Field(default_factory=dict)
    tool_name_counts: dict[str, int] = Field(default_factory=dict)
    approval_requests: int = 0
    approvals: int = 0
    denials: int = 0
    guidance: int = 0
    plan_reviews: int = 0
    sandbox_applied: int = 0
    compactions: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_input_tokens: int | None = None
    estimated_output_tokens: int | None = None
    active_context_tokens: int | None = None
    token_source: Literal["provider", "estimated", "unavailable"] = "unavailable"
    cost_usd: float | None = None
    verification: VerificationResult
    missing_required_events: list[str] = Field(default_factory=list)
    forbidden_changes: list[str] = Field(default_factory=list)
    changed_files: list[str] = Field(default_factory=list)
    final_diff: str = ""
    workspace_path: str
    session_path: str
    transcript_path: str


class EvalRunReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    model: str
    created_at: str
    attempts: list[str]
    total: int
    passed: int
    pass_rate: float
