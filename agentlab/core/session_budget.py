"""Durable, session-wide guardrails for autonomous work."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    allowed: bool
    reason: str = ""


@dataclass(slots=True)
class SessionBudgetController:
    """Track cumulative autonomous work without coupling to a provider."""

    max_provider_calls: int = 480
    max_tool_steps: int = 960
    max_input_tokens: int = 2_000_000
    max_output_tokens: int = 400_000
    max_cost_usd: float = 25.0
    max_wall_seconds: int = 4 * 60 * 60
    max_no_progress: int = 3
    provider_calls: int = 0
    tool_steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    no_progress: int = 0
    started_at: str = ""
    paused_reason: str = ""

    def __post_init__(self) -> None:
        if not self.started_at:
            self.started_at = _now().isoformat()

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None, **limits: Any) -> "SessionBudgetController":
        value = dict(payload or {})
        return cls(**{key: value[key] for key in cls.__dataclass_fields__ if key in value}, **limits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_provider_calls": self.max_provider_calls,
            "max_tool_steps": self.max_tool_steps,
            "max_input_tokens": self.max_input_tokens,
            "max_output_tokens": self.max_output_tokens,
            "max_cost_usd": self.max_cost_usd,
            "max_wall_seconds": self.max_wall_seconds,
            "max_no_progress": self.max_no_progress,
            "provider_calls": self.provider_calls,
            "tool_steps": self.tool_steps,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "no_progress": self.no_progress,
            "started_at": self.started_at,
            "paused_reason": self.paused_reason,
        }

    def can_dispatch(self) -> BudgetDecision:
        if self.paused_reason:
            return BudgetDecision(False, self.paused_reason)
        try:
            elapsed = (_now() - datetime.fromisoformat(self.started_at)).total_seconds()
        except (TypeError, ValueError):
            elapsed = 0
        checks = (
            (self.provider_calls >= self.max_provider_calls, "session provider-call budget exhausted"),
            (self.tool_steps >= self.max_tool_steps, "session tool-step budget exhausted"),
            (self.input_tokens >= self.max_input_tokens, "session input-token budget exhausted"),
            (self.output_tokens >= self.max_output_tokens, "session output-token budget exhausted"),
            (self.cost_usd >= self.max_cost_usd, "session cost budget exhausted"),
            (elapsed >= self.max_wall_seconds, "session wall-clock deadline reached"),
            (self.no_progress >= self.max_no_progress, "session no-progress limit reached"),
        )
        for exceeded, reason in checks:
            if exceeded:
                return BudgetDecision(False, reason)
        return BudgetDecision(True)

    def record_usage(self, usage: Any | None = None, *, provider_calls: int = 1, tool_steps: int = 0, progress: bool = False) -> BudgetDecision:
        self.provider_calls += max(0, provider_calls)
        self.tool_steps += max(0, tool_steps)
        self.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        self.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
        self.cost_usd += float(getattr(usage, "cost_usd", 0.0) or 0.0)
        self.no_progress = 0 if progress else self.no_progress + 1
        decision = self.can_dispatch()
        if not decision.allowed:
            self.paused_reason = decision.reason
        return decision

    def mark_progress(self) -> None:
        self.no_progress = 0
        self.paused_reason = "" if self.paused_reason == "session no-progress limit reached" else self.paused_reason
