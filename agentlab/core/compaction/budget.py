"""Claude Code style context budget calculations."""

from __future__ import annotations

from dataclasses import dataclass

from agentlab.core.models import AgentRunConfig


@dataclass(frozen=True, slots=True)
class CompactionBudget:
    provider_context_tokens: int
    effective_context_tokens: int
    auto_compact_tokens: int
    warning_tokens: int
    blocking_tokens: int
    summary_reserved_tokens: int

    @classmethod
    def from_config(cls, provider_context_tokens: int, run_config: AgentRunConfig, *, model_max_output_tokens: int | None = None) -> "CompactionBudget":
        configured_reserve = max(0, int(run_config.compact_summary_reserved_tokens))
        provider_output = max(0, int(model_max_output_tokens or 0))
        # A fixed 20k reserve is correct for normal long-context models, but
        # it must not erase an intentionally small test/provider window. Keep
        # at least three quarters of the advertised context usable.
        window_cap = max(0, int(provider_context_tokens) // 4)
        reserve = min(configured_reserve, window_cap)
        if provider_output:
            reserve = min(reserve, provider_output)
        effective = max(1, int(provider_context_tokens) - reserve)
        # ``0`` means use the Claude Code compatible buffer threshold.  A
        # positive ratio is retained only for deliberately small test windows
        # and unusual provider profiles.
        ratio_override = run_config.compact_trigger_ratio if 0 < run_config.compact_trigger_ratio < 1 else None
        auto = int(effective * ratio_override) if ratio_override is not None and 0 < ratio_override < 1 else effective - max(1, int(run_config.auto_compact_buffer_tokens))
        auto = max(1, min(effective, auto))
        return cls(
            provider_context_tokens=max(1, int(provider_context_tokens)),
            effective_context_tokens=effective,
            auto_compact_tokens=auto,
            warning_tokens=max(1, auto - int(run_config.warning_buffer_tokens)),
            blocking_tokens=max(1, effective - int(run_config.manual_compact_buffer_tokens)),
            summary_reserved_tokens=reserve,
        )
