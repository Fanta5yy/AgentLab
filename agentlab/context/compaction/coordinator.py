"""Small orchestration record for the two-stage compaction pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from agentlab.context.compaction.budget import CompactionBudget
from agentlab.core.models import AgentRunConfig


@dataclass(slots=True)
class CompactionCoordinator:
    run_config: AgentRunConfig

    def budget(self, provider_context_tokens: int, *, model_max_output_tokens: int | None = None) -> CompactionBudget:
        return CompactionBudget.from_config(
            provider_context_tokens,
            self.run_config,
            model_max_output_tokens=model_max_output_tokens,
        )
