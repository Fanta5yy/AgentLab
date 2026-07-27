"""Small orchestration record for the two-stage compaction pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from agentlab.core.compaction.budget import CompactionBudget
from agentlab.core.compaction.micro import MicroCompactionResult, MicroCompactor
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

    def microcompact(self, messages: list[dict], *, already_cleared: set[str] | None = None) -> MicroCompactionResult:
        return MicroCompactor(self.run_config).select(messages, already_cleared=already_cleared)
