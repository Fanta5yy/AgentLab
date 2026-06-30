"""Rule-based auto reviewer for reviewable tool actions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from agentlab.permissions import PermissionAction, PermissionOutcome, PermissionRisk


class AutoReviewAction(StrEnum):
    APPROVE = "approve"
    REJECT_WITH_GUIDANCE = "reject_with_guidance"
    ESCALATE_TO_USER = "escalate_to_user"


@dataclass(frozen=True, slots=True)
class AutoReviewResult:
    action: AutoReviewAction
    reason: str
    safer_alternative: str = ""


class RuleBasedAutoReviewer:
    """Approve only actions that are clearly sandbox-contained and low risk."""

    def review(self, *, tool_name: str, arguments: dict[str, Any], outcome: PermissionOutcome) -> AutoReviewResult:
        if outcome.action != PermissionAction.REVIEW_REQUIRED:
            return AutoReviewResult(AutoReviewAction.REJECT_WITH_GUIDANCE, "auto reviewer only handles review-required actions", outcome.safer_alternative)

        if outcome.metadata.get("protected_path") or outcome.metadata.get("sensitive_path"):
            return AutoReviewResult(
                AutoReviewAction.ESCALATE_TO_USER,
                "protected path changes require human review",
                outcome.safer_alternative or "Ask the user before modifying secrets, AgentLab state, or other protected paths.",
            )

        if tool_name in {"write_file", "edit_file", "batch_replace"} and outcome.risk == PermissionRisk.WORKSPACE_WRITE:
            return AutoReviewResult(AutoReviewAction.APPROVE, "normal workspace file edit")

        if outcome.risk == PermissionRisk.WORKSPACE_WRITE:
            return AutoReviewResult(AutoReviewAction.APPROVE, "sandbox-contained workspace change")

        if outcome.risk == PermissionRisk.READ_ONLY:
            return AutoReviewResult(AutoReviewAction.APPROVE, "read-only action")

        if outcome.risk in {PermissionRisk.INSTALL, PermissionRisk.MIGRATION, PermissionRisk.EXTERNAL_SIDE_EFFECT}:
            return AutoReviewResult(
                AutoReviewAction.ESCALATE_TO_USER,
                f"{outcome.risk.value} requires human review",
                outcome.safer_alternative or "Ask the user before installing dependencies, running migrations, or changing external systems.",
            )

        if outcome.risk == PermissionRisk.NETWORK:
            return AutoReviewResult(
                AutoReviewAction.ESCALATE_TO_USER,
                "network access requires human review",
                outcome.safer_alternative or "Use local evidence or ask the user to allow network access.",
            )

        return AutoReviewResult(
            AutoReviewAction.REJECT_WITH_GUIDANCE,
            f"{outcome.risk.value} is not safe enough for auto approval",
            outcome.safer_alternative or "Use a read-only or more specific command, or ask the user for guidance.",
        )
