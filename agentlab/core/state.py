"""Read models that aggregate independent durable runtime stores."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentlab.core.goal import GoalState
from agentlab.core.models import AgentRunRecord
from agentlab.storage.tasks import Task


@dataclass(slots=True)
class TeamState:
    team_id: str
    leader_agent_id: str
    task_list_id: str
    enabled: bool = False
    member_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "team_id": self.team_id,
            "leader_agent_id": self.leader_agent_id,
            "task_list_id": self.task_list_id,
            "enabled": self.enabled,
            "member_ids": list(self.member_ids),
        }


@dataclass(slots=True)
class RuntimeStateSnapshot:
    plan: dict[str, Any] | None = None
    tasks: list[Task] = field(default_factory=list)
    goal: GoalState | None = None
    agents: list[AgentRunRecord] = field(default_factory=list)
    team: TeamState | None = None
    recent_verification: dict[str, Any] = field(default_factory=dict)
    recent_handoffs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan,
            "tasks": [task.to_dict() for task in self.tasks],
            "goal": self.goal.to_dict() if self.goal else None,
            "agents": [agent.to_dict() for agent in self.agents],
            "team": self.team.to_dict() if self.team else None,
            "recent_verification": dict(self.recent_verification),
            "recent_handoffs": [dict(item) for item in self.recent_handoffs],
        }
