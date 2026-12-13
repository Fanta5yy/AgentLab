"""单轮预算由执行层管理。是否追加 Goal 轮次由运行策略决定。"""

import asyncio
from typing import Any

from agentlab.core.agent import CodingAgent
from agentlab.core.budget import RunUsageLedger
from agentlab.core.models import AgentRunResult, StopReason
from agentlab.runtime.dispatch import PromptSubmission
from agentlab.runtime.goals import continue_active_goal
from agentlab.runtime.policy import RuntimePolicy
from agentlab.session.ledger import repair_interrupted_tool_uses


async def execute_agent_turn(
    agent: CodingAgent,
    submission: PromptSubmission | None,
    policy: RuntimePolicy,
    *,
    background_notification: dict[str, Any] | None = None,
) -> AgentRunResult:
    config = agent.run_config
    ledger = RunUsageLedger(policy=config.budget_policy, backstop=config.backstop_policy)
    try:
        if submission is not None:
            result = await agent.run(
                submission.model_text,
                display_text=submission.display_text,
                message_metadata=submission.message_metadata,
                tool_allowlist=submission.tool_allowlist,
                budget_ledger=ledger,
            )
        elif background_notification is not None and policy.wake_on_background_result:
            result = await agent.run(
                "Process the completed background subagent notifications.",
                background_notification=background_notification,
                budget_ledger=ledger,
            )
        else:
            raise ValueError("Missing turn input or background execution disabled")
    except (asyncio.CancelledError, Exception):
        # 审批/工具中断会留下未配对的 tool_call。会话仍驻留时无需等到重开才修复。
        if not policy.allow_background_work:
            repair_interrupted_tool_uses(agent.session)
        raise
    if not policy.allow_background_work and result.stop_reason == StopReason.ERROR:
        repair_interrupted_tool_uses(agent.session)
    if policy.continue_goals:
        return await continue_active_goal(agent, result, budget_ledger=ledger)
    return result
