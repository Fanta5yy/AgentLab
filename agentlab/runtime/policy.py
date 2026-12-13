"""调度权与工具权限相互独立。模式由创建运行时的宿主选择。"""

from dataclasses import dataclass, replace
from enum import StrEnum

from agentlab.core.models import AgentRunConfig
from agentlab.shell.config import shell_config_from_run_config


class RuntimeMode(StrEnum):
    STANDALONE = "standalone"
    HOSTED = "hosted"


@dataclass(frozen=True, slots=True)
class RuntimePolicy:
    continue_goals: bool
    schedule_tasks: bool
    wake_on_background_result: bool
    allow_background_work: bool

    @classmethod
    def for_mode(cls, mode: RuntimeMode) -> "RuntimePolicy":
        standalone = mode == RuntimeMode.STANDALONE
        return cls(
            continue_goals=standalone,
            schedule_tasks=standalone,
            wake_on_background_result=standalone,
            allow_background_work=standalone,
        )

    def restrict(self, config: AgentRunConfig) -> AgentRunConfig:
        if self.allow_background_work:
            return config
        # 子代理可从角色配置继承后台模式。托管首版统一收起这些入口。
        hidden = {
            "Agent", "SendMessage", "TeamMessage", "TaskStop", "apply_agent_candidate",
            "ShellJobRead", "ShellJobStop", "mcp_list_servers", "mcp_list_tools", "mcp_call_tool",
        }
        shell = replace(shell_config_from_run_config(config), background_on_timeout=False, allow_background=False)
        return replace(
            config, teams_enabled=False, shell_config=shell, agent_mcp_servers=(),
            agent_tool_disallowlist=tuple(sorted(hidden.union(config.agent_tool_disallowlist))),
        )
