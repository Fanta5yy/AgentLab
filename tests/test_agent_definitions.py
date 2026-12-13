from __future__ import annotations

from agentlab.core.models import AgentIsolation
from agentlab.security.models import PermissionMode
from agentlab.subagents.profiles import load_subagent_registry


def test_agent_definitions_load_builtin_readonly_and_reserved_profiles(tmp_path):
    registry = load_subagent_registry(tmp_path)

    explore = registry.profiles["explore"]
    research = registry.profiles["research"]
    plan = registry.profiles["plan"]
    general = registry.profiles["general-purpose"]

    assert explore.permission_mode == PermissionMode.PLAN
    assert explore.isolation == AgentIsolation.READONLY
    assert {"read_file", "search_text", "TaskGet"} <= explore.tools
    assert "write_file" not in explore.tools
    assert "Agent" not in explore.tools
    assert "SendMessage" not in explore.tools
    assert explore.max_turns is None
    assert explore.max_tool_steps is None
    assert research.permission_mode == PermissionMode.PLAN
    assert research.isolation == AgentIsolation.READONLY
    assert research.tools == {"web_search", "web_fetch", "read_tool_result", "read_artifact"}
    assert "write_file" not in research.tools
    assert "Agent" not in research.tools
    assert "mcp_list_tools" not in research.tools
    assert "mcp_call_tool" not in research.tools
    assert research.max_turns is None
    assert research.max_tool_steps is None
    assert plan.permission_mode == PermissionMode.PLAN
    assert plan.isolation == AgentIsolation.READONLY
    assert plan.max_turns is None
    assert plan.max_tool_steps is None
    assert general.permission_mode == PermissionMode.AUTO
    assert general.isolation == AgentIsolation.WORKTREE
    assert general.tools == {"*"}
    assert general.max_turns is None
    assert general.max_tool_steps is None


def test_agent_definition_frontmatter_validation_and_custom_readonly_profile(tmp_path):
    agents_dir = tmp_path / ".agentlab" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "reviewer.md").write_text(
        """---
name: reviewer
description: Review without edits
tools:
  - read_file
  - search_text
  - TaskGet
permission_mode: plan
max_turns: 2
max_tool_steps: 3
---
Review the delegated scope without changing files.
""",
        encoding="utf-8",
    )
    (agents_dir / "bad.md").write_text(
        """---
name: bad
tools:
  - not_a_tool
---
Bad tool.
""",
        encoding="utf-8",
    )

    registry = load_subagent_registry(tmp_path)

    assert registry.profiles["reviewer"].tools == {"read_file", "search_text", "TaskGet"}
    assert registry.profiles["reviewer"].max_turns == 2
    assert registry.profiles["reviewer"].max_tool_steps == 3
    assert registry.errors
    assert "not_a_tool" in registry.errors[0]


def test_custom_agent_without_tools_inherits_parent_tool_pool(tmp_path):
    agents_dir = tmp_path / ".agentlab" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "general.md").write_text(
        """---
name: general
description: General agent
---
Use the available tools.
""",
        encoding="utf-8",
    )

    registry = load_subagent_registry(tmp_path)

    assert registry.profiles["general"].tools == {"*"}
    assert registry.profiles["general"].max_turns is None
