import pytest

from agentlab.security.rules import PermissionRule, PermissionRuleAction
from agentlab_server.execution import open_runtime
from tests.conftest import FakeProvider, FakeTurn


async def test_runtime_is_local_and_closed_on_exit(tmp_path):
    provider = FakeProvider([FakeTurn(content="done")])
    async with open_runtime(tmp_path, provider=provider) as runtime:
        assert runtime.cwd == tmp_path.resolve()
        rule = PermissionRule.parse(PermissionRuleAction.ALLOW, "Read", source="test")
        result = await runtime.run_prompt("Give a short reply", tool_allowlist=(rule,))
        assert result.final_text == "done"
        assert result.turn_id and result.run_ids
    assert runtime.closed


async def test_exception_does_not_leak_session(tmp_path):
    with pytest.raises(RuntimeError, match="caller stopped"):
        async with open_runtime(tmp_path, provider=FakeProvider([])) as runtime:
            raise RuntimeError("caller stopped")
    assert runtime.closed
