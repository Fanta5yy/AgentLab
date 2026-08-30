from __future__ import annotations

import pytest

from agentlab.core.goal import GoalController, GoalEvaluator, GoalStatus, GoalVerdict
from agentlab.session_runtime import SessionRuntime


def _session(tmp_path, session_id: str | None = None):
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    return SessionRuntime(workspace, session_id, storage_home=tmp_path / "home")


@pytest.mark.asyncio
async def test_goal_controller_records_all_verdicts() -> None:
    controller = GoalController()
    state = controller.set("tests pass")
    evaluator = GoalEvaluator(judge=lambda *_: "not_yet\nneed test evidence")

    verdict, state = await controller.evaluate(evaluator, [{"role": "assistant", "content": "edited code"}])

    assert verdict == GoalVerdict.NOT_YET
    assert state.status == GoalStatus.ACTIVE
    assert state.evaluated_turns == 1
    assert "need test" in state.last_reason


@pytest.mark.asyncio
async def test_goal_store_restores_terminal_event_and_injects_active_goal(tmp_path) -> None:
    session = _session(tmp_path)
    active = session.set_goal("ship the feature")

    assert "Active Goal" in session.context_injections()[-1]["content"]
    active.evaluated_turns = 1
    active.status = GoalStatus.ACHIEVED
    session.record_goal_evaluation(active, GoalVerdict.MET, "tests shown in transcript")
    session_id = session.session_id
    session.close()
    restored = _session(tmp_path, session_id)

    goal = restored.current_goal()
    assert goal is not None
    assert goal.status == GoalStatus.ACHIEVED
    assert not any(item["metadata"].get("source") == "active_goal" for item in restored.context_injections())


def test_goal_clear_is_durable(tmp_path) -> None:
    session = _session(tmp_path)
    session.set_goal("finish")
    cleared = session.clear_goal(reason="user stopped")

    assert cleared is not None
    assert cleared.status == GoalStatus.CLEARED
    session_id = session.session_id
    session.close()
    assert _session(tmp_path, session_id).current_goal().status == GoalStatus.CLEARED
