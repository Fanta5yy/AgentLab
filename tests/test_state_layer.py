from __future__ import annotations

from agentlab.storage import StoragePaths, TaskStore


def _store(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return TaskStore(StoragePaths(workspace, home=tmp_path / "home"), "tasks")


def test_task_metadata_merge_delete_and_dependency_cleanup(tmp_path) -> None:
    store = _store(tmp_path)
    first = store.create(subject="first", metadata={"keep": 1, "remove": 2})
    second = store.create(subject="second")
    store.update(first.id, metadata={"remove": None, "added": "yes"})
    store.update(second.id, add_blocked_by=[first.id])

    assert store.get(first.id).metadata == {"keep": 1, "added": "yes"}
    store.delete(first.id)
    assert store.get(second.id).blocked_by == []


def test_task_claim_reports_dependencies_and_owner_competition(tmp_path) -> None:
    store = _store(tmp_path)
    prerequisite = store.create(subject="one")
    dependent = store.create(subject="two")
    store.update(dependent.id, add_blocked_by=[prerequisite.id])

    blocked = store.claim(dependent.id, "agent-a")
    assert not blocked.success and blocked.reason == "blocked"
    assert store.claim(prerequisite.id, "agent-a").success
    claimed = store.claim(prerequisite.id, "agent-b")
    assert not claimed.success and claimed.reason == "already_claimed"


def test_team_state_is_single_and_durable(tmp_path) -> None:
    from agentlab.session_runtime import SessionRuntime

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = SessionRuntime(workspace, storage_home=tmp_path / "home")
    team = session.enable_team("leader")
    session.update_team_members(team, ["worker"])
    assert session.current_team().member_ids == ["leader", "worker"]
    try:
        session.enable_team("another")
    except ValueError as exc:
        assert "only one" in str(exc)
    else:
        raise AssertionError("nested or duplicate teams must be rejected")
    session.close()
