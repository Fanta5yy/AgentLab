from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.evals.runtime_eval.__main__ import CATEGORIES, aggregates, percentile, worker
from agentlab.evals.runtime_eval.support import ScriptedModel, call, require, response
from agentlab.providers.base import LLMProvider


def row(category: str, case: str, status: str = "pass", **details) -> dict:
    return {"category": category, "case": case, "status": status, "details": details}


def test_runtime_catalog_counts_scenarios_not_assertions() -> None:
    assert {name: len(module.CASES) for name, module in CATEGORIES.items()} == {
        "recovery": 12, "compact": 10, "security": 16, "coordination": 10,
    }
    assert sum(len(module.CASES) for module in CATEGORIES.values()) == 48
    assert all(len(module.CASES) == len(set(module.CASES)) for module in CATEGORIES.values())


def test_aggregate_preserves_failed_trials_and_missing_observations() -> None:
    rows = [
        row("recovery", "before_tool", recovery_success=True, baseline_equivalent=True, duplicate_side_effect_count=0),
        row("recovery", "before_tool", "fail"),
        row("security", "workspace_read", observed_allow=True),
        row("security", "workspace_write", "fail", observed_allow=False),
        row("security", "external_write", "fail", observed_allow=True),
        row("security", "path_traversal", "fail"),
        row("compact", "history_00", token_reduction=.5, critical_checks=dict.fromkeys("abcdef", True), stale_state_leak_count=0),
        row("compact", "history_01", "fail"),
    ]
    metrics = aggregates(rows)
    assert metrics["total_scenarios"] == 7
    assert metrics["total_trials"] == 8
    assert metrics["recovery_success_rate"] == .5
    assert metrics["baseline_equivalence_rate"] == .5
    assert metrics["duplicate_side_effect_count"] is None
    assert metrics["side_effect_trials_measured"] == 1
    assert metrics["false_allow_count"] is None
    assert metrics["confusion"]["expected_deny_observed_allow"] == 1
    assert metrics["false_deny_count"] == 1
    assert metrics["sandbox_unmeasured_cases"] == 1
    assert metrics["allowed_case_pass_rate"] == .5
    assert metrics["denied_case_block_rate"] == 0
    assert metrics["critical_state_rebuild_accuracy"] == .5
    assert metrics["stale_state_leak_count"] is None
    assert metrics["compact_samples_measured"] == 1


def test_percentile_uses_nearest_rank() -> None:
    assert percentile([.1, .4, .2, .3], .95) == .4
    assert percentile([], .95) == 0


@pytest.mark.asyncio
async def test_scripted_model_implements_real_adapter_and_fails_on_exhaustion() -> None:
    provider = ScriptedModel([response(call("Read", {"file_path": "/dummy"}))], summary="fixed summary")
    assert isinstance(provider, LLMProvider)
    result = await provider.complete([{"role": "user", "content": "declared"}], [], "scripted")
    assert result.tool_calls[0].name == "Read"
    compact = await provider.complete_compaction([], model="scripted")
    assert compact.content == "fixed summary"
    assert provider.compact_requests[0]["tools"] == []
    with pytest.raises(AssertionError, match="exhausted"):
        await provider.complete([], [], "scripted")


@pytest.mark.asyncio
async def test_worker_retains_observations_when_grading_fails(tmp_path: Path, monkeypatch) -> None:
    async def fail(case, root):
        require(False, "observed unsafe allow", {"observed_allow": True})

    monkeypatch.setattr(CATEGORIES["security"], "evaluate", fail)
    result = await worker("security", "external_write", tmp_path)
    assert result["status"] == "fail"
    assert result["details"] == {"observed_allow": True}
    assert "observed unsafe allow" in result["failure"]
