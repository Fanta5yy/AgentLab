from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from agentlab.cli import app
from agentlab.legacy_cleanup import apply_legacy_cleanup, plan_legacy_cleanup


def _legacy_workspace(workspace: Path) -> Path:
    root = workspace / ".agentlab"
    for name in ("sessions", "checkpoints", "apply_transactions", "skills", "evals"):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "sessions" / "old.jsonl").write_text("legacy", encoding="utf-8")
    (root / "checkpoints" / "old.json").write_text("legacy", encoding="utf-8")
    (root / "apply_transactions" / "old.json").write_text("legacy", encoding="utf-8")
    (root / ".DS_Store").write_text("noise", encoding="utf-8")
    (root / "settings.json").write_text("{}", encoding="utf-8")
    (root / "skills" / "project.md").write_text("skill", encoding="utf-8")
    (root / "evals" / "run.json").write_text("eval", encoding="utf-8")
    return root


def test_cleanup_legacy_is_dry_run_by_default(tmp_path: Path) -> None:
    root = _legacy_workspace(tmp_path)

    result = CliRunner().invoke(app, ["cleanup-legacy", "--cwd", str(tmp_path)])

    assert result.exit_code == 0
    assert "Dry run only" in result.output
    assert (root / "sessions").exists()
    assert (root / "settings.json").exists()


def test_cleanup_legacy_deletes_only_explicit_state_targets(tmp_path: Path) -> None:
    root = _legacy_workspace(tmp_path)

    result = CliRunner().invoke(app, ["cleanup-legacy", "--cwd", str(tmp_path), "--delete", "--yes"])

    assert result.exit_code == 0
    for name in ("sessions", "checkpoints", "apply_transactions", ".DS_Store"):
        assert not (root / name).exists()
    for name in ("settings.json", "skills", "evals"):
        assert (root / name).exists()


def test_cleanup_legacy_yes_requires_delete(tmp_path: Path) -> None:
    _legacy_workspace(tmp_path)

    result = CliRunner().invoke(app, ["cleanup-legacy", "--cwd", str(tmp_path), "--yes"])

    assert result.exit_code == 2
    assert "--yes requires --delete" in result.output


def test_cleanup_legacy_refuses_symlink_targets(tmp_path: Path) -> None:
    root = tmp_path / ".agentlab"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "sessions").symlink_to(outside, target_is_directory=True)

    result = CliRunner().invoke(app, ["cleanup-legacy", "--cwd", str(tmp_path), "--delete", "--yes"])

    assert result.exit_code == 2
    assert "Refusing cleanup symlink" in result.output
    assert outside.exists()


def test_cleanup_legacy_rejects_agentlab_symlink_outside_workspace(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (tmp_path / ".agentlab").symlink_to(outside, target_is_directory=True)

    plan = plan_legacy_cleanup(tmp_path)

    assert plan.errors
    assert outside.exists()


def test_cleanup_legacy_rejects_target_symlink_outside_workspace(tmp_path: Path) -> None:
    root = tmp_path / ".agentlab"
    root.mkdir()
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (root / "sessions").symlink_to(outside, target_is_directory=True)

    plan = plan_legacy_cleanup(tmp_path)

    assert plan.errors
    assert outside.exists()


def test_cleanup_legacy_migrates_mcp_config_when_target_is_absent(tmp_path: Path) -> None:
    root = _legacy_workspace(tmp_path)
    source = root / "mcp.json"
    source.write_text('{"mcpServers":{"playwright":{"command":"npx"}}}', encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["cleanup-legacy", "--cwd", str(tmp_path), "--migrate-mcp", "--delete", "--yes"],
    )

    assert result.exit_code == 0
    assert not source.exists()
    assert (tmp_path / ".mcp.json").read_text(encoding="utf-8") == '{"mcpServers":{"playwright":{"command":"npx"}}}'


def test_cleanup_legacy_rejects_conflicting_or_invalid_mcp_migration(tmp_path: Path) -> None:
    root = _legacy_workspace(tmp_path)
    (root / "mcp.json").write_text('{"mcpServers":{"playwright":{"command":"npx"}}}', encoding="utf-8")
    (tmp_path / ".mcp.json").write_text('{"mcpServers":{"playwright":{"command":"uvx"}}}', encoding="utf-8")

    conflict = plan_legacy_cleanup(tmp_path, migrate_mcp=True)
    assert conflict.errors
    assert not conflict.can_apply

    (tmp_path / ".mcp.json").unlink()
    (root / "mcp.json").write_text("not json", encoding="utf-8")
    invalid = plan_legacy_cleanup(tmp_path, migrate_mcp=True)
    assert invalid.errors
    assert (root / "mcp.json").exists()


def test_cleanup_legacy_removes_equivalent_mcp_source(tmp_path: Path) -> None:
    root = _legacy_workspace(tmp_path)
    source = root / "mcp.json"
    source.write_text('{"mcpServers":{}}', encoding="utf-8")
    (tmp_path / ".mcp.json").write_text('{ "mcpServers" : {} }', encoding="utf-8")

    plan = plan_legacy_cleanup(tmp_path, migrate_mcp=True)
    assert plan.can_apply
    apply_legacy_cleanup(plan)

    assert not source.exists()
    assert (tmp_path / ".mcp.json").exists()
