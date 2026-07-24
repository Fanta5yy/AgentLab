from __future__ import annotations

from pathlib import Path

from agentlab.skills import SkillCatalog
from agentlab.tui.commands import CommandSource


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_project_skill_overrides_user_and_renders_arguments(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(home / ".agentlab/skills/review/SKILL.md", "---\ndescription: user review\n---\nuser $ARGUMENTS")
    _write(tmp_path / ".agentlab/skills/review/SKILL.md", "---\ndescription: project review\nallowed-tools: [Read(src/**)]\n---\nreview $1 then $2")

    catalog = SkillCatalog.load(tmp_path, home=home)

    skill = catalog.skills["review"]
    assert skill.source == CommandSource.PROJECT_SKILL
    assert skill.render('"two words" test') == "review two words then test"
    assert skill.tool_allowlist[0].raw == "Read(src/**)"


def test_skill_diagnostics_cover_builtin_conflict_and_escaped_symlink(tmp_path: Path) -> None:
    _write(tmp_path / ".agentlab/skills/help/SKILL.md", "---\ndescription: conflict\n---\nbody")
    outside = tmp_path / "outside"
    _write(outside / "SKILL.md", "---\ndescription: escaped\n---\nbody")
    root = tmp_path / ".agentlab/skills/link"
    root.mkdir(parents=True)
    (root / "SKILL.md").symlink_to(outside / "SKILL.md")

    catalog = SkillCatalog.load(tmp_path, builtin_names={"help"}, home=tmp_path / "none")

    assert not catalog.skills
    assert any("conflicts" in item.message for item in catalog.diagnostics)
    assert any("escapes" in item.message for item in catalog.diagnostics)
