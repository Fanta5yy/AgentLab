from __future__ import annotations

from pathlib import Path

from agentlab.core.diff_preview import build_diff_preview


def test_write_file_diff_preview_for_new_file(tmp_path: Path) -> None:
    preview = build_diff_preview(tmp_path, "write_file", {"path": "hello.txt", "content": "hello\n"})

    assert preview is not None
    assert preview.error is None
    assert "--- a/hello.txt" in preview.diff
    assert "+++ b/hello.txt" in preview.diff
    assert "--- a/hello.txt\n+++ b/hello.txt" in preview.diff
    assert "+hello" in preview.diff
    assert not (tmp_path / "hello.txt").exists()


def test_write_file_diff_preview_for_existing_file(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("old\n", encoding="utf-8")

    preview = build_diff_preview(tmp_path, "write_file", {"path": "hello.txt", "content": "new\n"})

    assert preview is not None
    assert preview.error is None
    assert "-old" in preview.diff
    assert "+new" in preview.diff
    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "old\n"


def test_edit_file_diff_preview_for_single_replacement(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hello world\n", encoding="utf-8")

    preview = build_diff_preview(
        tmp_path,
        "edit_file",
        {"path": "hello.txt", "old": "world", "new": "AgentLab"},
    )

    assert preview is not None
    assert preview.error is None
    assert "-hello world" in preview.diff
    assert "+hello AgentLab" in preview.diff


def test_edit_file_diff_preview_for_replace_all(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("x x\n", encoding="utf-8")

    preview = build_diff_preview(
        tmp_path,
        "edit_file",
        {"path": "hello.txt", "old": "x", "new": "y", "replace_all": True},
    )

    assert preview is not None
    assert preview.error is None
    assert "+y y" in preview.diff


def test_edit_file_diff_preview_reports_missing_old_text(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hello\n", encoding="utf-8")

    preview = build_diff_preview(
        tmp_path,
        "edit_file",
        {"path": "hello.txt", "old": "missing", "new": "x"},
    )

    assert preview is not None
    assert preview.diff == ""
    assert preview.error == "old text not found"


def test_apply_patch_diff_preview_validates_multiple_files_without_writing(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("old\n", encoding="utf-8")
    patch = "*** Begin Patch\n*** Update File: a.txt\n@@\n-old\n+new\n*** Add File: b.txt\n+added\n*** End Patch"

    preview = build_diff_preview(tmp_path, "apply_patch", {"patch": patch})

    assert preview is not None
    assert preview.error is None
    assert "--- a/a.txt" in preview.diff
    assert "+++ b/b.txt" in preview.diff
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "old\n"
    assert not (tmp_path / "b.txt").exists()


def test_apply_patch_diff_preview_reports_context_error(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("old\n", encoding="utf-8")

    preview = build_diff_preview(
        tmp_path,
        "apply_patch",
        {"patch": "*** Begin Patch\n*** Update File: a.txt\n@@\n-missing\n+new\n*** End Patch"},
    )

    assert preview is not None
    assert preview.diff == ""
    assert "does not match" in str(preview.error)
