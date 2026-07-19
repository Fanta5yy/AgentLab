from __future__ import annotations

import subprocess

from agentlab.tui import clipboard


def test_clipboard_command_prefers_pbcopy_on_macos(monkeypatch) -> None:
    monkeypatch.setattr(clipboard.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(clipboard.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "pbcopy" else None)
    assert clipboard._clipboard_command() == ["pbcopy"]


def test_copy_to_system_clipboard_writes_text(monkeypatch) -> None:
    recorded: dict[str, object] = {}

    def fake_run(command, *, input, text, check, timeout, stdout, stderr):
        recorded.update(command=command, input=input, text=text, check=check, timeout=timeout, stdout=stdout, stderr=stderr)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(clipboard, "_clipboard_command", lambda: ["copy"])
    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    assert clipboard.copy_to_system_clipboard("hello")
    assert recorded["command"] == ["copy"]
    assert recorded["input"] == "hello"
