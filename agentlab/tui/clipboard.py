"""Clipboard helpers for the Textual TUI."""

from __future__ import annotations

import platform
import shutil
import subprocess


def copy_to_system_clipboard(text: str, *, timeout: float = 1.0) -> bool:
    """Copy text to the OS clipboard when a local clipboard command exists."""
    if not text:
        return False

    command = _clipboard_command()
    if command is None:
        return False

    try:
        subprocess.run(
            command,
            input=text,
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return True


def _clipboard_command() -> list[str] | None:
    system = platform.system().lower()
    if system == "darwin" and shutil.which("pbcopy"):
        return ["pbcopy"]
    if system == "windows" and shutil.which("clip"):
        return ["clip"]
    if shutil.which("wl-copy"):
        return ["wl-copy"]
    if shutil.which("xclip"):
        return ["xclip", "-selection", "clipboard"]
    if shutil.which("xsel"):
        return ["xsel", "--clipboard", "--input"]
    return None
