"""Capture and persist a credential-scrubbed login-shell environment."""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from agentlab.storage._atomic import atomic_write_bytes, atomic_write_json


_SECRET_NAME_RE = re.compile(
    r"(?:TOKEN|SECRET|PASSWORD|PASSWD|API[_-]?KEY|ACCESS[_-]?KEY|PRIVATE[_-]?KEY|CREDENTIAL|AUTH|COOKIE)",
    re.IGNORECASE,
)
_ALLOWED_NAMES = {
    "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "COLORTERM", "SHELL", "USER", "LOGNAME",
    "TMPDIR", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYTHONPATH", "NODE_PATH",
    "GOPATH", "GOROOT", "CARGO_HOME", "RUSTUP_HOME", "NVM_DIR", "VOLTA_HOME", "HOMEBREW_PREFIX",
    "HOMEBREW_CELLAR", "HOMEBREW_REPOSITORY", "SDKROOT", "DEVELOPER_DIR", "TZ", "NO_COLOR",
}
_IMMUTABLE_ZSH_OPTIONS = {"interactive", "login", "privileged", "shinstdin", "singlecommand"}
_SNAPSHOT_CACHE: dict[tuple[str, ...], "ShellEnvironmentSnapshot"] = {}


@dataclass(frozen=True, slots=True)
class ShellEnvironmentSnapshot:
    shell: str
    environment: dict[str, str]
    bootstrap: str

    @classmethod
    def capture(cls, *, trusted_bootstrap: bool = False) -> "ShellEnvironmentSnapshot":
        shell = os.environ.get("SHELL") or "/bin/zsh"
        cache_key = (
            *(os.environ.get(name, "") for name in ("SHELL", "PATH", "VIRTUAL_ENV", "CONDA_PREFIX")),
            str(trusted_bootstrap),
        )
        if cache_key in _SNAPSHOT_CACHE:
            return _SNAPSHOT_CACHE[cache_key]
        captured = _capture_login_environment(shell)
        snapshot = cls(
            shell=shell if Path(shell).exists() else "/bin/zsh",
            environment=_scrub_environment({**os.environ, **captured}),
            bootstrap=_capture_bootstrap(shell) if trusted_bootstrap else "",
        )
        _SNAPSHOT_CACHE[cache_key] = snapshot
        return snapshot

    @classmethod
    def minimal(cls) -> "ShellEnvironmentSnapshot":
        return cls(
            shell="/bin/zsh",
            environment={"PATH": "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "C.UTF-8", "TERM": "xterm-256color"},
            bootstrap="",
        )

    @classmethod
    def for_session(cls, session: object | None, *, trusted_bootstrap: bool = False) -> "ShellEnvironmentSnapshot":
        if session is None or not getattr(session, "session_dir", None):
            return cls.capture(trusted_bootstrap=trusted_bootstrap)
        root = Path(session.session_dir) / "shell-runtime"
        metadata_path = root / "environment.json"
        bootstrap_path = root / "bootstrap.zsh"
        try:
            raw = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("shell environment metadata must be an object")
            environment = _scrub_environment(dict(raw.get("environment") or {}))
            # Snapshots written before the trust marker are intentionally
            # bootstrapless.  This prevents a resumed session from executing
            # shell code that was persisted by an older AgentLab version.
            has_trusted_bootstrap = raw.get("trusted_bootstrap") is True
            if trusted_bootstrap and has_trusted_bootstrap:
                bootstrap = bootstrap_path.read_text(encoding="utf-8")
                return cls(str(raw.get("shell") or "/bin/zsh"), environment, bootstrap)
            if not trusted_bootstrap:
                snapshot = cls(str(raw.get("shell") or "/bin/zsh"), environment, "")
                if raw.get("trusted_bootstrap") is not False or bootstrap_path.exists() or raw.get("environment") != environment:
                    _persist_snapshot(session, root, snapshot, trusted_bootstrap=False)
                return snapshot
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass

        snapshot = cls.capture(trusted_bootstrap=trusted_bootstrap)
        _persist_snapshot(session, root, snapshot, trusted_bootstrap=trusted_bootstrap)
        return snapshot

    def runtime_env(self, runtime_dir: Path, *, proxy_url: str = "") -> dict[str, str]:
        home = runtime_dir / "home"
        temp = runtime_dir / "tmp"
        home.mkdir(parents=True, exist_ok=True)
        temp.mkdir(parents=True, exist_ok=True)
        env = {
            **self.environment,
            "HOME": str(home),
            "TMPDIR": str(temp),
            "PYTHONDONTWRITEBYTECODE": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_EDITOR": "true",
            "GIT_TERMINAL_PROMPT": "0",
            "PAGER": "cat",
            "GIT_PAGER": "cat",
            # Apple Git invokes xcrun.  Disable its per-user temp cache so
            # the shell sandbox never needs access to the shared Darwin temp
            # directory outside this command's runtime directory.
            "xcrun_nocache": "1",
            "AGENTLAB_SHELL_RUNTIME": str(runtime_dir),
        }
        if proxy_url:
            env.update(
                {
                    "HTTP_PROXY": proxy_url,
                    "HTTPS_PROXY": proxy_url,
                    "http_proxy": proxy_url,
                    "https_proxy": proxy_url,
                    "NO_PROXY": "",
                    "no_proxy": "",
                }
            )
        return env


def _scrub_environment(values: dict[object, object]) -> dict[str, str]:
    environment = {
        str(key): str(value)
        for key, value in values.items()
        if isinstance(key, str)
        and key in _ALLOWED_NAMES
        and not _SECRET_NAME_RE.search(key)
        and isinstance(value, str)
        and "\x00" not in value
    }
    environment.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin")
    environment.setdefault("LANG", "C.UTF-8")
    environment.setdefault("TERM", "xterm-256color")
    return environment


def _persist_snapshot(
    session: object,
    root: Path,
    snapshot: ShellEnvironmentSnapshot,
    *,
    trusted_bootstrap: bool,
) -> None:
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    bootstrap_ref = ""
    if trusted_bootstrap and snapshot.bootstrap:
        try:
            artifact = session.artifacts.put(snapshot.bootstrap.encode("utf-8"), display_name="shell-bootstrap.zsh")
            bootstrap_ref = f"artifacts/{artifact.sha256}"
        except (AttributeError, OSError):
            pass
    metadata_path = root / "environment.json"
    bootstrap_path = root / "bootstrap.zsh"
    atomic_write_json(
        metadata_path,
        {
            "shell": snapshot.shell,
            "environment": _scrub_environment(snapshot.environment),
            "bootstrap_ref": bootstrap_ref,
            "trusted_bootstrap": trusted_bootstrap,
        },
    )
    atomic_write_bytes(
        bootstrap_path,
        (snapshot.bootstrap if trusted_bootstrap else "").encode("utf-8"),
        mode=0o400,
    )
    try:
        metadata_path.chmod(0o600)
        bootstrap_path.chmod(0o400)
    except OSError:
        pass


def _capture_login_environment(shell: str) -> dict[str, str]:
    if not Path(shell).exists():
        return {}
    try:
        result = subprocess.run(
            [shell, "-lic", "/usr/bin/env -0"],
            check=False,
            capture_output=True,
            timeout=5,
            env={"HOME": str(Path.home()), "USER": os.environ.get("USER", ""), "LOGNAME": os.environ.get("LOGNAME", "")},
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    values: dict[str, str] = {}
    for entry in result.stdout.split(b"\0"):
        if b"=" not in entry:
            continue
        name, value = entry.split(b"=", 1)
        values[name.decode("utf-8", errors="ignore")] = value.decode("utf-8", errors="replace")
    return values


def _capture_bootstrap(shell: str) -> str:
    if not Path(shell).exists():
        return ""
    try:
        result = subprocess.run(
            [
                shell,
                "-lic",
                "alias -L 2>/dev/null; typeset -f 2>/dev/null; setopt 2>/dev/null | while IFS= read -r opt; do print -r -- \"setopt $opt\"; done",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
            env={"HOME": str(Path.home()), "USER": os.environ.get("USER", ""), "LOGNAME": os.environ.get("LOGNAME", "")},
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if result.returncode != 0:
        return ""
    retained: list[str] = []
    block: list[str] = []
    depth = 0
    for line in result.stdout.splitlines():
        if not block and re.match(r"^[A-Za-z_][A-Za-z0-9_:-]* \(\) \{$", line):
            block = [line]
            depth = 1
            continue
        if block:
            block.append(line)
            depth += line.count("{") - line.count("}")
            if depth <= 0:
                if not any(_SECRET_NAME_RE.search(item) for item in block):
                    retained.extend(block)
                block = []
            continue
        if _SECRET_NAME_RE.search(line):
            continue
        if line.startswith("setopt ") and line.split(maxsplit=1)[1].lower() in _IMMUTABLE_ZSH_OPTIONS:
            continue
        if line.startswith(("alias ", "setopt ")):
            retained.append(line)
    return ("\n".join(retained) + "\n")[:1_000_000]
