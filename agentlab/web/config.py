"""User-owned web research configuration and domain policy."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


GLOBAL_CONFIG_PATH = Path.home() / ".agentlab" / "config.toml"
DEFAULT_SEARCH_PROVIDERS = ["tavily", "firecrawl", "exa", "brave", "serpapi"]


def normalize_host(value: str) -> str:
    """Return one exact, lower-cased hostname suitable for a permission rule."""

    text = str(value or "").strip()
    if not text:
        return ""
    if "://" in text:
        text = urlsplit(text).hostname or ""
    text = text.strip("[]").rstrip(".").lower()
    try:
        return text.encode("idna").decode("ascii")
    except UnicodeError:
        return ""


def _hosts(value: object) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(host for item in value if (host := normalize_host(str(item)))))


@dataclass(slots=True)
class WebDomainPolicy:
    allow_hosts: list[str] = field(default_factory=list)
    ask_hosts: list[str] = field(default_factory=list)
    deny_hosts: list[str] = field(default_factory=list)
    config_path: Path = GLOBAL_CONFIG_PATH

    def decision(self, host: str) -> str:
        normalized = normalize_host(host)
        if normalized in self.deny_hosts:
            return "deny"
        if normalized in self.ask_hosts:
            return "ask"
        if normalized in self.allow_hosts:
            return "allow"
        return "ask"

    def allow_host(self, host: str) -> bool:
        normalized = normalize_host(host)
        if not normalized or normalized in self.deny_hosts:
            return False
        if normalized not in self.allow_hosts:
            self.allow_hosts.append(normalized)
            self.allow_hosts.sort()
        if normalized in self.ask_hosts:
            self.ask_hosts.remove(normalized)
        self.persist()
        return True

    def persist(self) -> None:
        """Update only the [web] host lists in the user configuration file."""

        path = self.config_path
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        data = tomllib.loads(existing) if existing.strip() else {}
        web = data.get("web") if isinstance(data.get("web"), dict) else {}
        web = dict(web)
        web["allow_hosts"] = list(self.allow_hosts)
        if self.ask_hosts:
            web["ask_hosts"] = list(self.ask_hosts)
        else:
            web.pop("ask_hosts", None)
        if self.deny_hosts:
            web["deny_hosts"] = list(self.deny_hosts)
        else:
            web.pop("deny_hosts", None)
        data["web"] = web
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_toml_dump(data), encoding="utf-8")


@dataclass(slots=True)
class WebConfig:
    search_providers: list[str] = field(default_factory=lambda: list(DEFAULT_SEARCH_PROVIDERS))
    domain_policy: WebDomainPolicy = field(default_factory=WebDomainPolicy)
    diagnostics: list[str] = field(default_factory=list)


def load_web_config(cwd: Path, *, home: Path | None = None) -> WebConfig:
    """Load web policy with the same global/project/local precedence as shell config."""

    home = (home or Path.home()).resolve()
    paths = (home / ".agentlab" / "config.toml", cwd.resolve() / "agentlab.toml", cwd.resolve() / ".agentlab" / "local.toml")
    providers = list(DEFAULT_SEARCH_PROVIDERS)
    diagnostics: list[str] = []
    allow: list[str] = []
    ask: list[str] = []
    deny: list[str] = []
    for path in paths:
        if not path.exists() or not path.is_file():
            continue
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        web = raw.get("web")
        if not isinstance(web, dict):
            continue
        search = web.get("search")
        if isinstance(search, dict):
            configured_providers = _providers(search.get("providers"))
            legacy_provider = str(search.get("provider") or "").strip().lower()
            if configured_providers:
                providers = configured_providers
            elif legacy_provider:
                providers = [legacy_provider]
                diagnostics.append(f"{path}: [web.search].provider is deprecated; use providers = [\"{legacy_provider}\"] instead.")
        if any(web.get(name) for name in ("allow_hosts", "ask_hosts", "deny_hosts")):
            diagnostics.append(
                f"{path}: legacy [web] host policy is inactive; migrate hosts to sandbox.network.allowedDomains/deniedDomains in settings.json."
            )
    policy = WebDomainPolicy(
        allow_hosts=list(dict.fromkeys(allow)),
        ask_hosts=list(dict.fromkeys(ask)),
        deny_hosts=list(dict.fromkeys(deny)),
        config_path=home / ".agentlab" / "config.toml",
    )
    return WebConfig(search_providers=providers, domain_policy=policy, diagnostics=diagnostics)


def _providers(value: object) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(item.strip().lower() for raw in value if isinstance(raw, str) and (item := raw.strip())))


def _toml_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _toml_dump(data: dict) -> str:
    """Small TOML emitter for the config shapes AgentLab owns."""

    lines: list[str] = []
    root = {key: value for key, value in data.items() if not isinstance(value, dict)}
    for key, value in root.items():
        lines.append(f"{key} = {_toml_value(value)}")
    for section, value in data.items():
        if not isinstance(value, dict):
            continue
        if lines:
            lines.append("")
        lines.append(f"[{section}]")
        nested: dict[str, object] = {}
        for key, item in value.items():
            if isinstance(item, dict):
                nested[key] = item
            else:
                lines.append(f"{key} = {_toml_value(item)}")
        for key, item in nested.items():
            lines.append("")
            lines.append(f"[{section}.{key}]")
            for child_key, child_value in dict(item).items():
                lines.append(f"{child_key} = {_toml_value(child_value)}")
    return "\n".join(lines).rstrip() + "\n"


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    return _toml_string(str(value))
