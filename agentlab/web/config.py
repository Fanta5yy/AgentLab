"""User-owned web research provider configuration."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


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


@dataclass(slots=True)
class WebConfig:
    search_providers: list[str] = field(default_factory=lambda: list(DEFAULT_SEARCH_PROVIDERS))
    diagnostics: list[str] = field(default_factory=list)


def load_web_config(cwd: Path, *, home: Path | None = None) -> WebConfig:
    """Load web policy with the same global/project/local precedence as shell config."""

    home = (home or Path.home()).resolve()
    paths = (home / ".agentlab" / "config.toml", cwd.resolve() / "agentlab.toml", cwd.resolve() / ".agentlab" / "local.toml")
    providers = list(DEFAULT_SEARCH_PROVIDERS)
    diagnostics: list[str] = []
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
                f"{path}: legacy [web] host policy is inactive; migrate public-read hosts to web.fetch.allowedDomains/deniedDomains and Shell hosts to sandbox.network in settings.json."
            )
    return WebConfig(search_providers=providers, diagnostics=diagnostics)


def _providers(value: object) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(item.strip().lower() for raw in value if isinstance(raw, str) and (item := raw.strip())))
