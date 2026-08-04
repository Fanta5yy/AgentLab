"""User-owned model preferences, credentials, and the built-in model catalog.

Secrets deliberately live outside ``settings.json`` and session transcripts.
The catalog is small today, but keeps model-specific reasoning options next to
the provider integration so the TUI never has to guess a provider protocol.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentlab.config import DEFAULT_MODEL
from agentlab.env import load_agentlab_env
from agentlab.storage._atomic import atomic_write_json, exclusive_lock


MODEL_SETTINGS_FILENAME = "model-settings.json"
CREDENTIALS_FILENAME = "credentials.json"
MODEL_SETTINGS_SCHEMA_VERSION = 1
CREDENTIALS_SCHEMA_VERSION = 1
DEEPSEEK_PROVIDER_ID = "deepseek"


@dataclass(frozen=True, slots=True)
class EffortOption:
    """One user-selectable reasoning setting for a concrete model."""

    id: str
    label: str
    detail: str
    request_effort: str | None
    thinking_enabled: bool
    effective_label: str


@dataclass(frozen=True, slots=True)
class ModelSpec:
    provider_id: str
    model_id: str
    label: str
    context_window_tokens: int
    max_output_tokens: int
    default_effort: str
    effort_options: tuple[EffortOption, ...]

    @property
    def key(self) -> str:
        return f"{self.provider_id}/{self.model_id}"

    def effort(self, value: str | None) -> EffortOption:
        requested = value or self.default_effort
        for option in self.effort_options:
            if option.id == requested:
                return option
        raise ValueError(f"Unsupported effort for {self.model_id}: {requested}")


@dataclass(frozen=True, slots=True)
class ModelSelection:
    provider_id: str
    model_id: str
    effort: str | None = None

    @property
    def key(self) -> str:
        return f"{self.provider_id}/{self.model_id}"


@dataclass(frozen=True, slots=True)
class CredentialResolution:
    api_key: str | None
    source: Literal["stored", "environment", "missing"]


_OFF = EffortOption("off", "Off", "Disable DeepSeek thinking", None, False, "off")
_FLASH_EFFORTS = (
    _OFF,
    EffortOption("low", "Low", "Provider uses low reasoning", "low", True, "low"),
    EffortOption("high", "High", "DeepSeek default", "high", True, "high"),
    EffortOption("xhigh", "XHigh", "DeepSeek maps XHigh to High on Flash", "xhigh", True, "high"),
    EffortOption("max", "Max", "Provider uses maximum reasoning", "max", True, "max"),
)
_PRO_EFFORTS = (
    _OFF,
    EffortOption("low", "Low", "DeepSeek currently maps Low to High on Pro", "low", True, "high"),
    EffortOption("high", "High", "Provider uses high reasoning", "high", True, "high"),
    EffortOption("xhigh", "XHigh", "DeepSeek currently maps XHigh to Max on Pro", "xhigh", True, "max"),
    EffortOption("max", "Max", "Provider uses maximum reasoning", "max", True, "max"),
)
_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(DEEPSEEK_PROVIDER_ID, "deepseek-v4-flash", "DeepSeek V4 Flash", 1_000_000, 384_000, "high", _FLASH_EFFORTS),
    ModelSpec(DEEPSEEK_PROVIDER_ID, "deepseek-v4-pro", "DeepSeek V4 Pro", 1_000_000, 384_000, "high", _PRO_EFFORTS),
)


def all_models() -> tuple[ModelSpec, ...]:
    return _MODELS


def resolve_model(model_id: str, provider_id: str = DEEPSEEK_PROVIDER_ID) -> ModelSpec:
    normalized_model = model_id.strip().lower()
    normalized_provider = provider_id.strip().lower()
    for spec in _MODELS:
        if spec.provider_id == normalized_provider and spec.model_id == normalized_model:
            return spec
    available = ", ".join(spec.model_id for spec in _MODELS if spec.provider_id == normalized_provider)
    raise ValueError(f"Unknown model: {model_id}. Available models: {available}")


def selection_for_model(model_id: str, *, effort: str | None = None) -> ModelSelection:
    spec = resolve_model(model_id)
    if effort is not None:
        spec.effort(effort)
    return ModelSelection(spec.provider_id, spec.model_id, effort)


def default_selection() -> ModelSelection:
    return selection_for_model(DEFAULT_MODEL)


def model_home(home: Path | None = None) -> Path:
    return (home or Path.home()) / ".agentlab"


def model_settings_path(home: Path | None = None) -> Path:
    return model_home(home) / MODEL_SETTINGS_FILENAME


def credentials_path(home: Path | None = None) -> Path:
    return model_home(home) / CREDENTIALS_FILENAME


def load_model_settings(home: Path | None = None) -> tuple[ModelSelection, dict[str, str]]:
    """Return the safe default when a local preference file is absent or invalid."""

    path = model_settings_path(home)
    data = _read_object(path)
    default = default_selection()
    raw_default = data.get("default")
    if isinstance(raw_default, dict):
        try:
            default = ModelSelection(
                str(raw_default.get("provider") or DEEPSEEK_PROVIDER_ID),
                str(raw_default.get("model") or ""),
                None,
            )
            resolve_model(default.model_id, default.provider_id)
        except ValueError:
            default = default_selection()
    efforts: dict[str, str] = {}
    raw_efforts = data.get("efforts")
    if isinstance(raw_efforts, dict):
        for key, value in raw_efforts.items():
            if not isinstance(key, str) or not isinstance(value, str):
                continue
            provider_id, separator, model_id = key.partition("/")
            if not separator:
                continue
            try:
                resolve_model(model_id, provider_id).effort(value)
            except ValueError:
                continue
            efforts[key] = value
    return default, efforts


def selection_from_preferences(*, model_override: str | None = None, home: Path | None = None) -> ModelSelection:
    default, efforts = load_model_settings(home)
    selection = selection_for_model(model_override) if model_override else default
    return ModelSelection(selection.provider_id, selection.model_id, efforts.get(selection.key))


def persist_default_selection(selection: ModelSelection, *, home: Path | None = None) -> None:
    spec = resolve_model(selection.model_id, selection.provider_id)
    spec.effort(selection.effort)
    path = model_settings_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        data["schema_version"] = MODEL_SETTINGS_SCHEMA_VERSION
        data["default"] = {"provider": spec.provider_id, "model": spec.model_id}
        _write_private_json(path, data)


def persist_effort(selection: ModelSelection, effort: str | None, *, home: Path | None = None) -> ModelSelection:
    spec = resolve_model(selection.model_id, selection.provider_id)
    if effort is not None:
        spec.effort(effort)
    path = model_settings_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        efforts = data.get("efforts")
        if not isinstance(efforts, dict):
            efforts = {}
        if effort is None:
            efforts.pop(spec.key, None)
        else:
            efforts[spec.key] = effort
        data["schema_version"] = MODEL_SETTINGS_SCHEMA_VERSION
        data["efforts"] = efforts
        _write_private_json(path, data)
    return ModelSelection(spec.provider_id, spec.model_id, effort)


def persist_api_key(provider_id: str, api_key: str, *, home: Path | None = None) -> None:
    if provider_id != DEEPSEEK_PROVIDER_ID:
        raise ValueError(f"Unknown provider: {provider_id}")
    key = api_key.strip()
    if not key:
        raise ValueError("API key cannot be empty")
    path = credentials_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        providers = data.get("providers")
        if not isinstance(providers, dict):
            providers = {}
        providers[provider_id] = {"api_key": key}
        data["schema_version"] = CREDENTIALS_SCHEMA_VERSION
        data["providers"] = providers
        _write_private_json(path, data)


def resolve_api_key(provider_id: str, *, cwd: Path | None = None, home: Path | None = None) -> CredentialResolution:
    """Resolve UI credentials before legacy environment configuration."""

    path = credentials_path(home)
    providers = _read_object(path).get("providers")
    if isinstance(providers, dict):
        entry = providers.get(provider_id)
        if isinstance(entry, dict) and isinstance(entry.get("api_key"), str) and entry["api_key"].strip():
            return CredentialResolution(entry["api_key"].strip(), "stored")
    load_agentlab_env(cwd)
    env_name = "DEEPSEEK_API_KEY" if provider_id == DEEPSEEK_PROVIDER_ID else ""
    value = os.getenv(env_name, "").strip() if env_name else ""
    return CredentialResolution(value or None, "environment" if value else "missing")


def create_provider(selection: ModelSelection, *, cwd: Path | None = None, home: Path | None = None):
    """Construct the selected built-in provider with an explicitly resolved key."""

    spec = resolve_model(selection.model_id, selection.provider_id)
    credential = resolve_api_key(spec.provider_id, cwd=cwd, home=home)
    if not credential.api_key:
        raise RuntimeError(f"No API key configured for {spec.provider_id}. Use /model to configure it.")
    if spec.provider_id == DEEPSEEK_PROVIDER_ID:
        from agentlab.providers.deepseek import DeepSeekProvider

        return DeepSeekProvider(api_key=credential.api_key)
    raise RuntimeError(f"No provider implementation for {spec.provider_id}")


def _read_object(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return dict(value) if isinstance(value, dict) else {}


def _write_private_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    atomic_write_json(path, value)


def credential_status(provider_id: str, *, cwd: Path | None = None, home: Path | None = None) -> str:
    """Return a display-safe credential source label."""

    return resolve_api_key(provider_id, cwd=cwd, home=home).source
