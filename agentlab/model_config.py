"""User-owned model connections, preferences, credentials, and catalogs.

The configuration deliberately separates non-secret connection metadata from
credentials.  A Custom model is identified by its connection as well as its
model ID; two Responses-compatible relays may expose the same model name
without sharing credentials, model discovery results, or native continuation
state.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from uuid import uuid4

from agentlab.config import DEFAULT_MODEL, DEFAULT_PROVIDER
from agentlab.env import load_agentlab_env
from agentlab.storage._atomic import atomic_write_json, exclusive_lock


MODEL_SETTINGS_FILENAME = "model-settings.json"
CREDENTIALS_FILENAME = "credentials.json"
MODEL_CATALOG_FILENAME = "model-catalog.json"
MODEL_SETTINGS_SCHEMA_VERSION = 2
CREDENTIALS_SCHEMA_VERSION = 2
MODEL_CATALOG_SCHEMA_VERSION = 2
DEEPSEEK_PROVIDER_ID = "deepseek"
OPENAI_PROVIDER_ID = "openai"
CUSTOM_PROVIDER_ID = "custom"
LEGACY_CUSTOM_PROFILE_ID = "legacy-default"
MAX_RECENT_MODELS = 8
MAX_FAVORITE_MODELS = 20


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
class CustomProfile:
    """One user-managed Responses-compatible endpoint, without its secret."""

    id: str
    label: str
    base_url: str
    protocol: Literal["responses"] = "responses"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    provider_id: str
    model_id: str
    label: str
    context_window_tokens: int
    max_output_tokens: int
    default_effort: str
    effort_options: tuple[EffortOption, ...]
    supports_responses: bool = False
    supports_tools: bool = True
    custom_profile_id: str | None = None
    custom_profile_label: str = ""

    @property
    def key(self) -> str:
        if self.provider_id == CUSTOM_PROVIDER_ID and self.custom_profile_id:
            return f"{CUSTOM_PROVIDER_ID}:{self.custom_profile_id}/{self.model_id}"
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
    custom_profile_id: str | None = None

    @property
    def key(self) -> str:
        if self.provider_id == CUSTOM_PROVIDER_ID and self.custom_profile_id:
            return f"{CUSTOM_PROVIDER_ID}:{self.custom_profile_id}/{self.model_id}"
        return f"{self.provider_id}/{self.model_id}"

    @property
    def native_connection_id(self) -> str:
        return self.custom_profile_id or ""


@dataclass(frozen=True, slots=True)
class CredentialResolution:
    api_key: str | None
    source: Literal["stored", "environment", "missing"]


_AUTO = EffortOption("auto", "Auto", "Use the model default", None, False, "auto")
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
    ModelSpec(DEEPSEEK_PROVIDER_ID, "deepseek-flash", "DeepSeek V4.1 Flash", 1_000_000, 384_000, "high", _FLASH_EFFORTS),
    ModelSpec(DEEPSEEK_PROVIDER_ID, "deepseek-v4-flash", "DeepSeek V4 Flash", 1_000_000, 384_000, "high", _FLASH_EFFORTS),
    ModelSpec(DEEPSEEK_PROVIDER_ID, "deepseek-v4-pro", "DeepSeek V4 Pro", 1_000_000, 384_000, "high", _PRO_EFFORTS),
)
_OPENAI_EFFORTS = (
    _AUTO,
    EffortOption("off", "Off", "Use no reasoning tokens", "none", False, "none"),
    EffortOption("minimal", "Minimal", "Use minimal reasoning", "minimal", True, "minimal"),
    EffortOption("low", "Low", "Use low reasoning", "low", True, "low"),
    EffortOption("medium", "Medium", "Balance speed and depth", "medium", True, "medium"),
    EffortOption("high", "High", "Use high reasoning", "high", True, "high"),
    EffortOption("xhigh", "XHigh", "Use extra-high reasoning", "xhigh", True, "xhigh"),
    EffortOption("max", "Max", "Use maximum reasoning", "max", True, "max"),
)
_OPENAI_PROFILES: dict[str, ModelSpec] = {
    "gpt-5.6-sol": ModelSpec(OPENAI_PROVIDER_ID, "gpt-5.6-sol", "GPT-5.6 Sol", 1_050_000, 128_000, "auto", _OPENAI_EFFORTS, True, True),
    "gpt-5.6-terra": ModelSpec(OPENAI_PROVIDER_ID, "gpt-5.6-terra", "GPT-5.6 Terra", 1_050_000, 128_000, "auto", _OPENAI_EFFORTS, True, True),
    "gpt-5.6-luna": ModelSpec(OPENAI_PROVIDER_ID, "gpt-5.6-luna", "GPT-5.6 Luna", 1_050_000, 128_000, "auto", _OPENAI_EFFORTS, True, True),
}
_NON_CODING_MODEL_MARKERS = (
    "audio", "embedding", "image", "moderation", "realtime", "sora", "tts", "whisper",
)


def model_home(home: Path | None = None) -> Path:
    return (home or Path.home()) / ".agentlab"


def model_settings_path(home: Path | None = None) -> Path:
    return model_home(home) / MODEL_SETTINGS_FILENAME


def model_catalog_path(home: Path | None = None) -> Path:
    return model_home(home) / MODEL_CATALOG_FILENAME


def credentials_path(home: Path | None = None) -> Path:
    return model_home(home) / CREDENTIALS_FILENAME


def list_custom_profiles(*, home: Path | None = None) -> tuple[CustomProfile, ...]:
    _migrate_legacy_custom(home)
    raw_profiles = _read_object(model_settings_path(home)).get("custom_profiles")
    if not isinstance(raw_profiles, dict):
        return ()
    profiles: list[CustomProfile] = []
    for profile_id, raw in raw_profiles.items():
        if not isinstance(profile_id, str) or not isinstance(raw, dict):
            continue
        label = str(raw.get("label") or "").strip()
        base_url = str(raw.get("base_url") or "").strip()
        if profile_id and label:
            profiles.append(CustomProfile(profile_id, label, base_url))
    return tuple(sorted(profiles, key=lambda profile: profile.label.casefold()))


def get_custom_profile(profile_id: str, *, home: Path | None = None) -> CustomProfile:
    normalized = profile_id.strip()
    for profile in list_custom_profiles(home=home):
        if profile.id == normalized:
            return profile
    raise ValueError(f"Unknown custom connection: {profile_id}")


def create_custom_profile(label: str, base_url: str, api_key: str, *, home: Path | None = None) -> CustomProfile:
    normalized_label = _validate_profile_label(label, home=home)
    normalized_url = _validate_base_url(base_url)
    normalized_key = api_key.strip()
    if not normalized_key:
        raise ValueError("API key cannot be empty")
    profile = CustomProfile(f"custom-{uuid4().hex[:12]}", normalized_label, normalized_url)
    path = model_settings_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        profiles = data.get("custom_profiles")
        if not isinstance(profiles, dict):
            profiles = {}
        profiles[profile.id] = {"label": profile.label, "base_url": profile.base_url, "protocol": profile.protocol}
        data["schema_version"] = MODEL_SETTINGS_SCHEMA_VERSION
        data["custom_profiles"] = profiles
        _write_private_json(path, data)
    persist_api_key(CUSTOM_PROVIDER_ID, normalized_key, custom_profile_id=profile.id, home=home)
    return profile


def update_custom_profile(
    profile_id: str,
    *,
    label: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    home: Path | None = None,
) -> CustomProfile:
    profile = get_custom_profile(profile_id, home=home)
    new_label = _validate_profile_label(label, home=home, excluding=profile.id) if label is not None else profile.label
    new_url = _validate_base_url(base_url) if base_url is not None else profile.base_url
    path = model_settings_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        profiles = data.get("custom_profiles")
        if not isinstance(profiles, dict) or profile.id not in profiles:
            raise ValueError(f"Unknown custom connection: {profile_id}")
        profiles[profile.id] = {"label": new_label, "base_url": new_url, "protocol": "responses"}
        data["schema_version"] = MODEL_SETTINGS_SCHEMA_VERSION
        data["custom_profiles"] = profiles
        _write_private_json(path, data)
    if api_key is not None:
        persist_api_key(CUSTOM_PROVIDER_ID, api_key, custom_profile_id=profile.id, home=home)
    return CustomProfile(profile.id, new_label, new_url)


def delete_custom_profile(profile_id: str, *, home: Path | None = None) -> None:
    """Delete one connection and every local cache or shortcut that names it."""

    profile = get_custom_profile(profile_id, home=home)
    settings_path = model_settings_path(home)
    with exclusive_lock(settings_path.with_suffix(".lock")):
        data = _read_object(settings_path)
        profiles = data.get("custom_profiles")
        if isinstance(profiles, dict):
            profiles.pop(profile.id, None)
        data["schema_version"] = MODEL_SETTINGS_SCHEMA_VERSION
        data["custom_profiles"] = profiles if isinstance(profiles, dict) else {}
        for field in ("favorites", "recent"):
            raw = data.get(field)
            if isinstance(raw, list):
                data[field] = [entry for entry in raw if not _raw_selection_matches_profile(entry, profile.id)]
        _write_private_json(settings_path, data)
    credential_path = credentials_path(home)
    with exclusive_lock(credential_path.with_suffix(".lock")):
        data = _read_object(credential_path)
        profiles = data.get("custom_profiles")
        if isinstance(profiles, dict):
            profiles.pop(profile.id, None)
        data["schema_version"] = CREDENTIALS_SCHEMA_VERSION
        data["custom_profiles"] = profiles if isinstance(profiles, dict) else {}
        _write_private_json(credential_path, data)
    catalog_path = model_catalog_path(home)
    with exclusive_lock(catalog_path.with_suffix(".lock")):
        data = _read_object(catalog_path)
        profiles = data.get("custom_profiles")
        if isinstance(profiles, dict):
            profiles.pop(profile.id, None)
        data["schema_version"] = MODEL_CATALOG_SCHEMA_VERSION
        data["custom_profiles"] = profiles if isinstance(profiles, dict) else {}
        _write_private_json(catalog_path, data)


def all_models(
    *,
    provider_id: str | None = None,
    custom_profile_id: str | None = None,
    home: Path | None = None,
) -> tuple[ModelSpec, ...]:
    """Return built-in and cached models, with Custom catalogs kept separate."""

    models = list(_MODELS)
    if provider_id in {None, OPENAI_PROVIDER_ID}:
        known = {item.model_id for item in models}
        cached = load_model_catalog(home).get(OPENAI_PROVIDER_ID, ())
        source = cached or tuple(_OPENAI_PROFILES.values())
        for item in source:
            if item.model_id not in known:
                models.append(item)
                known.add(item.model_id)
    if provider_id in {None, CUSTOM_PROVIDER_ID}:
        profiles = list_custom_profiles(home=home)
        if custom_profile_id is not None:
            profiles = [get_custom_profile(custom_profile_id, home=home)]
        for profile in profiles:
            for item in load_custom_model_catalog(profile.id, home=home):
                models.append(replace(item, custom_profile_id=profile.id, custom_profile_label=profile.label))
    if provider_id:
        models = [item for item in models if item.provider_id == provider_id]
    return tuple(models)


def resolve_model(
    model_id: str,
    provider_id: str = DEFAULT_PROVIDER,
    *,
    custom_profile_id: str | None = None,
    home: Path | None = None,
) -> ModelSpec:
    normalized_model = model_id.strip().lower()
    normalized_provider = provider_id.strip().lower()
    selected_profile = custom_profile_id
    if normalized_provider == CUSTOM_PROVIDER_ID:
        selected_profile = _resolve_custom_profile_id(selected_profile, home=home)
    for spec in all_models(provider_id=normalized_provider, custom_profile_id=selected_profile, home=home):
        if spec.model_id.casefold() == normalized_model:
            return spec
    if normalized_provider == OPENAI_PROVIDER_ID and normalized_model in _OPENAI_PROFILES:
        return _OPENAI_PROFILES[normalized_model]
    if normalized_provider == CUSTOM_PROVIDER_ID and normalized_model:
        profile = get_custom_profile(selected_profile or "", home=home)
        return model_catalog_entry(CUSTOM_PROVIDER_ID, model_id.strip(), custom_profile_id=profile.id, custom_profile_label=profile.label, source="manual")
    available = ", ".join(spec.model_id for spec in _MODELS if spec.provider_id == normalized_provider)
    raise ValueError(f"Unknown model: {model_id}. Available models: {available}")


def selection_for_model(
    model_id: str,
    *,
    effort: str | None = None,
    provider_id: str | None = None,
    custom_profile_id: str | None = None,
    home: Path | None = None,
) -> ModelSelection:
    normalized = model_id.strip()
    selected_provider = provider_id
    selected_profile = custom_profile_id
    if selected_provider is None and normalized.startswith(f"{CUSTOM_PROVIDER_ID}:"):
        prefix, separator, remainder = normalized.partition("/")
        if not separator:
            raise ValueError("Custom model syntax is custom:<connection-id>/<model-id>")
        selected_provider = CUSTOM_PROVIDER_ID
        selected_profile = prefix.partition(":")[2]
        normalized = remainder
    elif "/" in normalized and selected_provider is None:
        selected_provider, normalized = normalized.split("/", 1)
    if selected_provider is None:
        matches = [spec for spec in all_models(home=home) if spec.model_id.casefold() == normalized.casefold()]
        if len(matches) != 1:
            spec = resolve_model(normalized, DEFAULT_PROVIDER, home=home)
        else:
            spec = matches[0]
    else:
        spec = resolve_model(normalized, selected_provider, custom_profile_id=selected_profile, home=home)
    if effort is not None:
        spec.effort(effort)
    return ModelSelection(spec.provider_id, spec.model_id, effort, spec.custom_profile_id)


def selection_to_reference(selection: ModelSelection) -> str:
    """Encode a selection for transient TUI list values without path ambiguity."""

    return json.dumps(_selection_data(selection), ensure_ascii=True, separators=(",", ":"))


def selection_from_reference(value: str, *, home: Path | None = None) -> ModelSelection:
    try:
        raw = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid model selection") from exc
    selection = _selection_from_data(raw)
    if selection is None:
        raise ValueError("Invalid model selection")
    resolved = selection_for_model(
        selection.model_id,
        provider_id=selection.provider_id,
        custom_profile_id=selection.custom_profile_id,
        effort=selection.effort,
        home=home,
    )
    _, efforts = load_model_settings(home)
    return ModelSelection(resolved.provider_id, resolved.model_id, efforts.get(resolved.key, resolved.effort), resolved.custom_profile_id)


def default_selection() -> ModelSelection:
    return selection_for_model(DEFAULT_MODEL, provider_id=DEFAULT_PROVIDER)


def load_model_settings(home: Path | None = None) -> tuple[ModelSelection, dict[str, str]]:
    """Load the persisted default and effort overrides without losing a deleted selection."""

    _migrate_legacy_custom(home)
    data = _read_object(model_settings_path(home))
    default = default_selection()
    candidate = _selection_from_data(data.get("default"))
    if candidate is not None:
        if candidate.provider_id == CUSTOM_PROVIDER_ID and candidate.custom_profile_id and not _profile_exists(candidate.custom_profile_id, home=home):
            default = candidate
        else:
            try:
                default = selection_for_model(
                    candidate.model_id,
                    provider_id=candidate.provider_id,
                    custom_profile_id=candidate.custom_profile_id,
                    home=home,
                )
            except ValueError:
                pass
    efforts: dict[str, str] = {}
    raw_efforts = data.get("efforts")
    if isinstance(raw_efforts, dict):
        for key, value in raw_efforts.items():
            if not isinstance(key, str) or not isinstance(value, str):
                continue
            selection = _selection_from_key(key)
            if selection is None:
                continue
            try:
                resolve_model(selection.model_id, selection.provider_id, custom_profile_id=selection.custom_profile_id, home=home).effort(value)
            except ValueError:
                continue
            efforts[key] = value
    return default, efforts


def selection_from_preferences(*, model_override: str | None = None, home: Path | None = None) -> ModelSelection:
    default, efforts = load_model_settings(home)
    selection = selection_for_model(model_override, home=home) if model_override else default
    return ModelSelection(selection.provider_id, selection.model_id, efforts.get(selection.key), selection.custom_profile_id)


def persist_default_selection(selection: ModelSelection, *, home: Path | None = None) -> None:
    spec = resolve_model(selection.model_id, selection.provider_id, custom_profile_id=selection.custom_profile_id, home=home)
    spec.effort(selection.effort)
    path = model_settings_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        data["schema_version"] = MODEL_SETTINGS_SCHEMA_VERSION
        data["default"] = _selection_data(selection)
        _write_private_json(path, data)


def persist_effort(selection: ModelSelection, effort: str | None, *, home: Path | None = None) -> ModelSelection:
    spec = resolve_model(selection.model_id, selection.provider_id, custom_profile_id=selection.custom_profile_id, home=home)
    if effort is not None:
        spec.effort(effort)
    path = model_settings_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        efforts = data.get("efforts")
        if not isinstance(efforts, dict):
            efforts = {}
        if effort is None:
            efforts.pop(selection.key, None)
        else:
            efforts[selection.key] = effort
        data["schema_version"] = MODEL_SETTINGS_SCHEMA_VERSION
        data["efforts"] = efforts
        _write_private_json(path, data)
    return ModelSelection(spec.provider_id, spec.model_id, effort, spec.custom_profile_id)


def load_model_picker_state(*, home: Path | None = None) -> tuple[tuple[ModelSelection, ...], tuple[ModelSelection, ...]]:
    """Return valid favorites and MRU entries; deleted connections are omitted."""

    _migrate_legacy_custom(home)
    data = _read_object(model_settings_path(home))
    return (
        _load_selection_list(data.get("favorites"), home=home),
        _load_selection_list(data.get("recent"), home=home),
    )


def toggle_favorite_selection(selection: ModelSelection, *, home: Path | None = None) -> bool:
    _require_selection(selection, home=home)
    path = model_settings_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        favorites = _load_selection_list(data.get("favorites"), home=home)
        existing = next((item for item in favorites if item.key == selection.key), None)
        if existing is not None:
            favorites = tuple(item for item in favorites if item.key != selection.key)
            added = False
        else:
            favorites = (selection, *favorites)[:MAX_FAVORITE_MODELS]
            added = True
        data["schema_version"] = MODEL_SETTINGS_SCHEMA_VERSION
        data["favorites"] = [_selection_data(item) for item in favorites]
        _write_private_json(path, data)
    return added


def persist_recent_selection(selection: ModelSelection, *, home: Path | None = None) -> None:
    _require_selection(selection, home=home)
    path = model_settings_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        recent = _load_selection_list(data.get("recent"), home=home)
        recent = (selection, *(item for item in recent if item.key != selection.key))[:MAX_RECENT_MODELS]
        data["schema_version"] = MODEL_SETTINGS_SCHEMA_VERSION
        data["recent"] = [_selection_data(item) for item in recent]
        _write_private_json(path, data)


def persist_api_key(
    provider_id: str,
    api_key: str,
    *,
    custom_profile_id: str | None = None,
    home: Path | None = None,
) -> None:
    if provider_id not in {DEEPSEEK_PROVIDER_ID, OPENAI_PROVIDER_ID, CUSTOM_PROVIDER_ID}:
        raise ValueError(f"Unknown provider: {provider_id}")
    key = api_key.strip()
    if not key:
        raise ValueError("API key cannot be empty")
    profile_id = _resolve_custom_profile_id(custom_profile_id, home=home, create_legacy=provider_id == CUSTOM_PROVIDER_ID) if provider_id == CUSTOM_PROVIDER_ID else None
    path = credentials_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        if provider_id == CUSTOM_PROVIDER_ID:
            profiles = data.get("custom_profiles")
            if not isinstance(profiles, dict):
                profiles = {}
            profiles[profile_id or LEGACY_CUSTOM_PROFILE_ID] = {"api_key": key}
            data["custom_profiles"] = profiles
        else:
            providers = data.get("providers")
            if not isinstance(providers, dict):
                providers = {}
            providers[provider_id] = {"api_key": key}
            data["providers"] = providers
        data["schema_version"] = CREDENTIALS_SCHEMA_VERSION
        _write_private_json(path, data)


def resolve_api_key(
    provider_id: str,
    *,
    custom_profile_id: str | None = None,
    cwd: Path | None = None,
    home: Path | None = None,
) -> CredentialResolution:
    """Resolve a connection-scoped stored key before supported env fallbacks."""

    if provider_id == CUSTOM_PROVIDER_ID:
        try:
            profile_id = _resolve_custom_profile_id(custom_profile_id, home=home)
        except ValueError:
            # Before migration/create, the former singleton Custom setup may
            # exist only as environment variables. Keep that bootstrap path
            # available; newly created named profiles never inherit it.
            if custom_profile_id is not None or list_custom_profiles(home=home):
                return CredentialResolution(None, "missing")
            load_agentlab_env(cwd)
            value = os.getenv("AGENTLAB_CUSTOM_API_KEY", "").strip()
            return CredentialResolution(value or None, "environment" if value else "missing")
        profiles = _read_object(credentials_path(home)).get("custom_profiles")
        if isinstance(profiles, dict):
            entry = profiles.get(profile_id)
            if isinstance(entry, dict) and isinstance(entry.get("api_key"), str) and entry["api_key"].strip():
                return CredentialResolution(entry["api_key"].strip(), "stored")
        # The legacy fallback is retained only for the migrated one-connection setup.
        if profile_id != LEGACY_CUSTOM_PROFILE_ID:
            return CredentialResolution(None, "missing")
        env_name = "AGENTLAB_CUSTOM_API_KEY"
    else:
        providers = _read_object(credentials_path(home)).get("providers")
        if isinstance(providers, dict):
            entry = providers.get(provider_id)
            if isinstance(entry, dict) and isinstance(entry.get("api_key"), str) and entry["api_key"].strip():
                return CredentialResolution(entry["api_key"].strip(), "stored")
        env_name = {DEEPSEEK_PROVIDER_ID: "DEEPSEEK_API_KEY", OPENAI_PROVIDER_ID: "OPENAI_API_KEY"}.get(provider_id, "")
    load_agentlab_env(cwd)
    value = os.getenv(env_name, "").strip() if env_name else ""
    return CredentialResolution(value or None, "environment" if value else "missing")


def create_provider(selection: ModelSelection, *, cwd: Path | None = None, home: Path | None = None):
    """Construct a provider using the credential and endpoint of this selection."""

    spec = _require_selection(selection, home=home)
    credential = resolve_api_key(spec.provider_id, custom_profile_id=spec.custom_profile_id, cwd=cwd, home=home)
    if not credential.api_key:
        target = spec.custom_profile_label or spec.provider_id
        raise RuntimeError(f"No API key configured for {target}. Use /providers to configure it.")
    if spec.provider_id == DEEPSEEK_PROVIDER_ID:
        from agentlab.providers.deepseek import DeepSeekProvider

        return DeepSeekProvider(api_key=credential.api_key)
    if spec.provider_id == OPENAI_PROVIDER_ID:
        from agentlab.providers.openai import OpenAIProvider

        return OpenAIProvider(api_key=credential.api_key)
    if spec.provider_id == CUSTOM_PROVIDER_ID:
        from agentlab.providers.openai import CustomResponsesProvider

        profile = get_custom_profile(spec.custom_profile_id or "", home=home)
        try:
            base_url = _validate_base_url(profile.base_url)
        except ValueError as exc:
            raise RuntimeError(f"Custom connection {profile.label} has no valid Base URL. Use /providers to configure it.") from exc
        return CustomResponsesProvider(api_key=credential.api_key, base_url=base_url, connection_id=profile.id)
    raise RuntimeError(f"No provider implementation for {spec.provider_id}")


def model_catalog_entry(
    provider_id: str,
    model_id: str,
    *,
    created: int = 0,
    owned_by: str = "",
    source: str = "discovered",
    custom_profile_id: str | None = None,
    custom_profile_label: str = "",
) -> ModelSpec:
    """Build a safe display spec for a discovered or manually entered Responses model."""

    if provider_id not in {OPENAI_PROVIDER_ID, CUSTOM_PROVIDER_ID}:
        raise ValueError(f"Dynamic catalog is only supported for OpenAI Responses providers: {provider_id}")
    profile = _OPENAI_PROFILES.get(model_id.lower())
    if profile is not None:
        return replace(profile, provider_id=provider_id, custom_profile_id=custom_profile_id, custom_profile_label=custom_profile_label)
    return ModelSpec(
        provider_id=provider_id,
        model_id=model_id,
        label=model_id,
        context_window_tokens=200_000,
        max_output_tokens=32_000,
        default_effort="auto",
        effort_options=(_AUTO,),
        supports_responses=True,
        supports_tools=True,
        custom_profile_id=custom_profile_id,
        custom_profile_label=custom_profile_label,
    )


def is_coding_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return bool(lowered) and not any(marker in lowered for marker in _NON_CODING_MODEL_MARKERS)


def load_model_catalog(home: Path | None = None) -> dict[str, tuple[ModelSpec, ...]]:
    """Compatibility view: Custom combines all profiles; use the scoped helper for identity."""

    data = _read_object(model_catalog_path(home))
    output: dict[str, tuple[ModelSpec, ...]] = {}
    providers = data.get("providers")
    if isinstance(providers, dict):
        raw = providers.get(OPENAI_PROVIDER_ID)
        if isinstance(raw, list):
            output[OPENAI_PROVIDER_ID] = _catalog_specs(OPENAI_PROVIDER_ID, raw)
    custom_specs: list[ModelSpec] = []
    for profile in list_custom_profiles(home=home):
        custom_specs.extend(load_custom_model_catalog(profile.id, home=home))
    if custom_specs:
        output[CUSTOM_PROVIDER_ID] = tuple(custom_specs)
    return output


def load_custom_model_catalog(profile_id: str, *, home: Path | None = None) -> tuple[ModelSpec, ...]:
    profile = get_custom_profile(profile_id, home=home)
    profiles = _read_object(model_catalog_path(home)).get("custom_profiles")
    raw_entry = profiles.get(profile.id) if isinstance(profiles, dict) else None
    raw_items = raw_entry.get("items") if isinstance(raw_entry, dict) else []
    if not isinstance(raw_items, list):
        raw_items = []
    return tuple(
        replace(spec, custom_profile_id=profile.id, custom_profile_label=profile.label)
        for spec in _catalog_specs(CUSTOM_PROVIDER_ID, raw_items)
    )


def model_catalog_updated_at(
    provider_id: str = OPENAI_PROVIDER_ID,
    *,
    custom_profile_id: str | None = None,
    home: Path | None = None,
) -> str:
    data = _read_object(model_catalog_path(home))
    if provider_id == CUSTOM_PROVIDER_ID:
        profile_id = _resolve_custom_profile_id(custom_profile_id, home=home)
        profiles = data.get("custom_profiles")
        entry = profiles.get(profile_id) if isinstance(profiles, dict) else None
        return str(entry.get("updated_at") or "") if isinstance(entry, dict) else ""
    return str(data.get("updated_at") or "")


def persist_model_catalog(
    provider_id: str,
    models: list[dict[str, object]],
    *,
    custom_profile_id: str | None = None,
    home: Path | None = None,
) -> None:
    if provider_id not in {OPENAI_PROVIDER_ID, CUSTOM_PROVIDER_ID}:
        raise ValueError(f"Unknown dynamic provider: {provider_id}")
    profile_id = _resolve_custom_profile_id(custom_profile_id, home=home, create_legacy=provider_id == CUSTOM_PROVIDER_ID) if provider_id == CUSTOM_PROVIDER_ID else None
    path = model_catalog_path(home)
    items = _catalog_items(models)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        if provider_id == CUSTOM_PROVIDER_ID:
            profiles = data.get("custom_profiles")
            if not isinstance(profiles, dict):
                profiles = {}
            previous = profiles.get(profile_id or "")
            previous_items = previous.get("items") if isinstance(previous, dict) else []
            manual = _manual_items(previous_items)
            profiles[profile_id or LEGACY_CUSTOM_PROFILE_ID] = {"items": _merge_catalog_items(items, manual), "updated_at": _now()}
            data["custom_profiles"] = profiles
        else:
            providers = data.get("providers")
            if not isinstance(providers, dict):
                providers = {}
            providers[provider_id] = _merge_catalog_items(items, _manual_items(providers.get(provider_id, [])))
            data["providers"] = providers
            data["updated_at"] = _now()
        data["schema_version"] = MODEL_CATALOG_SCHEMA_VERSION
        _write_private_json(path, data)


def persist_manual_model(model_id: str, *, custom_profile_id: str | None = None, home: Path | None = None) -> ModelSpec:
    normalized = model_id.strip()
    if not normalized:
        raise ValueError("Model ID cannot be empty")
    profile_id = _resolve_custom_profile_id(custom_profile_id, home=home, create_legacy=True)
    profile = get_custom_profile(profile_id, home=home)
    path = model_catalog_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        profiles = data.get("custom_profiles")
        if not isinstance(profiles, dict):
            profiles = {}
        entry = profiles.get(profile.id)
        items = list(entry.get("items") or []) if isinstance(entry, dict) else []
        if not any(isinstance(item, dict) and str(item.get("id") or "").casefold() == normalized.casefold() for item in items):
            items.append({"id": normalized, "source": "manual"})
        profiles[profile.id] = {"items": items, "updated_at": str(entry.get("updated_at") or "") if isinstance(entry, dict) else ""}
        data["schema_version"] = MODEL_CATALOG_SCHEMA_VERSION
        data["custom_profiles"] = profiles
        _write_private_json(path, data)
    return model_catalog_entry(CUSTOM_PROVIDER_ID, normalized, custom_profile_id=profile.id, custom_profile_label=profile.label, source="manual")


# These two wrappers preserve the single-Custom API for environment-based users
# and for the one-time migration path. New code must use CustomProfile APIs.
def persist_custom_base_url(base_url: str, *, home: Path | None = None) -> str:
    normalized = _validate_base_url(base_url)
    profile_id = _resolve_custom_profile_id(None, home=home, create_legacy=True)
    update_custom_profile(profile_id, base_url=normalized, home=home)
    return normalized


def resolve_custom_base_url(*, custom_profile_id: str | None = None, cwd: Path | None = None, home: Path | None = None) -> str | None:
    try:
        profile_id = _resolve_custom_profile_id(custom_profile_id, home=home)
        value = get_custom_profile(profile_id, home=home).base_url
        return _validate_base_url(value)
    except ValueError:
        if custom_profile_id is not None:
            return None
    load_agentlab_env(cwd)
    value = os.getenv("AGENTLAB_CUSTOM_BASE_URL", "").strip()
    try:
        return _validate_base_url(value) if value else None
    except ValueError:
        return None


def credential_status(
    provider_id: str,
    *,
    custom_profile_id: str | None = None,
    cwd: Path | None = None,
    home: Path | None = None,
) -> str:
    return resolve_api_key(provider_id, custom_profile_id=custom_profile_id, cwd=cwd, home=home).source


def _catalog_specs(provider_id: str, raw_items: object) -> tuple[ModelSpec, ...]:
    if not isinstance(raw_items, list):
        return ()
    specs: list[ModelSpec] = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        model_id = str(raw.get("id") or "").strip()
        source = str(raw.get("source") or "discovered")
        if model_id and (source == "manual" or is_coding_model(model_id)):
            specs.append(model_catalog_entry(provider_id, model_id, created=int(raw.get("created") or 0), owned_by=str(raw.get("owned_by") or ""), source=source))
    return tuple(specs)


def _catalog_items(models: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        {"id": str(item.get("id") or ""), "created": int(item.get("created") or 0), "owned_by": str(item.get("owned_by") or "")}
        for item in models
        if isinstance(item, dict) and is_coding_model(str(item.get("id") or ""))
    ]


def _manual_items(raw_items: object) -> list[dict[str, object]]:
    if not isinstance(raw_items, list):
        return []
    return [dict(item) for item in raw_items if isinstance(item, dict) and str(item.get("source") or "") == "manual"]


def _merge_catalog_items(discovered: list[dict[str, object]], manual: list[dict[str, object]]) -> list[dict[str, object]]:
    """Keep a manual fallback only when discovery did not return that model."""

    output: list[dict[str, object]] = []
    seen: set[str] = set()
    for item in [*discovered, *manual]:
        model_id = str(item.get("id") or "").casefold()
        if not model_id or model_id in seen:
            continue
        output.append(item)
        seen.add(model_id)
    return output


def _selection_data(selection: ModelSelection) -> dict[str, str]:
    data = {"provider": selection.provider_id, "model": selection.model_id}
    if selection.custom_profile_id:
        data["profile"] = selection.custom_profile_id
    return data


def _selection_from_data(raw: object) -> ModelSelection | None:
    if not isinstance(raw, dict):
        return None
    provider = str(raw.get("provider") or "").strip()
    model = str(raw.get("model") or "").strip()
    profile = str(raw.get("profile") or "").strip() or None
    if not provider or not model:
        return None
    return ModelSelection(provider, model, None, profile)


def _selection_from_key(key: str) -> ModelSelection | None:
    if key.startswith(f"{CUSTOM_PROVIDER_ID}:"):
        prefix, separator, model = key.partition("/")
        profile = prefix.partition(":")[2]
        return ModelSelection(CUSTOM_PROVIDER_ID, model, None, profile) if separator and profile and model else None
    provider, separator, model = key.partition("/")
    return ModelSelection(provider, model) if separator and provider and model else None


def _load_selection_list(raw: object, *, home: Path | None) -> tuple[ModelSelection, ...]:
    if not isinstance(raw, list):
        return ()
    entries: list[ModelSelection] = []
    seen: set[str] = set()
    for item in raw:
        selection = _selection_from_data(item)
        if selection is None or selection.key in seen:
            continue
        try:
            _require_selection(selection, home=home)
        except ValueError:
            continue
        entries.append(selection)
        seen.add(selection.key)
    return tuple(entries)


def _require_selection(selection: ModelSelection, *, home: Path | None) -> ModelSpec:
    return resolve_model(selection.model_id, selection.provider_id, custom_profile_id=selection.custom_profile_id, home=home)


def _resolve_custom_profile_id(profile_id: str | None, *, home: Path | None, create_legacy: bool = False) -> str:
    if profile_id:
        get_custom_profile(profile_id, home=home)
        return profile_id
    profiles = list_custom_profiles(home=home)
    if len(profiles) == 1:
        return profiles[0].id
    if not profiles and create_legacy:
        _create_legacy_profile(home=home)
        return LEGACY_CUSTOM_PROFILE_ID
    if not profiles:
        raise ValueError("No custom connections configured. Use /providers to add one.")
    raise ValueError("Multiple custom connections are configured. Use /model search to choose one.")


def _profile_exists(profile_id: str, *, home: Path | None) -> bool:
    return any(profile.id == profile_id for profile in list_custom_profiles(home=home))


def _validate_profile_label(label: str | None, *, home: Path | None, excluding: str | None = None) -> str:
    normalized = (label or "").strip()
    if not normalized:
        raise ValueError("Connection name cannot be empty")
    if len(normalized) > 80:
        raise ValueError("Connection name must be 80 characters or fewer")
    if any(profile.label.casefold() == normalized.casefold() and profile.id != excluding for profile in list_custom_profiles(home=home)):
        raise ValueError(f"A custom connection named {normalized} already exists")
    return normalized


def _validate_base_url(base_url: str) -> str:
    value = base_url.strip()
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.params or parsed.query or parsed.fragment:
        raise ValueError("Custom base URL must be a complete http:// or https:// API URL without query parameters.")
    return value


def _raw_selection_matches_profile(raw: object, profile_id: str) -> bool:
    selection = _selection_from_data(raw)
    return selection is not None and selection.provider_id == CUSTOM_PROVIDER_ID and selection.custom_profile_id == profile_id


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _migrate_legacy_custom(home: Path | None) -> None:
    """Promote the former singleton Custom state once, without transcript rewrites."""

    settings_path = model_settings_path(home)
    credentials_file = credentials_path(home)
    catalog_file = model_catalog_path(home)
    settings = _read_object(settings_path)
    credentials = _read_object(credentials_file)
    catalog = _read_object(catalog_file)
    legacy_settings = settings.get("providers", {}).get(CUSTOM_PROVIDER_ID) if isinstance(settings.get("providers"), dict) else None
    legacy_credentials = credentials.get("providers", {}).get(CUSTOM_PROVIDER_ID) if isinstance(credentials.get("providers"), dict) else None
    legacy_items = catalog.get("providers", {}).get(CUSTOM_PROVIDER_ID) if isinstance(catalog.get("providers"), dict) else None
    has_legacy = any(value is not None for value in (legacy_settings, legacy_credentials, legacy_items))
    if not has_legacy:
        return
    profiles = settings.get("custom_profiles")
    if not isinstance(profiles, dict):
        profiles = {}
    base_url = str(legacy_settings.get("base_url") or "") if isinstance(legacy_settings, dict) else ""
    profiles.setdefault(LEGACY_CUSTOM_PROFILE_ID, {"label": "默认自定义连接", "base_url": base_url, "protocol": "responses"})
    settings["custom_profiles"] = profiles
    raw_default = settings.get("default")
    if isinstance(raw_default, dict) and str(raw_default.get("provider") or "") == CUSTOM_PROVIDER_ID and not raw_default.get("profile"):
        raw_default["profile"] = LEGACY_CUSTOM_PROFILE_ID
    efforts = settings.get("efforts")
    if isinstance(efforts, dict):
        for key, value in list(efforts.items()):
            if isinstance(key, str) and key.startswith(f"{CUSTOM_PROVIDER_ID}/"):
                efforts[f"{CUSTOM_PROVIDER_ID}:{LEGACY_CUSTOM_PROFILE_ID}/{key.removeprefix(f'{CUSTOM_PROVIDER_ID}/')}"] = value
                efforts.pop(key, None)
    if isinstance(settings.get("providers"), dict):
        settings["providers"].pop(CUSTOM_PROVIDER_ID, None)
    settings["schema_version"] = MODEL_SETTINGS_SCHEMA_VERSION

    credential_profiles = credentials.get("custom_profiles")
    if not isinstance(credential_profiles, dict):
        credential_profiles = {}
    if isinstance(legacy_credentials, dict):
        credential_profiles.setdefault(LEGACY_CUSTOM_PROFILE_ID, dict(legacy_credentials))
    credentials["custom_profiles"] = credential_profiles
    if isinstance(credentials.get("providers"), dict):
        credentials["providers"].pop(CUSTOM_PROVIDER_ID, None)
    credentials["schema_version"] = CREDENTIALS_SCHEMA_VERSION

    catalog_profiles = catalog.get("custom_profiles")
    if not isinstance(catalog_profiles, dict):
        catalog_profiles = {}
    if isinstance(legacy_items, list):
        catalog_profiles.setdefault(LEGACY_CUSTOM_PROFILE_ID, {"items": legacy_items, "updated_at": str(catalog.get("updated_at") or "")})
    catalog["custom_profiles"] = catalog_profiles
    if isinstance(catalog.get("providers"), dict):
        catalog["providers"].pop(CUSTOM_PROVIDER_ID, None)
    catalog["schema_version"] = MODEL_CATALOG_SCHEMA_VERSION

    _write_private_json(settings_path, settings)
    _write_private_json(credentials_file, credentials)
    _write_private_json(catalog_file, catalog)


def _create_legacy_profile(*, home: Path | None) -> None:
    if _profile_exists(LEGACY_CUSTOM_PROFILE_ID, home=home):
        return
    path = model_settings_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        profiles = data.get("custom_profiles")
        if not isinstance(profiles, dict):
            profiles = {}
        profiles.setdefault(LEGACY_CUSTOM_PROFILE_ID, {"label": "默认自定义连接", "base_url": "", "protocol": "responses"})
        data["schema_version"] = MODEL_SETTINGS_SCHEMA_VERSION
        data["custom_profiles"] = profiles
        _write_private_json(path, data)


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
