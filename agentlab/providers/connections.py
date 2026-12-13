"""连接的创建和删除同时涉及元数据、凭据和缓存，统一维护其文件格式和迁移。"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from uuid import uuid4

from agentlab.config.env import load_agentlab_env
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


@dataclass(frozen=True, slots=True)
class CustomProfile:
    """One user-managed Responses-compatible endpoint, without its secret."""

    id: str
    label: str
    base_url: str
    protocol: Literal["responses"] = "responses"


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
    profile_id = (
        _resolve_custom_profile_id(custom_profile_id, home=home, create_legacy=provider_id == CUSTOM_PROVIDER_ID)
        if provider_id == CUSTOM_PROVIDER_ID
        else None
    )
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


def _env_value(name: str, cwd: Path | None, env: Mapping[str, str] | None) -> str:
    if env is None:
        load_agentlab_env(cwd)
        env = os.environ
    return env.get(name, "").strip()


def resolve_api_key(
    provider_id: str,
    *,
    custom_profile_id: str | None = None,
    cwd: Path | None = None,
    home: Path | None = None,
    env: Mapping[str, str] | None = None,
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
            value = _env_value("AGENTLAB_CUSTOM_API_KEY", cwd, env)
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
    value = _env_value(env_name, cwd, env) if env_name else ""
    return CredentialResolution(value or None, "environment" if value else "missing")


def persist_custom_base_url(base_url: str, *, home: Path | None = None) -> str:
    normalized = _validate_base_url(base_url)
    profile_id = _resolve_custom_profile_id(None, home=home, create_legacy=True)
    update_custom_profile(profile_id, base_url=normalized, home=home)
    return normalized


def resolve_custom_base_url(
    *, custom_profile_id: str | None = None, cwd: Path | None = None, home: Path | None = None
) -> str | None:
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
    if any(
        profile.label.casefold() == normalized.casefold() and profile.id != excluding
        for profile in list_custom_profiles(home=home)
    ):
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
    return (
        selection is not None
        and selection.provider_id == CUSTOM_PROVIDER_ID
        and selection.custom_profile_id == profile_id
    )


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
    legacy_settings = (
        settings.get("providers", {}).get(CUSTOM_PROVIDER_ID) if isinstance(settings.get("providers"), dict) else None
    )
    legacy_credentials = (
        credentials.get("providers", {}).get(CUSTOM_PROVIDER_ID)
        if isinstance(credentials.get("providers"), dict)
        else None
    )
    legacy_items = (
        catalog.get("providers", {}).get(CUSTOM_PROVIDER_ID) if isinstance(catalog.get("providers"), dict) else None
    )
    has_legacy = any(value is not None for value in (legacy_settings, legacy_credentials, legacy_items))
    if not has_legacy:
        return
    profiles = settings.get("custom_profiles")
    if not isinstance(profiles, dict):
        profiles = {}
    base_url = str(legacy_settings.get("base_url") or "") if isinstance(legacy_settings, dict) else ""
    profiles.setdefault(
        LEGACY_CUSTOM_PROFILE_ID, {"label": "默认自定义连接", "base_url": base_url, "protocol": "responses"}
    )
    settings["custom_profiles"] = profiles
    raw_default = settings.get("default")
    if (
        isinstance(raw_default, dict)
        and str(raw_default.get("provider") or "") == CUSTOM_PROVIDER_ID
        and not raw_default.get("profile")
    ):
        raw_default["profile"] = LEGACY_CUSTOM_PROFILE_ID
    efforts = settings.get("efforts")
    if isinstance(efforts, dict):
        for key, value in list(efforts.items()):
            if isinstance(key, str) and key.startswith(f"{CUSTOM_PROVIDER_ID}/"):
                efforts[
                    f"{CUSTOM_PROVIDER_ID}:{LEGACY_CUSTOM_PROFILE_ID}/{key.removeprefix(f'{CUSTOM_PROVIDER_ID}/')}"
                ] = value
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
        catalog_profiles.setdefault(
            LEGACY_CUSTOM_PROFILE_ID, {"items": legacy_items, "updated_at": str(catalog.get("updated_at") or "")}
        )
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
        profiles.setdefault(
            LEGACY_CUSTOM_PROFILE_ID, {"label": "默认自定义连接", "base_url": "", "protocol": "responses"}
        )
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
