"""用户的默认模型、推理强度、最近使用与收藏。"""

from __future__ import annotations

import json
from pathlib import Path

from agentlab.config.defaults import DEFAULT_MODEL, DEFAULT_PROVIDER
from agentlab.providers.catalog import ModelSpec, resolve_model, selection_for_model
from agentlab.providers.connections import (
    CUSTOM_PROVIDER_ID,
    MODEL_SETTINGS_SCHEMA_VERSION,
    ModelSelection,
    _migrate_legacy_custom,
    _profile_exists,
    _read_object,
    _selection_data,
    _selection_from_data,
    _write_private_json,
    model_settings_path,
)
from agentlab.storage._atomic import exclusive_lock

MAX_RECENT_MODELS = 8
MAX_FAVORITE_MODELS = 20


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
    return ModelSelection(
        resolved.provider_id, resolved.model_id, efforts.get(resolved.key, resolved.effort), resolved.custom_profile_id
    )


def default_selection() -> ModelSelection:
    return selection_for_model(DEFAULT_MODEL, provider_id=DEFAULT_PROVIDER)


def load_model_settings(home: Path | None = None) -> tuple[ModelSelection, dict[str, str]]:
    """Load the persisted default and effort overrides without losing a deleted selection."""

    _migrate_legacy_custom(home)
    data = _read_object(model_settings_path(home))
    default = default_selection()
    candidate = _selection_from_data(data.get("default"))
    if candidate is not None:
        if (
            candidate.provider_id == CUSTOM_PROVIDER_ID
            and candidate.custom_profile_id
            and not _profile_exists(candidate.custom_profile_id, home=home)
        ):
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
                resolve_model(
                    selection.model_id, selection.provider_id, custom_profile_id=selection.custom_profile_id, home=home
                ).effort(value)
            except ValueError:
                continue
            efforts[key] = value
    return default, efforts


def selection_from_preferences(*, model_override: str | None = None, home: Path | None = None) -> ModelSelection:
    default, efforts = load_model_settings(home)
    selection = selection_for_model(model_override, home=home) if model_override else default
    return ModelSelection(
        selection.provider_id, selection.model_id, efforts.get(selection.key), selection.custom_profile_id
    )


def persist_default_selection(selection: ModelSelection, *, home: Path | None = None) -> None:
    spec = resolve_model(
        selection.model_id, selection.provider_id, custom_profile_id=selection.custom_profile_id, home=home
    )
    spec.effort(selection.effort)
    path = model_settings_path(home)
    with exclusive_lock(path.with_suffix(".lock")):
        data = _read_object(path)
        data["schema_version"] = MODEL_SETTINGS_SCHEMA_VERSION
        data["default"] = _selection_data(selection)
        _write_private_json(path, data)


def persist_effort(selection: ModelSelection, effort: str | None, *, home: Path | None = None) -> ModelSelection:
    spec = resolve_model(
        selection.model_id, selection.provider_id, custom_profile_id=selection.custom_profile_id, home=home
    )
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


def load_model_picker_state(
    *, home: Path | None = None
) -> tuple[tuple[ModelSelection, ...], tuple[ModelSelection, ...]]:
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
    return resolve_model(
        selection.model_id, selection.provider_id, custom_profile_id=selection.custom_profile_id, home=home
    )
