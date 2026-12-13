from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.providers.catalog import (
    all_models,
    persist_manual_model,
    persist_model_catalog,
    resolve_model,
    selection_for_model,
)
from agentlab.providers.connections import (
    CUSTOM_PROVIDER_ID,
    LEGACY_CUSTOM_PROFILE_ID,
    OPENAI_PROVIDER_ID,
    create_custom_profile,
    delete_custom_profile,
    get_custom_profile,
    list_custom_profiles,
    persist_api_key,
    persist_custom_base_url,
    resolve_api_key,
    resolve_custom_base_url,
)
from agentlab.providers.selection import (
    load_model_picker_state,
    persist_recent_selection,
    selection_from_preferences,
    toggle_favorite_selection,
)


def test_openai_credentials_and_model_cache_are_provider_scoped(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    persist_api_key(OPENAI_PROVIDER_ID, "openai-key", home=tmp_path)
    credential = resolve_api_key(OPENAI_PROVIDER_ID, home=tmp_path)

    assert credential.api_key == "openai-key"
    assert credential.source == "stored"

    persist_model_catalog(
        OPENAI_PROVIDER_ID,
        [
            {"id": "gpt-5.6-terra", "created": 1, "owned_by": "openai"},
            {"id": "gpt-image-1", "created": 1, "owned_by": "openai"},
            {"id": "gpt-future-code", "created": 2, "owned_by": "openai"},
            {"id": "future-text-model", "created": 3, "owned_by": "future"},
        ],
        home=tmp_path,
    )

    discovered = all_models(provider_id=OPENAI_PROVIDER_ID, home=tmp_path)
    assert any(spec.model_id == "gpt-future-code" for spec in discovered)
    assert any(spec.model_id == "future-text-model" for spec in discovered)
    assert not any(spec.model_id == "gpt-image-1" for spec in discovered)
    assert resolve_model("gpt-future-code", OPENAI_PROVIDER_ID, home=tmp_path).effort_options[0].id == "auto"
    terra = resolve_model("gpt-5.6-terra", OPENAI_PROVIDER_ID, home=tmp_path)
    assert terra.effort("off").request_effort == "none"
    assert terra.effort(None).id == "auto"
    assert selection_for_model("openai/gpt-5.6-terra", home=tmp_path).provider_id == OPENAI_PROVIDER_ID


def test_custom_provider_keeps_manual_models_and_uses_provider_scoped_settings(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENTLAB_CUSTOM_API_KEY", "env-relay-key")
    monkeypatch.setenv("AGENTLAB_CUSTOM_BASE_URL", "https://env.example/v1")
    assert resolve_api_key(CUSTOM_PROVIDER_ID, home=tmp_path).source == "environment"
    assert resolve_custom_base_url(home=tmp_path) == "https://env.example/v1"
    persist_api_key(CUSTOM_PROVIDER_ID, "relay-key", home=tmp_path)
    persist_custom_base_url("https://relay.example/api/v1", home=tmp_path)
    persist_manual_model("partner-gpt", home=tmp_path)
    persist_model_catalog(CUSTOM_PROVIDER_ID, [{"id": "gpt-5.6-terra"}], home=tmp_path)

    assert resolve_api_key(CUSTOM_PROVIDER_ID, home=tmp_path).api_key == "relay-key"
    assert resolve_custom_base_url(home=tmp_path) == "https://relay.example/api/v1"
    assert (tmp_path / ".agentlab" / "credentials.json").stat().st_mode & 0o777 == 0o600
    assert {spec.model_id for spec in all_models(provider_id=CUSTOM_PROVIDER_ID, home=tmp_path)} == {"gpt-5.6-terra", "partner-gpt"}
    assert resolve_model("partner-gpt", CUSTOM_PROVIDER_ID, home=tmp_path).effort_options[0].id == "auto"
    assert resolve_model("gpt-5.6-terra", CUSTOM_PROVIDER_ID, home=tmp_path).effort("high").request_effort == "high"


def test_custom_base_url_requires_a_complete_http_endpoint(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="complete http"):
        persist_custom_base_url("relay.example/v1", home=tmp_path)


def test_custom_connections_keep_credentials_and_catalogs_isolated(tmp_path: Path) -> None:
    relay_a = create_custom_profile("Relay A", "https://a.example/v1", "key-a", home=tmp_path)
    relay_b = create_custom_profile("Relay B", "https://b.example/v1", "key-b", home=tmp_path)
    persist_manual_model("shared-model", custom_profile_id=relay_a.id, home=tmp_path)
    persist_manual_model("shared-model", custom_profile_id=relay_b.id, home=tmp_path)
    persist_model_catalog(CUSTOM_PROVIDER_ID, [{"id": "a-only"}], custom_profile_id=relay_a.id, home=tmp_path)
    persist_model_catalog(CUSTOM_PROVIDER_ID, [{"id": "b-only"}], custom_profile_id=relay_b.id, home=tmp_path)

    assert [profile.label for profile in list_custom_profiles(home=tmp_path)] == ["Relay A", "Relay B"]
    assert resolve_api_key(CUSTOM_PROVIDER_ID, custom_profile_id=relay_a.id, home=tmp_path).api_key == "key-a"
    assert resolve_api_key(CUSTOM_PROVIDER_ID, custom_profile_id=relay_b.id, home=tmp_path).api_key == "key-b"
    assert {spec.model_id for spec in all_models(provider_id=CUSTOM_PROVIDER_ID, custom_profile_id=relay_a.id, home=tmp_path)} == {"a-only", "shared-model"}
    assert {spec.model_id for spec in all_models(provider_id=CUSTOM_PROVIDER_ID, custom_profile_id=relay_b.id, home=tmp_path)} == {"b-only", "shared-model"}

    selection_a = selection_for_model("shared-model", provider_id=CUSTOM_PROVIDER_ID, custom_profile_id=relay_a.id, home=tmp_path)
    selection_b = selection_for_model("shared-model", provider_id=CUSTOM_PROVIDER_ID, custom_profile_id=relay_b.id, home=tmp_path)
    assert selection_a.key != selection_b.key
    assert resolve_model("shared-model", CUSTOM_PROVIDER_ID, custom_profile_id=relay_a.id, home=tmp_path).custom_profile_label == "Relay A"


def test_picker_shortcuts_are_deduplicated_and_deleted_profiles_are_removed(tmp_path: Path) -> None:
    relay_a = create_custom_profile("Relay A", "https://a.example/v1", "key-a", home=tmp_path)
    relay_b = create_custom_profile("Relay B", "https://b.example/v1", "key-b", home=tmp_path)
    persist_manual_model("model-a", custom_profile_id=relay_a.id, home=tmp_path)
    persist_manual_model("model-b", custom_profile_id=relay_b.id, home=tmp_path)
    model_a = selection_for_model("model-a", provider_id=CUSTOM_PROVIDER_ID, custom_profile_id=relay_a.id, home=tmp_path)
    model_b = selection_for_model("model-b", provider_id=CUSTOM_PROVIDER_ID, custom_profile_id=relay_b.id, home=tmp_path)

    assert toggle_favorite_selection(model_a, home=tmp_path) is True
    assert toggle_favorite_selection(model_a, home=tmp_path) is False
    assert toggle_favorite_selection(model_a, home=tmp_path) is True
    persist_recent_selection(model_a, home=tmp_path)
    persist_recent_selection(model_b, home=tmp_path)
    favorites, recent = load_model_picker_state(home=tmp_path)
    assert [item.key for item in favorites] == [model_a.key]
    assert [item.key for item in recent] == [model_b.key, model_a.key]

    delete_custom_profile(relay_a.id, home=tmp_path)
    favorites, recent = load_model_picker_state(home=tmp_path)
    assert not favorites
    assert [item.key for item in recent] == [model_b.key]
    with pytest.raises(ValueError, match="Unknown custom connection"):
        get_custom_profile(relay_a.id, home=tmp_path)


def test_legacy_single_custom_configuration_migrates_to_default_connection(tmp_path: Path) -> None:
    import json

    root = tmp_path / ".agentlab"
    root.mkdir()
    (root / "model-settings.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "default": {"provider": "custom", "model": "legacy-model"},
                "efforts": {"custom/legacy-model": "auto"},
                "providers": {"custom": {"base_url": "https://legacy.example/v1"}},
            }
        ),
        encoding="utf-8",
    )
    (root / "credentials.json").write_text(json.dumps({"schema_version": 1, "providers": {"custom": {"api_key": "legacy-key"}}}), encoding="utf-8")
    (root / "model-catalog.json").write_text(json.dumps({"schema_version": 1, "providers": {"custom": [{"id": "legacy-model", "source": "manual"}]}}), encoding="utf-8")

    selection = selection_from_preferences(home=tmp_path)
    profile = get_custom_profile(LEGACY_CUSTOM_PROFILE_ID, home=tmp_path)
    assert profile.label == "默认自定义连接"
    assert profile.base_url == "https://legacy.example/v1"
    assert selection.custom_profile_id == LEGACY_CUSTOM_PROFILE_ID
    assert resolve_api_key(CUSTOM_PROVIDER_ID, custom_profile_id=LEGACY_CUSTOM_PROFILE_ID, home=tmp_path).api_key == "legacy-key"
    assert {spec.model_id for spec in all_models(provider_id=CUSTOM_PROVIDER_ID, custom_profile_id=LEGACY_CUSTOM_PROFILE_ID, home=tmp_path)} == {"legacy-model"}
