"""内置与用户模型目录、能力配置和模型标识解析。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from agentlab.config.defaults import DEFAULT_PROVIDER
from agentlab.providers.connections import (
    CUSTOM_PROVIDER_ID,
    DEEPSEEK_PROVIDER_ID,
    LEGACY_CUSTOM_PROFILE_ID,
    MODEL_CATALOG_SCHEMA_VERSION,
    OPENAI_PROVIDER_ID,
    ModelSelection,
    _now,
    _read_object,
    _resolve_custom_profile_id,
    _write_private_json,
    get_custom_profile,
    list_custom_profiles,
    model_catalog_path,
)
from agentlab.storage._atomic import exclusive_lock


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
    ModelSpec(
        DEEPSEEK_PROVIDER_ID, "deepseek-flash", "DeepSeek V4.1 Flash", 1_000_000, 384_000, "high", _FLASH_EFFORTS
    ),
    ModelSpec(
        DEEPSEEK_PROVIDER_ID, "deepseek-v4-flash", "DeepSeek V4 Flash", 1_000_000, 384_000, "high", _FLASH_EFFORTS
    ),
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
    "gpt-5.6-sol": ModelSpec(
        OPENAI_PROVIDER_ID, "gpt-5.6-sol", "GPT-5.6 Sol", 1_050_000, 128_000, "auto", _OPENAI_EFFORTS, True, True
    ),
    "gpt-5.6-terra": ModelSpec(
        OPENAI_PROVIDER_ID, "gpt-5.6-terra", "GPT-5.6 Terra", 1_050_000, 128_000, "auto", _OPENAI_EFFORTS, True, True
    ),
    "gpt-5.6-luna": ModelSpec(
        OPENAI_PROVIDER_ID, "gpt-5.6-luna", "GPT-5.6 Luna", 1_050_000, 128_000, "auto", _OPENAI_EFFORTS, True, True
    ),
}
_NON_CODING_MODEL_MARKERS = (
    "audio",
    "embedding",
    "image",
    "moderation",
    "realtime",
    "sora",
    "tts",
    "whisper",
)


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
        return model_catalog_entry(
            CUSTOM_PROVIDER_ID,
            model_id.strip(),
            custom_profile_id=profile.id,
            custom_profile_label=profile.label,
            source="manual",
        )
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
        return replace(
            profile,
            provider_id=provider_id,
            custom_profile_id=custom_profile_id,
            custom_profile_label=custom_profile_label,
        )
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
    profile_id = (
        _resolve_custom_profile_id(custom_profile_id, home=home, create_legacy=provider_id == CUSTOM_PROVIDER_ID)
        if provider_id == CUSTOM_PROVIDER_ID
        else None
    )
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
            profiles[profile_id or LEGACY_CUSTOM_PROFILE_ID] = {
                "items": _merge_catalog_items(items, manual),
                "updated_at": _now(),
            }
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
        if not any(
            isinstance(item, dict) and str(item.get("id") or "").casefold() == normalized.casefold() for item in items
        ):
            items.append({"id": normalized, "source": "manual"})
        profiles[profile.id] = {
            "items": items,
            "updated_at": str(entry.get("updated_at") or "") if isinstance(entry, dict) else "",
        }
        data["schema_version"] = MODEL_CATALOG_SCHEMA_VERSION
        data["custom_profiles"] = profiles
        _write_private_json(path, data)
    return model_catalog_entry(
        CUSTOM_PROVIDER_ID,
        normalized,
        custom_profile_id=profile.id,
        custom_profile_label=profile.label,
        source="manual",
    )


# These two wrappers preserve the single-Custom API for environment-based users
# and for the one-time migration path. New code must use CustomProfile APIs.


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
            specs.append(
                model_catalog_entry(
                    provider_id,
                    model_id,
                    created=int(raw.get("created") or 0),
                    owned_by=str(raw.get("owned_by") or ""),
                    source=source,
                )
            )
    return tuple(specs)


def _catalog_items(models: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        {
            "id": str(item.get("id") or ""),
            "created": int(item.get("created") or 0),
            "owned_by": str(item.get("owned_by") or ""),
        }
        for item in models
        if isinstance(item, dict) and is_coding_model(str(item.get("id") or ""))
    ]


def _manual_items(raw_items: object) -> list[dict[str, object]]:
    if not isinstance(raw_items, list):
        return []
    return [dict(item) for item in raw_items if isinstance(item, dict) and str(item.get("source") or "") == "manual"]


def _merge_catalog_items(
    discovered: list[dict[str, object]], manual: list[dict[str, object]]
) -> list[dict[str, object]]:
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
