"""从模型选择构造协议适配器。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from agentlab.providers.connections import (
    CUSTOM_PROVIDER_ID,
    DEEPSEEK_PROVIDER_ID,
    OPENAI_PROVIDER_ID,
    ModelSelection,
    _validate_base_url,
    get_custom_profile,
    resolve_api_key,
)
from agentlab.providers.selection import _require_selection


def create_provider(
    selection: ModelSelection, *, cwd: Path | None = None, home: Path | None = None,
    env: Mapping[str, str] | None = None,
):
    """Construct a provider using the credential and endpoint of this selection."""

    spec = _require_selection(selection, home=home)
    credential = resolve_api_key(spec.provider_id, custom_profile_id=spec.custom_profile_id, cwd=cwd, home=home, env=env)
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
            raise RuntimeError(
                f"Custom connection {profile.label} has no valid Base URL. Use /providers to configure it."
            ) from exc
        return CustomResponsesProvider(api_key=credential.api_key, base_url=base_url, connection_id=profile.id)
    raise RuntimeError(f"No provider implementation for {spec.provider_id}")
