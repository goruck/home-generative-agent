# ruff: noqa: S101
"""Tests for configuration subentries and resolution."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Self, cast

import pytest
import voluptuous as vol
from homeassistant.const import (
    CONF_API_KEY,
    CONF_HOST,
    CONF_LLM_HASS_API,
    CONF_PASSWORD,
    CONF_USERNAME,
)
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.selector import EntitySelector
from pytest_homeassistant.common import MockConfigEntry

import custom_components.home_generative_agent as hga_component
import custom_components.home_generative_agent.core.utils as utils_mod
from custom_components.home_generative_agent.config_flow import (
    HomeGenerativeAgentConfigFlow,
)
from custom_components.home_generative_agent.const import (
    CONF_ANTHROPIC_API_KEY,
    CONF_CHAT_MODEL_PROVIDER,
    CONF_CHAT_REASONING,
    CONF_CHAT_REASONING_BUDGET,
    CONF_CHAT_REASONING_BY_MODEL,
    CONF_CRITICAL_ACTION_PIN,
    CONF_DB_NAME,
    CONF_DB_PARAMS,
    CONF_EMBEDDING_MODEL_PROVIDER,
    CONF_EXPLAIN_ENABLED,
    CONF_FEATURE_FALLBACK_PROVIDER_IDS,
    CONF_FEATURE_MODEL,
    CONF_FEATURE_MODEL_CONTEXT_SIZE,
    CONF_FEATURE_MODEL_KEEPALIVE,
    CONF_FEATURE_MODEL_NAME,
    CONF_FEATURE_MODEL_REASONING,
    CONF_FEATURE_MODEL_REASONING_BUDGET,
    CONF_FEATURE_MODEL_REASONING_BY_MODEL,
    CONF_FEATURE_MODEL_TEMPERATURE,
    CONF_FEATURE_MODEL_TOP_P,
    CONF_GEMINI_API_KEY,
    CONF_NOTIFY_SERVICE,
    CONF_OLLAMA_CHAT_MODEL,
    CONF_OLLAMA_CHAT_URL,
    CONF_OLLAMA_EMBEDDING_MODEL,
    CONF_OLLAMA_EMBEDDING_URL,
    CONF_OLLAMA_REASONING,
    CONF_OLLAMA_SUMMARIZATION_URL,
    CONF_OLLAMA_URL,
    CONF_OLLAMA_VLM_URL,
    CONF_OPENAI_CHAT_MODEL,
    CONF_OPENAI_COMPATIBLE_API_KEY,
    CONF_OPENAI_COMPATIBLE_BASE_URL,
    CONF_OPENAI_COMPATIBLE_EMBEDDING_API_KEY,
    CONF_OPENAI_COMPATIBLE_EMBEDDING_DIMS,
    CONF_OPENAI_COMPATIBLE_EMBEDDING_MODEL,
    CONF_OPENAI_COMPATIBLE_EMBEDDING_URL,
    CONF_OPENAI_EMBEDDING_MODEL,
    CONF_OPENAI_SENTINEL_MODEL,
    CONF_PROMPT,
    CONF_SENTINEL_APPLIANCE_DURATION_MIN,
    CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W,
    CONF_SENTINEL_CAMERA_ENTRY_LINKS,
    CONF_SENTINEL_COOLDOWN_MINUTES,
    CONF_SENTINEL_DAILY_DIGEST_ENABLED,
    CONF_SENTINEL_DAILY_DIGEST_TIME,
    CONF_SENTINEL_ENABLED,
    CONF_SENTINEL_INTERVAL_SECONDS,
    CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH,
    CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT,
    CONF_SENTINEL_MODEL_PROVIDER,
    CONF_SENTINEL_QUIET_HOURS_END,
    CONF_SENTINEL_QUIET_HOURS_SEVERITIES,
    CONF_SENTINEL_QUIET_HOURS_START,
    CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE,
    CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS,
    CONF_SUMMARIZATION_MODEL_PROVIDER,
    CONF_VLM_PROVIDER,
    CONFIG_ENTRY_MINOR_VERSION,
    CONFIG_ENTRY_VERSION,
    DEFAULT_FEATURE_TYPES,
    DOMAIN,
    FEATURE_CATEGORY_MAP,
    FEATURE_DEFS,
    MODEL_CATEGORY_SPECS,
    RECOMMENDED_OLLAMA_URL,
    RECOMMENDED_OPENAI_CHAT_MODEL,
    RECOMMENDED_OPENAI_COMPATIBLE_EMBEDDING_DIMS,
    RECOMMENDED_OPENAI_EMBEDDING_MODEL,
    RECOMMENDED_SENTINEL_QUIET_HOURS_SEVERITIES,
    SUBENTRY_TYPE_DATABASE,
    SUBENTRY_TYPE_FEATURE,
    SUBENTRY_TYPE_MODEL_PROVIDER,
    SUBENTRY_TYPE_SENTINEL,
    SUBENTRY_TYPE_STT_PROVIDER,
    SUBENTRY_TYPE_TTS_PROVIDER,
)
from custom_components.home_generative_agent.core.db_utils import db_client_keepalives
from custom_components.home_generative_agent.core.subentry_resolver import (
    _model_name_fits,
    build_model_deployments,
    legacy_model_provider_configs,
    resolve_fallback_chains,
    resolve_model_provider_configs,
    resolve_runtime_options,
)
from custom_components.home_generative_agent.core.subentry_types import (
    ModelProviderConfig,
    ProviderType,
)
from custom_components.home_generative_agent.core.utils import (
    CannotConnectError,
    InvalidAuthError,
)
from custom_components.home_generative_agent.flows import (
    feature_subentry_flow as feature_flow_module,
)
from custom_components.home_generative_agent.flows.feature_subentry_flow import (
    FeatureSubentryFlow,
)
from custom_components.home_generative_agent.flows.feature_subentry_flow import (
    _provider_options as _feature_provider_options,
)
from custom_components.home_generative_agent.flows.model_provider_subentry_flow import (
    ModelProviderSubentryFlow,
)
from custom_components.home_generative_agent.flows.sentinel_subentry_flow import (
    _FIELD_EXCLUDE_ALL_ENTITIES,
    SentinelSubentryFlow,
    _default_payload,
    _merge_rule_entity_exclusions,
    _quiet_hour_str,
    _rule_entity_exclusions_advanced_json,
    _rule_entity_exclusions_all_list,
)
from custom_components.home_generative_agent.flows.stt_provider_subentry_flow import (
    SttProviderSubentryFlow,
)
from custom_components.home_generative_agent.flows.tts_provider_subentry_flow import (
    TtsProviderSubentryFlow,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant


_ASYNC_MIGRATE_ATTR = "async_migrate_entry"
async_migrate_entry = cast(
    "Any",
    getattr(hga_component, _ASYNC_MIGRATE_ATTR),
)


class DummySubentry:
    """Simple stand-in for ConfigSubentry."""

    def __init__(
        self,
        subentry_id: str,
        subentry_type: str,
        title: str,
        data: dict[str, Any],
    ) -> None:
        """Initialize dummy subentry."""
        self.subentry_id = subentry_id
        self.subentry_type = subentry_type
        self.title = title
        self.data: dict[str, Any] = data


class DummyEntry:
    """Simple stand-in for ConfigEntry used in unit tests."""

    def __init__(
        self, data: dict[str, Any] | None = None, options: dict[str, Any] | None = None
    ) -> None:
        """Initialize dummy entry."""
        self.entry_id = "entry1"
        self.domain = DOMAIN
        self.data: dict[str, Any] = data or {}
        self.options: dict[str, Any] = options or {}
        self.subentries: dict[str, DummySubentry] = {}
        self.version = CONFIG_ENTRY_VERSION


def _patch_entry(flow: Any, entry: DummyEntry) -> None:
    """Attach hass/entry to a subentry flow."""
    flow._get_entry = lambda: entry  # type: ignore[attr-defined]
    flow._source = "user"
    flow.context = {"source": "user"}


def test_supported_subentry_types() -> None:
    """Ensure all subentry flow types are registered."""
    entry = MockConfigEntry(domain=DOMAIN, title="Home Generative Agent")
    supported = HomeGenerativeAgentConfigFlow.async_get_supported_subentry_types(entry)
    assert set(supported) == {
        SUBENTRY_TYPE_MODEL_PROVIDER,
        SUBENTRY_TYPE_FEATURE,
        SUBENTRY_TYPE_STT_PROVIDER,
        SUBENTRY_TYPE_TTS_PROVIDER,
        SUBENTRY_TYPE_SENTINEL,
    }


def _make_stt_flow(hass: HomeAssistant, entry: DummyEntry) -> SttProviderSubentryFlow:
    """Build an STT subentry flow with the usual test doubles attached."""
    flow = SttProviderSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
    }
    flow.async_create_entry = lambda **kwargs: {  # type: ignore[assignment]
        "type": "create_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }
    flow.async_update_and_abort = lambda *_args, **kwargs: {  # type: ignore[assignment]
        "type": "update_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)
    return flow


def _make_tts_flow(hass: HomeAssistant, entry: DummyEntry) -> TtsProviderSubentryFlow:
    """Build a TTS subentry flow with the usual test doubles attached."""
    flow = TtsProviderSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
    }
    flow.async_create_entry = lambda **kwargs: {  # type: ignore[assignment]
        "type": "create_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }
    flow.async_update_and_abort = lambda *_args, **kwargs: {  # type: ignore[assignment]
        "type": "update_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)
    return flow


def _schema_marker(form: Any, field: str) -> Any:
    """Return the voluptuous marker for a field of a shown form's schema."""
    for key in form["data_schema"].schema:
        if getattr(key, "schema", None) == field:
            return key
    msg = f"field {field} not in schema"
    raise AssertionError(msg)


@pytest.mark.asyncio
async def test_stt_provider_flow_reuses_openai_provider(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """STT flow can reuse an existing OpenAI model provider."""
    entry = DummyEntry()
    openai_provider = DummySubentry(
        "openai1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM OpenAI",
        {"provider_type": "openai", "settings": {"api_key": "sk-reused"}},
    )
    entry.subentries[openai_provider.subentry_id] = openai_provider

    flow = _make_stt_flow(hass, entry)

    async def _noop_validate(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.openai_compatible_endpoint.validate_openai_key",
        _noop_validate,
    )

    first = await flow.async_step_user()
    assert first.get("type") == "form"

    second = await flow.async_step_provider(
        {"provider_type": "openai", "name": "STT - OpenAI"}
    )
    assert second.get("type") == "form"

    third = await flow.async_step_credentials(
        {"openai_provider_subentry_id": "openai1"}
    )
    assert third.get("type") == "form"

    result = await flow.async_step_model({"model_name": "whisper-1"})
    assert result.get("type") == "create_entry"
    result_data = result.get("data")
    assert result_data is not None
    assert result_data["provider_type"] == "openai"
    assert result_data["settings"]["openai_provider_subentry_id"] == "openai1"
    assert result_data["settings"]["api_key"] is None


@pytest.mark.asyncio
async def test_stt_provider_flow_uses_separate_key(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """STT flow stores a separate API key when no providers exist."""
    entry = DummyEntry()
    flow = _make_stt_flow(hass, entry)

    async def _noop_validate(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.openai_compatible_endpoint.validate_openai_key",
        _noop_validate,
    )

    first = await flow.async_step_user()
    assert first.get("type") == "form"

    second = await flow.async_step_provider(
        {"provider_type": "openai", "name": "STT - OpenAI"}
    )
    assert second.get("type") == "form"

    third = await flow.async_step_credentials({"api_key": "sk-separate"})
    assert third.get("type") == "form"

    result = await flow.async_step_model({"model_name": "gpt-4o-mini-transcribe"})
    assert result.get("type") == "create_entry"
    result_data = result.get("data")
    assert result_data is not None
    assert result_data["settings"]["api_key"] == "sk-separate"
    assert result_data["settings"]["openai_provider_subentry_id"] is None


@pytest.mark.asyncio
async def test_stt_provider_flow_local_keyless(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local STT flow stores a normalized base URL and no key or linked provider."""
    flow = _make_stt_flow(hass, DummyEntry())
    validated: list[tuple[str, str | None]] = []

    async def _noop_validate(
        _hass: Any,
        base_url: str,
        _api_key: str | None = None,
        _timeout_s: float = 10.0,
        *,
        capability_path: str | None = None,
    ) -> None:
        validated.append((base_url, capability_path))

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.openai_compatible_endpoint.validate_openai_compatible_url",
        _noop_validate,
    )

    second = await flow.async_step_provider(
        {"provider_type": "local", "name": "STT - Local"}
    )
    assert second.get("type") == "form"

    # Entered without /v1 on purpose: normalization must add it.
    third = await flow.async_step_credentials({"base_url": "http://ollama-box:8000"})
    assert third.get("type") == "form"
    # STT falls back to its own route, not the TTS one (issue #648).
    assert validated == [("http://ollama-box:8000/v1", "/audio/transcriptions")]

    result = await flow.async_step_model(
        {"model_name": "deepdml/faster-whisper-large-v3-turbo-ct2"}
    )
    assert result.get("type") == "create_entry"
    result_data = result.get("data")
    assert result_data is not None
    assert result_data["provider_type"] == "local"
    assert result_data["settings"]["base_url"] == "http://ollama-box:8000/v1"
    assert result_data["settings"]["api_key"] is None
    assert result_data["settings"]["openai_provider_subentry_id"] is None
    assert (
        result_data["model"]["model_name"]
        == "deepdml/faster-whisper-large-v3-turbo-ct2"
    )


@pytest.mark.asyncio
async def test_stt_provider_flow_local_unreachable_server(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreachable local server keeps the user on the credentials form."""
    flow = _make_stt_flow(hass, DummyEntry())

    async def _fail_validate(*_args: Any, **_kwargs: Any) -> None:
        raise CannotConnectError

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.openai_compatible_endpoint.validate_openai_compatible_url",
        _fail_validate,
    )

    await flow.async_step_provider({"provider_type": "local", "name": "STT - Local"})
    result = await flow.async_step_credentials({"base_url": "http://down-box:8000"})
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "cannot_connect"
    # The re-shown form keeps what was just typed — retrying against a booting
    # server must not demand retyping the URL.
    assert _schema_marker(result, "base_url").default() == "http://down-box:8000"


@pytest.mark.asyncio
async def test_stt_provider_flow_add_local_replaces_stale_default_name(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Adding a local provider without editing the pre-filled name gets the local name.

    The provider form renders before the dropdown is touched, so it pre-fills
    the default type's name ("STT - OpenAI"); submitting that unchanged for a
    local provider must not label the local backend as OpenAI in the Assist
    pipeline dropdown. A name the user actually typed still survives.
    """
    flow = _make_stt_flow(hass, DummyEntry())

    async def _noop_validate(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.openai_compatible_endpoint.validate_openai_compatible_url",
        _noop_validate,
    )

    await flow.async_step_provider({"provider_type": "local", "name": "STT - OpenAI"})
    await flow.async_step_credentials({"base_url": "http://box:8000"})
    result = await flow.async_step_model({"model_name": "some/whisper"})
    assert result.get("type") == "create_entry"
    assert result.get("title") == "STT - Local"
    result_data = result.get("data")
    assert result_data is not None
    assert result_data["name"] == "STT - Local"

    # A deliberately typed name is kept verbatim.
    flow = _make_stt_flow(hass, DummyEntry())
    await flow.async_step_provider({"provider_type": "local", "name": "Garage Whisper"})
    await flow.async_step_credentials({"base_url": "http://box:8000"})
    result = await flow.async_step_model({"model_name": "some/whisper"})
    assert result.get("title") == "Garage Whisper"


async def test_stt_provider_flow_same_type_reconfigure_keeps_stored_name(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Changing only the URL of an existing local entry never renames it.

    An entry stored as "STT - OpenAI" by the old add-flow pre-fill wart keeps
    that label on a same-type reconfigure; the stale-default rule applies to
    adds and type switches only, so an entity name and pipeline label never
    change behind the user's back.
    """
    entry = DummyEntry()
    entry.subentries["stt1"] = DummySubentry(
        "stt1",
        SUBENTRY_TYPE_STT_PROVIDER,
        "STT - OpenAI",
        {
            "provider_type": "local",
            "name": "STT - OpenAI",
            "settings": {
                "base_url": "http://old:8000/v1",
                "api_key": None,
                "openai_provider_subentry_id": None,
            },
            "model": {"model_name": "some/whisper"},
        },
    )
    flow = _make_stt_flow(hass, entry)
    cast("Any", flow)._subentry_id = "stt1"

    async def _noop_validate(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.openai_compatible_endpoint.validate_openai_compatible_url",
        _noop_validate,
    )
    await flow.async_step_user()
    await flow.async_step_provider({"provider_type": "local", "name": "STT - OpenAI"})
    await flow.async_step_credentials({"base_url": "http://new:8000"})
    result = await flow.async_step_model({"model_name": "some/whisper"})
    assert result.get("type") == "update_entry"
    assert result.get("title") == "STT - OpenAI"


async def test_stt_provider_flow_switch_to_local_resets_openai_state(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Reconfiguring openai -> local carries no key, model, or stale title across.

    The stored OpenAI secret must never prefill the local server's optional key
    field (it would be sent as a bearer token to a plaintext LAN endpoint), the
    OpenAI model name must not become the local default, and an untouched
    pre-filled name must follow the new provider type.
    """
    entry = DummyEntry()
    entry.subentries["stt1"] = DummySubentry(
        "stt1",
        SUBENTRY_TYPE_STT_PROVIDER,
        "STT - OpenAI",
        {
            "provider_type": "openai",
            "name": "STT - OpenAI",
            "settings": {
                "api_key": "sk-proj-real",
                "openai_provider_subentry_id": None,
            },
            "model": {"model_name": "gpt-4o-mini-transcribe"},
        },
    )
    flow = _make_stt_flow(hass, entry)
    cast("Any", flow)._subentry_id = "stt1"

    async def _noop_validate(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.openai_compatible_endpoint.validate_openai_compatible_url",
        _noop_validate,
    )

    first = await flow.async_step_user()
    assert first.get("type") == "form"

    # Submit the pre-filled name untouched, as a user tabbing past it would.
    second = await flow.async_step_provider(
        {"provider_type": "local", "name": "STT - OpenAI"}
    )
    assert second.get("type") == "form"
    key_marker = _schema_marker(second, "api_key")
    assert key_marker.default() == ""
    assert (key_marker.description or {}).get("suggested_value") is None

    third = await flow.async_step_credentials({"base_url": "http://box:8000"})
    assert third.get("type") == "form"
    assert _schema_marker(third, "model_name").default() == (
        "deepdml/faster-whisper-large-v3-turbo-ct2"
    )

    result = await flow.async_step_model(
        {"model_name": "deepdml/faster-whisper-large-v3-turbo-ct2"}
    )
    assert result.get("type") == "update_entry"
    result_data = result.get("data")
    assert result_data is not None
    assert result_data["provider_type"] == "local"
    assert result_data["name"] == "STT - Local"
    assert result_data["settings"] == {
        "base_url": "http://box:8000/v1",
        "api_key": None,
        "openai_provider_subentry_id": None,
    }


_ENDPOINT_MODULE = (
    "custom_components.home_generative_agent.flows.openai_compatible_endpoint"
)


async def test_tts_provider_flow_reuses_openai_provider(hass: HomeAssistant) -> None:
    """Linking an OpenAI model provider stores its id and blanks the key."""
    entry = DummyEntry()
    entry.subentries["openai1"] = DummySubentry(
        "openai1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "OpenAI",
        {"provider_type": "openai", "settings": {"api_key": "sk-shared"}},
    )
    flow = _make_tts_flow(hass, entry)

    second = await flow.async_step_provider({"provider_type": "openai"})
    assert second.get("type") == "form"
    assert _schema_marker(second, "openai_provider_subentry_id").default() == "openai1"

    third = await flow.async_step_credentials(
        {"openai_provider_subentry_id": "openai1", "api_key": "ignored"}
    )
    assert third.get("type") == "form"
    assert _schema_marker(third, "model_name").default() == "gpt-realtime-2.1-mini"
    assert _schema_marker(third, "voice").default() == "marin"

    # Display-cased voice (as the entity itself advertises it) is normalized.
    result = await flow.async_step_model(
        {"model_name": "gpt-4o-mini-tts", "voice": "Nova", "speed": 1.1}
    )
    assert result.get("type") == "create_entry"
    assert result.get("title") == "TTS - OpenAI"
    data = result.get("data")
    assert data is not None
    assert data["provider_type"] == "openai"
    assert data["settings"] == {
        "openai_provider_subentry_id": "openai1",
        "api_key": None,
    }
    assert data["model"] == {
        "model_name": "gpt-4o-mini-tts",
        "voice": "nova",
        "speed": 1.1,
        "instructions": None,
    }


async def test_tts_provider_flow_uses_separate_key(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A separate OpenAI key is validated and stored without a provider link."""
    flow = _make_tts_flow(hass, DummyEntry())
    validated: list[str] = []

    async def _validate(_hass: Any, api_key: str, *_a: Any, **_k: Any) -> None:
        validated.append(api_key)

    monkeypatch.setattr(f"{_ENDPOINT_MODULE}.validate_openai_key", _validate)

    await flow.async_step_provider({"provider_type": "openai", "name": "Speaker"})
    third = await flow.async_step_credentials({"api_key": "sk-separate"})
    assert third.get("type") == "form"
    assert validated == ["sk-separate"]

    result = await flow.async_step_model(
        {"model_name": "tts-1", "voice": "", "instructions": "Warm and slow."}
    )
    assert result.get("type") == "create_entry"
    assert result.get("title") == "Speaker"
    data = result.get("data")
    assert data is not None
    assert data["settings"] == {
        "api_key": "sk-separate",
        "openai_provider_subentry_id": None,
    }
    # A blank voice falls back to the provider's recommended voice; a blank
    # speed to the default; instructions are stored even for tts-1 (the
    # runtime, not the flow, decides whether the model accepts them).
    assert data["model"] == {
        "model_name": "tts-1",
        "voice": "marin",
        "speed": 1.0,
        "instructions": "Warm and slow.",
    }


async def test_tts_provider_flow_openai_invalid_key(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected key redisplays the credentials form with invalid_auth."""
    flow = _make_tts_flow(hass, DummyEntry())

    async def _reject(*_args: Any, **_kwargs: Any) -> None:
        raise InvalidAuthError

    monkeypatch.setattr(f"{_ENDPOINT_MODULE}.validate_openai_key", _reject)
    await flow.async_step_provider({"provider_type": "openai"})
    result = await flow.async_step_credentials({"api_key": "sk-bad"})
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_auth"


async def test_tts_provider_flow_local_keyless(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local TTS flow stores a normalized base URL and no key or linked provider."""
    flow = _make_tts_flow(hass, DummyEntry())
    validated: list[tuple[str, str | None, str | None]] = []

    async def _validate(
        _hass: Any,
        base_url: str,
        api_key: str | None = None,
        _timeout_s: float = 10.0,
        *,
        capability_path: str | None = None,
    ) -> None:
        validated.append((base_url, api_key, capability_path))

    monkeypatch.setattr(f"{_ENDPOINT_MODULE}.validate_openai_compatible_url", _validate)

    await flow.async_step_provider({"provider_type": "local", "name": "TTS - Local"})
    # Entered without /v1 on purpose: normalization must add it before validation.
    third = await flow.async_step_credentials({"base_url": "speaches-box:8000"})
    assert third.get("type") == "form"
    # The speech route is the fallback probe for TTS-only servers that serve no
    # model catalog (issue #648).
    assert validated == [("http://speaches-box:8000/v1", None, "/audio/speech")]
    assert _schema_marker(third, "model_name").default() == (
        "speaches-ai/Kokoro-82M-v1.0-ONNX"
    )
    assert _schema_marker(third, "voice").default() == "af_heart"

    result = await flow.async_step_model(
        {
            "model_name": "speaches-ai/piper-en_US-hfc_female-medium",
            "voice": "hfc_female",
        }
    )
    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert data["provider_type"] == "local"
    assert data["settings"] == {
        "base_url": "http://speaches-box:8000/v1",
        "api_key": None,
        "openai_provider_subentry_id": None,
    }
    assert data["model"]["model_name"] == "speaches-ai/piper-en_US-hfc_female-medium"
    assert data["model"]["voice"] == "hfc_female"
    assert data["model"]["speed"] == 1.0


async def test_tts_provider_flow_local_unreachable_server_keeps_input(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed connection test redisplays the typed URL, not an empty form."""
    flow = _make_tts_flow(hass, DummyEntry())

    async def _fail(*_args: Any, **_kwargs: Any) -> None:
        raise CannotConnectError

    monkeypatch.setattr(f"{_ENDPOINT_MODULE}.validate_openai_compatible_url", _fail)
    await flow.async_step_provider({"provider_type": "local"})
    result = await flow.async_step_credentials({"base_url": "http://down-box:8000"})
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "cannot_connect"
    assert _schema_marker(result, "base_url").default() == "http://down-box:8000"


async def test_tts_provider_flow_speed_is_clamped(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Out-of-range or garbage speeds are clamped to the API's range or defaulted."""

    async def _noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(f"{_ENDPOINT_MODULE}.validate_openai_compatible_url", _noop)
    for submitted, stored in ((9.0, 4.0), (0.1, 0.25), ("fast", 1.0), (None, 1.0)):
        flow = _make_tts_flow(hass, DummyEntry())
        await flow.async_step_provider({"provider_type": "local"})
        await flow.async_step_credentials({"base_url": "http://box:8000"})
        result = await flow.async_step_model({"model_name": "m", "speed": submitted})
        data = result.get("data")
        assert data is not None
        assert data["model"]["speed"] == stored, submitted


async def test_tts_provider_flow_add_local_replaces_stale_default_name(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Submitting the pre-filled OpenAI name for a local provider yields the local name."""

    async def _noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(f"{_ENDPOINT_MODULE}.validate_openai_compatible_url", _noop)
    flow = _make_tts_flow(hass, DummyEntry())
    await flow.async_step_provider({"provider_type": "local", "name": "TTS - OpenAI"})
    await flow.async_step_credentials({"base_url": "http://box:8000"})
    result = await flow.async_step_model({"model_name": "m"})
    assert result.get("title") == "TTS - Local"


async def test_tts_provider_flow_switch_to_local_resets_openai_state(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reconfiguring openai -> local carries no key, model, voice, or stale title."""
    entry = DummyEntry()
    entry.subentries["tts1"] = DummySubentry(
        "tts1",
        SUBENTRY_TYPE_TTS_PROVIDER,
        "TTS - OpenAI",
        {
            "provider_type": "openai",
            "name": "TTS - OpenAI",
            "settings": {
                "api_key": "sk-proj-real",
                "openai_provider_subentry_id": None,
            },
            "model": {"model_name": "gpt-4o-mini-tts", "voice": "nova", "speed": 1.0},
        },
    )
    flow = _make_tts_flow(hass, entry)
    cast("Any", flow)._subentry_id = "tts1"

    async def _noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(f"{_ENDPOINT_MODULE}.validate_openai_compatible_url", _noop)

    first = await flow.async_step_user()
    assert first.get("type") == "form"
    second = await flow.async_step_provider(
        {"provider_type": "local", "name": "TTS - OpenAI"}
    )
    key_marker = _schema_marker(second, "api_key")
    assert key_marker.default() == ""
    assert (key_marker.description or {}).get("suggested_value") is None

    third = await flow.async_step_credentials({"base_url": "http://box:8000"})
    assert _schema_marker(third, "model_name").default() == (
        "speaches-ai/Kokoro-82M-v1.0-ONNX"
    )
    assert _schema_marker(third, "voice").default() == "af_heart"

    result = await flow.async_step_model(
        {"model_name": "speaches-ai/Kokoro-82M-v1.0-ONNX", "voice": "af_heart"}
    )
    assert result.get("type") == "update_entry"
    data = result.get("data")
    assert data is not None
    assert data["provider_type"] == "local"
    assert data["name"] == "TTS - Local"
    assert data["settings"] == {
        "base_url": "http://box:8000/v1",
        "api_key": None,
        "openai_provider_subentry_id": None,
    }


@pytest.mark.asyncio
async def test_sentinel_subentry_flow_hashes_level_increase_pin(
    hass: HomeAssistant,
) -> None:
    """Sentinel flow stores only the hashed level-increase PIN."""
    entry = DummyEntry()
    flow = SentinelSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
    }
    flow.async_create_entry = lambda **kwargs: {  # type: ignore[assignment]
        "type": "create_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)

    first = await flow.async_step_user()
    assert first.get("type") == "form"

    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            "sentinel_cooldown_minutes": 30,
            "sentinel_entity_cooldown_minutes": 15,
            "sentinel_pending_prompt_ttl_minutes": 240,
            "sentinel_discovery_enabled": False,
            "sentinel_discovery_interval_seconds": 3600,
            "sentinel_discovery_max_records": 200,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: True,
            CONF_CRITICAL_ACTION_PIN: "1234",
        }
    )
    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert CONF_CRITICAL_ACTION_PIN not in data
    assert data[CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE] is True
    assert data[CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH]
    assert data[CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT]


@pytest.mark.asyncio
async def test_model_provider_flow_creates_ollama(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Model provider flow creates an Ollama subentry payload."""
    entry = DummyEntry()
    flow = ModelProviderSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
    }
    flow.async_create_entry = lambda **kwargs: {  # type: ignore[assignment]
        "type": "create_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)

    async def _noop_validate(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.model_provider_subentry_flow.validate_ollama_url",
        _noop_validate,
    )

    first = await flow.async_step_user()
    assert first.get("type") == "form"

    second = await flow.async_step_deployment({"deployment": "edge"})
    assert second.get("type") == "form"

    third = await flow.async_step_provider(
        {"provider_type": "ollama", "name": "Primary Ollama"}
    )
    assert third.get("type") == "form"

    result = await flow.async_step_settings({"base_url": "http://localhost:11434"})
    assert result.get("type") == "create_entry"
    result_data = result.get("data")
    assert result_data is not None
    assert result_data["provider_type"] == "ollama"
    assert "settings" in result_data


@pytest.mark.asyncio
async def test_feature_flow_links_provider(hass: HomeAssistant) -> None:
    """Feature flow saves provider reference."""
    provider = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Primary Ollama",
        {"provider_type": "ollama", "capabilities": ["chat"]},
    )
    feature = DummySubentry(
        "feature1",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {"feature_type": "conversation", "model_provider_id": "prov1"},
    )
    entry = DummyEntry()
    entry.subentries[provider.subentry_id] = provider
    entry.subentries[feature.subentry_id] = feature

    flow = FeatureSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }

    def _update_subentry(
        _entry: DummyEntry,
        subentry: DummySubentry,
        data: Mapping[str, Any],
        title: str | None,
    ) -> None:
        _ = title
        subentry.data = {**subentry.data, **data}

    flow.hass.config_entries.async_update_subentry = (  # type: ignore[assignment]
        _update_subentry
    )
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)
    flow.context["subentry_id"] = feature.subentry_id

    first = await flow.async_step_user()
    assert first.get("type") == "form"
    provider_step = await flow.async_step_conversation({"model_provider_id": "prov1"})
    assert provider_step.get("type") == "form"
    result = await flow.async_step_feature_model({"model_name": "gpt-oss"})
    assert result.get("type") == "abort"
    assert feature.data["model_provider_id"] == "prov1"
    assert feature.data[CONF_FEATURE_MODEL][CONF_FEATURE_MODEL_NAME] == "gpt-oss"
    # Saved with the assignment, so it is there if the provider is deleted
    # before the next setup (#1216).
    assert feature.data["model_provider_deployment"] == "edge"


def test_resolve_runtime_options_prefers_subentries() -> None:
    """Subentries should override legacy options when present."""
    provider = DummySubentry(
        "provider1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Primary Ollama",
        {
            "provider_type": "ollama",
            "capabilities": ["chat", "vlm", "summarization", "embedding"],
            "settings": {"base_url": "http://ollama:11434"},
        },
    )
    feature = DummySubentry(
        "feature1",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {
            "feature_type": "conversation",
            "model_provider_id": "provider1",
            "name": "Conversation",
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "chat-ollama"},
        },
    )
    entry = DummyEntry()
    entry.subentries = {
        provider.subentry_id: provider,
        feature.subentry_id: feature,
    }

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_CHAT_MODEL_PROVIDER] == "ollama"
    assert options[CONF_OLLAMA_CHAT_MODEL] == "chat-ollama"


def test_legacy_ollama_urls_split_providers() -> None:
    """Legacy Ollama URLs should map to separate providers when they differ."""
    entry = DummyEntry(
        options={
            CONF_OLLAMA_URL: "http://ollama-base:11434",
            CONF_OLLAMA_CHAT_URL: "http://ollama-chat:11434",
            CONF_OLLAMA_VLM_URL: "http://ollama-vlm:11434",
            CONF_OLLAMA_SUMMARIZATION_URL: "http://ollama-sum:11434",
        }
    )

    providers = legacy_model_provider_configs(
        cast("ConfigEntry[Any]", entry), entry.options
    )
    ollama_providers = [
        provider
        for provider in providers.values()
        if provider.provider_type == "ollama"
    ]
    expected_provider_count = 3
    assert len(ollama_providers) == expected_provider_count
    assert any(
        provider.data["settings"]["base_url"] == "http://ollama-chat:11434"
        and "chat" in provider.capabilities
        and "embedding" in provider.capabilities
        for provider in ollama_providers
    )
    assert any(
        provider.data["settings"]["base_url"] == "http://ollama-vlm:11434"
        and provider.capabilities == {"vlm"}
        for provider in ollama_providers
    )
    assert any(
        provider.data["settings"]["base_url"] == "http://ollama-sum:11434"
        and provider.capabilities == {"summarization"}
        for provider in ollama_providers
    )

    # Only the migration reads them: an entry with no Model Provider subentry
    # gets no provider from its legacy options at runtime (#1118).
    assert resolve_model_provider_configs(entry, entry.options) == {}  # type: ignore[arg-type]
    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert CONF_CHAT_MODEL_PROVIDER not in options
    assert CONF_VLM_PROVIDER not in options
    assert CONF_SUMMARIZATION_MODEL_PROVIDER not in options


def test_resolve_runtime_options_no_sentinel_subentry_disables_sentinel() -> None:
    """When no Sentinel subentry exists, CONF_SENTINEL_ENABLED must be False."""
    entry = DummyEntry(options={})
    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_SENTINEL_ENABLED] is False


def test_resolve_runtime_options_prefers_sentinel_subentry() -> None:
    """Sentinel subentry should override legacy sentinel option keys."""
    sentinel_interval = 120
    entry = DummyEntry(
        options={
            CONF_SENTINEL_ENABLED: False,
            CONF_SENTINEL_INTERVAL_SECONDS: 999,
            CONF_EXPLAIN_ENABLED: False,
        }
    )
    sentinel = DummySubentry(
        "sentinel1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: sentinel_interval,
            CONF_EXPLAIN_ENABLED: True,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: True,
            CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH: "hash",
            CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT: "salt",
        },
    )
    entry.subentries[sentinel.subentry_id] = sentinel

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_SENTINEL_ENABLED] is True
    assert options[CONF_SENTINEL_INTERVAL_SECONDS] == sentinel_interval
    assert options[CONF_EXPLAIN_ENABLED] is True
    assert options[CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE] is True
    assert options[CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH] == "hash"
    assert options[CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT] == "salt"


def test_resolve_runtime_options_propagates_exclusions_and_thresholds() -> None:
    """Exclusions and appliance thresholds flow from subentry data to options."""
    exclusions = {"appliance_power_duration": ["sensor.ac_power"]}
    entry = DummyEntry(options={})
    sentinel = DummySubentry(
        "sentinel1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: exclusions,
            CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W: 500.0,
            CONF_SENTINEL_APPLIANCE_DURATION_MIN: 180,
        },
    )
    entry.subentries[sentinel.subentry_id] = sentinel

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS] == exclusions
    assert options[CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W] == 500.0
    assert options[CONF_SENTINEL_APPLIANCE_DURATION_MIN] == 180

    # Without the keys in subentry data, defaults apply.
    sentinel.data.pop(CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS)
    sentinel.data.pop(CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W)
    sentinel.data.pop(CONF_SENTINEL_APPLIANCE_DURATION_MIN)
    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS] == {}
    assert options[CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W] == 100.0
    assert options[CONF_SENTINEL_APPLIANCE_DURATION_MIN] == 60


def test_resolve_runtime_options_sentinel_notify_fallback() -> None:
    """Sentinel notify service should override global only when explicitly set."""
    entry = DummyEntry(options={CONF_NOTIFY_SERVICE: "notify.mobile_app_global"})
    sentinel = DummySubentry(
        "sentinel1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_NOTIFY_SERVICE: "notify.mobile_app_sentinel",
        },
    )
    entry.subentries[sentinel.subentry_id] = sentinel

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_NOTIFY_SERVICE] == "notify.mobile_app_sentinel"

    sentinel.data.pop(CONF_NOTIFY_SERVICE)
    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_NOTIFY_SERVICE] == "notify.mobile_app_global"


@pytest.mark.asyncio
async def test_migration_creates_provider_and_feature_subentries(
    hass: HomeAssistant,
) -> None:
    """Migration should add provider and feature subentries from legacy options."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        version=2,
        data={},
        options={
            CONF_API_KEY: "sk-key",
            CONF_CHAT_MODEL_PROVIDER: "openai",
            CONF_VLM_PROVIDER: "openai",
            CONF_SUMMARIZATION_MODEL_PROVIDER: "openai",
            CONF_DB_NAME: "db",
            CONF_DB_PARAMS: [],
            CONF_USERNAME: "user",
            CONF_PASSWORD: "pass",
            CONF_HOST: "localhost",
        },
    )
    entry.add_to_hass(hass)

    assert await async_migrate_entry(hass, entry)
    providers = [
        s
        for s in entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_MODEL_PROVIDER
    ]
    features = [
        s for s in entry.subentries.values() if s.subentry_type == SUBENTRY_TYPE_FEATURE
    ]
    sentinel = [
        s
        for s in entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_SENTINEL
    ]
    assert providers
    assert features
    assert sentinel
    assert entry.version == CONFIG_ENTRY_VERSION


# ---------------------------------------------------------------------------
# openai_compatible provider tests
# ---------------------------------------------------------------------------


def _make_compat_flow(hass: Any, entry: DummyEntry) -> ModelProviderSubentryFlow:
    """Return a ModelProviderSubentryFlow wired up for testing."""
    flow = ModelProviderSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
    }
    flow.async_create_entry = lambda **kwargs: {  # type: ignore[assignment]
        "type": "create_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)
    return flow


@pytest.mark.asyncio
async def test_model_provider_flow_creates_openai_compatible(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Model provider flow creates an openai_compatible subentry with base_url and api_key."""
    entry = DummyEntry()
    flow = _make_compat_flow(hass, entry)

    async def _noop_validate(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.model_provider_subentry_flow.validate_openai_compatible_url",
        _noop_validate,
    )

    first = await flow.async_step_user()
    assert first.get("type") == "form"

    second = await flow.async_step_deployment({"deployment": "edge"})
    assert second.get("type") == "form"

    third = await flow.async_step_provider(
        {"provider_type": "openai_compatible", "name": "Edge-LLM OpenAI Compatible"}
    )
    assert third.get("type") == "form"

    result = await flow.async_step_settings(
        {"base_url": "http://localhost:8000", CONF_API_KEY: "sk-local"}
    )
    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert data["provider_type"] == "openai_compatible"
    assert data["deployment"] == "edge"
    settings = data["settings"]
    assert settings["base_url"] == "http://localhost:8000"
    assert settings["api_key"] == "sk-local"


@pytest.mark.asyncio
async def test_model_provider_flow_openai_compatible_defaults_api_key(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """openai_compatible flow stores 'none' when no api_key is supplied."""
    entry = DummyEntry()
    flow = _make_compat_flow(hass, entry)

    async def _noop_validate(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.model_provider_subentry_flow.validate_openai_compatible_url",
        _noop_validate,
    )

    await flow.async_step_deployment({"deployment": "edge"})
    await flow.async_step_provider({"provider_type": "openai_compatible"})

    # Omit api_key entirely — should default to "none"
    result = await flow.async_step_settings({"base_url": "http://vllm:8000"})
    assert result.get("type") == "create_entry"
    result_data = result.get("data")
    assert result_data is not None
    assert result_data["settings"]["api_key"] == "none"


@pytest.mark.asyncio
async def test_model_provider_flow_openai_compatible_cannot_connect(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation failure shows cannot_connect error and re-displays the form."""
    entry = DummyEntry()
    flow = _make_compat_flow(hass, entry)

    async def _raise_connect(*_args: Any, **_kwargs: Any) -> None:
        raise CannotConnectError

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.model_provider_subentry_flow.validate_openai_compatible_url",
        _raise_connect,
    )

    await flow.async_step_deployment({"deployment": "edge"})
    await flow.async_step_provider({"provider_type": "openai_compatible"})

    result = await flow.async_step_settings({"base_url": "http://bad-host:8000"})
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "cannot_connect"


@pytest.mark.asyncio
async def test_model_provider_flow_openai_compatible_invalid_auth(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation 401 shows invalid_auth error and re-displays the form."""
    entry = DummyEntry()
    flow = _make_compat_flow(hass, entry)

    async def _raise_auth(*_args: Any, **_kwargs: Any) -> None:
        raise InvalidAuthError

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.model_provider_subentry_flow.validate_openai_compatible_url",
        _raise_auth,
    )

    await flow.async_step_deployment({"deployment": "edge"})
    await flow.async_step_provider({"provider_type": "openai_compatible"})

    result = await flow.async_step_settings(
        {"base_url": "http://vllm:8000", CONF_API_KEY: "bad-key"}
    )
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_auth"


def test_model_provider_flow_openai_compatible_only_in_edge() -> None:
    """openai_compatible must appear in edge options but NOT in cloud options."""
    flow = ModelProviderSubentryFlow()

    flow._deployment = "edge"
    edge_values = [opt["value"] for opt in flow._provider_options()]
    assert "openai_compatible" in edge_values
    assert "ollama" in edge_values
    assert "openai" not in edge_values  # openai is cloud-only

    flow._deployment = "cloud"
    cloud_values = [opt["value"] for opt in flow._provider_options()]
    assert "openai_compatible" not in cloud_values
    assert "openai" in cloud_values
    assert "gemini" in cloud_values


def test_resolve_runtime_options_openai_compatible() -> None:
    """openai_compatible subentry propagates base_url and api_key into runtime options."""
    provider = DummySubentry(
        "compat1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Edge-LLM OpenAI Compatible",
        {
            "provider_type": "openai_compatible",
            "capabilities": ["chat", "vlm", "summarization", "embedding"],
            "settings": {
                "base_url": "http://localhost:8000",
                "api_key": "sk-local",
            },
        },
    )
    feature = DummySubentry(
        "feature1",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {
            "feature_type": "conversation",
            "model_provider_id": "compat1",
            "name": "Conversation",
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "gpt-4o"},
        },
    )
    entry = DummyEntry()
    entry.subentries = {
        provider.subentry_id: provider,
        feature.subentry_id: feature,
    }

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_CHAT_MODEL_PROVIDER] == "openai_compatible"
    assert options[CONF_OPENAI_COMPATIBLE_BASE_URL] == "http://localhost:8000"
    assert options[CONF_OPENAI_COMPATIBLE_API_KEY] == "sk-local"


def test_provider_capabilities_includes_openai_compatible() -> None:
    """MODEL_CATEGORY_SPECS includes openai_compatible in all four model categories."""
    for category in ("chat", "vlm", "summarization", "embedding"):
        spec = MODEL_CATEGORY_SPECS[category]
        assert "openai_compatible" in spec["providers"], (
            f"openai_compatible missing from {category} providers"
        )
        assert "openai_compatible" in spec["recommended_models"], (
            f"openai_compatible missing from {category} recommended_models"
        )
        assert "openai_compatible" in spec["model_keys"], (
            f"openai_compatible missing from {category} model_keys"
        )


def test_vlm_ollama_supported_models() -> None:
    """Curated Ollama VLM options include the tested models (issue #469)."""
    vlm_ollama = MODEL_CATEGORY_SPECS["vlm"]["providers"]["ollama"]
    assert "qwen2.5vl:7b" in vlm_ollama
    assert "qwen3-vl:8b" in vlm_ollama
    assert "gemma3:4b" in vlm_ollama
    recommended = MODEL_CATEGORY_SPECS["vlm"]["recommended_models"]["ollama"]
    assert recommended in vlm_ollama


# ---------------------------------------------------------------------------
# Sentinel subentry — daily digest fields (Fix 4)
# ---------------------------------------------------------------------------


def test_sentinel_default_payload_contains_digest_keys() -> None:
    """_default_payload() includes both daily digest keys with non-empty defaults."""
    payload = _default_payload()
    assert CONF_SENTINEL_DAILY_DIGEST_ENABLED in payload
    assert CONF_SENTINEL_DAILY_DIGEST_TIME in payload
    # Default time must be a non-empty HH:MM:SS string.
    assert isinstance(payload[CONF_SENTINEL_DAILY_DIGEST_TIME], str)
    assert len(payload[CONF_SENTINEL_DAILY_DIGEST_TIME]) > 0


def test_sentinel_schema_contains_digest_fields(hass: Any) -> None:
    """_schema() includes both daily digest selectors."""
    flow = SentinelSubentryFlow()
    flow.hass = hass
    schema = flow._schema(_default_payload())
    schema_keys = {str(k) for k in schema.schema}
    assert CONF_SENTINEL_DAILY_DIGEST_ENABLED in schema_keys
    assert CONF_SENTINEL_DAILY_DIGEST_TIME in schema_keys


@pytest.mark.asyncio
async def test_sentinel_subentry_flow_accepts_digest_fields(hass: Any) -> None:
    """Sentinel flow stores digest fields when provided in user_input."""
    entry = DummyEntry()
    flow = SentinelSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
    }
    flow.async_create_entry = lambda **kwargs: {  # type: ignore[assignment]
        "type": "create_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            "sentinel_cooldown_minutes": 30,
            "sentinel_entity_cooldown_minutes": 15,
            "sentinel_pending_prompt_ttl_minutes": 240,
            "sentinel_discovery_enabled": False,
            "sentinel_discovery_interval_seconds": 3600,
            "sentinel_discovery_max_records": 200,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_DAILY_DIGEST_ENABLED: True,
            CONF_SENTINEL_DAILY_DIGEST_TIME: "07:30:00",
        }
    )
    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert data[CONF_SENTINEL_DAILY_DIGEST_ENABLED] is True
    assert data[CONF_SENTINEL_DAILY_DIGEST_TIME] == "07:30:00"


def test_sentinel_default_payload_contains_camera_entry_links() -> None:
    """_default_payload() includes sentinel_camera_entry_links as an empty dict."""
    payload = _default_payload()
    assert CONF_SENTINEL_CAMERA_ENTRY_LINKS in payload
    assert payload[CONF_SENTINEL_CAMERA_ENTRY_LINKS] == {}


def test_sentinel_schema_contains_camera_entry_links(hass: Any) -> None:
    """_schema() includes the sentinel_camera_entry_links text selector."""
    flow = SentinelSubentryFlow()
    flow.hass = hass
    schema = flow._schema(_default_payload())
    schema_keys = {str(k) for k in schema.schema}
    assert CONF_SENTINEL_CAMERA_ENTRY_LINKS in schema_keys


@pytest.mark.asyncio
async def test_sentinel_flow_camera_entry_links_valid_json(hass: Any) -> None:
    """Flow parses a valid JSON string into a dict for sentinel_camera_entry_links."""
    entry = DummyEntry()
    flow = SentinelSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
    }
    flow.async_create_entry = lambda **kwargs: {  # type: ignore[assignment]
        "type": "create_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_CAMERA_ENTRY_LINKS: '{"camera.driveway": ["lock.front_door"]}',
        }
    )
    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert data[CONF_SENTINEL_CAMERA_ENTRY_LINKS] == {
        "camera.driveway": ["lock.front_door"]
    }


@pytest.mark.asyncio
async def test_sentinel_flow_camera_entry_links_invalid_json(hass: Any) -> None:
    """Flow returns an error for malformed sentinel_camera_entry_links JSON."""
    entry = DummyEntry()
    flow = SentinelSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
    }
    flow.async_create_entry = lambda **kwargs: {  # type: ignore[assignment]
        "type": "create_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_CAMERA_ENTRY_LINKS: "not valid json {{",
        }
    )
    assert result is not None
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_camera_entry_links"


@pytest.mark.asyncio
async def test_sentinel_flow_camera_entry_links_wrong_structure(hass: Any) -> None:
    """Flow returns an error when sentinel_camera_entry_links is not dict[str, list[str]]."""
    entry = DummyEntry()
    flow = SentinelSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
    }
    flow.async_create_entry = lambda **kwargs: {  # type: ignore[assignment]
        "type": "create_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            # Value is a string, not a list — wrong structure.
            CONF_SENTINEL_CAMERA_ENTRY_LINKS: '{"camera.driveway": "lock.front_door"}',
        }
    )
    assert result is not None
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_camera_entry_links"


def test_sentinel_default_payload_contains_exclusions_and_thresholds() -> None:
    """_default_payload() includes exclusions (empty) and appliance thresholds."""
    payload = _default_payload()
    assert payload[CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS] == {}
    assert payload[CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W] == 100.0
    assert payload[CONF_SENTINEL_APPLIANCE_DURATION_MIN] == 60


def test_sentinel_schema_contains_exclusions_and_threshold_fields(hass: Any) -> None:
    """_schema() includes the exclusions text selector and threshold selectors."""
    flow = SentinelSubentryFlow()
    flow.hass = hass
    schema = flow._schema(_default_payload())
    schema_keys = {str(k) for k in schema.schema}
    assert CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS in schema_keys
    assert CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W in schema_keys
    assert CONF_SENTINEL_APPLIANCE_DURATION_MIN in schema_keys


@pytest.mark.asyncio
async def test_sentinel_flow_rule_entity_exclusions_valid_json(hass: Any) -> None:
    """Flow parses a valid JSON string into a dict for rule entity exclusions."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: (
                '{"appliance_power_duration": ["sensor.ac_power"], '
                '"*": ["sensor.test_bench"]}'
            ),
        }
    )
    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert data[CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS] == {
        "appliance_power_duration": ["sensor.ac_power"],
        "*": ["sensor.test_bench"],
    }


def _settings_input(**overrides: Any) -> dict[str, Any]:
    """Minimal valid settings-step submission, with per-test overrides."""
    return {
        CONF_SENTINEL_ENABLED: True,
        CONF_SENTINEL_INTERVAL_SECONDS: 300,
        CONF_EXPLAIN_ENABLED: False,
        CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
        **overrides,
    }


def test_exclusion_helpers_split_on_entry_shape_not_map_key() -> None:
    """
    Literal all-rules IDs go to the picker; globs stay in the advanced JSON.

    HA's ``EntitySelector`` validates through ``cv.entity_id_or_uuid`` and
    rejects glob patterns, and voluptuous validates a field's ``default``
    even when the field is absent from the submission.  So routing a stored
    ``{"*": ["camera.map_*"]}`` -- which docs/sentinel.md recommends -- into
    the picker would make the settings form unsubmittable, with the offending
    value invisible in both fields.  The split is on entry shape for that
    reason; pin it.
    """
    payload = {
        CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {
            "*": ["camera.map_*", "lock.a"],
            "appliance_power_duration": ["sensor.ac"],
        }
    }
    assert _rule_entity_exclusions_all_list(payload) == ["lock.a"]
    assert json.loads(_rule_entity_exclusions_advanced_json(payload)) == {
        "appliance_power_duration": ["sensor.ac"],
        "*": ["camera.map_*"],
    }


@pytest.mark.parametrize(
    "stored", ["not-a-dict", None, 7, {"*": "lock.a"}, {"*": [1, "lock.a"]}]
)
def test_exclusion_helpers_tolerate_malformed_stored_values(stored: Any) -> None:
    """Hand-edited or corrupt storage must not break form rendering."""
    payload = {CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: stored}
    assert isinstance(_rule_entity_exclusions_all_list(payload), list)
    assert isinstance(json.loads(_rule_entity_exclusions_advanced_json(payload)), dict)


def test_sentinel_schema_contains_exclude_all_entity_picker(hass: Any) -> None:
    """_schema() exposes the all-rules picker as a multi-select EntitySelector."""
    flow = SentinelSubentryFlow()
    flow.hass = hass
    by_name = {str(k): v for k, v in flow._schema(_default_payload()).schema.items()}
    assert _FIELD_EXCLUDE_ALL_ENTITIES in by_name
    selector = by_name[_FIELD_EXCLUDE_ALL_ENTITIES]
    assert isinstance(selector, EntitySelector)
    # multiple=True is what makes the submitted value a list; a single-entity
    # selector would hand the merge a bare string and be silently discarded.
    assert selector.config["multiple"] is True


def test_sentinel_schema_with_stored_glob_still_validates(hass: Any) -> None:
    """
    A stored all-rules glob must not brick the settings form.

    Regression test for the config-flow lockout: voluptuous validates the
    ``default`` of an Optional field even when that field is absent from the
    submission, so a glob reaching the picker rejects *every* submission of
    the whole form, not just that field.
    """
    flow = SentinelSubentryFlow()
    flow.hass = hass
    payload = {
        **_default_payload(),
        CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {"*": ["camera.map_*"]},
    }
    # Must not raise vol.Invalid.
    flow._schema(payload)(
        {CONF_SENTINEL_ENABLED: True, CONF_SENTINEL_INTERVAL_SECONDS: 300}
    )


def test_merge_rule_entity_exclusions_round_trips_losslessly() -> None:
    """Rendering the split fields and resubmitting them unchanged is a no-op."""
    stored = {
        "*": ["camera.map_*", "lock.a"],
        "appliance_power_duration": ["sensor.ac"],
    }
    payload = {CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: stored}
    data = {
        _FIELD_EXCLUDE_ALL_ENTITIES: _rule_entity_exclusions_all_list(payload),
        CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: (
            _rule_entity_exclusions_advanced_json(payload)
        ),
    }
    errors: dict[str, str] = {}
    _merge_rule_entity_exclusions(data, errors)
    assert errors == {}
    assert data[CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS] == stored
    assert _FIELD_EXCLUDE_ALL_ENTITIES not in data


@pytest.mark.parametrize(
    ("picker", "advanced", "expected"),
    [
        # Picker-only: entities land under the all-rules key.
        (["lock.b", "lock.a"], "{}", {"*": ["lock.a", "lock.b"]}),
        # Union with a manually typed "*", sorted and deduplicated.
        (["lock.b", "lock.a"], '{"*": ["lock.a"]}', {"*": ["lock.a", "lock.b"]}),
        # Shrinking the picker removes an entry but keeps the JSON half.
        (
            ["lock.a"],
            '{"rule_x": ["sensor.c"]}',
            {"*": ["lock.a"], "rule_x": ["sensor.c"]},
        ),
        # Clearing the picker drops the key entirely -- no dangling {"*": []}.
        ([], '{"rule_x": ["sensor.c"]}', {"rule_x": ["sensor.c"]}),
        ([], "{}", {}),
        # Globs typed into the advanced field survive an unrelated picker edit.
        (["lock.a"], '{"*": ["camera.map_*"]}', {"*": ["camera.map_*", "lock.a"]}),
        # A non-list picker value is coerced, not crashed on.
        ("lock.oops", "{}", {}),
    ],
)
def test_merge_rule_entity_exclusions_cases(
    picker: Any, advanced: str, expected: dict[str, list[str]]
) -> None:
    """The picker and advanced halves recombine into one map."""
    data = {
        _FIELD_EXCLUDE_ALL_ENTITIES: picker,
        CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: advanced,
    }
    errors: dict[str, str] = {}
    _merge_rule_entity_exclusions(data, errors)
    assert errors == {}
    assert data[CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS] == expected
    # UI-only field: it must never reach persisted subentry data.
    assert _FIELD_EXCLUDE_ALL_ENTITIES not in data


@pytest.mark.parametrize("bad", ["nodots", "a" * 32, "lock." + "x" * 300])
def test_merge_rejects_picker_entries_the_engine_would_drop(bad: str) -> None:
    """
    The picker enforces the same entry rules as the JSON field.

    ``EntitySelector`` accepts a bare entity-registry UUID, which has no dot
    and so is discarded by the engine's parser at load with only a log
    warning.  Rejecting it here keeps the form and the engine in lockstep
    instead of silently persisting an exclusion that never takes effect.
    """
    data = {
        _FIELD_EXCLUDE_ALL_ENTITIES: [bad, "lock.good"],
        CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: "{}",
    }
    errors: dict[str, str] = {}
    _merge_rule_entity_exclusions(data, errors)
    assert errors.get("base") == "invalid_rule_entity_exclusions"


def test_merge_returns_raw_picker_value_for_error_reshow() -> None:
    """
    The merge hands back what it popped, so the caller cannot lose it.

    The error re-show needs the submitted picker list, but the merge pops
    that key.  Returning it removes the statement-order coupling that would
    otherwise silently wipe the user's selection whenever some unrelated
    field failed validation.
    """
    data = {
        _FIELD_EXCLUDE_ALL_ENTITIES: ["lock.a"],
        CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: "not valid json {{",
    }
    errors: dict[str, str] = {}
    assert _merge_rule_entity_exclusions(data, errors) == ["lock.a"]
    assert errors.get("base") == "invalid_rule_entity_exclusions"


@pytest.mark.asyncio
async def test_sentinel_flow_exclude_all_picker_merges_into_star(hass: Any) -> None:
    """End to end: picker entities are stored under the all-rules key."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        _settings_input(
            **{
                _FIELD_EXCLUDE_ALL_ENTITIES: ["lock.panel_phantom", "lock.a"],
                CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: (
                    '{"appliance_power_duration": ["sensor.ac"]}'
                ),
            }
        )
    )

    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert data[CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS] == {
        "appliance_power_duration": ["sensor.ac"],
        "*": ["lock.a", "lock.panel_phantom"],
    }
    assert _FIELD_EXCLUDE_ALL_ENTITIES not in data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bad_field", "expected_error"),
    [
        (
            {CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: "not json {{"},
            "invalid_rule_entity_exclusions",
        ),
        ({CONF_CRITICAL_ACTION_PIN: "abc"}, "invalid_pin"),
    ],
)
async def test_sentinel_flow_error_reshow_restores_picker(
    hass: Any, bad_field: dict[str, Any], expected_error: str
) -> None:
    """An error re-show must not silently drop the submitted picker entities."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        _settings_input(
            **{_FIELD_EXCLUDE_ALL_ENTITIES: ["lock.panel_phantom"]}, **bad_field
        )
    )

    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == expected_error
    schema = cast("vol.Schema", result.get("data_schema"))
    suggested = {
        str(k): k.description.get("suggested_value")
        for k in schema.schema
        if getattr(k, "description", None)
    }
    assert suggested[_FIELD_EXCLUDE_ALL_ENTITIES] == ["lock.panel_phantom"]


@pytest.mark.asyncio
async def test_sentinel_flow_rule_entity_exclusions_invalid_json(hass: Any) -> None:
    """Flow returns an error for malformed rule entity exclusions JSON."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: "not valid json {{",
        }
    )
    assert result is not None
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_rule_entity_exclusions"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_entries",
    [
        '{"*": ["*"]}',  # dot-less: "*" belongs in the type key
        '{"*": ["*.*"]}',  # match-all glob with a dot but no literal char
        '{"camera_entry_unsecured": ["?*.*"]}',  # match-all variant
        '{"*": ["[!.]*.*"]}',  # char-class match-all bypass (PR #483 review, P1)
        f'{{"camera_entry_unsecured": ["camera.{"x" * 300}"]}}',  # overlong
    ],
)
async def test_sentinel_flow_rule_entity_exclusions_invalid_entries(
    hass: Any, bad_entries: str
) -> None:
    """Flow rejects match-all, dot-less, and overlong exclusion entries."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: bad_entries,
        }
    )
    assert result is not None
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_rule_entity_exclusions"


@pytest.mark.asyncio
async def test_sentinel_flow_camera_links_not_exclusion_validated(hass: Any) -> None:
    """Exclusion-entry strictness must not leak into the camera-links field."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            # A dot-less value is nonsense for camera links but must still be
            # accepted: only the exclusions field validates entry shape.
            CONF_SENTINEL_CAMERA_ENTRY_LINKS: '{"camera.driveway": ["nodots"]}',
        }
    )
    assert result is not None
    assert result.get("type") == "create_entry"


@pytest.mark.asyncio
async def test_sentinel_flow_rule_entity_exclusions_wrong_structure(hass: Any) -> None:
    """Flow returns an error when exclusions are not dict[str, list[str]]."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            # Value is a string, not a list — wrong structure.
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: (
                '{"appliance_power_duration": "sensor.ac_power"}'
            ),
        }
    )
    assert result is not None
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_rule_entity_exclusions"


@pytest.mark.asyncio
async def test_sentinel_flow_accepts_appliance_thresholds(hass: Any) -> None:
    """Flow stores appliance threshold fields when provided in user_input."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W: 500,
            CONF_SENTINEL_APPLIANCE_DURATION_MIN: 180,
        }
    )
    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert data[CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W] == 500
    assert data[CONF_SENTINEL_APPLIANCE_DURATION_MIN] == 180


def _quiet_hours_flow(hass: Any) -> tuple[SentinelSubentryFlow, DummyEntry]:
    """Return a Sentinel flow wired with stub form/entry callbacks."""
    entry = DummyEntry()
    flow = SentinelSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
    }
    flow.async_create_entry = lambda **kwargs: {  # type: ignore[assignment]
        "type": "create_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)
    return flow, entry


def test_sentinel_default_payload_contains_quiet_hours_severities() -> None:
    """_default_payload() includes quiet-hours severities but no start/end (off)."""
    payload = _default_payload()
    assert payload[CONF_SENTINEL_QUIET_HOURS_SEVERITIES] == (
        RECOMMENDED_SENTINEL_QUIET_HOURS_SEVERITIES
    )
    # Start/end absent means quiet hours are disabled by default.
    assert CONF_SENTINEL_QUIET_HOURS_START not in payload
    assert CONF_SENTINEL_QUIET_HOURS_END not in payload


def test_sentinel_schema_contains_quiet_hours_fields(hass: Any) -> None:
    """_schema() includes the three quiet-hours selectors."""
    flow = SentinelSubentryFlow()
    flow.hass = hass
    schema = flow._schema(_default_payload())
    schema_keys = {str(k) for k in schema.schema}
    assert CONF_SENTINEL_QUIET_HOURS_START in schema_keys
    assert CONF_SENTINEL_QUIET_HOURS_END in schema_keys
    assert CONF_SENTINEL_QUIET_HOURS_SEVERITIES in schema_keys


@pytest.mark.asyncio
async def test_sentinel_flow_stores_quiet_hours(hass: Any) -> None:
    """Flow converts quiet-hours select values to ints and stores severities."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_QUIET_HOURS_START: "22",
            CONF_SENTINEL_QUIET_HOURS_END: "7",
            CONF_SENTINEL_QUIET_HOURS_SEVERITIES: ["low", "medium"],
        }
    )
    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert data[CONF_SENTINEL_QUIET_HOURS_START] == 22
    assert data[CONF_SENTINEL_QUIET_HOURS_END] == 7
    assert data[CONF_SENTINEL_QUIET_HOURS_SEVERITIES] == ["low", "medium"]


@pytest.mark.asyncio
async def test_sentinel_flow_quiet_hours_disabled_by_default(hass: Any) -> None:
    """Empty quiet-hours selects leave the keys absent (feature off)."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_QUIET_HOURS_START: "",
            CONF_SENTINEL_QUIET_HOURS_END: "",
        }
    )
    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert CONF_SENTINEL_QUIET_HOURS_START not in data
    assert CONF_SENTINEL_QUIET_HOURS_END not in data
    assert data[CONF_SENTINEL_QUIET_HOURS_SEVERITIES] == (
        RECOMMENDED_SENTINEL_QUIET_HOURS_SEVERITIES
    )


@pytest.mark.asyncio
async def test_sentinel_flow_quiet_hours_incomplete_pair_errors(hass: Any) -> None:
    """Setting only one of start/end returns a form error."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_QUIET_HOURS_START: "22",
            CONF_SENTINEL_QUIET_HOURS_END: "",
        }
    )
    assert result is not None
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "quiet_hours_incomplete"


@pytest.mark.asyncio
async def test_sentinel_flow_quiet_hours_invalid_hour_errors(hass: Any) -> None:
    """Out-of-range or non-numeric quiet-hours values return a form error."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_QUIET_HOURS_START: "25",
            CONF_SENTINEL_QUIET_HOURS_END: "7",
        }
    )
    assert result is not None
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_quiet_hours"


def _suggested_value(schema: Any, key: str) -> Any:
    """Return the suggested_value attached to a schema key, or None."""
    for marker in schema.schema:
        if str(marker) == key:
            description = getattr(marker, "description", None)
            if isinstance(description, dict):
                return description.get("suggested_value")
    return None


def test_quiet_hour_str_normalizes_values() -> None:
    """_quiet_hour_str maps stored ints to select strings and garbage to ''."""
    key = CONF_SENTINEL_QUIET_HOURS_START
    assert _quiet_hour_str({}, key) == ""
    assert _quiet_hour_str({key: None}, key) == ""
    assert _quiet_hour_str({key: ""}, key) == ""
    assert _quiet_hour_str({key: 22}, key) == "22"
    assert _quiet_hour_str({key: "7"}, key) == "7"
    # Corrupted stored values degrade to disabled rather than crashing the form.
    assert _quiet_hour_str({key: "garbage"}, key) == ""


@pytest.mark.asyncio
async def test_sentinel_flow_quiet_hours_non_numeric_errors(hass: Any) -> None:
    """Non-numeric quiet-hours values return the invalid_quiet_hours error."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_QUIET_HOURS_START: "abc",
            CONF_SENTINEL_QUIET_HOURS_END: "7",
        }
    )
    assert result is not None
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_quiet_hours"


@pytest.mark.asyncio
async def test_sentinel_flow_quiet_hours_reconfigure_prefill(hass: Any) -> None:
    """Stored int quiet hours prefill the form as select string values."""
    flow, entry = _quiet_hours_flow(hass)
    sentinel = DummySubentry(
        "sentinel1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_QUIET_HOURS_START: 22,
            CONF_SENTINEL_QUIET_HOURS_END: 7,
            CONF_SENTINEL_QUIET_HOURS_SEVERITIES: ["low", "medium"],
        },
    )
    entry.subentries[sentinel.subentry_id] = sentinel

    result = await flow.async_step_settings(None)
    assert result.get("type") == "form"
    schema = result.get("data_schema")
    assert schema is not None
    # Ints stored in the subentry must surface as select option strings.
    assert _suggested_value(schema, CONF_SENTINEL_QUIET_HOURS_START) == "22"
    assert _suggested_value(schema, CONF_SENTINEL_QUIET_HOURS_END) == "7"
    assert _suggested_value(schema, CONF_SENTINEL_QUIET_HOURS_SEVERITIES) == [
        "low",
        "medium",
    ]


@pytest.mark.asyncio
async def test_sentinel_flow_quiet_hours_error_redisplay_preserves_input(
    hass: Any,
) -> None:
    """After a quiet-hours error the redisplayed form keeps the entered values."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_QUIET_HOURS_START: "22",
            CONF_SENTINEL_QUIET_HOURS_END: "",
        }
    )
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "quiet_hours_incomplete"
    schema = result.get("data_schema")
    assert schema is not None
    assert _suggested_value(schema, CONF_SENTINEL_QUIET_HOURS_START) == "22"
    assert _suggested_value(schema, CONF_SENTINEL_QUIET_HOURS_END) == ""


@pytest.mark.asyncio
async def test_sentinel_flow_quiet_hours_midnight_boundary(hass: Any) -> None:
    """Hour 0 (midnight) is a valid boundary value, not treated as Disabled."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_QUIET_HOURS_START: "0",
            CONF_SENTINEL_QUIET_HOURS_END: "23",
        }
    )
    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert data[CONF_SENTINEL_QUIET_HOURS_START] == 0
    assert data[CONF_SENTINEL_QUIET_HOURS_END] == 23
    # A stored int 0 must round-trip to the "0" select value, not "Disabled".
    assert (
        _quiet_hour_str(
            {CONF_SENTINEL_QUIET_HOURS_START: 0}, CONF_SENTINEL_QUIET_HOURS_START
        )
        == "0"
    )


@pytest.mark.asyncio
async def test_sentinel_flow_quiet_hours_severities_filtered(hass: Any) -> None:
    """Unknown severity values are dropped on save; known values are kept."""
    flow, _entry = _quiet_hours_flow(hass)

    await flow.async_step_user()
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_QUIET_HOURS_START: "22",
            CONF_SENTINEL_QUIET_HOURS_END: "7",
            CONF_SENTINEL_QUIET_HOURS_SEVERITIES: ["low", "critical", "Medium"],
        }
    )
    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert data[CONF_SENTINEL_QUIET_HOURS_SEVERITIES] == ["low"]


def test_resolve_runtime_options_passes_quiet_hours_through() -> None:
    """Quiet-hours keys stored in the Sentinel subentry reach runtime options."""
    entry = DummyEntry(options={})
    sentinel = DummySubentry(
        "sentinel1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_QUIET_HOURS_START: 22,
            CONF_SENTINEL_QUIET_HOURS_END: 7,
            CONF_SENTINEL_QUIET_HOURS_SEVERITIES: ["low", "medium"],
        },
    )
    entry.subentries[sentinel.subentry_id] = sentinel

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_SENTINEL_QUIET_HOURS_START] == 22
    assert options[CONF_SENTINEL_QUIET_HOURS_END] == 7
    assert options[CONF_SENTINEL_QUIET_HOURS_SEVERITIES] == ["low", "medium"]


def test_resolve_runtime_options_quiet_hours_default_disabled() -> None:
    """Without stored quiet-hours keys, resolved options disable the feature."""
    entry = DummyEntry(options={})
    sentinel = DummySubentry(
        "sentinel1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {CONF_SENTINEL_ENABLED: True},
    )
    entry.subentries[sentinel.subentry_id] = sentinel

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_SENTINEL_QUIET_HOURS_START] is None
    assert options[CONF_SENTINEL_QUIET_HOURS_END] is None
    assert options[CONF_SENTINEL_QUIET_HOURS_SEVERITIES] == (
        RECOMMENDED_SENTINEL_QUIET_HOURS_SEVERITIES
    )


# ---------------------------------------------------------------------------
# v5 -> v6 migration: CONF_LLM_HASS_API normalisation
# ---------------------------------------------------------------------------


def _make_v5_entry(hass: Any, options: dict[str, Any]) -> Any:
    """Return a v5 MockConfigEntry with the given options, added to hass."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        version=5,
        data={},
        options=options,
    )
    entry.add_to_hass(hass)
    return entry


@pytest.mark.asyncio
async def test_migration_v5_to_v6_string_api_id(hass: HomeAssistant) -> None:
    """v5 string API id is wrapped in a list."""
    entry = _make_v5_entry(hass, {CONF_LLM_HASS_API: "assist"})
    assert await async_migrate_entry(hass, entry)
    assert entry.options[CONF_LLM_HASS_API] == ["assist"]
    assert entry.version == CONFIG_ENTRY_VERSION


@pytest.mark.asyncio
async def test_migration_v5_none_sentinel_ends_on_assist(hass: HomeAssistant) -> None:
    """
    v5 'none' becomes [] at v6, and v6.2 turns that into the Assist default.

    A stored [] failed every conversation with "No LLM APIs could be loaded"
    (issue #949), so v6.2 rewrites it to the default an absent key ran.
    """
    entry = _make_v5_entry(hass, {CONF_LLM_HASS_API: "none"})
    assert await async_migrate_entry(hass, entry)
    assert entry.options.get(CONF_LLM_HASS_API) == [llm.LLM_API_ASSIST]
    assert entry.version == CONFIG_ENTRY_VERSION


@pytest.mark.asyncio
async def test_migration_v5_absent_key_ends_on_assist(hass: HomeAssistant) -> None:
    """A v5 entry with no CONF_LLM_HASS_API key ends on the Assist default."""
    entry = _make_v5_entry(hass, {})
    assert await async_migrate_entry(hass, entry)
    assert entry.options.get(CONF_LLM_HASS_API) == [llm.LLM_API_ASSIST]
    assert entry.version == CONFIG_ENTRY_VERSION


# ---------------------------------------------------------------------------
# v6.1 -> v6.2 migration: an unset CONF_LLM_HASS_API is written out (#949)
# ---------------------------------------------------------------------------


def _make_v6_entry(hass: Any, options: dict[str, Any]) -> Any:
    """Return a v6 MockConfigEntry with the given options, added to hass."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        version=6,
        data={},
        options=options,
    )
    entry.add_to_hass(hass)
    return entry


@pytest.mark.asyncio
async def test_migration_v6_absent_key_keeps_running_assist(
    hass: HomeAssistant,
) -> None:
    """
    An absent key ran Assist at v6.1, so v6.2 stores Assist explicitly.

    The v6 options flow deleted the key when every API was deselected, so this
    is the state of any entry whose user cleared the selection.
    """
    entry = _make_v6_entry(hass, {CONF_PROMPT: "keep me"})
    assert await async_migrate_entry(hass, entry)
    assert entry.options[CONF_LLM_HASS_API] == [llm.LLM_API_ASSIST]
    assert entry.options[CONF_PROMPT] == "keep me"
    assert entry.version == CONFIG_ENTRY_VERSION


@pytest.mark.asyncio
async def test_migration_v6_empty_list_becomes_assist(hass: HomeAssistant) -> None:
    """A stored [] failed every turn at v6.1; v6.2 replaces it with Assist."""
    entry = _make_v6_entry(hass, {CONF_LLM_HASS_API: []})
    assert await async_migrate_entry(hass, entry)
    assert entry.options[CONF_LLM_HASS_API] == [llm.LLM_API_ASSIST]
    assert entry.version == CONFIG_ENTRY_VERSION


@pytest.mark.asyncio
async def test_migration_v6_selection_is_kept(hass: HomeAssistant) -> None:
    """A v6 selection is kept exactly; only the version moves."""
    entry = _make_v6_entry(hass, {CONF_LLM_HASS_API: ["mcp-abc"]})
    assert await async_migrate_entry(hass, entry)
    assert entry.options[CONF_LLM_HASS_API] == ["mcp-abc"]
    assert entry.version == CONFIG_ENTRY_VERSION


@pytest.mark.asyncio
async def test_migration_v6_does_not_rerun_the_v3_to_v6_steps(
    hass: HomeAssistant,
) -> None:
    """
    A v6.1 entry gets only the v6.2 step.

    The v3 -> v6 body moves model settings into subentries and trims options;
    rerunning it on a v6 entry would drop options set since then.
    """
    entry = _make_v6_entry(
        hass,
        {CONF_LLM_HASS_API: ["assist"], CONF_SENTINEL_COOLDOWN_MINUTES: 12},
    )
    assert await async_migrate_entry(hass, entry)
    assert entry.options[CONF_SENTINEL_COOLDOWN_MINUTES] == 12
    assert entry.version == CONFIG_ENTRY_VERSION


@pytest.mark.asyncio
async def test_migration_current_entry_is_left_alone(hass: HomeAssistant) -> None:
    """An entry already at the current version is not rewritten."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        version=CONFIG_ENTRY_VERSION,
        minor_version=CONFIG_ENTRY_MINOR_VERSION,
        data={},
        options={},
    )
    entry.add_to_hass(hass)
    assert await async_migrate_entry(hass, entry)
    assert dict(entry.options) == {}


@pytest.mark.asyncio
async def test_migration_lands_on_the_minor_version(hass: HomeAssistant) -> None:
    """
    The fix is a minor bump, so an older release can still load the entry.

    Home Assistant refuses an entry whose major version is above its
    handler's, but loads one whose minor version is higher.
    """
    entry = _make_v6_entry(hass, {})
    assert await async_migrate_entry(hass, entry)
    assert (entry.version, entry.minor_version) == (6, CONFIG_ENTRY_MINOR_VERSION)


@pytest.mark.asyncio
async def test_migration_warns_when_it_turns_control_back_on(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """A stored 'no APIs' choice becoming Assist is logged; an absent key is not."""
    assert await async_migrate_entry(hass, _make_v6_entry(hass, {}))
    assert "#949" not in caplog.text

    entry = _make_v5_entry(hass, {CONF_LLM_HASS_API: "none"})
    assert await async_migrate_entry(hass, entry)
    assert "#949" in caplog.text


@pytest.mark.asyncio
async def test_migration_warns_for_a_stored_empty_list(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """The main #949 case: a v6.1 entry that stored [] is told control is back."""
    assert await async_migrate_entry(
        hass, _make_v6_entry(hass, {CONF_LLM_HASS_API: []})
    )
    assert "#949" in caplog.text


def _entry_with_data(hass: Any, version: int, data: dict[str, Any]) -> Any:
    """Return an entry whose LLM API value is held in data, not options."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        version=version,
        data=data,
        options={},
    )
    entry.add_to_hass(hass)
    return entry


@pytest.mark.asyncio
async def test_migration_v5_keeps_a_selection_held_in_data(
    hass: HomeAssistant,
) -> None:
    """
    A pre-v6 selection in entry.data survives the v5 step.

    Runtime lays options over data, so the v5 step writing [] to options for
    a key it found absent there masked the data selection, and v6.2 then
    turned that [] into Assist (#998).
    """
    entry = _entry_with_data(hass, 5, {CONF_LLM_HASS_API: "mcp-abc"})
    assert await async_migrate_entry(hass, entry)
    assert {**entry.data, **entry.options}[CONF_LLM_HASS_API] == ["mcp-abc"]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [5, 6])
async def test_migration_copies_a_data_held_selection_into_options(
    hass: HomeAssistant, version: int
) -> None:
    """
    A selection held only in entry.data is copied into entry.options.

    The Options form reads entry.options alone, so it showed the Assist
    default, and the next save of any option wrote Assist over the
    selection that was running (#998).
    """
    entry = _entry_with_data(hass, version, {CONF_LLM_HASS_API: ["mcp-abc"]})
    assert await async_migrate_entry(hass, entry)
    assert entry.options[CONF_LLM_HASS_API] == ["mcp-abc"]


@pytest.mark.asyncio
async def test_migration_restores_a_data_selection_an_old_upgrade_masked(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """
    An options [] over a data selection gets the data selection back.

    The pre-#999 v5 -> v6 step read options only and wrote [] there, which
    masked a selection held in data and failed every conversation; v6.2
    restores what the user picked instead of Assist and a false "turned
    off" warning (#998).
    """
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        version=6,
        data={CONF_LLM_HASS_API: ["mcp-abc"]},
        options={CONF_LLM_HASS_API: []},
    )
    entry.add_to_hass(hass)
    caplog.set_level(logging.INFO)
    assert await async_migrate_entry(hass, entry)
    assert entry.options[CONF_LLM_HASS_API] == ["mcp-abc"]
    assert "#949" not in caplog.text
    assert "Restored" in caplog.text
    assert "mcp-abc" in caplog.text


@pytest.mark.asyncio
async def test_migration_keeps_a_data_held_no_control_choice_on_assist(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """A pre-v6 "none" held in data is a choice, not a selection to restore."""
    entry = _entry_with_data(hass, 5, {CONF_LLM_HASS_API: "none"})
    assert await async_migrate_entry(hass, entry)
    assert entry.options[CONF_LLM_HASS_API] == [llm.LLM_API_ASSIST]
    assert "#949" in caplog.text


@pytest.mark.asyncio
async def test_migration_reads_a_data_held_none_as_no_apis(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """
    A pre-v6 "none" in data with no options key is a choice, not an API id.

    Copied as ["none"] it loaded nothing and failed every conversation
    without the #949 warning.
    """
    entry = _entry_with_data(hass, 6, {CONF_LLM_HASS_API: "none"})
    assert await async_migrate_entry(hass, entry)
    assert entry.options[CONF_LLM_HASS_API] == [llm.LLM_API_ASSIST]
    assert "#949" in caplog.text


@pytest.mark.asyncio
async def test_migration_honors_an_explicit_v5_no_control_over_data(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """
    A v5 "none" in options is a known No control choice, not a masking [].

    The data selection is not restored over it; it gets Assist and the
    #949 warning like any other turned-off install.
    """
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        version=5,
        data={CONF_LLM_HASS_API: ["mcp-abc"]},
        options={CONF_LLM_HASS_API: "none"},
    )
    entry.add_to_hass(hass)
    assert await async_migrate_entry(hass, entry)
    assert entry.options[CONF_LLM_HASS_API] == [llm.LLM_API_ASSIST]
    assert "#949" in caplog.text


@pytest.mark.asyncio
async def test_migration_warns_for_an_empty_choice_held_in_data(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """An empty choice in entry.data becoming Assist is logged too (#998)."""
    entry = _entry_with_data(hass, 6, {CONF_LLM_HASS_API: []})
    assert await async_migrate_entry(hass, entry)
    assert {**entry.data, **entry.options}[CONF_LLM_HASS_API] == [llm.LLM_API_ASSIST]
    assert "#949" in caplog.text


@pytest.mark.asyncio
async def test_migration_repairs_a_list_of_blank_ids(hass: HomeAssistant) -> None:
    """A list the reader normalizes to [] is repaired like []."""
    entry = _make_v6_entry(hass, {CONF_LLM_HASS_API: [""]})
    assert await async_migrate_entry(hass, entry)
    assert entry.options[CONF_LLM_HASS_API] == [llm.LLM_API_ASSIST]


# ---------------------------------------------------------------------------
# LM Studio / openai_compatible embedding dims (fix #375)
# ---------------------------------------------------------------------------


def test_resolve_runtime_options_openai_compatible_embedding_dims() -> None:
    """Configured embedding dims in provider settings propagate to runtime options."""
    provider = DummySubentry(
        "compat1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Edge-LLM",
        {
            "provider_type": "openai_compatible",
            "capabilities": ["embedding"],
            "settings": {
                "base_url": "http://lmstudio:1234",
                "api_key": "none",
                CONF_OPENAI_COMPATIBLE_EMBEDDING_DIMS: 768,
            },
        },
    )
    entry = DummyEntry()
    entry.subentries = {provider.subentry_id: provider}

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_EMBEDDING_MODEL_PROVIDER] == "openai_compatible"
    assert options[CONF_OPENAI_COMPATIBLE_EMBEDDING_DIMS] == 768


def test_resolve_runtime_options_openai_compatible_embedding_dims_none() -> None:
    """When dims is absent from provider settings, key is not written to options."""
    provider = DummySubentry(
        "compat1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Edge-LLM",
        {
            "provider_type": "openai_compatible",
            "capabilities": ["embedding"],
            "settings": {
                "base_url": "http://lmstudio:1234",
                "api_key": "none",
            },
        },
    )
    entry = DummyEntry()
    entry.subentries = {provider.subentry_id: provider}

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert CONF_OPENAI_COMPATIBLE_EMBEDDING_DIMS not in options


def test_recommended_openai_compatible_embedding_dims_value() -> None:
    """Default dims constant is 768 — matches nomic-embed-text native output size."""
    assert RECOMMENDED_OPENAI_COMPATIBLE_EMBEDDING_DIMS == 768


# ---------------------------------------------------------------------------
# Embedding feature (issue #457)
# ---------------------------------------------------------------------------


def test_embedding_feature_registered() -> None:
    """The embedding feature type is defined and mapped to its model category."""
    assert "embedding" in FEATURE_DEFS
    assert FEATURE_DEFS["embedding"]["required"] is False
    assert FEATURE_CATEGORY_MAP["embedding"] == "embedding"
    assert "embedding" in DEFAULT_FEATURE_TYPES


def _make_entry_with_features(
    providers: list[DummySubentry], features: list[DummySubentry]
) -> DummyEntry:
    entry = DummyEntry()
    entry.subentries = {s.subentry_id: s for s in [*providers, *features]}
    return entry


def test_embedding_feature_selects_separate_openai_compatible_server() -> None:
    """
    Chat and embedding features on different OpenAI-compatible servers.

    The embedding provider's base URL must land in the embedding-specific
    option key without clobbering the chat provider's base URL.
    """
    chat_provider = DummySubentry(
        "chat_prov",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Chat llama-server",
        {
            "provider_type": "openai_compatible",
            "capabilities": ["chat", "embedding"],
            "settings": {"base_url": "http://chat-host:8080", "api_key": "sk-chat"},
        },
    )
    emb_provider = DummySubentry(
        "emb_prov",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Embedding llama-server",
        {
            "provider_type": "openai_compatible",
            "capabilities": ["embedding"],
            "settings": {
                "base_url": "http://emb-host:8081",
                "api_key": "sk-emb",
                CONF_OPENAI_COMPATIBLE_EMBEDDING_DIMS: 768,
            },
        },
    )
    chat_feature = DummySubentry(
        "chat_feat",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {
            "feature_type": "conversation",
            "model_provider_id": "chat_prov",
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "qwen3.5-vl"},
        },
    )
    emb_feature = DummySubentry(
        "emb_feat",
        SUBENTRY_TYPE_FEATURE,
        "Embeddings",
        {
            "feature_type": "embedding",
            "model_provider_id": "emb_prov",
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "nomic-embed-text-v1.5"},
        },
    )
    entry = _make_entry_with_features(
        [chat_provider, emb_provider], [chat_feature, emb_feature]
    )

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_CHAT_MODEL_PROVIDER] == "openai_compatible"
    assert options[CONF_EMBEDDING_MODEL_PROVIDER] == "openai_compatible"
    assert options[CONF_OPENAI_COMPATIBLE_BASE_URL] == "http://chat-host:8080"
    assert options[CONF_OPENAI_COMPATIBLE_API_KEY] == "sk-chat"
    assert options[CONF_OPENAI_COMPATIBLE_EMBEDDING_URL] == "http://emb-host:8081"
    assert options[CONF_OPENAI_COMPATIBLE_EMBEDDING_API_KEY] == "sk-emb"
    assert options[CONF_OPENAI_COMPATIBLE_EMBEDDING_DIMS] == 768
    assert options[CONF_OPENAI_COMPATIBLE_EMBEDDING_MODEL] == "nomic-embed-text-v1.5"


def test_embedding_feature_selects_ollama_on_custom_url() -> None:
    """An Ollama embedding provider propagates its own URL for embeddings."""
    chat_provider = DummySubentry(
        "chat_prov",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Chat llama-server",
        {
            "provider_type": "openai_compatible",
            "capabilities": ["chat", "embedding"],
            "settings": {"base_url": "http://chat-host:8080", "api_key": "none"},
        },
    )
    emb_provider = DummySubentry(
        "emb_prov",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Embedding Ollama",
        {
            "provider_type": "ollama",
            "capabilities": ["embedding"],
            "settings": {"base_url": "http://ollama-host:11434"},
        },
    )
    chat_feature = DummySubentry(
        "chat_feat",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {
            "feature_type": "conversation",
            "model_provider_id": "chat_prov",
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "qwen3.5-vl"},
        },
    )
    emb_feature = DummySubentry(
        "emb_feat",
        SUBENTRY_TYPE_FEATURE,
        "Embeddings",
        {
            "feature_type": "embedding",
            "model_provider_id": "emb_prov",
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "mxbai-embed-large"},
        },
    )
    entry = _make_entry_with_features(
        [chat_provider, emb_provider], [chat_feature, emb_feature]
    )

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_EMBEDDING_MODEL_PROVIDER] == "ollama"
    assert options[CONF_OLLAMA_EMBEDDING_URL] == "http://ollama-host:11434"
    # Chat provider's URL is untouched.
    assert options[CONF_OPENAI_COMPATIBLE_BASE_URL] == "http://chat-host:8080"


def test_embedding_without_feature_inherits_chat_provider() -> None:
    """Without an embedding feature, the chat provider is inherited (legacy behavior)."""
    chat_provider = DummySubentry(
        "chat_prov",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Chat llama-server",
        {
            "provider_type": "openai_compatible",
            "capabilities": ["chat", "embedding"],
            "settings": {"base_url": "http://chat-host:8080", "api_key": "sk-x"},
        },
    )
    chat_feature = DummySubentry(
        "chat_feat",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {
            "feature_type": "conversation",
            "model_provider_id": "chat_prov",
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "qwen3.5-vl"},
        },
    )
    entry = _make_entry_with_features([chat_provider], [chat_feature])

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_EMBEDDING_MODEL_PROVIDER] == "openai_compatible"
    assert options[CONF_OPENAI_COMPATIBLE_EMBEDDING_URL] == "http://chat-host:8080"
    assert options[CONF_OPENAI_COMPATIBLE_EMBEDDING_API_KEY] == "sk-x"


# ---------------------------------------------------------------------------
# build_model_deployments
# ---------------------------------------------------------------------------


def test_build_model_deployments_ollama_returns_edge() -> None:
    """Ollama provider must map its capabilities to 'edge' deployment."""
    provider = ModelProviderConfig(
        entry_id="p_ollama",
        name="Ollama Local",
        provider_type="ollama",
        capabilities={"chat", "vlm", "summarization"},
        data={},
        deployment="edge",
    )
    entry = DummyEntry()
    result = build_model_deployments(entry, {"p_ollama": provider}, {})  # type: ignore[arg-type]
    assert result.get("chat") == "edge"


def test_build_model_deployments_openai_returns_cloud() -> None:
    """OpenAI provider must map its capabilities to 'cloud' deployment."""
    provider = ModelProviderConfig(
        entry_id="p_openai",
        name="OpenAI Cloud",
        provider_type="openai",
        capabilities={"chat"},
        data={"settings": {}},
        deployment="cloud",
    )
    entry = DummyEntry()
    result = build_model_deployments(entry, {"p_openai": provider}, {})  # type: ignore[arg-type]
    assert result.get("chat") == "cloud"


def test_build_model_deployments_empty_providers_returns_empty() -> None:
    """No providers must yield an empty deployment map."""
    entry = DummyEntry()
    result = build_model_deployments(entry, {}, {})  # type: ignore[arg-type]
    assert result == {}


# ---------------------------------------------------------------------------
# Anthropic provider tests
# ---------------------------------------------------------------------------


def test_model_provider_flow_anthropic_only_in_cloud() -> None:
    """Anthropic must appear in cloud options but NOT in edge options."""
    flow = ModelProviderSubentryFlow()

    flow._deployment = "cloud"
    cloud_values = [opt["value"] for opt in flow._provider_options()]
    assert "anthropic" in cloud_values

    flow._deployment = "edge"
    edge_values = [opt["value"] for opt in flow._provider_options()]
    assert "anthropic" not in edge_values


def test_provider_capabilities_includes_anthropic_for_chat_vlm_summarization() -> None:
    """MODEL_CATEGORY_SPECS includes anthropic in chat, vlm, and summarization."""
    for category in ("chat", "vlm", "summarization"):
        spec = MODEL_CATEGORY_SPECS[category]
        assert "anthropic" in spec["providers"], (
            f"anthropic missing from {category} providers"
        )
        assert "anthropic" in spec["recommended_models"], (
            f"anthropic missing from {category} recommended_models"
        )
        assert "anthropic" in spec["model_keys"], (
            f"anthropic missing from {category} model_keys"
        )


def test_provider_capabilities_anthropic_absent_from_embedding() -> None:
    """Anthropic must NOT appear in the embedding category."""
    spec = MODEL_CATEGORY_SPECS["embedding"]
    assert "anthropic" not in spec.get("providers", {})


def test_resolve_runtime_options_anthropic_propagates_api_key() -> None:
    """Anthropic subentry propagates api_key into CONF_ANTHROPIC_API_KEY."""
    provider = DummySubentry(
        "anthro1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM Anthropic",
        {
            "provider_type": "anthropic",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization"],
            "settings": {"api_key": "sk-ant-test"},
        },
    )
    feature = DummySubentry(
        "feature1",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {
            "feature_type": "conversation",
            "model_provider_id": "anthro1",
            "name": "Conversation",
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "claude-sonnet-4-6"},
        },
    )
    entry = DummyEntry()
    entry.subentries = {
        provider.subentry_id: provider,
        feature.subentry_id: feature,
    }

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_CHAT_MODEL_PROVIDER] == "anthropic"
    assert options[CONF_ANTHROPIC_API_KEY] == "sk-ant-test"


def test_build_model_deployments_anthropic_returns_cloud() -> None:
    """Anthropic provider must map its capabilities to 'cloud' deployment."""
    provider = ModelProviderConfig(
        entry_id="p_anthropic",
        name="Cloud-LLM Anthropic",
        provider_type="anthropic",
        capabilities={"chat", "vlm", "summarization"},
        data={"settings": {}},
        deployment="cloud",
    )
    entry = DummyEntry()
    result = build_model_deployments(entry, {"p_anthropic": provider}, {})  # type: ignore[arg-type]
    assert result.get("chat") == "cloud"
    assert result.get("vlm") == "cloud"
    assert result.get("summarization") == "cloud"


# ---------------------------------------------------------------------------
# Basic and Advanced setup mode — feature flow (Issue #433)
# ---------------------------------------------------------------------------


def _make_feature_flow_for_basic(hass: Any, entry: DummyEntry) -> FeatureSubentryFlow:
    """Return a FeatureSubentryFlow patched for basic-setup tests."""
    flow = FeatureSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "step_id": kwargs.get("step_id"),
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
        "description_placeholders": kwargs.get("description_placeholders"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)

    def _add_subentry(_entry: Any, subentry: Any) -> None:
        entry.subentries[subentry.subentry_id] = subentry

    def _update_subentry(
        _entry: Any, subentry: Any, data: Any = None, **_kw: Any
    ) -> None:
        if data is not None:
            subentry.data = dict(data)

    def _update_entry(_entry: Any, **kwargs: Any) -> None:
        if "options" in kwargs:
            _entry.options = kwargs["options"]

    flow.hass.config_entries.async_add_subentry = _add_subentry  # type: ignore[assignment]
    flow.hass.config_entries.async_update_subentry = _update_subentry  # type: ignore[assignment]
    flow.hass.config_entries.async_update_entry = _update_entry  # type: ignore[assignment]
    return flow


@pytest.mark.asyncio
async def test_feature_new_setup_shows_mode_selector(hass: HomeAssistant) -> None:
    """New setup shows the Basic/Advanced mode selector."""
    entry = DummyEntry()
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_user()
    assert result.get("type") == "form"
    assert result.get("step_id") == "setup_mode"


@pytest.mark.asyncio
async def test_feature_mode_selector_shows_overwrite_warning_when_features_exist(
    hass: HomeAssistant,
) -> None:
    """Mode selector includes overwrite warning when feature subentries already exist."""
    provider = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Provider",
        {"provider_type": "openai", "capabilities": ["chat"]},
    )
    existing_feature = DummySubentry(
        "feat1",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {"feature_type": "conversation", "model_provider_id": "prov1"},
    )
    entry = DummyEntry()
    entry.subentries = {
        provider.subentry_id: provider,
        existing_feature.subentry_id: existing_feature,
    }
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_user()
    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("overwrite_warning") != ""


@pytest.mark.asyncio
async def test_feature_mode_selector_no_warning_when_no_features_exist(
    hass: HomeAssistant,
) -> None:
    """Mode selector has an empty overwrite_warning when no feature subentries exist."""
    entry = DummyEntry()
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_user()
    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("overwrite_warning") == ""


@pytest.mark.asyncio
async def test_feature_basic_setup_creates_all_features(hass: HomeAssistant) -> None:
    """Basic setup creates feature subentries for all three features when a compatible provider exists."""
    provider = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "All-in-one Provider",
        {"provider_type": "openai", "capabilities": ["chat", "vlm", "summarization"]},
    )
    entry = DummyEntry()
    entry.subentries[provider.subentry_id] = provider

    flow = _make_feature_flow_for_basic(hass, entry)

    await flow.async_step_user()
    result = await flow.async_step_setup_mode({"setup_mode": "basic"})

    # Basic setup skips the database form and shows the status screen directly.
    assert result.get("type") == "form"
    assert result.get("step_id") == "setup_status"

    feature_types = {
        s.data.get("feature_type")
        for s in entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_FEATURE
    }
    assert feature_types == {
        "conversation",
        "camera_image_analysis",
        "conversation_summary",
    }

    # A database subentry with default credentials was created.
    db_subentry = next(
        (
            s
            for s in entry.subentries.values()
            if s.subentry_type == SUBENTRY_TYPE_DATABASE
        ),
        None,
    )
    assert db_subentry is not None


def _basic_entry() -> DummyEntry:
    entry = DummyEntry()
    provider = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Provider",
        {"provider_type": "openai", "capabilities": ["chat", "vlm", "summarization"]},
    )
    entry.subentries[provider.subentry_id] = provider
    return entry


def _database(entry: DummyEntry) -> Any:
    return next(
        (
            s
            for s in entry.subentries.values()
            if s.subentry_type == SUBENTRY_TYPE_DATABASE
        ),
        None,
    )


@pytest.mark.asyncio
async def test_basic_setup_tests_the_default_database_before_saving_it(
    hass: HomeAssistant, default_database_reachable: list[str]
) -> None:
    """Reachable: the defaults are tested once and saved, and the screen says so."""
    entry = _basic_entry()
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_setup_mode({"setup_mode": "basic"})

    assert default_database_reachable == [_DEFAULT_URI]
    assert _database(entry) is not None
    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("database_status") == "Configured"


_DEFAULT_URI = "postgresql://ha_user:ha_password@localhost:5432/ha_db?sslmode=disable"


def _features(entry: DummyEntry) -> list[Any]:
    return [
        s for s in entry.subentries.values() if s.subentry_type == SUBENTRY_TYPE_FEATURE
    ]


@pytest.mark.parametrize("error", [CannotConnectError, InvalidAuthError, RuntimeError])
@pytest.mark.asyncio
async def test_basic_setup_saves_no_database_it_cannot_reach(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    """
    Unreachable: no Database subentry is written, and the screen says why.

    Settings that cannot connect left the entry in "Failed to set up, will
    retry" with nothing at setup time saying so (#765). A refused connection,
    a rejected sign-in and an unexpected error are all "unreachable"; the
    features are still saved and the reload still scheduled.
    """

    async def _refuse(_hass: Any, _db_uri: str) -> None:
        raise error

    monkeypatch.setattr(feature_flow_module, "validate_db_uri", _refuse)
    entry = _basic_entry()
    flow = _make_feature_flow_for_basic(hass, entry)
    reloads: list[bool] = []
    flow._schedule_reload = lambda: reloads.append(True)  # type: ignore[assignment]

    result = await flow.async_step_setup_mode({"setup_mode": "basic"})

    assert result.get("step_id") == "setup_status"
    assert _database(entry) is None
    assert _features(entry)
    assert reloads == [True]
    assert flow._basic_db_state == "unreachable"
    status = (result.get("description_placeholders") or {}).get("database_status")
    assert status is not None
    assert status.startswith(
        "Not configured. Basic setup could not connect to or sign in"
    )
    assert "Advanced setup" in status
    assert "face recognition" in status


@pytest.mark.asyncio
async def test_basic_setup_tests_the_database_before_writing_anything(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled or slow test leaves nothing half-saved: it runs first."""
    entry = _basic_entry()
    seen: list[int] = []

    async def _probe(_hass: Any, _db_uri: str) -> None:
        seen.append(len(_features(entry)))

    monkeypatch.setattr(feature_flow_module, "validate_db_uri", _probe)
    flow = _make_feature_flow_for_basic(hass, entry)

    await flow.async_step_setup_mode({"setup_mode": "basic"})

    assert seen == [0]
    assert _features(entry)


@pytest.mark.asyncio
async def test_basic_setup_tests_an_existing_database_and_never_changes_it(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    An install already stuck by #765 learns why instead of reading "Configured".

    Its Database subentry is tested with its own settings and left as it is.
    """
    entry = _basic_entry()
    data = {
        "username": "ha_user",
        "password": "ha_password",
        "host": "localhost",
        "port": 5432,
        "db_name": "ha_db",
    }
    db = DummySubentry("db1", SUBENTRY_TYPE_DATABASE, "Database", dict(data))
    entry.subentries[db.subentry_id] = db
    tested: list[str] = []

    async def _refuse(_hass: Any, db_uri: str) -> None:
        tested.append(db_uri)
        raise CannotConnectError

    monkeypatch.setattr(feature_flow_module, "validate_db_uri", _refuse)
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_setup_mode({"setup_mode": "basic"})

    assert tested == ["postgresql://ha_user:ha_password@localhost:5432/ha_db"]
    assert _database(entry) is db
    assert dict(db.data) == data
    status = (result.get("description_placeholders") or {}).get("database_status")
    assert status is not None
    assert status.startswith("Configured, but it cannot connect just now,")
    assert "Advanced setup" in status
    assert "delete the Database entry" in status


@pytest.mark.asyncio
async def test_basic_setup_says_legacy_database_settings_are_still_used(
    hass: HomeAssistant, default_database_reachable: list[str]
) -> None:
    """
    An install from before subentries keeps its database, even if the defaults work.

    A default Database subentry would override its options and move it to
    another database, losing its history.
    """
    entry = _basic_entry()
    entry.options = {"db_uri": "postgresql://u:p@nas:5432/hga"}
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_setup_mode({"setup_mode": "basic"})

    assert _database(entry) is None
    assert flow._basic_db_state == "legacy"
    assert default_database_reachable == []
    status = (result.get("description_placeholders") or {}).get("database_status")
    assert status is not None
    assert "uses database settings saved before Database entries existed" in status


@pytest.mark.asyncio
async def test_basic_setup_adds_no_second_database_if_one_appeared_meanwhile(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checked again after the test: a flow finishing meanwhile wins."""
    entry = _basic_entry()
    other = DummySubentry("db_other", SUBENTRY_TYPE_DATABASE, "Database", {})

    async def _probe(_hass: Any, _db_uri: str) -> None:
        entry.subentries[other.subentry_id] = other

    monkeypatch.setattr(feature_flow_module, "validate_db_uri", _probe)
    flow = _make_feature_flow_for_basic(hass, entry)

    await flow.async_step_setup_mode({"setup_mode": "basic"})

    databases = [
        s
        for s in entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_DATABASE
    ]
    assert databases == [other]
    # The entry that appeared was not the one tested: no claim about it.
    assert flow._basic_db_state is None


@pytest.mark.asyncio
async def test_basic_setup_keeps_a_reachable_existing_database(
    hass: HomeAssistant, default_database_reachable: list[str]
) -> None:
    """A working Database subentry is tested, kept, and reported as configured."""
    entry = _basic_entry()
    data = {
        "username": "me",
        "password": "pw",
        "host": "nas",
        "port": 5432,
        "db_name": "hga",
    }
    db = DummySubentry("db1", SUBENTRY_TYPE_DATABASE, "Database", dict(data))
    entry.subentries[db.subentry_id] = db
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_setup_mode({"setup_mode": "basic"})

    assert default_database_reachable == ["postgresql://me:pw@nas:5432/hga"]
    assert _database(entry) is db
    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("database_status") == "Configured"


@pytest.mark.asyncio
async def test_the_database_form_still_rejects_a_bad_uri(
    hass: HomeAssistant,
) -> None:
    """The real URI checks run under the test stub: no host is refused."""
    entry = _basic_entry()
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_database(
        {"username": "u", "password": "p", "host": "", "port": 5432, "db_name": "hga"}
    )

    assert result.get("step_id") == "database"
    assert (result.get("errors") or {}).get("base") == "cannot_connect"
    assert _database(entry) is None


@pytest.mark.asyncio
async def test_feature_basic_setup_assigns_first_compatible_provider(
    hass: HomeAssistant,
) -> None:
    """Basic setup assigns the first provider in entry.subentries.values() order."""
    prov_a = DummySubentry(
        "prov_a",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Provider A",
        {"provider_type": "openai", "capabilities": ["chat", "vlm", "summarization"]},
    )
    prov_b = DummySubentry(
        "prov_b",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Provider B",
        {"provider_type": "openai", "capabilities": ["chat", "vlm", "summarization"]},
    )
    entry = DummyEntry()
    entry.subentries["prov_a"] = prov_a
    entry.subentries["prov_b"] = prov_b

    flow = _make_feature_flow_for_basic(hass, entry)

    await flow.async_step_setup_mode({"setup_mode": "basic"})

    conversation_subentry = next(
        (
            s
            for s in entry.subentries.values()
            if s.subentry_type == SUBENTRY_TYPE_FEATURE
            and s.data.get("feature_type") == "conversation"
        ),
        None,
    )
    assert conversation_subentry is not None
    assert conversation_subentry.data.get("model_provider_id") == "prov_a"


@pytest.mark.asyncio
async def test_feature_basic_setup_skips_camera_without_vlm_provider(
    hass: HomeAssistant,
) -> None:
    """Basic setup skips Camera Image Analysis when no VLM-capable provider exists."""
    chat_only = DummySubentry(
        "chat1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Chat Only",
        {"provider_type": "openai", "capabilities": ["chat", "summarization"]},
    )
    entry = DummyEntry()
    entry.subentries[chat_only.subentry_id] = chat_only

    flow = _make_feature_flow_for_basic(hass, entry)

    await flow.async_step_setup_mode({"setup_mode": "basic"})

    feature_types = {
        s.data.get("feature_type")
        for s in entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_FEATURE
    }
    assert "camera_image_analysis" not in feature_types
    assert "conversation" in feature_types
    assert "camera_image_analysis" in flow._basic_skipped_features


@pytest.mark.asyncio
async def test_feature_basic_setup_aborts_when_no_providers(
    hass: HomeAssistant,
) -> None:
    """Basic setup aborts with no_provider_for_basic_setup when no providers exist."""
    entry = DummyEntry()
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_setup_mode({"setup_mode": "basic"})

    assert result.get("type") == "abort"
    assert result.get("reason") == "no_provider_for_basic_setup"


@pytest.mark.asyncio
async def test_feature_basic_setup_status_screen(hass: HomeAssistant) -> None:
    """Basic setup status screen shows feature and database status after writes."""
    provider = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Provider",
        {"provider_type": "openai", "capabilities": ["chat", "vlm", "summarization"]},
    )
    db_subentry = DummySubentry(
        "db1",
        SUBENTRY_TYPE_DATABASE,
        "Database",
        {"username": "user"},
    )
    feature_subentry = DummySubentry(
        "feat1",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {"feature_type": "conversation"},
    )
    entry = DummyEntry()
    entry.subentries = {
        provider.subentry_id: provider,
        db_subentry.subentry_id: db_subentry,
        feature_subentry.subentry_id: feature_subentry,
    }

    flow = _make_feature_flow_for_basic(hass, entry)
    flow._basic_mode = True
    flow._basic_skipped_features = ["camera_image_analysis"]

    result = await flow.async_step_setup_status(None)

    assert result.get("type") == "form"
    assert result.get("step_id") == "setup_status"
    placeholders = result.get("description_placeholders") or {}
    assert "Conversation" in placeholders.get("features_enabled", "")
    assert "Configured" in placeholders.get("database_status", "")
    assert "Camera Image Analysis" in placeholders.get("skipped_section", "")

    # Submitting the form aborts with setup_complete.
    done = await flow.async_step_setup_status({})
    assert done.get("type") == "abort"
    assert done.get("reason") == "setup_complete"


@pytest.mark.asyncio
async def test_feature_reconfigure_bypasses_mode_selector(
    hass: HomeAssistant,
) -> None:
    """async_step_reconfigure goes directly to the Advanced path, not the mode selector."""
    provider = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Provider",
        {"provider_type": "openai", "capabilities": ["chat"]},
    )
    feature = DummySubentry(
        "feat1",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {"feature_type": "conversation", "model_provider_id": "prov1"},
    )
    entry = DummyEntry()
    entry.subentries = {
        provider.subentry_id: provider,
        feature.subentry_id: feature,
    }

    flow = _make_feature_flow_for_basic(hass, entry)
    flow.context["subentry_id"] = feature.subentry_id

    result = await flow.async_step_reconfigure()

    assert result.get("type") == "form"
    assert result.get("step_id") != "setup_mode"


@pytest.mark.asyncio
async def test_feature_advanced_mode_reaches_feature_enable(
    hass: HomeAssistant,
) -> None:
    """Selecting Advanced setup routes to the feature_enable form."""
    provider = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Provider",
        {"provider_type": "openai", "capabilities": ["chat"]},
    )
    feature = DummySubentry(
        "feat1",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {"feature_type": "conversation", "model_provider_id": "prov1"},
    )
    entry = DummyEntry()
    entry.subentries = {
        provider.subentry_id: provider,
        feature.subentry_id: feature,
    }

    flow = _make_feature_flow_for_basic(hass, entry)

    await flow.async_step_user()
    result = await flow.async_step_setup_mode({"setup_mode": "advanced"})

    assert result.get("type") == "form"
    assert result.get("step_id") == "feature_enable"


# ---------------------------------------------------------------------------
# Basic and Advanced setup mode — Sentinel flow (Issue #433)
# ---------------------------------------------------------------------------


def _make_sentinel_flow_for_mode(hass: Any, entry: DummyEntry) -> SentinelSubentryFlow:
    """Return a SentinelSubentryFlow patched for mode-selector tests."""
    flow = SentinelSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "step_id": kwargs.get("step_id"),
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
        "description_placeholders": kwargs.get("description_placeholders"),
    }
    flow.async_create_entry = lambda **kwargs: {  # type: ignore[assignment]
        "type": "create_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)
    return flow


@pytest.mark.asyncio
async def test_sentinel_new_setup_shows_mode_selector(hass: HomeAssistant) -> None:
    """New Sentinel setup shows the Basic/Advanced mode selector."""
    entry = DummyEntry()
    flow = _make_sentinel_flow_for_mode(hass, entry)

    result = await flow.async_step_user()
    assert result.get("type") == "form"
    assert result.get("step_id") == "setup_mode"


@pytest.mark.asyncio
async def test_sentinel_mode_selector_shows_overwrite_warning_when_configured(
    hass: HomeAssistant,
) -> None:
    """Mode selector includes overwrite warning when a Sentinel subentry already exists."""
    existing = DummySubentry(
        "sent1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {CONF_SENTINEL_ENABLED: True},
    )
    entry = DummyEntry()
    entry.subentries[existing.subentry_id] = existing
    flow = _make_sentinel_flow_for_mode(hass, entry)

    result = await flow.async_step_user()
    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("overwrite_warning") != ""


@pytest.mark.asyncio
async def test_sentinel_mode_selector_no_warning_when_not_configured(
    hass: HomeAssistant,
) -> None:
    """Mode selector has an empty overwrite_warning when no Sentinel subentry exists."""
    entry = DummyEntry()
    flow = _make_sentinel_flow_for_mode(hass, entry)

    result = await flow.async_step_user()
    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("overwrite_warning") == ""


@pytest.mark.asyncio
async def test_sentinel_basic_setup_stores_defaults_plus_user_fields(
    hass: HomeAssistant,
) -> None:
    """Sentinel Basic setup stores _default_payload() values plus the user-provided fields."""
    entry = DummyEntry()
    flow = _make_sentinel_flow_for_mode(hass, entry)

    await flow.async_step_setup_mode({"setup_mode": "basic"})
    result = await flow.async_step_basic_settings(
        {
            CONF_SENTINEL_ENABLED: False,
            CONF_SENTINEL_DAILY_DIGEST_ENABLED: True,
            CONF_SENTINEL_DAILY_DIGEST_TIME: "07:00:00",
        }
    )

    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert data[CONF_SENTINEL_ENABLED] is False
    assert data[CONF_SENTINEL_DAILY_DIGEST_ENABLED] is True
    assert data[CONF_SENTINEL_DAILY_DIGEST_TIME] == "07:00:00"
    # All default-payload keys must also be present.
    defaults = _default_payload()
    for key in defaults:
        assert key in data, f"missing default key in basic settings result: {key}"


@pytest.mark.asyncio
async def test_sentinel_basic_setup_rejects_invalid_pin(hass: HomeAssistant) -> None:
    """Sentinel Basic setup returns an error for a non-digit PIN."""
    entry = DummyEntry()
    flow = _make_sentinel_flow_for_mode(hass, entry)

    await flow.async_step_setup_mode({"setup_mode": "basic"})
    result = await flow.async_step_basic_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_DAILY_DIGEST_ENABLED: False,
            CONF_SENTINEL_DAILY_DIGEST_TIME: "08:00:00",
            CONF_CRITICAL_ACTION_PIN: "abc",
        }
    )
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_pin"


@pytest.mark.asyncio
async def test_sentinel_advanced_setup_still_works(hass: HomeAssistant) -> None:
    """Selecting Advanced setup routes to the full settings form."""
    entry = DummyEntry()
    flow = _make_sentinel_flow_for_mode(hass, entry)

    await flow.async_step_user()
    result = await flow.async_step_setup_mode({"setup_mode": "advanced"})

    assert result.get("type") == "form"
    assert result.get("step_id") == "settings"


@pytest.mark.asyncio
async def test_sentinel_reconfigure_bypasses_mode_selector(
    hass: HomeAssistant,
) -> None:
    """async_step_reconfigure goes directly to the full settings form."""
    sentinel_sub = DummySubentry(
        "sentinel1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {CONF_SENTINEL_ENABLED: True},
    )
    entry = DummyEntry()
    entry.subentries[sentinel_sub.subentry_id] = sentinel_sub

    flow = _make_sentinel_flow_for_mode(hass, entry)

    result = await flow.async_step_reconfigure()

    assert result.get("type") == "form"
    assert result.get("step_id") != "setup_mode"


@pytest.mark.asyncio
async def test_sentinel_user_flow_updates_existing_not_duplicate(
    hass: HomeAssistant,
) -> None:
    """User flow with an existing Sentinel subentry updates it, not create a duplicate."""
    existing = DummySubentry(
        "sentinel1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {CONF_SENTINEL_ENABLED: True},
    )
    entry = DummyEntry()
    entry.subentries[existing.subentry_id] = existing

    flow = _make_sentinel_flow_for_mode(hass, entry)
    update_calls: list[Any] = []
    flow.async_update_and_abort = lambda *args, **_kwargs: (  # type: ignore[assignment]
        update_calls.append(args)
        or {"type": "abort", "reason": "reconfigure_successful"}
    )

    await flow.async_step_setup_mode({"setup_mode": "advanced"})
    # Minimal user_input — schema validation is bypassed in unit tests
    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: False,
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_DAILY_DIGEST_ENABLED: False,
            CONF_SENTINEL_DAILY_DIGEST_TIME: "08:00:00",
            CONF_SENTINEL_CAMERA_ENTRY_LINKS: "{}",
        }
    )

    assert result.get("type") == "abort", "expected update-and-abort, not create_entry"
    assert len(update_calls) == 1, "async_update_and_abort should be called once"


@pytest.mark.asyncio
async def test_sentinel_user_flow_with_duplicate_sentinels_updates_first(
    hass: HomeAssistant,
) -> None:
    """User flow with multiple Sentinel subentries updates the first, adds no more."""
    sub1 = DummySubentry("sent1", SUBENTRY_TYPE_SENTINEL, "Sentinel", {})
    sub2 = DummySubentry("sent2", SUBENTRY_TYPE_SENTINEL, "Sentinel", {})
    entry = DummyEntry()
    entry.subentries[sub1.subentry_id] = sub1
    entry.subentries[sub2.subentry_id] = sub2

    flow = _make_sentinel_flow_for_mode(hass, entry)
    update_calls: list[Any] = []
    flow.async_update_and_abort = lambda *args, **_kwargs: (  # type: ignore[assignment]
        update_calls.append(args)
        or {"type": "abort", "reason": "reconfigure_successful"}
    )

    await flow.async_step_setup_mode({"setup_mode": "basic"})
    result = await flow.async_step_basic_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_DAILY_DIGEST_ENABLED: False,
            CONF_SENTINEL_DAILY_DIGEST_TIME: "08:00:00",
        }
    )

    assert result.get("type") == "abort", (
        "must update, not create, when duplicates exist"
    )
    assert len(update_calls) == 1


# ---------------------------------------------------------------------------
# Localized setup_mode step — translation lookup and selector (Issue #494)
# ---------------------------------------------------------------------------


def _load_en_translations() -> dict[str, Any]:
    """Load the integration's English translation file."""
    path = (
        Path(__file__).parents[3]
        / "custom_components"
        / "home_generative_agent"
        / "translations"
        / "en.json"
    )
    with path.open(encoding="utf-8") as fp:
        return json.load(fp)


def _setup_mode_selector_config(result: Any) -> dict[str, Any]:
    """Extract the SelectSelector config from a setup_mode form result."""
    schema = result["data_schema"].schema
    selector = next(value for key, value in schema.items() if str(key) == "setup_mode")
    return selector.config


def _patch_common_translations(
    monkeypatch: pytest.MonkeyPatch, translations: dict[str, str]
) -> list[tuple[Any, ...]]:
    """Patch the localization translation loader; return recorded call args."""
    calls: list[tuple[Any, ...]] = []

    async def _fake_get_translations(*args: Any) -> dict[str, str]:
        calls.append(args)
        return translations

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.localization."
        "async_get_translations",
        _fake_get_translations,
    )
    return calls


@pytest.mark.asyncio
async def test_setup_mode_warning_survives_translation_load_failure(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corrupt translation file (loader raises) degrades to the English text."""

    async def _raise_load_error(*_args: Any) -> dict[str, str]:
        msg = "corrupt translation file"
        raise HomeAssistantError(msg)

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.localization."
        "async_get_translations",
        _raise_load_error,
    )
    existing = DummySubentry(
        "sent1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {CONF_SENTINEL_ENABLED: True},
    )
    entry = DummyEntry()
    entry.subentries[existing.subentry_id] = existing
    flow = _make_sentinel_flow_for_mode(hass, entry)

    result = await flow.async_step_user()

    expected = "\n\n" + _load_en_translations()["common"]["sentinel_overwrite_warning"]
    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("overwrite_warning") == expected


@pytest.mark.asyncio
async def test_feature_setup_mode_warning_falls_back_to_english(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing translations: the warning falls back to the en.json English text."""
    _patch_common_translations(monkeypatch, {})
    existing_feature = DummySubentry(
        "feat1",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {"feature_type": "conversation", "model_provider_id": "prov1"},
    )
    entry = DummyEntry()
    entry.subentries[existing_feature.subentry_id] = existing_feature
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_user()

    expected = "\n\n" + _load_en_translations()["common"]["feature_overwrite_warning"]
    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("overwrite_warning") == expected


@pytest.mark.asyncio
async def test_feature_setup_mode_warning_uses_translation(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Translation available: the overwrite warning comes from the loader."""
    localized = "Lokalizovane varovani pro funkce."
    key = f"component.{DOMAIN}.common.feature_overwrite_warning"
    calls = _patch_common_translations(monkeypatch, {key: localized})

    existing_feature = DummySubentry(
        "feat1",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {"feature_type": "conversation", "model_provider_id": "prov1"},
    )
    entry = DummyEntry()
    entry.subentries[existing_feature.subentry_id] = existing_feature
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_user()

    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("overwrite_warning") == "\n\n" + localized
    assert calls == [(hass, hass.config.language, "common", {DOMAIN})]


@pytest.mark.asyncio
async def test_feature_setup_mode_selector_uses_translation_key(
    hass: HomeAssistant,
) -> None:
    """The setup_mode selector uses plain values with a translation key."""
    entry = DummyEntry()
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_user()

    config = _setup_mode_selector_config(result)
    assert config["options"] == ["basic", "advanced"]
    assert config["translation_key"] == "setup_mode"
    assert config["mode"] == "list"
    assert config["sort"] is False
    assert config["custom_value"] is False


@pytest.mark.asyncio
async def test_feature_setup_mode_translation_hidden_without_existing(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No existing feature subentry: warning stays empty, loader never called."""
    key = f"component.{DOMAIN}.common.feature_overwrite_warning"
    calls = _patch_common_translations(monkeypatch, {key: "\n\nLokalizovane varovani."})
    entry = DummyEntry()
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_user()

    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("overwrite_warning") == ""
    assert calls == []


@pytest.mark.asyncio
async def test_sentinel_setup_mode_warning_falls_back_to_english(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing translations: the warning falls back to the en.json English text."""
    _patch_common_translations(monkeypatch, {})
    existing = DummySubentry(
        "sent1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {CONF_SENTINEL_ENABLED: True},
    )
    entry = DummyEntry()
    entry.subentries[existing.subentry_id] = existing
    flow = _make_sentinel_flow_for_mode(hass, entry)

    result = await flow.async_step_user()

    expected = "\n\n" + _load_en_translations()["common"]["sentinel_overwrite_warning"]
    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("overwrite_warning") == expected


@pytest.mark.asyncio
async def test_sentinel_setup_mode_warning_uses_translation(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Translation available: the overwrite warning comes from the loader."""
    localized = "Lokalizovane varovani pro Sentinel."
    key = f"component.{DOMAIN}.common.sentinel_overwrite_warning"
    calls = _patch_common_translations(monkeypatch, {key: localized})

    existing = DummySubentry(
        "sent1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {CONF_SENTINEL_ENABLED: True},
    )
    entry = DummyEntry()
    entry.subentries[existing.subentry_id] = existing
    flow = _make_sentinel_flow_for_mode(hass, entry)

    result = await flow.async_step_user()

    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("overwrite_warning") == "\n\n" + localized
    assert calls == [(hass, hass.config.language, "common", {DOMAIN})]


@pytest.mark.asyncio
async def test_sentinel_setup_mode_translation_hidden_without_existing(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No existing Sentinel subentry: warning stays empty, loader never called."""
    key = f"component.{DOMAIN}.common.sentinel_overwrite_warning"
    calls = _patch_common_translations(monkeypatch, {key: "\n\nLokalizovane varovani."})
    entry = DummyEntry()
    flow = _make_sentinel_flow_for_mode(hass, entry)

    result = await flow.async_step_user()

    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("overwrite_warning") == ""
    assert calls == []


@pytest.mark.asyncio
async def test_sentinel_setup_mode_selector_uses_translation_key(
    hass: HomeAssistant,
) -> None:
    """The setup_mode selector uses plain values with a translation key."""
    entry = DummyEntry()
    flow = _make_sentinel_flow_for_mode(hass, entry)

    result = await flow.async_step_user()

    config = _setup_mode_selector_config(result)
    assert config["options"] == ["basic", "advanced"]
    assert config["translation_key"] == "setup_mode"
    assert config["mode"] == "list"
    assert config["sort"] is False
    assert config["custom_value"] is False


# ---------------------------------------------------------------------------
# Issue #593: multiple providers side by side
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_model_provider_flow_offers_cloud_when_provider_exists(
    hass: HomeAssistant,
) -> None:
    """Adding a second provider still reaches the cloud provider types."""
    entry = DummyEntry()
    entry.subentries["gem1"] = DummySubentry(
        "gem1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM Gemini",
        {
            "provider_type": "gemini",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization", "embedding"],
            "settings": {"api_key": "gk"},
        },
    )
    flow = _make_compat_flow(hass, entry)
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "step_id": kwargs.get("step_id"),
        "data_schema": kwargs["data_schema"],
    }

    first = cast("dict[str, Any]", await flow.async_step_user())
    assert first.get("step_id") == "deployment"

    second = cast(
        "dict[str, Any]",
        await flow.async_step_deployment({"deployment": "cloud"}),
    )
    assert second.get("step_id") == "provider"
    options: list[Any] = []
    for key, value in second["data_schema"].schema.items():
        if str(key) == "provider_type":
            options = value.config["options"]
    assert [opt["value"] for opt in options] == ["openai", "gemini", "anthropic"]


@pytest.mark.asyncio
async def test_deployment_step_has_no_preselected_default() -> None:
    """
    The deployment choice must be made deliberately.

    A preselected "Edge" reads as "cloud providers are unavailable" once the
    next step drops them from the list (issue #593).
    """
    flow = ModelProviderSubentryFlow()
    captured: dict[str, Any] = {}
    flow.async_show_form = lambda **kwargs: captured.update(kwargs) or {}  # type: ignore[assignment]

    await flow.async_step_deployment()

    defaults = [
        key.default
        for key in captured["data_schema"].schema
        if str(key) == "deployment"
    ]
    assert defaults == [vol.UNDEFINED]


def test_provider_options_fallback_covers_every_type() -> None:
    """A provider stored without a deployment can reconfigure to any type."""
    flow = ModelProviderSubentryFlow()
    flow._deployment = None
    values = [opt["value"] for opt in flow._provider_options()]
    assert set(values) == {
        "ollama",
        "openai_compatible",
        "openai",
        "gemini",
        "anthropic",
    }


def test_embedding_feature_pinned_to_incapable_provider_falls_through() -> None:
    """
    An embedding feature pinned to Anthropic must not select Anthropic.

    Reconfiguring a provider in place keeps its subentry id, so feature
    subentries keep pointing at a provider type that can no longer serve
    them (issue #593).
    """
    anthropic = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM Anthropic",
        {
            "provider_type": "anthropic",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization"],
            "settings": {"api_key": "sk-ant"},
        },
    )
    gemini = DummySubentry(
        "prov2",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM Gemini",
        {
            "provider_type": "gemini",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization", "embedding"],
            "settings": {"api_key": "gk"},
        },
    )
    emb_feature = DummySubentry(
        "emb_feat",
        SUBENTRY_TYPE_FEATURE,
        "Embeddings",
        {"feature_type": "embedding", "model_provider_id": "prov1"},
    )
    entry = DummyEntry()
    entry.subentries = {s.subentry_id: s for s in (anthropic, gemini, emb_feature)}

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_EMBEDDING_MODEL_PROVIDER] == "gemini"


def test_embedding_feature_pinned_to_anthropic_alone_stays_unset() -> None:
    """With only Anthropic configured, embeddings must not be sent to it."""
    anthropic = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM Anthropic",
        {
            "provider_type": "anthropic",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization"],
            "settings": {"api_key": "sk-ant"},
        },
    )
    emb_feature = DummySubentry(
        "emb_feat",
        SUBENTRY_TYPE_FEATURE,
        "Embeddings",
        {"feature_type": "embedding", "model_provider_id": "prov1"},
    )
    entry = DummyEntry()
    entry.subentries = {s.subentry_id: s for s in (anthropic, emb_feature)}

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options.get(CONF_EMBEDDING_MODEL_PROVIDER) != "anthropic"


def test_build_model_deployments_skips_incapable_pinned_provider() -> None:
    """Deployment mapping must not credit Anthropic with embeddings."""
    providers = {
        "prov1": ModelProviderConfig(
            entry_id="prov1",
            name="Cloud-LLM Anthropic",
            provider_type="anthropic",
            capabilities={"chat", "vlm", "summarization"},
            data={"settings": {}},
            deployment="cloud",
        ),
        "prov2": ModelProviderConfig(
            entry_id="prov2",
            name="Primary Ollama",
            provider_type="ollama",
            capabilities={"embedding"},
            data={"settings": {}},
            deployment="edge",
        ),
    }
    emb_feature = DummySubentry(
        "emb_feat",
        SUBENTRY_TYPE_FEATURE,
        "Embeddings",
        {"feature_type": "embedding", "model_provider_id": "prov1"},
    )
    entry = DummyEntry()
    entry.subentries = {"emb_feat": emb_feature}

    deployments = build_model_deployments(entry, providers, {})  # type: ignore[arg-type]
    assert deployments["embedding"] == "edge"


@pytest.mark.asyncio
async def test_feature_notice_names_the_capability_gap(hass: HomeAssistant) -> None:
    """
    The notice distinguishes "no providers" from "no capable provider".

    Telling an Anthropic-only user to "add a model provider" when they already
    have one is what made issue #593 look like a dead end.
    """
    flow = FeatureSubentryFlow()
    flow.hass = hass

    empty_entry = DummyEntry()
    notice = await flow._async_provider_notice(empty_entry, "embedding")  # type: ignore[arg-type]
    assert "No model provider is configured" in notice

    anthropic_entry = DummyEntry()
    anthropic_entry.subentries["prov1"] = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM Anthropic",
        {
            "provider_type": "anthropic",
            "capabilities": ["chat", "vlm", "summarization"],
            "settings": {"api_key": "sk-ant"},
        },
    )
    notice = await flow._async_provider_notice(anthropic_entry, "embedding")  # type: ignore[arg-type]
    assert "None of your model providers support this feature" in notice
    assert "Gemini" in notice
    assert "Anthropic" not in notice


# ---------------------------------------------------------------------------
# Issue #593 review findings: the guard must not over-reach
# ---------------------------------------------------------------------------


def test_unknown_provider_type_keeps_every_category() -> None:
    """
    A provider type the specs have never heard of must fail OPEN.

    "triton" and "docker_runner" are declared in ProviderType and given
    deployment defaults but appear in no MODEL_CATEGORY_SPECS category. A
    guard that answers "unsupported" for them would silently strip such a
    provider of chat, vlm, summarization and embedding all at once.
    """
    provider = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Triton",
        {
            "provider_type": "triton",
            "capabilities": ["chat"],
            "settings": {},
        },
    )
    feature = DummySubentry(
        "feat1",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {"feature_type": "conversation", "model_provider_id": "prov1"},
    )
    entry = DummyEntry()
    entry.subentries = {s.subentry_id: s for s in (provider, feature)}

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_CHAT_MODEL_PROVIDER] == "triton"


def test_substituted_provider_does_not_inherit_the_pinned_model_name() -> None:
    """
    A redirected category must not carry the pinned provider's model name.

    Reconfiguring Gemini to Anthropic leaves the Embeddings feature pinned to
    that subentry with a Gemini model name stored. Resolving the category to a
    capable OpenAI provider and then writing `gemini-embedding-001` onto
    OpenAI's model key would 404 on every embed call while setup still
    reported healthy - #593's silent failure moved to a new provider.
    """
    anthropic = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM Anthropic",
        {
            "provider_type": "anthropic",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization"],
            "settings": {"api_key": "sk-ant"},
        },
    )
    openai = DummySubentry(
        "prov2",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM OpenAI",
        {
            "provider_type": "openai",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization", "embedding"],
            "settings": {"api_key": "sk-openai"},
        },
    )
    emb_feature = DummySubentry(
        "emb_feat",
        SUBENTRY_TYPE_FEATURE,
        "Embeddings",
        {
            "feature_type": "embedding",
            "model_provider_id": "prov1",
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "gemini-embedding-001"},
        },
    )
    entry = DummyEntry()
    entry.subentries = {s.subentry_id: s for s in (anthropic, openai, emb_feature)}

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_EMBEDDING_MODEL_PROVIDER] == "openai"
    assert options[CONF_OPENAI_EMBEDDING_MODEL] != "gemini-embedding-001"
    assert options[CONF_OPENAI_EMBEDDING_MODEL] == RECOMMENDED_OPENAI_EMBEDDING_MODEL


def test_pinned_model_name_survives_when_the_pin_is_honored() -> None:
    """A feature resolved to its own pinned provider keeps its chosen model."""
    openai = DummySubentry(
        "prov2",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM OpenAI",
        {
            "provider_type": "openai",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization", "embedding"],
            "settings": {"api_key": "sk-openai"},
        },
    )
    emb_feature = DummySubentry(
        "emb_feat",
        SUBENTRY_TYPE_FEATURE,
        "Embeddings",
        {
            "feature_type": "embedding",
            "model_provider_id": "prov2",
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "text-embedding-3-large"},
        },
    )
    entry = DummyEntry()
    entry.subentries = {s.subentry_id: s for s in (openai, emb_feature)}

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_OPENAI_EMBEDDING_MODEL] == "text-embedding-3-large"


def _incapable_pin_chain_providers() -> dict[str, ModelProviderConfig]:
    """Anthropic (no embeddings), plus two providers that do have them."""
    return {
        "prov1": ModelProviderConfig(
            entry_id="prov1",
            name="Cloud-LLM Anthropic",
            provider_type="anthropic",
            capabilities={"chat", "vlm", "summarization"},
            data={"settings": {}},
            deployment="cloud",
        ),
        "prov2": ModelProviderConfig(
            entry_id="prov2",
            name="Cloud-LLM Gemini",
            provider_type="gemini",
            capabilities={"chat", "vlm", "summarization", "embedding"},
            data={"settings": {}},
            deployment="cloud",
        ),
        "prov3": ModelProviderConfig(
            entry_id="prov3",
            name="Primary Ollama",
            provider_type="ollama",
            capabilities={"embedding"},
            data={"settings": {}},
            deployment="edge",
        ),
    }


def test_fallback_chain_drops_incapable_pin_but_keeps_the_users_order() -> None:
    """
    An incapable primary promotes the user's own next choice, not insertion order.

    Discarding the whole feature would hand the category to the automatic
    loop, which walks providers in subentry insertion order - here Gemini,
    the provider the user ranked second, would lose to whichever came first.
    """
    providers = _incapable_pin_chain_providers()
    emb_feature = DummySubentry(
        "emb_feat",
        SUBENTRY_TYPE_FEATURE,
        "Embeddings",
        {
            "feature_type": "embedding",
            "model_provider_id": "prov1",
            CONF_FEATURE_FALLBACK_PROVIDER_IDS: ["prov3", "prov2"],
        },
    )
    entry = DummyEntry()
    entry.subentries = {"emb_feat": emb_feature}

    chains = resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]
    assert [p.entry_id for p in chains["embedding"]] == ["prov3", "prov2"]


def test_fallback_chain_keeps_a_capable_pin_first() -> None:
    """A capable pin stays the primary and its ordered fallbacks follow."""
    providers = _incapable_pin_chain_providers()
    emb_feature = DummySubentry(
        "emb_feat",
        SUBENTRY_TYPE_FEATURE,
        "Embeddings",
        {
            "feature_type": "embedding",
            "model_provider_id": "prov2",
            CONF_FEATURE_FALLBACK_PROVIDER_IDS: ["prov3"],
        },
    )
    entry = DummyEntry()
    entry.subentries = {"emb_feat": emb_feature}

    chains = resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]
    assert [p.entry_id for p in chains["embedding"]] == ["prov2", "prov3"]


def test_fallback_chain_falls_through_when_nothing_ranked_is_capable() -> None:
    """With no capable provider in the user's list, the automatic loop takes over."""
    providers = _incapable_pin_chain_providers()
    emb_feature = DummySubentry(
        "emb_feat",
        SUBENTRY_TYPE_FEATURE,
        "Embeddings",
        {"feature_type": "embedding", "model_provider_id": "prov1"},
    )
    entry = DummyEntry()
    entry.subentries = {"emb_feat": emb_feature}

    chains = resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]
    assert chains["embedding"]
    assert all(p.provider_type != "anthropic" for p in chains["embedding"])


def test_provider_picker_hides_a_capability_less_anthropic_subentry() -> None:
    """
    A subentry stored before capabilities existed must not be offered for embeddings.

    Its empty capabilities set passes the caps filter, so the picker used to
    offer Anthropic for Embeddings and the resolver then refused to use it -
    the feature was left silently unserved and the new notice, which only
    renders when the picker is empty, could never fire.
    """
    legacy_anthropic = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM Anthropic",
        {"provider_type": "anthropic", "settings": {"api_key": "sk-ant"}},
    )
    entry = DummyEntry()
    entry.subentries = {"prov1": legacy_anthropic}

    assert _feature_provider_options(entry, "embedding") == []  # type: ignore[arg-type]
    assert [
        opt["value"]
        for opt in _feature_provider_options(entry, "chat")  # type: ignore[arg-type]
    ] == ["prov1"]


def test_runtime_options_and_fallback_chain_agree_on_the_promoted_provider() -> None:
    """
    The category's active provider must be the head of its own fallback chain.

    Setup pairs the embedding model instance built from the runtime options
    with `fallback_chains["embedding"][0]`'s id and deployment. If the two
    disagree - options picking the first capable provider in subentry order
    while the chain promotes the user's first ranked fallback - the instance
    is filed under the wrong provider, the ranked provider is never used and
    the other is retried twice.
    """
    anthropic = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM Anthropic",
        {
            "provider_type": "anthropic",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization"],
            "settings": {"api_key": "sk-ant"},
        },
    )
    gemini = DummySubentry(
        "prov2",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Cloud-LLM Gemini",
        {
            "provider_type": "gemini",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization", "embedding"],
            "settings": {"api_key": "gk"},
        },
    )
    ollama = DummySubentry(
        "prov3",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Primary Ollama",
        {
            "provider_type": "ollama",
            "deployment": "edge",
            "capabilities": ["embedding"],
            "settings": {"base_url": "http://ollama-host:11434"},
        },
    )
    # Pinned to the incapable Anthropic, with Ollama ranked ahead of Gemini.
    # Gemini is the earlier subentry, so an order-blind pick would take it.
    emb_feature = DummySubentry(
        "emb_feat",
        SUBENTRY_TYPE_FEATURE,
        "Embeddings",
        {
            "feature_type": "embedding",
            "model_provider_id": "prov1",
            CONF_FEATURE_FALLBACK_PROVIDER_IDS: ["prov3", "prov2"],
        },
    )
    entry = DummyEntry()
    entry.subentries = {
        s.subentry_id: s for s in (anthropic, gemini, ollama, emb_feature)
    }
    providers = {
        sub.subentry_id: ModelProviderConfig(
            entry_id=sub.subentry_id,
            name=sub.title,
            provider_type=sub.data["provider_type"],
            capabilities=set(sub.data["capabilities"]),
            data={"settings": sub.data["settings"]},
            deployment=sub.data["deployment"],
        )
        for sub in (anthropic, gemini, ollama)
    }

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    chains = resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]
    deployments = build_model_deployments(entry, providers, {})  # type: ignore[arg-type]

    assert chains["embedding"][0].entry_id == "prov3"
    assert options[CONF_EMBEDDING_MODEL_PROVIDER] == "ollama"
    assert deployments["embedding"] == "edge"


def _f1_entry_and_providers() -> tuple[DummyEntry, dict[str, ModelProviderConfig]]:
    """Conversation pinned to Ollama, Embeddings pinned to incapable Anthropic."""
    specs: list[tuple[str, ProviderType, set[str], str]] = [
        ("p0", "openai", {"chat", "vlm", "summarization", "embedding"}, "cloud"),
        ("p1", "ollama", {"chat", "vlm", "summarization", "embedding"}, "edge"),
        ("p2", "anthropic", {"chat", "vlm", "summarization"}, "cloud"),
    ]
    subs = [
        DummySubentry(
            pid,
            SUBENTRY_TYPE_MODEL_PROVIDER,
            pid,
            {
                "provider_type": ptype,
                "capabilities": sorted(caps),
                "deployment": dep,
                "settings": {"base_url": f"http://{pid}"},
            },
        )
        for pid, ptype, caps, dep in specs
    ]
    features = [
        DummySubentry(
            "f_conv",
            SUBENTRY_TYPE_FEATURE,
            "Conversation",
            {"feature_type": "conversation", "model_provider_id": "p1"},
        ),
        DummySubentry(
            "f_emb",
            SUBENTRY_TYPE_FEATURE,
            "Embeddings",
            {"feature_type": "embedding", "model_provider_id": "p2"},
        ),
    ]
    entry = DummyEntry()
    entry.subentries = {s.subentry_id: s for s in [*subs, *features]}
    providers = {
        pid: ModelProviderConfig(
            entry_id=pid,
            name=pid,
            provider_type=ptype,
            capabilities=caps,
            data={"settings": {"base_url": f"http://{pid}"}},
            deployment=dep,
        )
        for pid, ptype, caps, dep in specs
    }
    return entry, providers


def test_all_three_resolvers_agree_when_a_pin_is_dropped() -> None:
    """
    The embedding-piggybacks-on-chat rule must not live in one resolver only.

    With the Embeddings pin dropped, resolve_runtime_options used to reach
    that rule and pick the chat provider while the other two ran the plain
    capability loop and picked the first capable provider in subentry order.
    Setup then paired the model instance built from the options with
    `chains["embedding"][0]`'s id and deployment, so the instance was filed
    under a provider that did not build it, the ranked provider was never
    constructed, and the id comparison that triggers the fallback
    notification compared equal - silently.
    """
    entry, providers = _f1_entry_and_providers()

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    deployments = build_model_deployments(entry, providers, {})  # type: ignore[arg-type]
    chains = resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]

    head = chains["embedding"][0]
    assert options[CONF_EMBEDDING_MODEL_PROVIDER] == head.provider_type
    assert deployments["embedding"] == head.deployment
    # The conversation pin is capable, so embeddings ride along with it.
    assert head.entry_id == "p1"


def test_every_chain_head_matches_its_resolved_provider() -> None:
    """The invariant setup depends on, asserted across all four categories."""
    entry, providers = _f1_entry_and_providers()

    deployments = build_model_deployments(entry, providers, {})  # type: ignore[arg-type]
    chains = resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]

    for category, chain in chains.items():
        assert chain, f"{category} chain is empty"
        assert deployments[category] == chain[0].deployment, category


def test_dangling_pin_keeps_the_users_model_name() -> None:
    """
    A pin naming a deleted provider must not cost the user their model.

    The id is truthy and never equal to the resolved provider's, so the
    "this model name belongs to someone else" check treated it as a foreign
    pin and silently substituted the recommended default. Nothing repairs a
    dangling pin, so the substitution persisted across reloads.
    """
    ollama = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Primary Ollama",
        {
            "provider_type": "ollama",
            "deployment": "edge",
            "capabilities": ["chat", "vlm", "summarization", "embedding"],
            "settings": {"base_url": "http://ollama-host:11434"},
        },
    )
    emb_feature = DummySubentry(
        "emb_feat",
        SUBENTRY_TYPE_FEATURE,
        "Embeddings",
        {
            "feature_type": "embedding",
            "model_provider_id": "deleted-provider",
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "my-custom-embed"},
        },
    )
    entry = DummyEntry()
    entry.subentries = {s.subentry_id: s for s in (ollama, emb_feature)}

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_OLLAMA_EMBEDDING_MODEL] == "my-custom-embed"


def _dangling_conversation_entry() -> DummyEntry:
    """Conversation pinned to a deleted provider; an OpenAI provider remains."""
    openai = DummySubentry(
        "prov_openai",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Primary OpenAI",
        {
            "provider_type": "openai",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization", "embedding"],
            "settings": {"api_key": "sk-test"},
        },
    )
    conversation = DummySubentry(
        "conv_feat",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {
            "feature_type": "conversation",
            "model_provider_id": "deleted-ollama",
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "qwen3.8:latest"},
        },
    )
    entry = DummyEntry()
    entry.subentries = {s.subentry_id: s for s in (openai, conversation)}
    return entry


def test_dangling_pin_warns_where_the_feature_moved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    A feature whose provider was deleted must not move without a word (#1115).

    Deleting the provider now reloads at once, and the resolver hands the
    feature to the first provider that can serve it - possibly a cloud one
    when a local server was deleted. The log says where it went.
    """
    with caplog.at_level("WARNING"):
        resolve_runtime_options(_dangling_conversation_entry())  # type: ignore[arg-type]

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    moved = [m for m in warnings if "no longer exists" in m]
    assert len(moved) == 1
    assert "'conversation'" in moved[0]
    assert "using 'Primary OpenAI' (openai, cloud) instead" in moved[0]


def test_dangling_pin_warning_without_a_replacement(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    With no remaining provider able to serve it, the warning says so.

    The remaining provider serves embeddings only. Deleting the last provider
    of all is a different case: nothing runs and Repairs says so (#1118).
    """
    entry = _dangling_conversation_entry()
    embed_only = DummySubentry(
        "prov_openai",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Primary OpenAI",
        {
            "provider_type": "openai",
            "deployment": "cloud",
            "capabilities": ["embedding"],
            "settings": {"api_key": "sk-test"},
        },
    )
    entry.subentries["prov_openai"] = embed_only

    with caplog.at_level("WARNING"):
        resolve_runtime_options(entry)  # type: ignore[arg-type]

    moved = [
        r.getMessage() for r in caplog.records if "no longer exists" in r.getMessage()
    ]
    assert len(moved) == 1
    assert "no configured provider can serve it" in moved[0]


def test_dangling_sentinel_pin_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    """
    A Sentinel Model pinned to a deleted provider gets one warning, not two.

    The opt-in notice already says it runs on the Conversation model.
    """
    entry = _dangling_conversation_entry()
    sentinel = DummySubentry(
        "sentinel_feat",
        SUBENTRY_TYPE_FEATURE,
        "Sentinel Model",
        {"feature_type": "sentinel_model", "model_provider_id": "deleted-ollama"},
    )
    entry.subentries[sentinel.subentry_id] = sentinel

    with caplog.at_level("WARNING"):
        resolve_runtime_options(entry)  # type: ignore[arg-type]

    about_sentinel = [
        r.getMessage()
        for r in caplog.records
        if r.levelname == "WARNING" and "sentinel" in r.getMessage().lower()
    ]
    assert len(about_sentinel) == 1, about_sentinel
    assert "Conversation model" in about_sentinel[0]


def test_dangling_pin_warning_only_on_the_reload_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The other resolvers run the same decision and must not repeat the line."""
    entry = _dangling_conversation_entry()
    providers = resolve_model_provider_configs(entry, {})  # type: ignore[arg-type]

    with caplog.at_level("WARNING"):
        build_model_deployments(entry, providers, {})  # type: ignore[arg-type]
        resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]

    assert not [r for r in caplog.records if "no longer exists" in r.getMessage()]


def _entry_with_fallbacks(pin: str, fallbacks: list[str]) -> DummyEntry:
    """Conversation on *pin* with ranked *fallbacks*; providers A and C exist."""
    feature = DummySubentry(
        "feat",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {
            "feature_type": "conversation",
            "model_provider_id": pin,
            "fallback_provider_ids": fallbacks,
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: "gpt-5.5"},
        },
    )
    entry = DummyEntry()
    entry.subentries = {
        s.subentry_id: s
        for s in (
            _provider("prov_a", "OpenAI A", "openai", "sk-a"),
            _provider("prov_c", "OpenAI C", "openai", "sk-c"),
            feature,
        )
    }
    return entry


def test_deleted_fallback_is_named_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    A deleted provider that was only a feature's fallback is not dropped unsaid.

    The pin still exists, so the deleted-pin warning does not fire, and the
    feature is left with one fallback of the two it ranked (#1118).
    """
    entry = _entry_with_fallbacks("prov_a", ["deleted-b", "prov_c"])

    with caplog.at_level("WARNING"):
        resolve_runtime_options(entry)  # type: ignore[arg-type]
    providers = resolve_model_provider_configs(entry, {})  # type: ignore[arg-type]
    chains = resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    expected = (
        "Feature 'conversation' ranks 1 fallback model provider(s) that no "
        "longer exist; they are skipped. Open the feature and save it to "
        "choose its fallbacks again."
    )
    assert warnings == [expected]
    assert [p.entry_id for p in chains["chat"]] == ["prov_a", "prov_c"]


def test_deleted_fallback_warning_beside_the_deleted_pin_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Pin and a fallback both deleted: each gets its own line."""
    entry = _entry_with_fallbacks("deleted-a", ["deleted-b", "deleted-b"])

    with caplog.at_level("WARNING"):
        resolve_runtime_options(entry)  # type: ignore[arg-type]

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2, warnings
    assert "is assigned a model provider that no longer exists" in warnings[0]
    assert "ranks 1 fallback model provider(s)" in warnings[1]


def test_deleted_fallback_is_not_logged_with_no_provider_left(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With every provider gone the form cannot drop the ids, so no advice."""
    entry = _entry_with_fallbacks("deleted-a", ["deleted-b"])
    entry.subentries = {"feat": entry.subentries["feat"]}

    with caplog.at_level("WARNING"):
        resolve_runtime_options(entry)  # type: ignore[arg-type]

    assert not [r for r in caplog.records if "fallback" in r.getMessage()]


def test_existing_fallbacks_log_nothing(caplog: pytest.LogCaptureFixture) -> None:
    """Fallbacks that all exist, and the other resolvers, stay quiet."""
    with caplog.at_level("WARNING"):
        resolve_runtime_options(_entry_with_fallbacks("prov_a", ["prov_c"]))  # type: ignore[arg-type]
        entry = _entry_with_fallbacks("prov_a", ["deleted-b"])
        providers = resolve_model_provider_configs(entry, {})  # type: ignore[arg-type]
        build_model_deployments(entry, providers, {})  # type: ignore[arg-type]
        resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]

    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def _provider(sid: str, name: str, ptype: str, key: str) -> DummySubentry:
    """Return a cloud provider subentry serving chat and Sentinel."""
    return DummySubentry(
        sid,
        SUBENTRY_TYPE_MODEL_PROVIDER,
        name,
        {
            "provider_type": ptype,
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization", "sentinel"],
            "settings": {"api_key": key},
        },
    )


def _fallback_entry(
    feature_type: str, model_name: str, fallbacks: list[str]
) -> DummyEntry:
    """
    Feature pinned to deleted provider A, with ranked fallbacks.

    C comes before B in subentry order, so automatic selection would pick C.
    """
    feature = DummySubentry(
        "feat",
        SUBENTRY_TYPE_FEATURE,
        feature_type,
        {
            "feature_type": feature_type,
            "model_provider_id": "deleted-a",
            "fallback_provider_ids": fallbacks,
            CONF_FEATURE_MODEL: {CONF_FEATURE_MODEL_NAME: model_name},
        },
    )
    entry = DummyEntry()
    entry.subentries = {
        s.subentry_id: s
        for s in (
            _provider("prov_c", "Account C", "openai", "sk-c"),
            _provider("prov_b", "Account B", "openai", "sk-b"),
            feature,
        )
    }
    return entry


def test_dangling_pin_promotes_the_features_own_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    A deleted pin hands the feature to its ranked fallback, not the first provider.

    _feature_chain returned nothing once the pin was gone, so the fallbacks
    the user ranked were ignored and automatic selection picked C (#1118).
    Every resolver must agree on B, and the warning must name it.
    """
    entry = _fallback_entry("conversation", "gpt-6-luna", ["prov_b"])
    providers = resolve_model_provider_configs(entry, {})  # type: ignore[arg-type]

    with caplog.at_level("WARNING"):
        options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    chains = resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]

    assert chains["chat"][0].entry_id == "prov_b"
    assert options[CONF_CHAT_MODEL_PROVIDER] == "openai"
    assert options[CONF_OPENAI_CHAT_MODEL] == "gpt-6-luna"
    moved = [
        r.getMessage() for r in caplog.records if "no longer exists" in r.getMessage()
    ]
    assert len(moved) == 1
    assert "using 'Account B'" in moved[0]


def test_dangling_pin_skips_deleted_fallbacks_too() -> None:
    """A fallback that was deleted as well is skipped; the next one is used."""
    entry = _fallback_entry("conversation", "gpt-6-luna", ["deleted-x", "prov_b"])
    providers = resolve_model_provider_configs(entry, {})  # type: ignore[arg-type]
    chains = resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]
    assert chains["chat"][0].entry_id == "prov_b"


def test_dangling_pin_without_fallbacks_still_selects_automatically() -> None:
    """With no ranked fallback left, the first capable provider serves it."""
    entry = _fallback_entry("conversation", "gpt-6-luna", [])
    providers = resolve_model_provider_configs(entry, {})  # type: ignore[arg-type]
    chains = resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]
    assert chains["chat"][0].entry_id == "prov_c"


def test_dangling_sentinel_pin_runs_on_its_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    A Sentinel Model whose provider was deleted uses its ranked fallback.

    It is not filled automatically, so before #1118 it ran on the
    Conversation model; with a fallback it now runs there, and says so.
    """
    entry = _fallback_entry("sentinel_model", "gpt-6-luna", ["prov_b"])

    with caplog.at_level("WARNING"):
        options = resolve_runtime_options(entry)  # type: ignore[arg-type]

    assert options[CONF_SENTINEL_MODEL_PROVIDER] == "openai"
    assert options[CONF_OPENAI_SENTINEL_MODEL] == "gpt-6-luna"
    about = [
        r.getMessage()
        for r in caplog.records
        if r.levelname == "WARNING" and "sentinel" in r.getMessage().lower()
    ]
    assert len(about) == 1, about
    assert "using 'Account B'" in about[0]


def test_dangling_pin_drops_a_model_name_of_another_type() -> None:
    """
    A Gemini model name is not sent to the OpenAI provider the feature moved to.

    The name was kept for any dangling pin, so every request asked OpenAI for
    a Gemini model and failed (#1118). The recommended model stands in.
    """
    entry = _fallback_entry("conversation", "gemini-3.5-flash-lite", ["prov_b"])
    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_OPENAI_CHAT_MODEL] == RECOMMENDED_OPENAI_CHAT_MODEL


def test_dangling_pin_keeps_a_custom_name_of_the_same_family() -> None:
    """An unlisted OpenAI name moving to another OpenAI account is kept."""
    entry = _fallback_entry("conversation", "gpt-6.2-astra", ["prov_b"])
    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_OPENAI_CHAT_MODEL] == "gpt-6.2-astra"


def test_dangling_pin_skips_a_fallback_without_the_capability() -> None:
    """A ranked fallback that cannot serve the category is passed over."""
    entry = _fallback_entry("conversation", "gpt-6-luna", ["prov_e", "prov_b"])
    entry.subentries["prov_e"] = DummySubentry(
        "prov_e",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Embed only",
        {
            "provider_type": "openai",
            "deployment": "cloud",
            "capabilities": ["embedding"],
            "settings": {"api_key": "sk-e"},
        },
    )
    providers = resolve_model_provider_configs(entry, {})  # type: ignore[arg-type]
    chains = resolve_fallback_chains(entry, providers, {})  # type: ignore[arg-type]
    assert chains["chat"][0].entry_id == "prov_b"


def test_dangling_sentinel_pin_without_fallback_is_not_moved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no fallback, Sentinel runs on the Conversation model, not provider C."""
    entry = _fallback_entry("sentinel_model", "gpt-6-luna", [])
    with caplog.at_level("WARNING"):
        options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert CONF_SENTINEL_MODEL_PROVIDER not in options
    assert not [r for r in caplog.records if "no longer exists" in r.getMessage()]


def test_dangling_ollama_default_is_not_sent_to_openai() -> None:
    """Ollama's default gpt-oss looks like an OpenAI name but must not move there."""
    entry = _fallback_entry("conversation", "gpt-oss", ["prov_b"])
    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_OPENAI_CHAT_MODEL] == RECOMMENDED_OPENAI_CHAT_MODEL


@pytest.mark.parametrize(
    ("name", "provider_type", "fits"),
    [
        ("gpt-6-luna", "openai", True),
        ("ft:gpt-6-luna:org::abc", "openai", False),
        ("gpt-oss", "openai", False),
        ("gpt-oss:20b", "openai", False),
        ("GPT-6-LUNA", "openai", True),
        ("gemini-3.5-flash-lite", "openai", False),
        ("qwen3.8:latest", "openai", False),
        ("gemini-3.6-flash", "gemini", True),
        ("gpt-6-luna", "gemini", False),
        ("claude-sonnet-4-6", "anthropic", True),
        ("gemini-3.6-flash", "anthropic", False),
        ("qwen3.8:latest", "ollama", True),
        ("gpt-oss", "ollama", True),
        ("gpt-6-luna", "ollama", False),
        ("claude-sonnet-4-6", "ollama", False),
        ("gpt-4o", "ollama", False),
        ("claude-local:latest", "ollama", True),
        ("qwen3.8", "ollama", True),
        ("gpt-6-luna", "openai_compatible", True),
        ("gpt-oss", "openai_compatible", False),
        ("qwen3.8:latest", "openai_compatible", False),
        ("claude-sonnet-4-6", "openai_compatible", True),
        ("Qwen/Qwen3-32B", "openai_compatible", True),
        ("gemini-3.6-flash", "openai_compatible", True),
        ("", "ollama", False),
        (None, "openai", False),
    ],
)
def test_model_name_fits(name: object, provider_type: str, fits: bool) -> None:  # noqa: FBT001
    """A dangling pin's model name is judged against the new provider's type."""
    assert _model_name_fits(name, provider_type) is fits


def test_dropped_pin_warning_names_the_provider_actually_used(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    The warning must name the real destination, not a placeholder.

    It used to say "using 'another configured provider' instead" whenever the
    user's own ranked list came back empty - including when nothing was
    selected at all, so the line claimed a substitution that never happened.
    """
    entry, providers = _f1_entry_and_providers()
    _ = providers

    with caplog.at_level("WARNING"):
        resolve_runtime_options(entry)  # type: ignore[arg-type]

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("has no embedding support" in m for m in warnings)
    assert any("using 'p1' instead" in m for m in warnings)
    assert not any("another configured provider" in m for m in warnings)


@pytest.mark.asyncio
async def test_provider_step_default_is_always_an_offered_option(
    hass: HomeAssistant,
) -> None:
    """
    The pre-selected provider type must be one the deployment actually offers.

    The step defaulted to a hardcoded "ollama". After choosing Cloud - which
    offers OpenAI, Gemini and Anthropic - that value is absent from the
    select's own options, so Home Assistant renders the raw value instead of
    a label and the field shows a provider that cannot be picked from it.
    """
    entry = DummyEntry()
    flow = _make_compat_flow(hass, entry)
    captured: dict[str, Any] = {}
    flow.async_show_form = lambda **kwargs: captured.update(kwargs) or {}  # type: ignore[assignment]

    await flow.async_step_deployment({"deployment": "cloud"})

    schema = captured["data_schema"].schema
    provider_key = next(k for k in schema if str(k) == "provider_type")
    offered = [opt["value"] for opt in schema[provider_key].config["options"]]
    assert offered == ["openai", "gemini", "anthropic"]
    assert provider_key.default() in offered


@pytest.mark.asyncio
async def test_new_provider_name_follows_the_type_actually_chosen(
    hass: HomeAssistant,
) -> None:
    """
    A new provider must not arrive pre-named after a type the user did not pick.

    The name field was pre-filled from the defaulted type, so accepting the
    form as offered created an Anthropic provider titled "Primary Ollama" -
    `user_input.get("name")` is truthy, so the stale name won.
    """
    entry = DummyEntry()
    flow = _make_compat_flow(hass, entry)
    captured: dict[str, Any] = {}
    flow.async_show_form = lambda **kwargs: captured.update(kwargs) or {}  # type: ignore[assignment]

    await flow.async_step_deployment({"deployment": "cloud"})
    name_key = next(k for k in captured["data_schema"].schema if str(k) == "name")
    assert name_key.default is vol.UNDEFINED

    # Submitting with the field untouched names it after the chosen type.
    await flow.async_step_provider({"provider_type": "anthropic"})
    assert flow._name == "Cloud-LLM Anthropic"


@pytest.mark.asyncio
async def test_reconfigure_keeps_the_existing_provider_title(
    hass: HomeAssistant,
) -> None:
    """A reconfigure must still offer the title the user already chose."""
    entry = DummyEntry()
    entry.subentries["gem1"] = DummySubentry(
        "gem1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "My Own Gemini Name",
        {
            "provider_type": "gemini",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization", "embedding"],
            "settings": {"api_key": "gk"},
        },
    )
    flow = _make_compat_flow(hass, entry)
    flow.context = {"source": "reconfigure", "subentry_id": "gem1"}
    flow._source = "reconfigure"
    captured: dict[str, Any] = {}
    flow.async_show_form = lambda **kwargs: captured.update(kwargs) or {}  # type: ignore[assignment]

    await flow.async_step_user()

    schema = captured["data_schema"].schema
    provider_key = next(k for k in schema if str(k) == "provider_type")
    name_key = next(k for k in schema if str(k) == "name")
    assert provider_key.default() == "gemini"
    assert name_key.default() == "My Own Gemini Name"


@pytest.mark.asyncio
async def test_reconfigure_to_another_type_does_not_prefill_the_old_credential(
    hass: HomeAssistant,
) -> None:
    """
    Switching a provider's type must not carry the old service's key across.

    Every cloud provider stores its credential under settings["api_key"], so
    pre-filling from the stored subentry put the Gemini key into the Anthropic
    key field. Being a password field it renders as dots, so submitting sends
    that key to api.anthropic.com for validation and returns "Invalid
    credentials" for a key that was never wrong.
    """
    entry = DummyEntry()
    entry.subentries["gem1"] = DummySubentry(
        "gem1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Primary Gemini",
        {
            "provider_type": "gemini",
            "deployment": "cloud",
            "capabilities": ["chat", "vlm", "summarization", "embedding"],
            "settings": {"api_key": "GEMINI-SECRET"},
        },
    )
    flow = _make_compat_flow(hass, entry)
    flow.context = {"source": "reconfigure", "subentry_id": "gem1"}
    flow._source = "reconfigure"
    captured: dict[str, Any] = {}
    flow.async_show_form = lambda **kwargs: captured.update(kwargs) or {}  # type: ignore[assignment]

    # Reconfiguring to Anthropic: the key field must come up empty.
    flow._provider_type = "anthropic"
    await flow.async_step_settings()
    key = next(
        k for k in captured["data_schema"].schema if str(k) == CONF_ANTHROPIC_API_KEY
    )
    assert key.default() == ""
    assert captured["data_schema"].schema[key] is not None
    assert "GEMINI-SECRET" not in str(key.description)

    # Reconfiguring Gemini as Gemini still remembers its own key.
    captured.clear()
    flow._provider_type = "gemini"
    await flow.async_step_settings()
    key = next(
        k for k in captured["data_schema"].schema if str(k) == CONF_GEMINI_API_KEY
    )
    assert key.default() == "GEMINI-SECRET"


# ---------------------------------------------------------------------------
# Per-model thinking configuration (issue #580)
# ---------------------------------------------------------------------------


def _thinking_flow(
    hass: HomeAssistant, entry: DummyEntry, feature: DummySubentry
) -> FeatureSubentryFlow:
    """Build a FeatureSubentryFlow wired to a dummy entry for thinking tests."""
    flow = FeatureSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
        "description_placeholders": kwargs.get("description_placeholders"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }

    def _update_subentry(
        _entry: DummyEntry,
        subentry: DummySubentry,
        data: Mapping[str, Any],
        title: str | None,
    ) -> None:
        _ = title
        subentry.data = {**subentry.data, **data}

    flow.hass.config_entries.async_update_subentry = (  # type: ignore[assignment]
        _update_subentry
    )
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)
    flow.context["subentry_id"] = feature.subentry_id
    return flow


def _thinking_entry(
    feature_model: dict[str, Any] | None = None,
) -> tuple[DummyEntry, DummySubentry]:
    """Build a dummy entry with an openai_compatible chat provider + feature."""
    provider = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "llama.cpp",
        {
            "provider_type": "openai_compatible",
            "capabilities": ["chat"],
            "settings": {"base_url": "http://llama:8080", "api_key": "none"},
        },
    )
    feature_data: dict[str, Any] = {
        "feature_type": "conversation",
        "model_provider_id": "prov1",
        "name": "Conversation",
    }
    if feature_model is not None:
        feature_data[CONF_FEATURE_MODEL] = feature_model
    feature = DummySubentry(
        "feature1", SUBENTRY_TYPE_FEATURE, "Conversation", feature_data
    )
    entry = DummyEntry()
    entry.subentries = {
        provider.subentry_id: provider,
        feature.subentry_id: feature,
    }
    return entry, feature


def _schema_keys(form: Mapping[str, Any]) -> set[str]:
    return {str(key) for key in form["data_schema"].schema}


@pytest.mark.asyncio
async def test_feature_flow_openai_compatible_shows_thinking_fields(
    hass: HomeAssistant,
) -> None:
    """The chat model form offers thinking + budget for OpenAI-compatible."""
    entry, feature = _thinking_entry()
    flow = _thinking_flow(hass, entry, feature)

    await flow.async_step_user()
    form = await flow.async_step_conversation({"model_provider_id": "prov1"})
    keys = _schema_keys(form)
    assert CONF_FEATURE_MODEL_REASONING in keys
    assert CONF_FEATURE_MODEL_REASONING_BUDGET in keys


@pytest.mark.asyncio
async def test_feature_flow_saves_thinking_per_model(hass: HomeAssistant) -> None:
    """Saving thinking settings stores flat values plus a per-model entry."""
    entry, feature = _thinking_entry()
    flow = _thinking_flow(hass, entry, feature)

    await flow.async_step_user()
    await flow.async_step_conversation({"model_provider_id": "prov1"})
    result = await flow.async_step_feature_model(
        {
            CONF_FEATURE_MODEL_NAME: "gemma-4-e4b",
            CONF_FEATURE_MODEL_REASONING: "true",
            CONF_FEATURE_MODEL_REASONING_BUDGET: 512.0,
        }
    )
    assert result.get("type") == "abort"
    model = feature.data[CONF_FEATURE_MODEL]
    assert model[CONF_FEATURE_MODEL_REASONING] is True
    assert model[CONF_FEATURE_MODEL_REASONING_BUDGET] == 512
    assert model[CONF_FEATURE_MODEL_REASONING_BY_MODEL] == {
        "gemma-4-e4b": {"reasoning": True, "budget": 512}
    }


@pytest.mark.asyncio
async def test_feature_flow_switching_model_restores_remembered_thinking(
    hass: HomeAssistant,
) -> None:
    """Switching to a remembered model wins over the stale on-screen values."""
    entry, feature = _thinking_entry(
        {
            CONF_FEATURE_MODEL_NAME: "gemma-4-e4b",
            CONF_FEATURE_MODEL_REASONING: True,
            CONF_FEATURE_MODEL_REASONING_BUDGET: 512,
            CONF_FEATURE_MODEL_REASONING_BY_MODEL: {
                "gemma-4-e4b": {"reasoning": True, "budget": 512},
                "qwen3-8b": {"reasoning": False},
            },
        }
    )
    flow = _thinking_flow(hass, entry, feature)

    await flow.async_step_user()
    await flow.async_step_conversation({"model_provider_id": "prov1"})
    # The submitted thinking fields still show Gemma's values; Qwen's
    # remembered entry must win.
    result = await flow.async_step_feature_model(
        {
            CONF_FEATURE_MODEL_NAME: "qwen3-8b",
            CONF_FEATURE_MODEL_REASONING: "true",
            CONF_FEATURE_MODEL_REASONING_BUDGET: 512.0,
        }
    )
    assert result.get("type") == "abort"
    model = feature.data[CONF_FEATURE_MODEL]
    assert model[CONF_FEATURE_MODEL_REASONING] is False
    assert CONF_FEATURE_MODEL_REASONING_BUDGET not in model
    assert model[CONF_FEATURE_MODEL_REASONING_BY_MODEL] == {
        "gemma-4-e4b": {"reasoning": True, "budget": 512},
        "qwen3-8b": {"reasoning": False},
    }


@pytest.mark.asyncio
async def test_feature_flow_switching_back_restores_first_model(
    hass: HomeAssistant,
) -> None:
    """Round-trip Gemma -> Qwen -> Gemma restores Gemma's budget."""
    entry, feature = _thinking_entry(
        {
            CONF_FEATURE_MODEL_NAME: "qwen3-8b",
            CONF_FEATURE_MODEL_REASONING: False,
            CONF_FEATURE_MODEL_REASONING_BY_MODEL: {
                "gemma-4-e4b": {"reasoning": True, "budget": 512},
                "qwen3-8b": {"reasoning": False},
            },
        }
    )
    flow = _thinking_flow(hass, entry, feature)

    await flow.async_step_user()
    await flow.async_step_conversation({"model_provider_id": "prov1"})
    result = await flow.async_step_feature_model(
        {
            CONF_FEATURE_MODEL_NAME: "gemma-4-e4b",
            CONF_FEATURE_MODEL_REASONING: "false",
        }
    )
    assert result.get("type") == "abort"
    model = feature.data[CONF_FEATURE_MODEL]
    assert model[CONF_FEATURE_MODEL_REASONING] is True
    assert model[CONF_FEATURE_MODEL_REASONING_BUDGET] == 512


def test_resolve_runtime_options_chat_thinking_propagates() -> None:
    """Chat thinking settings resolve into provider-agnostic runtime options."""
    by_model = {
        "gemma-4-e4b": {"reasoning": True, "budget": 512},
        "qwen3-8b": {"reasoning": False},
    }
    entry, _feature = _thinking_entry(
        {
            CONF_FEATURE_MODEL_NAME: "gemma-4-e4b",
            CONF_FEATURE_MODEL_REASONING: True,
            CONF_FEATURE_MODEL_REASONING_BUDGET: 512,
            CONF_FEATURE_MODEL_REASONING_BY_MODEL: by_model,
        }
    )

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_CHAT_REASONING] is True
    assert options[CONF_CHAT_REASONING_BUDGET] == 512
    assert options[CONF_CHAT_REASONING_BY_MODEL] == by_model


def test_resolve_runtime_options_chat_thinking_off_propagates_false() -> None:
    """Explicit Off (False) survives resolution instead of being dropped."""
    entry, _feature = _thinking_entry(
        {
            CONF_FEATURE_MODEL_NAME: "qwen3-8b",
            CONF_FEATURE_MODEL_REASONING: False,
        }
    )

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_CHAT_REASONING] is False
    assert CONF_CHAT_REASONING_BUDGET not in options


def test_resolve_runtime_options_ollama_reasoning_false_kept() -> None:
    """Ollama chat with explicit Off resolves CONF_OLLAMA_REASONING=False."""
    provider = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Primary Ollama",
        {
            "provider_type": "ollama",
            "capabilities": ["chat"],
            "settings": {"base_url": "http://ollama:11434"},
        },
    )
    feature = DummySubentry(
        "feature1",
        SUBENTRY_TYPE_FEATURE,
        "Conversation",
        {
            "feature_type": "conversation",
            "model_provider_id": "prov1",
            "name": "Conversation",
            CONF_FEATURE_MODEL: {
                CONF_FEATURE_MODEL_NAME: "qwen3:8b",
                CONF_FEATURE_MODEL_REASONING: False,
            },
        },
    )
    entry = DummyEntry()
    entry.subentries = {
        provider.subentry_id: provider,
        feature.subentry_id: feature,
    }

    options = resolve_runtime_options(entry)  # type: ignore[arg-type]
    assert options[CONF_OLLAMA_REASONING] is False
    assert options[CONF_CHAT_REASONING] is False


@pytest.mark.asyncio
async def test_feature_flow_switching_to_unremembered_model_uses_defaults(
    hass: HomeAssistant,
) -> None:
    """A model with no remembered entry never inherits the on-screen values."""
    entry, feature = _thinking_entry(
        {
            CONF_FEATURE_MODEL_NAME: "gemma-4-e4b",
            CONF_FEATURE_MODEL_REASONING: True,
            CONF_FEATURE_MODEL_REASONING_BUDGET: 8192,
            CONF_FEATURE_MODEL_REASONING_BY_MODEL: {
                "gemma-4-e4b": {"reasoning": True, "budget": 8192},
            },
        }
    )
    flow = _thinking_flow(hass, entry, feature)

    await flow.async_step_user()
    await flow.async_step_conversation({"model_provider_id": "prov1"})
    # The form still shows gemma's values; phi-4 must not inherit them.
    result = await flow.async_step_feature_model(
        {
            CONF_FEATURE_MODEL_NAME: "phi-4",
            CONF_FEATURE_MODEL_REASONING: "true",
            CONF_FEATURE_MODEL_REASONING_BUDGET: 8192.0,
        }
    )
    assert result.get("type") == "abort"
    model = feature.data[CONF_FEATURE_MODEL]
    assert CONF_FEATURE_MODEL_REASONING not in model
    assert CONF_FEATURE_MODEL_REASONING_BUDGET not in model
    assert model[CONF_FEATURE_MODEL_REASONING_BY_MODEL] == {
        "gemma-4-e4b": {"reasoning": True, "budget": 8192},
    }


@pytest.mark.asyncio
async def test_feature_flow_budget_with_default_enables_thinking(
    hass: HomeAssistant,
) -> None:
    """Entering a budget while the select is at Provider default turns On."""
    entry, feature = _thinking_entry({CONF_FEATURE_MODEL_NAME: "gemma-4-e4b"})
    flow = _thinking_flow(hass, entry, feature)

    await flow.async_step_user()
    await flow.async_step_conversation({"model_provider_id": "prov1"})
    result = await flow.async_step_feature_model(
        {
            CONF_FEATURE_MODEL_NAME: "gemma-4-e4b",
            CONF_FEATURE_MODEL_REASONING: "default",
            CONF_FEATURE_MODEL_REASONING_BUDGET: 512.0,
        }
    )
    assert result.get("type") == "abort"
    model = feature.data[CONF_FEATURE_MODEL]
    assert model[CONF_FEATURE_MODEL_REASONING] is True
    assert model[CONF_FEATURE_MODEL_REASONING_BUDGET] == 512
    assert model[CONF_FEATURE_MODEL_REASONING_BY_MODEL] == {
        "gemma-4-e4b": {"reasoning": True, "budget": 512}
    }


@pytest.mark.asyncio
async def test_sentinel_subentry_flow_persists_network_audit_keys(
    hass: HomeAssistant,
) -> None:
    """The advanced Sentinel form carries the network-audit keys through."""
    from custom_components.home_generative_agent.const import (  # noqa: PLC0415
        CONF_SENTINEL_AUTH_IP_RETENTION_DAYS,
        CONF_SENTINEL_HA_TOKEN_STALE_DAYS,
        CONF_SENTINEL_NETWORK_ENABLED,
        CONF_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN,
    )

    entry = DummyEntry()
    flow = SentinelSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
    }
    flow.async_create_entry = lambda **kwargs: {  # type: ignore[assignment]
        "type": "create_entry",
        "title": kwargs.get("title"),
        "data": kwargs.get("data"),
    }
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)

    form = await flow.async_step_settings()
    data_schema = cast("Any", form).get("data_schema")
    assert data_schema is not None
    schema_keys = {str(getattr(k, "schema", k)) for k in data_schema.schema}
    for key in (
        CONF_SENTINEL_NETWORK_ENABLED,
        CONF_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN,
        CONF_SENTINEL_HA_TOKEN_STALE_DAYS,
        CONF_SENTINEL_AUTH_IP_RETENTION_DAYS,
    ):
        assert key in schema_keys, key

    result = await flow.async_step_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_INTERVAL_SECONDS: 300,
            CONF_EXPLAIN_ENABLED: False,
            CONF_SENTINEL_NETWORK_ENABLED: False,
            CONF_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN: 45,
            CONF_SENTINEL_HA_TOKEN_STALE_DAYS: 30,
            CONF_SENTINEL_AUTH_IP_RETENTION_DAYS: 10,
        }
    )
    assert result.get("type") == "create_entry"
    data = result.get("data")
    assert data is not None
    assert data[CONF_SENTINEL_NETWORK_ENABLED] is False
    assert data[CONF_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN] == 45
    assert data[CONF_SENTINEL_HA_TOKEN_STALE_DAYS] == 30
    assert data[CONF_SENTINEL_AUTH_IP_RETENTION_DAYS] == 10


def test_runtime_options_default_network_audit_keys() -> None:
    """A Sentinel subentry without the new keys resolves to their defaults."""
    from custom_components.home_generative_agent.const import (  # noqa: PLC0415
        CONF_SENTINEL_AUTH_IP_RETENTION_DAYS,
        CONF_SENTINEL_HA_TOKEN_STALE_DAYS,
        CONF_SENTINEL_NETWORK_ENABLED,
        CONF_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN,
        RECOMMENDED_SENTINEL_AUTH_IP_RETENTION_DAYS,
        RECOMMENDED_SENTINEL_HA_TOKEN_STALE_DAYS,
        RECOMMENDED_SENTINEL_NETWORK_ENABLED,
        RECOMMENDED_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN,
    )
    from custom_components.home_generative_agent.core.subentry_resolver import (  # noqa: PLC0415
        resolve_runtime_options,
    )

    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        subentries_data=[
            {
                "subentry_type": SUBENTRY_TYPE_SENTINEL,
                "title": "Sentinel",
                "unique_id": None,
                "data": {CONF_SENTINEL_ENABLED: True},
            }
        ],
    )
    options = resolve_runtime_options(entry)
    assert (
        options[CONF_SENTINEL_NETWORK_ENABLED] is RECOMMENDED_SENTINEL_NETWORK_ENABLED
    )
    assert (
        options[CONF_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN]
        == RECOMMENDED_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN
    )
    assert (
        options[CONF_SENTINEL_HA_TOKEN_STALE_DAYS]
        == RECOMMENDED_SENTINEL_HA_TOKEN_STALE_DAYS
    )
    assert (
        options[CONF_SENTINEL_AUTH_IP_RETENTION_DAYS]
        == RECOMMENDED_SENTINEL_AUTH_IP_RETENTION_DAYS
    )


# --- STT request format and extra request body (issue #610) ------------------


def _has_field(form: Any, field: str) -> bool:
    """Whether a shown form's schema carries this field at all."""
    return any(
        getattr(key, "schema", None) == field for key in form["data_schema"].schema
    )


async def _local_stt_flow_to_model(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> SttProviderSubentryFlow:
    """Walk a local STT flow up to the model step."""

    async def _noop_validate(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        "custom_components.home_generative_agent.flows.openai_compatible_endpoint.validate_openai_compatible_url",
        _noop_validate,
    )
    flow = _make_stt_flow(hass, DummyEntry())
    await flow.async_step_provider({"provider_type": "local", "name": "STT - Local"})
    await flow.async_step_credentials({"base_url": "http://openrouter-proxy:8000"})
    return flow


@pytest.mark.asyncio
async def test_stt_local_flow_stores_request_format_and_extra_body(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The local model step stores the picked format and the parsed JSON body."""
    flow = await _local_stt_flow_to_model(hass, monkeypatch)
    result = await flow.async_step_model(
        {
            "model_name": "microsoft/mai-transcribe-2",
            "request_format": "json_base64",
            "extra_body": '{"provider": {"options": {"azure": {"x": 1}}}}',
        }
    )
    assert result.get("type") == "create_entry"
    model = (result.get("data") or {})["model"]
    assert model["request_format"] == "json_base64"
    assert model["extra_body"] == {"provider": {"options": {"azure": {"x": 1}}}}


@pytest.mark.asyncio
async def test_stt_local_flow_defaults_to_multipart_and_empty_body(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leaving both new fields alone keeps the pre-#610 wire behavior."""
    flow = await _local_stt_flow_to_model(hass, monkeypatch)
    result = await flow.async_step_model({"model_name": "whisper-1"})
    model = (result.get("data") or {})["model"]
    assert model["request_format"] == "multipart"
    assert model["extra_body"] == {}


@pytest.mark.asyncio
async def test_stt_flow_rejects_malformed_extra_body(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Broken JSON keeps the user on the form with what they typed intact."""
    flow = await _local_stt_flow_to_model(hass, monkeypatch)
    typed = '{"provider": {'
    result = await flow.async_step_model(
        {"model_name": "whisper-1", "extra_body": typed}
    )
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_extra_body"
    # Losing a long hand-written body to one missing brace would be brutal.
    assert _schema_marker(result, "extra_body").default() == typed


@pytest.mark.asyncio
async def test_stt_flow_rejects_non_object_extra_body(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid JSON that is not an object has nowhere to merge into."""
    flow = await _local_stt_flow_to_model(hass, monkeypatch)
    result = await flow.async_step_model(
        {"model_name": "whisper-1", "extra_body": '["provider"]'}
    )
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_extra_body"


@pytest.mark.asyncio
async def test_stt_openai_flow_has_no_request_format_field(
    hass: HomeAssistant,
) -> None:
    """
    The OpenAI API speaks multipart only, so the format picker is local-only.

    The extra body field stays, though: it still reaches OpenAI transcription
    parameters that HGA does not surface.
    """
    flow = _make_stt_flow(hass, DummyEntry())
    await flow.async_step_provider({"provider_type": "openai", "name": "STT - OpenAI"})
    form = await flow.async_step_model()
    assert not _has_field(form, "request_format")
    assert _has_field(form, "extra_body")


@pytest.mark.asyncio
async def test_stt_openai_flow_stores_multipart_regardless(
    hass: HomeAssistant,
) -> None:
    """An OpenAI subentry never stores the JSON format, even if posted."""
    flow = _make_stt_flow(hass, DummyEntry())
    await flow.async_step_provider({"provider_type": "openai", "name": "STT - OpenAI"})
    result = await flow.async_step_model(
        {"model_name": "whisper-1", "request_format": "json_base64"}
    )
    assert (result.get("data") or {})["model"]["request_format"] == "multipart"


@pytest.mark.asyncio
async def test_stt_flow_reshows_stored_extra_body_as_json_text(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stored body comes back as editable text, not a Python dict repr."""
    flow = await _local_stt_flow_to_model(hass, monkeypatch)
    await flow.async_step_model(
        {"model_name": "whisper-1", "extra_body": '{"hotwords": "Frigate"}'}
    )
    cast("Any", flow)._model = {"extra_body": {"hotwords": "Frigate"}}
    form = await flow.async_step_model()
    shown = _schema_marker(form, "extra_body").default()
    assert json.loads(shown) == {"hotwords": "Frigate"}


@pytest.mark.asyncio
async def test_stt_flow_rejects_deeply_nested_extra_body(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Deeply nested JSON is rejected, not raised.

    json.loads blows the stack on this input, and RecursionError is a
    RuntimeError rather than a ValueError — so without an explicit catch the
    one input this field exists to sanitize takes the whole flow down.
    """
    flow = await _local_stt_flow_to_model(hass, monkeypatch)
    nested = "[" * 100000 + "]" * 100000
    result = await flow.async_step_model(
        {"model_name": "whisper-1", "extra_body": nested}
    )
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_extra_body"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["stream", "file", "input_audio"])
async def test_stt_flow_rejects_transport_owned_extra_body_keys(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """
    HGA owns how the audio and the response are carried.

    `stream` is the one that matters: an endpoint honoring it answers with
    text/event-stream, the SDK hands that back as a plain string, and a plain
    string is exactly what a successful transcript looks like — so raw SSE
    frames would be spoken back as the utterance with no error anywhere.
    """
    flow = await _local_stt_flow_to_model(hass, monkeypatch)
    result = await flow.async_step_model(
        {"model_name": "whisper-1", "extra_body": json.dumps({key: True})}
    )
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "reserved_extra_body_key"


@pytest.mark.asyncio
async def test_stt_flow_keeps_other_fields_when_model_name_is_missing(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cleared model box must not silently revert everything else typed."""
    flow = await _local_stt_flow_to_model(hass, monkeypatch)
    result = await flow.async_step_model(
        {
            "model_name": "",
            "language": "cs",
            "extra_body": '{"hotwords": "Frigate"}',
        }
    )
    assert result.get("type") == "form"
    assert (result.get("errors") or {}).get("base") == "invalid_model"
    assert _schema_marker(result, "language").default() == "cs"
    assert _schema_marker(result, "extra_body").default() == '{"hotwords": "Frigate"}'


# ---------------------------------------------------------------------------
# Un-pulled Ollama embedding model (issue #757)
# ---------------------------------------------------------------------------

_FLOW_MODULE = "custom_components.home_generative_agent.flows.feature_subentry_flow"


def _ollama_provider(pid: str, url: str) -> DummySubentry:
    return DummySubentry(
        pid,
        SUBENTRY_TYPE_MODEL_PROVIDER,
        f"Ollama {pid}",
        {
            "provider_type": "ollama",
            "capabilities": ["chat", "embedding"],
            "settings": {"base_url": url},
        },
    )


def _ollama_embedding_entry(
    feature_type: str = "embedding",
) -> tuple[DummyEntry, DummySubentry]:
    primary = _ollama_provider("prov1", "http://ollama:11434")
    fallback = _ollama_provider("prov2", "http://fallback:11434")
    feature = DummySubentry(
        "feature1",
        SUBENTRY_TYPE_FEATURE,
        "Feature",
        {"feature_type": feature_type, "model_provider_id": "prov1"},
    )
    entry = DummyEntry()
    entry.subentries = {
        primary.subentry_id: primary,
        fallback.subentry_id: fallback,
        feature.subentry_id: feature,
    }
    return entry, feature


_NO_TABLE = object()


def _serve_ollama(
    monkeypatch: pytest.MonkeyPatch,
    listings: dict[str, list[str] | None],
    dims: dict[str, int] | None = None,
    store: object = _NO_TABLE,
) -> list[str]:
    """
    Answer /api/tags per server; None is an unreachable server.

    Returns the URLs the submit-time check fetched, in order. The form's
    model dropdown (list_ollama_models) sees the same listings. ``dims`` is
    the vector size /api/show reports per server; a server not in it does not
    report one. ``store`` is the store column's size: by default no table yet
    (so a new store's 1024 applies), None for a database that cannot be asked.
    """
    fetched: list[str] = []
    sizes = dims or {}

    async def _dims(_hass: HomeAssistant, url: str, *_: Any) -> int | None:
        return sizes.get(url)

    async def _store(_pool: Any, *, default: int | None) -> int | None:
        return default if store is _NO_TABLE else cast("int | None", store)

    monkeypatch.setattr(
        "custom_components.home_generative_agent.core.utils."
        "fetch_ollama_embedding_dims",
        _dims,
    )
    monkeypatch.setattr(f"{_FLOW_MODULE}.async_store_vector_dims", _store)

    async def _fetch(_hass: HomeAssistant, url: str, *_: Any) -> list[str] | None:
        fetched.append(url)
        return listings.get(url)

    async def _list(_hass: HomeAssistant, url: str, *_: Any) -> list[str]:
        return listings.get(url) or []

    monkeypatch.setattr(f"{_FLOW_MODULE}.fetch_ollama_models", _fetch)
    monkeypatch.setattr(f"{_FLOW_MODULE}.list_ollama_models", _list)
    return fetched


async def _submit_embedding_model(
    flow: FeatureSubentryFlow,
    user_input: dict[str, Any],
    feature_type: str = "embedding",
) -> Any:
    await flow.async_step_user()
    await getattr(flow, f"async_step_{feature_type}")({"model_provider_id": "prov1"})
    return await flow.async_step_feature_model(user_input)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("installed", "submitted", "saved"),
    [
        # The #755 report: a typed name the server never pulled.
        (["mxbai-embed-large:latest"], "qwen3-embedding:0.6b", False),
        # A server that answered with no models lacks this one too.
        ([], "qwen3-embedding:0.6b", False),
        # An untagged name is the server's ":latest".
        (["mxbai-embed-large:latest"], "mxbai-embed-large", True),
        # Unreachable, or no model listing: can't tell, so saving is allowed.
        (None, "qwen3-embedding:0.6b", True),
    ],
)
async def test_feature_flow_rejects_unpulled_ollama_embedding_model(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    installed: list[str] | None,
    submitted: str,
    *,
    saved: bool,
) -> None:
    """The embedding form refuses a model the Ollama server does not have."""
    _serve_ollama(monkeypatch, {"http://ollama:11434": installed})
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)

    result = await _submit_embedding_model(flow, {CONF_FEATURE_MODEL_NAME: submitted})

    if saved:
        assert result.get("type") == "abort"
        assert feature.data[CONF_FEATURE_MODEL][CONF_FEATURE_MODEL_NAME] == submitted
    else:
        assert result.get("type") == "form"
        assert result.get("errors") == {"base": "ollama_model_not_installed"}
        assert CONF_FEATURE_MODEL not in feature.data


@pytest.mark.asyncio
async def test_feature_flow_refuses_wrong_size_embedding_model(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A model of another vector size is refused; submitting again saves it.

    The #755 follow-up: nomic-embed-text is installed but produces 768-dimension
    vectors, which a 1024-dimension store rejects on every write. The override
    covers a server that reports its size wrong.
    """
    _serve_ollama(
        monkeypatch,
        {"http://ollama:11434": ["nomic-embed-text:latest"]},
        dims={"http://ollama:11434": 768},
    )
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)

    first = await _submit_embedding_model(
        flow, {CONF_FEATURE_MODEL_NAME: "nomic-embed-text"}
    )

    assert first.get("type") == "form"
    assert first.get("errors") == {"base": "ollama_embedding_dims_mismatch"}
    placeholders = first.get("description_placeholders") or {}
    assert placeholders["dims"] == "768"
    assert placeholders["expected"] == "1024"
    assert placeholders["url"] == "http://ollama:11434"
    assert CONF_FEATURE_MODEL not in feature.data

    second = await flow.async_step_feature_model(
        {CONF_FEATURE_MODEL_NAME: "nomic-embed-text"}
    )

    assert second.get("type") == "abort"
    assert (
        feature.data[CONF_FEATURE_MODEL][CONF_FEATURE_MODEL_NAME] == "nomic-embed-text"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("reported", "saved"), [(768, True), (1024, False)])
async def test_feature_flow_holds_the_model_to_the_existing_store(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    reported: int,
    *,
    saved: bool,
) -> None:
    """A store first created at 768 keeps 768, so 768 fits and 1024 does not."""
    _serve_ollama(
        monkeypatch,
        {"http://ollama:11434": ["m:latest"]},
        dims={"http://ollama:11434": reported},
        store=768,
    )
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)

    result = await _submit_embedding_model(flow, {CONF_FEATURE_MODEL_NAME: "m"})

    if saved:
        assert result.get("type") == "abort"
    else:
        assert result.get("errors") == {"base": "ollama_embedding_dims_mismatch"}
        assert (result.get("description_placeholders") or {})["expected"] == "768"


@pytest.mark.asyncio
async def test_feature_flow_names_only_the_wrong_size_fallback(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A fallback of the wrong size alone gets the fallback error, naming it.

    Choosing another model would break the right-size primary, so the advice
    is to match the primary's build there or drop that fallback.
    """
    _serve_ollama(
        monkeypatch,
        {"http://ollama:11434": ["m:latest"], "http://fallback:11434": ["m:latest"]},
        dims={"http://ollama:11434": 1024, "http://fallback:11434": 768},
    )
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)

    result = await _submit_embedding_model(
        flow,
        {CONF_FEATURE_MODEL_NAME: "m", CONF_FEATURE_FALLBACK_PROVIDER_IDS: ["prov2"]},
    )

    assert result.get("errors") == {"base": "ollama_fallback_embedding_dims_mismatch"}
    assert (result.get("description_placeholders") or {})[
        "url"
    ] == "http://fallback:11434"


@pytest.mark.asyncio
async def test_feature_flow_overrides_each_refusal_once(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Missing on one server and the wrong size on another: two refusals, then save.

    Each resubmit skips only the checks already seen to fail, so the two
    errors never alternate for the same input.
    """
    _serve_ollama(
        monkeypatch,
        {
            "http://ollama:11434": ["other:latest"],
            "http://fallback:11434": ["m:latest"],
        },
        dims={"http://fallback:11434": 768},
    )
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)
    user_input = {
        CONF_FEATURE_MODEL_NAME: "m",
        CONF_FEATURE_FALLBACK_PROVIDER_IDS: ["prov2"],
    }

    first = await _submit_embedding_model(flow, dict(user_input))
    second = await flow.async_step_feature_model(dict(user_input))
    third = await flow.async_step_feature_model(dict(user_input))

    assert first.get("errors") == {"base": "ollama_model_not_installed"}
    # Only the fallback has the model, and it is the wrong size.
    assert second.get("errors") == {"base": "ollama_fallback_embedding_dims_mismatch"}
    assert third.get("type") == "abort"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry_data", "runtime_data", "expected"),
    [
        # A loaded entry: its live pool, and a new store's size if no table.
        ({}, "pool", ("pool", 1024)),
        # Setup already made the store: a missing table is not a new one.
        ({"vectors_bootstrapped": True}, "pool", ("pool", None)),
        # Not loaded: no pool, so the size cannot be read.
        ({}, None, (None, 1024)),
    ],
)
async def test_feature_flow_reads_store_size_from_the_entry(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    entry_data: dict[str, Any],
    runtime_data: str | None,
    expected: tuple[str | None, int | None],
) -> None:
    """The size check asks the running entry's own database."""
    _serve_ollama(monkeypatch, {"http://ollama:11434": ["m:latest"]})
    seen: list[tuple[Any, int | None]] = []
    pool = object()

    async def _store(store_pool: Any, *, default: int | None) -> int | None:
        seen.append((store_pool, default))
        return None

    monkeypatch.setattr(f"{_FLOW_MODULE}.async_store_vector_dims", _store)
    entry, feature = _ollama_embedding_entry()
    entry.data.update(entry_data)
    if runtime_data is not None:
        entry.runtime_data = SimpleNamespace(pool=pool)  # type: ignore[attr-defined]
    flow = _thinking_flow(hass, entry, feature)

    await _submit_embedding_model(flow, {CONF_FEATURE_MODEL_NAME: "m"})

    want_pool = pool if expected[0] == "pool" else None
    assert seen == [(want_pool, expected[1])]


@pytest.mark.asyncio
async def test_feature_flow_rechecks_a_server_that_comes_back(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    An override covers only the servers that answered when it was given.

    A fallback that was unreachable on the first submit and answers on the
    resubmit without the model is refused, not waved through.
    """
    listings: dict[str, list[str] | None] = {
        "http://ollama:11434": ["other:latest"],
        "http://fallback:11434": None,
    }
    _serve_ollama(monkeypatch, listings)
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)
    user_input = {
        CONF_FEATURE_MODEL_NAME: "m",
        CONF_FEATURE_FALLBACK_PROVIDER_IDS: ["prov2"],
    }

    first = await _submit_embedding_model(flow, dict(user_input))
    listings["http://fallback:11434"] = ["other:latest"]
    second = await flow.async_step_feature_model(dict(user_input))

    assert first.get("errors") == {"base": "ollama_model_not_installed"}
    assert second.get("errors") == {"base": "ollama_model_not_installed"}
    assert (second.get("description_placeholders") or {})["url"] == (
        "http://ollama:11434, http://fallback:11434"
    )


@pytest.mark.asyncio
async def test_feature_flow_ignores_a_size_without_a_listing(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A server that could not list its models is not judged on its size.

    Its size request runs alongside the listing (one timeout, not two), but
    without a listing nothing says it has the model, so the size is ignored.
    """
    _serve_ollama(
        monkeypatch, {"http://ollama:11434": None}, dims={"http://ollama:11434": 768}
    )
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)

    result = await _submit_embedding_model(flow, {CONF_FEATURE_MODEL_NAME: "m"})

    assert result.get("type") == "abort"


@pytest.mark.asyncio
async def test_feature_flow_rechecks_a_size_that_was_unknown(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A size override covers only the sizes the user was shown.

    The primary is refused for its size while a fallback's size is unknown;
    when the fallback reports a wrong size on the resubmit, it is refused too.
    """
    dims: dict[str, int] = {"http://ollama:11434": 768}
    _serve_ollama(
        monkeypatch,
        {"http://ollama:11434": ["m:latest"], "http://fallback:11434": ["m:latest"]},
        dims=dims,
    )
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)
    user_input = {
        CONF_FEATURE_MODEL_NAME: "m",
        CONF_FEATURE_FALLBACK_PROVIDER_IDS: ["prov2"],
    }

    first = await _submit_embedding_model(flow, dict(user_input))
    dims["http://fallback:11434"] = 384
    second = await flow.async_step_feature_model(dict(user_input))

    assert first.get("errors") == {"base": "ollama_embedding_dims_mismatch"}
    assert second.get("errors") == {"base": "ollama_embedding_dims_mismatch"}
    assert (second.get("description_placeholders") or {})["url"] == (
        "http://ollama:11434 (768), http://fallback:11434 (384)"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dims", "store"),
    [
        ({"http://ollama:11434": 1024}, _NO_TABLE),
        # The server does not report the model's size.
        ({}, _NO_TABLE),
        # The database cannot be asked for the store's size.
        ({"http://ollama:11434": 768}, None),
    ],
)
async def test_feature_flow_saves_right_or_unknown_size_embedding_model(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    dims: dict[str, int],
    store: object,
) -> None:
    """A model of the right size saves, and so does one whose fit is unknown."""
    _serve_ollama(
        monkeypatch,
        {"http://ollama:11434": ["mxbai-embed-large:latest"]},
        dims=dims,
        store=store,
    )
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)

    result = await _submit_embedding_model(
        flow, {CONF_FEATURE_MODEL_NAME: "mxbai-embed-large"}
    )

    assert result.get("type") == "abort"
    assert (
        feature.data[CONF_FEATURE_MODEL][CONF_FEATURE_MODEL_NAME] == "mxbai-embed-large"
    )


@pytest.mark.asyncio
async def test_feature_flow_saves_refused_model_on_second_submit(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Submitting a refused name again saves it, trimmed."""
    _serve_ollama(monkeypatch, {"http://ollama:11434": ["mxbai-embed-large:latest"]})
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)

    first = await _submit_embedding_model(
        flow, {CONF_FEATURE_MODEL_NAME: " custom-embed "}
    )
    assert first.get("errors") == {"base": "ollama_model_not_installed"}
    second = await flow.async_step_feature_model(
        {CONF_FEATURE_MODEL_NAME: "custom-embed"}
    )

    assert second.get("type") == "abort"
    assert feature.data[CONF_FEATURE_MODEL][CONF_FEATURE_MODEL_NAME] == "custom-embed"


@pytest.mark.asyncio
async def test_feature_flow_refuses_model_missing_on_fallback_server(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A selected Ollama fallback provider is checked too (#749)."""
    fetched = _serve_ollama(
        monkeypatch,
        {
            "http://ollama:11434": ["qwen3-embedding:0.6b"],
            "http://fallback:11434": ["mxbai-embed-large:latest"],
        },
    )
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)

    result = await _submit_embedding_model(
        flow,
        {
            CONF_FEATURE_MODEL_NAME: "qwen3-embedding:0.6b",
            CONF_FEATURE_FALLBACK_PROVIDER_IDS: ["prov2"],
        },
    )

    assert result.get("errors") == {"base": "ollama_model_not_installed"}
    assert fetched == ["http://ollama:11434", "http://fallback:11434"]


@pytest.mark.asyncio
async def test_feature_flow_rechecks_a_model_removed_since_render(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dropdown's cached list cannot vouch for a model removed since."""
    listings: dict[str, list[str] | None] = {
        "http://ollama:11434": ["qwen3-embedding:0.6b"]
    }
    fetched = _serve_ollama(monkeypatch, listings)
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)
    await flow.async_step_user()
    await flow.async_step_embedding({"model_provider_id": "prov1"})

    listings["http://ollama:11434"] = ["mxbai-embed-large:latest"]
    result = await flow.async_step_feature_model(
        {CONF_FEATURE_MODEL_NAME: "qwen3-embedding:0.6b"}
    )

    assert result.get("errors") == {"base": "ollama_model_not_installed"}
    assert fetched == ["http://ollama:11434"]


@pytest.mark.asyncio
async def test_feature_flow_accepts_model_pulled_while_form_open(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model pulled after the form rendered is accepted on submit."""
    listings: dict[str, list[str] | None] = {
        "http://ollama:11434": ["mxbai-embed-large:latest"]
    }
    _serve_ollama(monkeypatch, listings)
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)
    await flow.async_step_user()
    await flow.async_step_embedding({"model_provider_id": "prov1"})

    listings["http://ollama:11434"] = ["qwen3-embedding:0.6b"]
    result = await flow.async_step_feature_model(
        {CONF_FEATURE_MODEL_NAME: "qwen3-embedding:0.6b"}
    )

    assert result.get("type") == "abort"


async def _embedding_keepalive_field(flow: FeatureSubentryFlow) -> Any:
    """Return the keep-alive field of the Embeddings model form."""
    await flow.async_step_user()
    await flow.async_step_embedding({"model_provider_id": "prov1"})
    form = await flow.async_step_feature_model()
    fields = {str(key): key for key in cast("Any", form)["data_schema"].schema}
    assert CONF_FEATURE_MODEL_CONTEXT_SIZE not in fields
    return fields[CONF_FEATURE_MODEL_KEEPALIVE]


@pytest.mark.asyncio
async def test_embedding_keepalive_is_empty_until_set(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A save for another reason stores no keep-alive (#1151)."""
    _serve_ollama(monkeypatch, {"http://ollama:11434": ["mxbai-embed-large:latest"]})
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)

    field = await _embedding_keepalive_field(flow)
    result = await flow.async_step_feature_model(
        {CONF_FEATURE_MODEL_NAME: "mxbai-embed-large"}
    )

    assert field.default is vol.UNDEFINED
    assert (field.description or {}).get("suggested_value") is None
    assert result.get("type") == "abort"
    assert CONF_FEATURE_MODEL_KEEPALIVE not in feature.data[CONF_FEATURE_MODEL]


@pytest.mark.asyncio
@pytest.mark.parametrize("keepalive", [0, -1, 600])
async def test_embedding_keepalive_is_saved_and_shown_again(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch, keepalive: int
) -> None:
    """Zero (unload at once) comes back as zero, not as a default."""
    _serve_ollama(monkeypatch, {"http://ollama:11434": ["mxbai-embed-large:latest"]})
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)
    await _embedding_keepalive_field(flow)
    await flow.async_step_feature_model(
        {
            CONF_FEATURE_MODEL_NAME: "mxbai-embed-large",
            CONF_FEATURE_MODEL_KEEPALIVE: keepalive,
        }
    )

    field = await _embedding_keepalive_field(_thinking_flow(hass, entry, feature))

    saved = feature.data[CONF_FEATURE_MODEL]
    assert saved[CONF_FEATURE_MODEL_KEEPALIVE] == keepalive
    assert CONF_FEATURE_MODEL_CONTEXT_SIZE not in saved
    assert field.description == {"suggested_value": keepalive}


@pytest.mark.asyncio
async def test_clearing_the_embedding_keepalive_sends_none_again(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An emptied field goes back to the server's own default."""
    _serve_ollama(monkeypatch, {"http://ollama:11434": ["mxbai-embed-large:latest"]})
    entry, feature = _ollama_embedding_entry()
    feature.data = {
        **feature.data,
        CONF_FEATURE_MODEL: {
            CONF_FEATURE_MODEL_NAME: "mxbai-embed-large",
            CONF_FEATURE_MODEL_KEEPALIVE: 600,
        },
    }
    flow = _thinking_flow(hass, entry, feature)
    await _embedding_keepalive_field(flow)

    await flow.async_step_feature_model({CONF_FEATURE_MODEL_NAME: "mxbai-embed-large"})

    assert CONF_FEATURE_MODEL_KEEPALIVE not in feature.data[CONF_FEATURE_MODEL]


@pytest.mark.asyncio
async def test_a_cleared_embedding_keepalive_stays_cleared_on_an_error(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The form shown again with an error must not bring the stored value back."""
    _serve_ollama(monkeypatch, {"http://ollama:11434": ["mxbai-embed-large:latest"]})
    entry, feature = _ollama_embedding_entry()
    feature.data = {
        **feature.data,
        CONF_FEATURE_MODEL: {
            CONF_FEATURE_MODEL_NAME: "mxbai-embed-large",
            CONF_FEATURE_MODEL_KEEPALIVE: 600,
        },
    }
    flow = _thinking_flow(hass, entry, feature)
    await _embedding_keepalive_field(flow)

    form = await flow.async_step_feature_model({CONF_FEATURE_MODEL_NAME: "missing"})

    assert form.get("errors") == {"base": "ollama_model_not_installed"}
    fields = {str(key): key for key in cast("Any", form)["data_schema"].schema}
    shown = fields[CONF_FEATURE_MODEL_KEEPALIVE].description or {}
    assert shown.get("suggested_value") is None


@pytest.mark.asyncio
async def test_feature_flow_does_not_check_chat_models(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chat model fails loudly on first use, so only embeddings are checked."""
    fetched = _serve_ollama(
        monkeypatch, {"http://ollama:11434": ["mxbai-embed-large:latest"]}
    )
    entry, feature = _ollama_embedding_entry("conversation")
    flow = _thinking_flow(hass, entry, feature)

    result = await _submit_embedding_model(
        flow, {CONF_FEATURE_MODEL_NAME: "not-pulled:7b"}, "conversation"
    )

    assert result.get("type") == "abort"
    assert fetched == []


@pytest.mark.asyncio
async def test_feature_flow_skips_ollama_fallback_behind_other_primary(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Behind an OpenAI primary, the submitted name is OpenAI's model.

    An Ollama fallback embeds with the separately resolved Ollama model, so
    checking the submitted name there would refuse a working setup; the
    startup check covers that server with the right model.
    """
    fetched = _serve_ollama(monkeypatch, {"http://fallback:11434": ["x:latest"]})
    entry, feature = _ollama_embedding_entry()
    entry.subentries["prov1"] = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "OpenAI",
        {"provider_type": "openai", "capabilities": ["chat", "embedding"]},
    )
    flow = _thinking_flow(hass, entry, feature)

    result = await _submit_embedding_model(
        flow,
        {
            CONF_FEATURE_MODEL_NAME: "text-embedding-3-small",
            CONF_FEATURE_FALLBACK_PROVIDER_IDS: ["prov2"],
        },
    )

    assert result.get("type") == "abort"
    assert fetched == []


@pytest.mark.asyncio
async def test_feature_flow_override_does_not_cover_a_new_server(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resubmitting overrides only the servers the model was refused on."""
    _serve_ollama(
        monkeypatch,
        {
            "http://ollama:11434": ["mxbai-embed-large:latest"],
            "http://fallback:11434": ["mxbai-embed-large:latest"],
        },
    )
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)

    first = await _submit_embedding_model(flow, {CONF_FEATURE_MODEL_NAME: "custom"})
    second = await flow.async_step_feature_model(
        {
            CONF_FEATURE_MODEL_NAME: "custom",
            CONF_FEATURE_FALLBACK_PROVIDER_IDS: ["prov2"],
        }
    )

    assert first.get("errors") == {"base": "ollama_model_not_installed"}
    assert second.get("errors") == {"base": "ollama_model_not_installed"}
    assert CONF_FEATURE_MODEL not in feature.data


@pytest.mark.asyncio
async def test_feature_flow_checks_primary_at_its_runtime_url(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A primary with no base_url embeds at the default URL, so that is checked."""
    fetched = _serve_ollama(monkeypatch, {})
    entry, feature = _ollama_embedding_entry()
    entry.subentries["prov1"].data["settings"] = {"chat_url": "http://chat:11434"}
    flow = _thinking_flow(hass, entry, feature)

    await _submit_embedding_model(flow, {CONF_FEATURE_MODEL_NAME: "custom"})

    assert fetched == [RECOMMENDED_OLLAMA_URL]


@pytest.mark.asyncio
async def test_feature_flow_blank_model_name_keeps_the_default(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whitespace-only name is not saved as an empty model."""
    _serve_ollama(monkeypatch, {"http://ollama:11434": ["mxbai-embed-large:latest"]})
    entry, feature = _ollama_embedding_entry()
    flow = _thinking_flow(hass, entry, feature)

    result = await _submit_embedding_model(flow, {CONF_FEATURE_MODEL_NAME: "   "})

    assert result.get("type") == "abort"
    assert feature.data[CONF_FEATURE_MODEL].get(CONF_FEATURE_MODEL_NAME) != ""


@pytest.mark.asyncio
async def test_the_database_test_has_one_deadline(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server that stalls at any point cannot hold a setup flow (#765)."""
    from custom_components.home_generative_agent.core import utils  # noqa: PLC0415

    finished: list[bool] = []

    async def _stall(_db_uri: str) -> None:
        # psycopg catches the cancel mid-query and waits on the server again.
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            await asyncio.sleep(0.5)
        finished.append(True)

    monkeypatch.setattr(utils, "_db_probe", _stall)
    monkeypatch.setattr(utils, "_DB_PROBE_DEADLINE_S", 0.05)
    with pytest.raises(CannotConnectError):
        await utils.validate_db_uri(hass, "postgresql://u:p@db:5432/hga")
    # The flow stopped waiting before the probe gave up its own wait; the
    # abandoned probe then finishes on its own and closes its connection.
    assert finished == []
    pending = [
        task
        for task in asyncio.all_tasks()
        if task is not asyncio.current_task() and not task.done()
    ]
    await asyncio.gather(*pending, return_exceptions=True)
    assert finished == [True]


@pytest.mark.asyncio
async def test_the_database_test_keeps_the_users_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The URI is connected to as given, and the query timeout is set on it.

    Passing ``options`` as a keyword replaced the user's own ``options``, so
    the test checked other settings than startup uses.
    """
    from custom_components.home_generative_agent.core import utils  # noqa: PLC0415

    seen: dict[str, Any] = {"sql": []}

    class _Cursor:
        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

        async def execute(self, sql: str) -> None:
            seen["sql"].append(sql)

        async def fetchone(self) -> tuple[int]:
            return (1,)

    class _Conn:
        def cursor(self) -> _Cursor:
            return _Cursor()

        async def close(self) -> None:
            seen["closed"] = True

    async def _connect(uri: str, **kwargs: Any) -> _Conn:
        seen["uri"] = uri
        seen["kwargs"] = kwargs
        return _Conn()

    monkeypatch.setattr(utils.psycopg.AsyncConnection, "connect", _connect)
    uri = "postgresql://u:p@db:5432/hga?options=-c%20search_path%3Dhga"

    await utils._db_probe_connect(uri)

    assert seen["uri"] == uri
    assert seen["kwargs"] == {"connect_timeout": 10, **db_client_keepalives(uri)}
    assert seen["sql"] == ["SET statement_timeout = 5000", "SELECT 1"]
    assert seen["closed"] is True


@pytest.mark.asyncio
async def test_basic_setup_reports_incomplete_existing_settings(
    hass: HomeAssistant, default_database_reachable: list[str]
) -> None:
    """Settings that cannot form a URI are reported and left as they are."""
    entry = _basic_entry()
    db = DummySubentry("db1", SUBENTRY_TYPE_DATABASE, "Database", {"host": "nas"})
    entry.subentries[db.subentry_id] = db
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_setup_mode({"setup_mode": "basic"})

    assert result.get("step_id") == "setup_status"
    assert flow._basic_db_state == "existing_invalid"
    assert dict(db.data) == {"host": "nas"}
    assert default_database_reachable == []
    status = (result.get("description_placeholders") or {}).get("database_status")
    assert status is not None
    assert "saved Database settings are incomplete" in status


@pytest.mark.asyncio
async def test_basic_setup_survives_malformed_legacy_settings(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Old settings that cannot be read still reach the status screen."""

    async def _refuse(_hass: Any, _db_uri: str) -> None:
        raise CannotConnectError

    monkeypatch.setattr(feature_flow_module, "validate_db_uri", _refuse)
    entry = _basic_entry()
    entry.options = {
        "db_name": "hga",
        "username": "u",
        "password": "p",
        "host": "nas",
        "port": "not-a-port",
    }
    flow = _make_feature_flow_for_basic(hass, entry)

    result = await flow.async_step_setup_mode({"setup_mode": "basic"})

    assert result.get("step_id") == "setup_status"
    assert flow._basic_db_state == "legacy"


@pytest.mark.parametrize(
    "state",
    ["unreachable", "existing_unreachable", "existing_invalid", "legacy"],
)
@pytest.mark.asyncio
async def test_basic_database_status_is_localized(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """Each status line comes from the "common" translations; the fallback is en.json."""
    key, fallback = feature_flow_module._BASIC_DATABASE_STATUS[state]
    assert fallback == _load_en_translations()["common"][key]
    _patch_common_translations(
        monkeypatch,
        {f"component.home_generative_agent.common.{key}": "Lokalizov\u00e1no"},
    )
    flow = _make_feature_flow_for_basic(hass, _basic_entry())
    flow._basic_db_state = state

    result = await flow.async_step_setup_status(None)

    placeholders = result.get("description_placeholders") or {}
    assert placeholders.get("database_status") == "Lokalizov\u00e1no"


@pytest.mark.asyncio
async def test_the_database_test_keeps_a_connect_timeout_the_user_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connect_timeout in the URI is the user's; the test does not override it."""
    from custom_components.home_generative_agent.core import utils  # noqa: PLC0415

    seen: dict[str, Any] = {}

    async def _connect(_uri: str, **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise utils.psycopg.OperationalError

    monkeypatch.setattr(utils.psycopg.AsyncConnection, "connect", _connect)
    with pytest.raises(utils.psycopg.OperationalError):
        await utils._db_probe_connect("postgresql://u:p@db:5432/hga?connect_timeout=30")
    assert "connect_timeout" not in seen


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(OSError("refused"), id="refused"),
        pytest.param(UnicodeError("label empty or too long"), id="bad-host-label"),
    ],
)
@pytest.mark.asyncio
async def test_the_database_test_maps_probe_failures_to_cannot_connect(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Every way the probe fails is cannot_connect, so no form step crashes."""
    from custom_components.home_generative_agent.core import utils  # noqa: PLC0415

    async def _fail(_db_uri: str) -> None:
        raise error

    monkeypatch.setattr(utils, "_db_probe", _fail)
    with pytest.raises(CannotConnectError):
        await utils.validate_db_uri(hass, "postgresql://u:p@db..local:5432/hga")


@pytest.mark.asyncio
async def test_the_database_test_maps_a_psycopg_error_to_cannot_connect(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused connection or rejected password arrives as a psycopg error."""
    from custom_components.home_generative_agent.core import utils  # noqa: PLC0415

    async def _refuse(_db_uri: str) -> None:
        msg = "password authentication failed"
        raise utils.psycopg.OperationalError(msg)

    monkeypatch.setattr(utils, "_db_probe", _refuse)
    with pytest.raises(CannotConnectError):
        await utils.validate_db_uri(hass, "postgresql://u:p@db:5432/hga")


@pytest.mark.parametrize(
    "uri",
    [
        "postgresql://u:p@[db:5432/hga",
        "mysql://u:p@db:3306/hga",
        "postgresql://u:p@:5432/hga",
        "postgresql://u:p@db:5432/",
    ],
)
@pytest.mark.asyncio
async def test_a_malformed_database_uri_is_refused_without_connecting(
    hass: HomeAssistant, default_database_reachable: list[str], uri: str
) -> None:
    """A host such as "[db" made urlparse raise in the Advanced step (#765)."""
    from custom_components.home_generative_agent.core import utils  # noqa: PLC0415

    with pytest.raises(CannotConnectError):
        await utils.validate_db_uri(hass, uri)
    assert default_database_reachable == []


@pytest.mark.asyncio
async def test_basic_setup_reports_an_existing_entry_with_no_host_as_incomplete(
    hass: HomeAssistant, default_database_reachable: list[str]
) -> None:
    """An empty host forms a URI but names no server: incomplete, not unreachable."""
    entry = _basic_entry()
    data = {
        "username": "u",
        "password": "p",
        "host": "",
        "port": 5432,
        "db_name": "hga",
    }
    db = DummySubentry("db1", SUBENTRY_TYPE_DATABASE, "Database", dict(data))
    entry.subentries[db.subentry_id] = db
    flow = _make_feature_flow_for_basic(hass, entry)

    await flow.async_step_setup_mode({"setup_mode": "basic"})

    assert flow._basic_db_state == "existing_invalid"
    assert default_database_reachable == []


@pytest.mark.asyncio
async def test_basic_setup_writes_nothing_if_the_dialog_closed_during_the_test(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing the dialog does not stop a step in progress; the step checks."""
    from homeassistant.data_entry_flow import UnknownFlow  # noqa: PLC0415

    entry = _basic_entry()
    flow = _make_feature_flow_for_basic(hass, entry)
    flow.flow_id = "closed-flow"

    def _gone(_flow_id: str) -> Any:
        raise UnknownFlow

    monkeypatch.setattr(hass.config_entries.subentries, "async_get", _gone)

    result = await flow.async_step_setup_mode({"setup_mode": "basic"})

    assert result.get("type") == "abort"
    assert _features(entry) == []
    assert _database(entry) is None


@pytest.mark.asyncio
async def test_migration_keeps_a_selection_stored_in_entry_data(
    hass: HomeAssistant,
) -> None:
    """
    A selection stored in entry.data is not overwritten.

    Runtime options lay entry.options over entry.data, so a selection in data
    is the one that runs and the repair must not write Assist over it.
    """
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        version=6,
        data={CONF_LLM_HASS_API: ["mcp-abc"]},
        options={},
    )
    entry.add_to_hass(hass)
    assert await async_migrate_entry(hass, entry)
    effective = {**entry.data, **entry.options}
    assert effective[CONF_LLM_HASS_API] == ["mcp-abc"]
    assert entry.minor_version == CONFIG_ENTRY_MINOR_VERSION


@pytest.mark.asyncio
async def test_migration_from_an_older_minor_still_repairs(
    hass: HomeAssistant,
) -> None:
    """A v5 entry's own minor version does not skip the 6.2 repair."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        version=5,
        minor_version=3,
        data={},
        options={},
    )
    entry.add_to_hass(hass)
    assert await async_migrate_entry(hass, entry)
    assert entry.options[CONF_LLM_HASS_API] == [llm.LLM_API_ASSIST]


def _conversation_flow_on(
    hass: HomeAssistant, provider_type: str, model: dict[str, Any] | None = None
) -> tuple[FeatureSubentryFlow, DummySubentry]:
    """Return a Conversation feature flow on a provider of the given type."""
    provider = DummySubentry(
        "prov1",
        SUBENTRY_TYPE_MODEL_PROVIDER,
        "Provider",
        {"provider_type": provider_type, "capabilities": ["chat"]},
    )
    data: dict[str, Any] = {
        "feature_type": "conversation",
        "model_provider_id": "prov1",
    }
    if model is not None:
        data[CONF_FEATURE_MODEL] = model
    feature = DummySubentry("feature1", SUBENTRY_TYPE_FEATURE, "Conversation", data)
    entry = DummyEntry()
    entry.subentries[provider.subentry_id] = provider
    entry.subentries[feature.subentry_id] = feature
    flow = FeatureSubentryFlow()
    flow.hass = hass
    flow.async_show_form = lambda **kwargs: {  # type: ignore[assignment]
        "type": "form",
        "data_schema": kwargs["data_schema"],
        "errors": kwargs.get("errors"),
    }
    flow.async_abort = lambda **kwargs: {  # type: ignore[assignment]
        "type": "abort",
        "reason": kwargs.get("reason"),
    }

    def _update_subentry(
        _entry: DummyEntry,
        subentry: DummySubentry,
        data: Mapping[str, Any],
        title: str | None,
    ) -> None:
        _ = title
        subentry.data = {**subentry.data, **data}

    flow.hass.config_entries.async_update_subentry = (  # type: ignore[assignment]
        _update_subentry
    )
    flow._schedule_reload = lambda: None  # type: ignore[assignment]
    _patch_entry(flow, entry)
    flow.context["subentry_id"] = feature.subentry_id
    return flow, feature


async def _model_form_fields(flow: FeatureSubentryFlow) -> set[str]:
    await flow.async_step_user()
    form = await flow.async_step_conversation({"model_provider_id": "prov1"})
    assert form.get("type") == "form"
    fields = {str(key) for key in cast("Any", form)["data_schema"].schema}
    # The model form itself, with the temperature the Top P sits next to.
    assert {"model_name", "temperature"} <= fields
    return fields


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_type", "shown"),
    [
        ("ollama", True),
        ("openai", True),
        ("openai_compatible", True),
        ("anthropic", False),
    ],
)
async def test_the_top_p_field_is_offered_except_for_anthropic(
    hass: HomeAssistant, provider_type: str, *, shown: bool
) -> None:
    flow, _ = _conversation_flow_on(hass, provider_type)
    assert (CONF_FEATURE_MODEL_TOP_P in await _model_form_fields(flow)) is shown


@pytest.mark.asyncio
async def test_a_submitted_top_p_is_saved_with_the_model(hass: HomeAssistant) -> None:
    flow, feature = _conversation_flow_on(hass, "ollama")
    await _model_form_fields(flow)
    result = await flow.async_step_feature_model(
        {"model_name": "gpt-oss", CONF_FEATURE_MODEL_TOP_P: 0.9}
    )
    assert result.get("type") == "abort"
    assert feature.data[CONF_FEATURE_MODEL][CONF_FEATURE_MODEL_TOP_P] == 0.9


@pytest.mark.asyncio
async def test_emptying_the_top_p_box_removes_the_value(hass: HomeAssistant) -> None:
    flow, feature = _conversation_flow_on(
        hass,
        "ollama",
        {CONF_FEATURE_MODEL_NAME: "gpt-oss", CONF_FEATURE_MODEL_TOP_P: 0.9},
    )
    await _model_form_fields(flow)
    result = await flow.async_step_feature_model({"model_name": "gpt-oss"})
    assert result.get("type") == "abort"
    assert feature.data[CONF_FEATURE_MODEL].get(CONF_FEATURE_MODEL_TOP_P) is None


_FORMER_ONLY = ["gpt-oss:latest", "qwen3-vl:8b", "qwen3:8b", "qwen3:4b"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("installed", "expected"),
    [
        (_FORMER_ONLY, "gpt-oss"),
        ([*_FORMER_ONLY, "qwen3.8:latest"], "qwen3.8"),
        (None, "qwen3.8"),
    ],
)
async def test_feature_form_offers_a_default_the_server_has(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    installed: list[str] | None,
    expected: str,
) -> None:
    """Saving the form untouched must not name a model nobody pulled (#1107)."""
    _serve_ollama(monkeypatch, {"http://ollama:11434": installed})
    entry, feature = _ollama_embedding_entry("conversation")
    flow = _thinking_flow(hass, entry, feature)

    await flow.async_step_user()
    result = await flow.async_step_conversation({"model_provider_id": "prov1"})

    schema = cast("Any", result.get("data_schema")).schema
    field = next(key for key in schema if key == CONF_FEATURE_MODEL_NAME)
    assert cast("Any", field).default() == expected


@pytest.mark.asyncio
async def test_feature_form_falls_back_to_what_setup_saw_on_a_silent_server(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opening the form while Ollama restarts keeps the model that runs (#1107)."""
    _serve_ollama(monkeypatch, {"http://ollama:11434": None})
    monkeypatch.setitem(
        utils_mod._OLLAMA_INSTALLED, "http://ollama:11434", frozenset(_FORMER_ONLY)
    )
    entry, feature = _ollama_embedding_entry("conversation")
    flow = _thinking_flow(hass, entry, feature)

    await flow.async_step_user()
    result = await flow.async_step_conversation({"model_provider_id": "prov1"})

    schema = cast("Any", result.get("data_schema")).schema
    field = next(key for key in schema if key == CONF_FEATURE_MODEL_NAME)
    assert cast("Any", field).default() == "gpt-oss"


@pytest.mark.asyncio
async def test_basic_setup_leaves_the_ollama_default_unsaved(
    hass: HomeAssistant,
) -> None:
    """Basic setup names no Ollama model, so setup picks one (#1107)."""
    entry = DummyEntry()
    provider = _ollama_provider("prov1", "http://ollama:11434")
    provider.data["capabilities"] = ["chat", "vlm", "summarization"]
    entry.subentries[provider.subentry_id] = provider
    flow = _make_feature_flow_for_basic(hass, entry)

    await flow.async_step_user()
    await flow.async_step_setup_mode({"setup_mode": "basic"})

    saved = {
        s.data["feature_type"]: s.data[CONF_FEATURE_MODEL].get(CONF_FEATURE_MODEL_NAME)
        for s in entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_FEATURE
    }
    assert saved == {
        "conversation": None,
        "camera_image_analysis": None,
        "conversation_summary": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [2, 5])
async def test_migration_names_no_ollama_model_the_user_never_chose(
    hass: HomeAssistant, version: int
) -> None:
    """
    An old entry that ran the default is left unnamed, not given the new one.

    A saved name is never checked against what the server has, so naming the
    new default here would ask for a model nobody pulled (#1107).
    """
    subentries = []
    if version > 2:
        subentries = [
            {
                "subentry_type": SUBENTRY_TYPE_MODEL_PROVIDER,
                "title": "Ollama",
                "unique_id": "ollama",
                "data": {
                    "provider_type": "ollama",
                    "capabilities": ["chat", "vlm", "summarization"],
                    "settings": {"base_url": "http://ollama:11434"},
                },
            },
            {
                "subentry_type": SUBENTRY_TYPE_FEATURE,
                "title": "Conversation",
                "unique_id": "conversation",
                "data": {"feature_type": "conversation"},
            },
        ]
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=version,
        data={},
        options={CONF_OLLAMA_URL: "http://ollama:11434"},
        subentries_data=cast("Any", subentries),
    )
    entry.add_to_hass(hass)

    assert await async_migrate_entry(hass, entry)

    features = [
        s for s in entry.subentries.values() if s.subentry_type == SUBENTRY_TYPE_FEATURE
    ]
    assert features
    for feature in features:
        assert not feature.data.get(CONF_FEATURE_MODEL, {}).get(CONF_FEATURE_MODEL_NAME)


@pytest.mark.asyncio
async def test_setup_leaves_the_ollama_default_unsaved(hass: HomeAssistant) -> None:
    """Assigning the only provider saves no name: the server decides it (#1107)."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=CONFIG_ENTRY_VERSION,
        data={},
        subentries_data=cast(
            "Any",
            [
                {
                    "subentry_type": SUBENTRY_TYPE_MODEL_PROVIDER,
                    "title": "Ollama",
                    "unique_id": "ollama",
                    "data": {
                        "provider_type": "ollama",
                        "capabilities": ["chat", "vlm", "summarization"],
                        "settings": {"base_url": "http://ollama:11434"},
                    },
                }
            ],
        ),
    )
    entry.add_to_hass(hass)

    hga_component._ensure_default_feature_subentries(hass, entry)
    hga_component._assign_first_provider_if_needed(hass, entry)

    models = [
        s.data[CONF_FEATURE_MODEL]
        for s in entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_FEATURE and s.data.get("model_provider_id")
    ]
    assert models
    assert all(CONF_FEATURE_MODEL_NAME not in model for model in models)
    # The other defaults are still saved.
    assert all(CONF_FEATURE_MODEL_TEMPERATURE in model for model in models)
