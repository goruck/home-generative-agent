# ruff: noqa: S101
"""Tests for the global options schema layout."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
import voluptuous as vol
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers.selector import (
    BooleanSelector,
    ConstantSelector,
    EntitySelector,
    NumberSelector,
    TextSelector,
)
from pytest_homeassistant.common import MockConfigEntry

from custom_components.home_generative_agent.config_flow import (
    HomeGenerativeAgentOptionsFlow,
    _schema_for_options,
)
from custom_components.home_generative_agent.const import (
    CONF_CRITICAL_ACTION_PIN,
    CONF_CRITICAL_ACTION_PIN_ENABLED,
    CONF_SCHEMA_FIRST_YAML,
    CONF_SPEAKER_SENSORS,
    CONF_STT_HALLUCINATION_EXACT_PATTERNS,
    CONF_STT_HALLUCINATION_PATTERNS,
    CONF_TOOL_EXCLUSIONS,
    CONF_VIDEO_ANALYZER_EVENT_RECORDING_ENABLED,
    CONF_VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_S,
    CONF_VIDEO_ANALYZER_MODE,
    CONF_VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_S,
    CONF_VIDEO_ANALYZER_RECORDING_MAX_FRAMES,
    CONF_VOICE_TOOL_ACK,
    CONF_VOXPRINT_WAIT,
    DOMAIN,
    VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_MAX_S,
    VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_MAX_S,
)


def _schema_keys(schema: dict[Any, Any]) -> list[str]:
    """Return schema option keys in render order."""
    return [str(cast("Any", key).schema) for key in schema]


def _schema_key(schema: dict[Any, Any], key_name: str) -> Any:
    """Return a schema marker by name."""
    return next(key for key in schema if cast("Any", key).schema == key_name)


@pytest.mark.asyncio
async def test_options_schema_pin_is_directly_under_pin_switch(hass: Any) -> None:
    """PIN entry should render immediately after the critical-action switch."""
    schema = await _schema_for_options(hass, {CONF_CRITICAL_ACTION_PIN_ENABLED: True})
    keys = _schema_keys(schema)

    pin_switch_idx = keys.index(CONF_CRITICAL_ACTION_PIN_ENABLED)
    assert keys[pin_switch_idx + 1] == CONF_CRITICAL_ACTION_PIN
    assert keys[pin_switch_idx + 2] == CONF_SCHEMA_FIRST_YAML


@pytest.mark.asyncio
async def test_options_schema_stt_filters_are_bottom_multiline_section(
    hass: Any,
) -> None:
    """STT filters should render as multiline fields in a bottom section."""
    schema = await _schema_for_options(
        hass,
        {
            CONF_STT_HALLUCINATION_PATTERNS: ["back to our show"],
            CONF_STT_HALLUCINATION_EXACT_PATTERNS: ["the end"],
        },
    )
    keys = _schema_keys(schema)

    assert keys[-5:] == [
        CONF_VOICE_TOOL_ACK,
        "voice_tool_acknowledgement_timing",
        "stt_filters_section",
        CONF_STT_HALLUCINATION_PATTERNS,
        CONF_STT_HALLUCINATION_EXACT_PATTERNS,
    ]
    assert isinstance(
        schema[_schema_key(schema, "stt_filters_section")],
        ConstantSelector,
    )
    assert isinstance(
        schema[_schema_key(schema, CONF_STT_HALLUCINATION_PATTERNS)],
        TextSelector,
    )
    assert isinstance(
        schema[_schema_key(schema, CONF_STT_HALLUCINATION_EXACT_PATTERNS)],
        TextSelector,
    )
    assert (
        cast("Any", _schema_key(schema, CONF_STT_HALLUCINATION_PATTERNS)).default()
        == "back to our show"
    )


def _fake_apis(*ids: str) -> list[Any]:
    """Build fake registered LLM APIs with the given ids."""
    return [SimpleNamespace(id=api_id, name=api_id.title()) for api_id in ids]


def _patch_registered_apis(*api_ids: str) -> Any:
    """Patch the config-flow LLM API registry to the given ids."""
    return patch(
        "custom_components.home_generative_agent.config_flow.llm.async_get_apis",
        return_value=_fake_apis(*api_ids),
    )


async def _schema_with_apis(
    hass: Any, opts: dict[str, Any], *api_ids: str
) -> dict[Any, Any]:
    """Build the options schema with the given registered LLM APIs."""
    with _patch_registered_apis(*api_ids):
        return await _schema_for_options(hass, opts)


def _suggested_llm_apis(schema: dict[Any, Any]) -> list[str]:
    """Return the pre-filled LLM API selection from the schema."""
    marker = cast("Any", _schema_key(schema, CONF_LLM_HASS_API))
    return marker.description["suggested_value"]


def _llm_api_options(schema: dict[Any, Any]) -> dict[str, str]:
    """Return the LLM API selector options as a value -> label mapping."""
    selector = cast("Any", schema[_schema_key(schema, CONF_LLM_HASS_API)])
    return {opt["value"]: opt["label"] for opt in selector.config["options"]}


def _tool_exclusion_values(schema: dict[Any, Any]) -> list[str]:
    """Return the values the excluded-tools picker offers."""
    selector = cast("Any", schema[_schema_key(schema, CONF_TOOL_EXCLUSIONS)])
    return [opt["value"] for opt in selector.config["options"]]


@pytest.mark.asyncio
async def test_options_schema_preserves_stale_llm_api_ids(hass: Any) -> None:
    """
    Removed API ids (e.g. deleted MCP servers) stay selected and selectable.

    A stale id pre-filled into a selector that no longer lists it fails
    SelectSelector validation on submit, leaving the options form permanently
    unsaveable (issue #568). The stale id is therefore re-added as a labeled
    option: the form saves again, but nothing is dropped without an explicit
    user deselection — a transient provider outage can never erase the
    selection, nor silently swap in the Assist default.
    """
    schema = await _schema_with_apis(
        hass, {CONF_LLM_HASS_API: ["assist", "mcp-deleted"]}, "assist", "mcp-new"
    )

    assert _suggested_llm_apis(schema) == ["assist", "mcp-deleted"]
    options = _llm_api_options(schema)
    assert options["mcp-deleted"] == "mcp-deleted (no longer available)"
    assert "mcp-new" in options


@pytest.mark.asyncio
async def test_options_schema_keeps_valid_llm_api_ids(hass: Any) -> None:
    """Stored ids that are still registered pre-fill the form unchanged."""
    schema = await _schema_with_apis(
        hass, {CONF_LLM_HASS_API: ["assist", "mcp-new"]}, "assist", "mcp-new"
    )

    assert _suggested_llm_apis(schema) == ["assist", "mcp-new"]
    assert not [
        label
        for label in _llm_api_options(schema).values()
        if "(no longer available)" in label
    ]


def _admin_api_registry() -> Any:
    """Register Assist plus HA 2026.11's admin-only "homeassistant" API."""
    return patch(
        "custom_components.home_generative_agent.config_flow.llm.async_get_apis",
        return_value=[
            SimpleNamespace(id="assist", name="Assist"),
            SimpleNamespace(
                id="homeassistant", name="Home Assistant", requires_admin=True
            ),
        ],
    )


@pytest.mark.asyncio
async def test_options_schema_offers_an_admin_only_llm_api_labeled(hass: Any) -> None:
    """An admin-only API is offered, and its label says who it loads for (#918)."""
    with _admin_api_registry():
        schema = await _schema_for_options(hass, {CONF_LLM_HASS_API: ["assist"]})

    assert _llm_api_options(schema) == {
        "assist": "Assist",
        "homeassistant": "Home Assistant (admin users only)",
    }


@pytest.mark.asyncio
async def test_options_schema_lists_an_admin_only_apis_tools_from_the_index(
    hass: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """
    The form has no user, so the API's tools come from the tool index.

    Home Assistant refuses to load the API with no admin user, so the form
    does not ask (and logs no failure). The tools an admin's turn indexed are
    offered, so one can still be excluded.
    """
    get_api = AsyncMock(return_value=SimpleNamespace(tools=[]))
    with (
        _admin_api_registry(),
        patch(
            "custom_components.home_generative_agent.config_flow.llm.async_get_api",
            new=get_api,
        ),
    ):
        schema = await _schema_for_options(
            hass,
            {CONF_LLM_HASS_API: ["assist", "homeassistant"]},
            indexed_keys={"homeassistant::homeassistant__call_action"},
        )

    assert _suggested_llm_apis(schema) == ["assist", "homeassistant"]
    assert [call.args[1] for call in get_api.await_args_list] == ["assist"]
    assert "Could not list tools of LLM API homeassistant" not in caplog.text
    assert "homeassistant::homeassistant__call_action" in _tool_exclusion_values(schema)


@pytest.mark.asyncio
async def test_options_schema_defaults_to_empty_llm_api_selection(hass: Any) -> None:
    """A config entry with no stored LLM API pre-fills an empty selection."""
    schema = await _schema_with_apis(hass, {}, "assist")

    assert _suggested_llm_apis(schema) == []


@pytest.mark.asyncio
async def test_options_schema_warns_only_for_stale_llm_api_ids(
    hass: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """
    The stale-id warning names every unavailable id and stays silent otherwise.

    Also covers a stored list whose ids are ALL stale: every id stays selected
    and selectable, so the form remains saveable (issue #568) while the
    selection survives verbatim.
    """
    schema = await _schema_with_apis(
        hass, {CONF_LLM_HASS_API: ["mcp-deleted", "mcp-gone"]}, "assist"
    )

    assert _suggested_llm_apis(schema) == ["mcp-deleted", "mcp-gone"]
    assert set(_llm_api_options(schema)) == {"assist", "mcp-deleted", "mcp-gone"}
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert any(
        "mcp-deleted" in r.getMessage() and "mcp-gone" in r.getMessage()
        for r in warnings
    )

    caplog.clear()
    await _schema_with_apis(hass, {CONF_LLM_HASS_API: ["assist"]}, "assist")

    assert not [
        r
        for r in caplog.records
        if r.levelname == "WARNING" and "no longer registered" in r.getMessage()
    ]


@pytest.mark.asyncio
async def test_options_schema_handles_legacy_string_llm_api(hass: Any) -> None:
    """A legacy single-string stored value is normalized, valid or not."""
    valid = await _schema_with_apis(hass, {CONF_LLM_HASS_API: "assist"}, "assist")
    stale = await _schema_with_apis(hass, {CONF_LLM_HASS_API: "mcp-deleted"}, "assist")

    assert _suggested_llm_apis(valid) == ["assist"]
    assert _suggested_llm_apis(stale) == ["mcp-deleted"]
    assert "mcp-deleted" in _llm_api_options(stale)


@pytest.mark.asyncio
async def test_options_schema_tolerates_degenerate_llm_api_values(
    hass: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """
    None, "" and non-string list elements render cleanly with no warning.

    An explicit None previously crashed the schema build (TypeError on
    iteration), re-creating the form-blocking failure class of issue #568;
    "" would wrap to [""] and a dict element would raise TypeError on the
    set-membership test.
    """
    none_schema = await _schema_with_apis(hass, {CONF_LLM_HASS_API: None}, "assist")
    empty_schema = await _schema_with_apis(hass, {CONF_LLM_HASS_API: ""}, "assist")
    mixed_schema = await _schema_with_apis(
        hass, {CONF_LLM_HASS_API: ["assist", {"id": "mcp-old"}]}, "assist"
    )

    assert _suggested_llm_apis(none_schema) == []
    assert _suggested_llm_apis(empty_schema) == []
    assert _suggested_llm_apis(mixed_schema) == ["assist"]
    assert not [
        r
        for r in caplog.records
        if r.levelname == "WARNING" and "no longer registered" in r.getMessage()
    ]


@pytest.mark.asyncio
async def test_options_flow_init_form_preserves_stale_llm_api(hass: Any) -> None:
    """
    The rendered options-flow form keeps a stale id selected and selectable.

    Exercises the real #568 repro surface (async_step_init merging
    DEFAULT_OPTIONS with the entry's stored options), not just the schema
    helper the other tests call directly.
    """
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        options={CONF_LLM_HASS_API: ["assist", "mcp-deleted"]},
    )
    entry.add_to_hass(hass)
    flow = HomeGenerativeAgentOptionsFlow()
    flow.hass = hass
    flow.handler = entry.entry_id

    with _patch_registered_apis("assist", "mcp-new"):
        result = cast("dict[str, Any]", await flow.async_step_init(None))

    assert result["type"] == FlowResultType.FORM
    schema = cast("Any", result["data_schema"]).schema
    assert _suggested_llm_apis(schema) == ["assist", "mcp-deleted"]
    assert "mcp-deleted" in _llm_api_options(schema)


async def _submit_options(
    hass: Any, stored: dict[str, Any], user_input: dict[str, Any]
) -> dict[str, Any]:
    entry = MockConfigEntry(
        domain=DOMAIN, title="Home Generative Agent", options=stored
    )
    entry.add_to_hass(hass)
    flow = HomeGenerativeAgentOptionsFlow()
    flow.hass = hass
    flow.handler = entry.entry_id
    result = cast("dict[str, Any]", await flow.async_step_init(user_input))
    assert result["type"] == FlowResultType.CREATE_ENTRY
    return result["data"]


@pytest.mark.asyncio
async def test_clearing_voice_acknowledgement_turns_it_off(hass: Any) -> None:
    """The frontend omits an emptied optional field; that must clear it."""
    stored = {CONF_VOICE_TOOL_ACK: "Let me check."}

    assert CONF_VOICE_TOOL_ACK not in await _submit_options(hass, stored, {})
    kept = await _submit_options(hass, stored, {CONF_VOICE_TOOL_ACK: "One moment."})
    assert kept[CONF_VOICE_TOOL_ACK] == "One moment."


@pytest.mark.asyncio
async def test_speaker_sensors_are_offered_and_can_be_cleared(hass: Any) -> None:
    """Any sensor can be picked; an emptied or omitted picker turns it off."""
    schema = await _schema_for_options(hass, {})
    selector = cast("Any", schema[_schema_key(schema, CONF_SPEAKER_SENSORS)])
    assert isinstance(selector, EntitySelector)
    assert selector.config["multiple"] is True

    stored = {CONF_SPEAKER_SENSORS: ["sensor.kitchen_voice"]}
    picked = {CONF_SPEAKER_SENSORS: ["sensor.hall_voice"]}
    assert (await _submit_options(hass, stored, picked))[CONF_SPEAKER_SENSORS] == [
        "sensor.hall_voice"
    ]
    for cleared in ({}, {CONF_SPEAKER_SENSORS: []}):
        assert CONF_SPEAKER_SENSORS not in await _submit_options(hass, stored, cleared)


@pytest.mark.asyncio
async def test_voxprint_wait_is_off_by_default_and_can_be_toggled(hass: Any) -> None:
    """The wait is opt-in, and turning it off again is saved."""
    for stored, shown in (({}, False), ({CONF_VOXPRINT_WAIT: True}, True)):
        schema = await _schema_for_options(hass, stored)
        key = _schema_key(schema, CONF_VOXPRINT_WAIT)
        assert isinstance(schema[key], BooleanSelector)
        assert key.default() is shown

    for before, after in ((False, True), (True, False)):
        saved = await _submit_options(
            hass, {CONF_VOXPRINT_WAIT: before}, {CONF_VOXPRINT_WAIT: after}
        )
        assert saved[CONF_VOXPRINT_WAIT] is after


@pytest.mark.parametrize(
    ("key", "maximum"),
    [
        (
            CONF_VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_S,
            VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_MAX_S,
        ),
        (
            CONF_VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_S,
            VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_MAX_S,
        ),
    ],
)
@pytest.mark.asyncio
async def test_options_schema_offers_notification_cooldown_with_analyzer_on(
    hass: Any, key: str, maximum: int
) -> None:
    """The cooldown is a bounded number, default 0, shown with the analyzer on."""
    schema = await _schema_for_options(
        hass, {CONF_VIDEO_ANALYZER_MODE: "notify_on_anomaly"}
    )
    marker = _schema_key(schema, key)
    selector = schema[marker]

    assert marker.default() == 0
    assert isinstance(selector, NumberSelector)
    assert selector.config["min"] == 0
    assert selector.config["max"] == maximum
    validate = cast("Any", selector)
    with pytest.raises(vol.Invalid):
        validate(-1)
    with pytest.raises(vol.Invalid):
        validate(maximum + 1)


@pytest.mark.parametrize(
    ("key", "maximum"),
    [
        (
            CONF_VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_S,
            VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_MAX_S,
        ),
        (
            CONF_VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_S,
            VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_MAX_S,
        ),
    ],
)
@pytest.mark.asyncio
async def test_options_schema_keeps_a_saved_notification_cooldown(
    hass: Any, key: str, maximum: int
) -> None:
    """A saved value comes back as the field's default."""
    schema = await _schema_for_options(
        hass, {CONF_VIDEO_ANALYZER_MODE: "always_notify", key: maximum}
    )
    marker = _schema_key(schema, key)

    assert marker.default() == maximum


@pytest.mark.parametrize(
    ("key", "maximum"),
    [
        (
            CONF_VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_S,
            VIDEO_ANALYZER_NOTIFICATION_COOLDOWN_MAX_S,
        ),
        (
            CONF_VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_S,
            VIDEO_ANALYZER_HOUSE_NOTIFICATION_COOLDOWN_MAX_S,
        ),
    ],
)
@pytest.mark.asyncio
async def test_options_schema_hides_notification_cooldown_with_analyzer_off(
    hass: Any, key: str, maximum: int
) -> None:
    """With the analyzer disabled there are no notifications to rate-limit."""
    del maximum
    schema = await _schema_for_options(hass, {CONF_VIDEO_ANALYZER_MODE: "disable"})

    assert key not in _schema_keys(schema)


@pytest.mark.asyncio
async def test_options_schema_offers_recording_frame_cap_under_recording_switch(
    hass: Any,
) -> None:
    """The frame cap sits under the recording switch: a number 1-8, default 8."""
    schema = await _schema_for_options(hass, {})
    keys = _schema_keys(schema)
    switch_idx = keys.index(CONF_VIDEO_ANALYZER_EVENT_RECORDING_ENABLED)
    assert keys[switch_idx + 1] == CONF_VIDEO_ANALYZER_RECORDING_MAX_FRAMES

    marker = _schema_key(schema, CONF_VIDEO_ANALYZER_RECORDING_MAX_FRAMES)
    selector = schema[marker]
    assert marker.default() == 8
    assert isinstance(selector, NumberSelector)
    assert selector.config["min"] == 1
    assert selector.config["max"] == 8
    validate = cast("Any", selector)
    with pytest.raises(vol.Invalid):
        validate(0)
    with pytest.raises(vol.Invalid):
        validate(9)


@pytest.mark.asyncio
async def test_options_schema_recording_frame_cap_shows_stored_value(
    hass: Any,
) -> None:
    schema = await _schema_for_options(
        hass, {CONF_VIDEO_ANALYZER_RECORDING_MAX_FRAMES: 3.0}
    )
    marker = _schema_key(schema, CONF_VIDEO_ANALYZER_RECORDING_MAX_FRAMES)
    assert marker.default() == 3.0
