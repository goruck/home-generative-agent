# ruff: noqa: S101
"""get_entity_history resolves only entities exposed to Assist (issue #716)."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest
from homeassistant.components.homeassistant.const import DATA_EXPOSED_ENTITIES
from homeassistant.components.homeassistant.exposed_entities import (
    async_expose_entity,
)
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.agent import tools as tools_module
from custom_components.home_generative_agent.agent.tools import (
    _get_existing_entity_id,
    get_entity_history,
    resolve_entity_ids,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant


@pytest.fixture(autouse=True)
async def _home(hass: HomeAssistant) -> None:
    """Build a home with exposed, hidden and user-exposed entities."""
    assert await async_setup_component(hass, "homeassistant", {})
    # Lights are auto-exposed to Assist.
    hass.states.async_set("light.porch", "off", {"friendly_name": "Porch Light"})
    # Locks are never auto-exposed.
    hass.states.async_set("lock.front", "locked", {"friendly_name": "Front Door"})
    # Moisture sensors are not auto-exposed; the user exposed this one only.
    hass.states.async_set(
        "binary_sensor.sink",
        "off",
        {"friendly_name": "Sink Leak", "device_class": "moisture"},
    )
    async_expose_entity(hass, "conversation", "binary_sensor.sink", should_expose=True)
    hass.states.async_set(
        "binary_sensor.basement",
        "off",
        {"friendly_name": "Basement Leak", "device_class": "moisture"},
    )
    # Two entities share a name; the user hid one of them.
    hass.states.async_set("light.desk", "on", {"friendly_name": "Desk Lamp"})
    hass.states.async_set("light.desk_old", "off", {"friendly_name": "Desk Lamp"})
    async_expose_entity(hass, "conversation", "light.desk_old", should_expose=False)


@pytest.mark.asyncio
async def test_exposed_entities_resolve(hass: HomeAssistant) -> None:
    assert await _get_existing_entity_id("Porch Light", hass, "light") == "light.porch"
    assert (
        await _get_existing_entity_id("Sink Leak", hass, "binary_sensor")
        == "binary_sensor.sink"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "domain"),
    [
        ("Front Door", "lock"),
        ("Basement Leak", "binary_sensor"),
    ],
)
async def test_hidden_entity_reads_as_nonexistent(
    hass: HomeAssistant, name: str, domain: str
) -> None:
    """A hidden entity's error is the nonexistent one, so it isn't confirmed."""
    with pytest.raises(ValueError, match="entity found") as hidden:
        await _get_existing_entity_id(name, hass, domain)
    with pytest.raises(ValueError, match="entity found") as missing:
        await _get_existing_entity_id(f"{name} X", hass, domain)
    assert str(hidden.value) == str(missing.value).replace(f"{name} X", name)


@pytest.mark.asyncio
async def test_hidden_duplicate_does_not_make_a_name_ambiguous(
    hass: HomeAssistant,
) -> None:
    assert await _get_existing_entity_id("Desk Lamp", hass, "light") == "light.desk"


@pytest.mark.asyncio
async def test_no_exposure_registry_resolves_nothing(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail closed: nothing can be shown to be exposed without the registry."""
    monkeypatch.delitem(hass.data, DATA_EXPOSED_ENTITIES)
    with pytest.raises(ValueError, match="entity found"):
        await _get_existing_entity_id("Porch Light", hass, "light")


@pytest.mark.asyncio
async def test_history_tool_refuses_a_hidden_entity_without_reading_it(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The issue's case: a hidden lock named at a satellite returns not-found."""
    fetch = AsyncMock(return_value={})
    monkeypatch.setattr(tools_module, "_fetch_data_from_history", fetch)
    monkeypatch.setattr(tools_module, "_fetch_data_from_long_term_stats", fetch)
    config: dict[str, Any] = {"configurable": {"hass": hass}}

    result = await get_entity_history.ainvoke(
        {
            "friendly_names": ["Front Door"],
            "domains": ["lock"],
            "local_start_time": "2026-10-04T00:00:00-0700",
            "local_end_time": "2026-10-04T12:00:00-0700",
        },
        config=cast("Any", config),
    )

    assert result == {"error": "No 'lock' entity found with friendly name 'Front Door'"}
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_refused_lookup_is_not_logged_as_an_error(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """A hidden entity's refusal is an expected answer, not a fault (#952)."""
    config: dict[str, Any] = {"configurable": {"hass": hass}}

    with caplog.at_level(logging.DEBUG, logger=tools_module.LOGGER.name):
        result = await get_entity_history.ainvoke(
            {
                "friendly_names": ["Front Door"],
                "domains": ["lock"],
                "local_start_time": "2026-10-04T00:00:00-0700",
                "local_end_time": "2026-10-04T12:00:00-0700",
            },
            config=cast("Any", config),
        )

    assert "error" in result
    own = [r for r in caplog.records if r.name == tools_module.LOGGER.name]
    assert [r.levelno for r in own if r.levelno >= logging.WARNING] == []
    assert all(r.exc_info is None for r in own)
    assert any("No 'lock' entity found" in r.getMessage() for r in own)


@pytest.mark.asyncio
async def test_resolve_entity_ids_fuzzy_match_skips_hidden_entities(
    hass: HomeAssistant,
) -> None:
    """A near-miss id must not reveal a hidden device's real id."""
    config: dict[str, Any] = {"configurable": {"hass": hass}}
    result = await resolve_entity_ids.ainvoke(
        {"entity_ids": ["lock.front_door", "light.porch_light", "lock.front"]},
        config=cast("Any", config),
    )
    # Hidden lock: the fuzzy match is withheld, the guess comes back as given.
    assert result["lock.front_door"] == "lock.front_door"
    # Exposed light: still corrected.
    assert result["light.porch_light"] == "light.porch"
    # An exact id is returned unchanged, as an unknown id is.
    assert result["lock.front"] == "lock.front"


def _porch_history(**_kwargs: Any) -> dict[str, list[dict[str, Any]]]:
    """Return one change for the exposed porch light."""
    return {
        "light.porch": [
            {"state": "on", "last_changed": dt_util.utcnow().isoformat()},
        ]
    }


@pytest.mark.asyncio
async def test_history_without_a_period_covers_the_last_24_hours(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A question with no period is answered for the last day, and says so (#1120).

    Both times were required, so on "How many times has the front door been
    opened?" qwen3.8 skipped the bound tool and replied "no suitable tool".
    """
    fetch = AsyncMock(side_effect=_porch_history)
    monkeypatch.setattr(tools_module, "_fetch_data_from_history", fetch)
    config: dict[str, Any] = {"configurable": {"hass": hass}}
    before = dt_util.utcnow()

    result = await get_entity_history.ainvoke(
        {"friendly_names": ["Porch Light"], "domains": ["light"]},
        config=cast("Any", config),
    )

    fetch.assert_awaited_once()
    assert fetch.await_args is not None
    start = fetch.await_args.kwargs["start_time"]
    end = fetch.await_args.kwargs["end_time"]
    assert abs((before - timedelta(days=1)) - start) < timedelta(minutes=1)
    assert abs(end - before) < timedelta(minutes=1)
    assert "light.porch" in result
    assert "last 24 hours" in result["period_used"]


@pytest.mark.asyncio
@pytest.mark.parametrize("given", ["start", "end"])
async def test_history_with_one_time_fills_the_other_sensibly(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch, given: str
) -> None:
    """
    Only a start runs to now; only an end covers the day before it.

    The end used to default to start + 1 day and the start to now - 1 day, so
    "since Monday" stopped on Tuesday and "before 8am two days ago" had its
    start after its end, both with no note.
    """
    fetch = AsyncMock(side_effect=_porch_history)
    monkeypatch.setattr(tools_module, "_fetch_data_from_history", fetch)
    config: dict[str, Any] = {"configurable": {"hass": hass}}
    before = dt_util.utcnow()
    at = (dt_util.now() - timedelta(days=3)).replace(microsecond=0)
    key = "local_start_time" if given == "start" else "local_end_time"

    result = await get_entity_history.ainvoke(
        {
            "friendly_names": ["Porch Light"],
            "domains": ["light"],
            key: at.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        config=cast("Any", config),
    )

    assert fetch.await_args is not None
    start = fetch.await_args.kwargs["start_time"]
    end = fetch.await_args.kwargs["end_time"]
    if given == "start":
        assert start == at
        assert abs(end - before) < timedelta(minutes=1)
        assert "up to now" in result["period_used"]
    else:
        assert end == at
        assert start == at - timedelta(days=1)
        assert "24 hours before the end" in result["period_used"]


@pytest.mark.asyncio
async def test_history_with_no_data_still_names_the_default_period(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No changes in the default day must not read as "never"."""
    fetch = AsyncMock(return_value={})
    monkeypatch.setattr(tools_module, "_fetch_data_from_history", fetch)
    config: dict[str, Any] = {"configurable": {"hass": hass}}

    result = await get_entity_history.ainvoke(
        {"friendly_names": ["Porch Light"], "domains": ["light"]},
        config=cast("Any", config),
    )

    assert list(result) == ["period_used"]
    assert "last 24 hours" in result["period_used"]


@pytest.mark.asyncio
async def test_history_with_a_period_adds_no_period_note(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The note is only for a defaulted period."""
    fetch = AsyncMock(side_effect=_porch_history)
    monkeypatch.setattr(tools_module, "_fetch_data_from_history", fetch)
    config: dict[str, Any] = {"configurable": {"hass": hass}}
    now = dt_util.now()

    result = await get_entity_history.ainvoke(
        {
            "friendly_names": ["Porch Light"],
            "domains": ["light"],
            "local_start_time": (now - timedelta(hours=3)).strftime(
                "%Y-%m-%dT%H:%M:%S"
            ),
            "local_end_time": now.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        config=cast("Any", config),
    )

    assert "light.porch" in result
    assert "period_used" not in result


def test_history_period_is_optional_in_the_tool_schema() -> None:
    """The model may leave the period out; only the names are required."""
    schema = cast("Any", get_entity_history.tool_call_schema).model_json_schema()
    assert set(schema["required"]) == {"friendly_names", "domains"}
    assert "local_start_time" in schema["properties"]


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", ["", "  ", "null", "None"])
async def test_history_blank_times_count_as_left_out(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch, blank: str
) -> None:
    """
    gpt-oss fills times it should leave out with "" (#1120, live on the box).

    They failed to parse and the tool returned {}, which the model read as
    "no recorded state changes".
    """
    fetch = AsyncMock(side_effect=_porch_history)
    monkeypatch.setattr(tools_module, "_fetch_data_from_history", fetch)
    config: dict[str, Any] = {"configurable": {"hass": hass}}

    result = await get_entity_history.ainvoke(
        {
            "friendly_names": ["Porch Light"],
            "domains": ["light"],
            "local_start_time": blank,
            "local_end_time": blank,
        },
        config=cast("Any", config),
    )

    assert "light.porch" in result
    assert "last 24 hours" in result["period_used"]


@pytest.mark.asyncio
async def test_history_unreadable_time_is_an_error_the_model_can_fix(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unparseable time is reported to the model, not returned as no data."""
    fetch = AsyncMock(side_effect=_porch_history)
    monkeypatch.setattr(tools_module, "_fetch_data_from_history", fetch)
    config: dict[str, Any] = {"configurable": {"hass": hass}}

    result = await get_entity_history.ainvoke(
        {
            "friendly_names": ["Porch Light"],
            "domains": ["light"],
            "local_start_time": "yesterday-ish",
        },
        config=cast("Any", config),
    )

    assert result["error"].startswith("start_time not valid")
    assert "leave both out" in result["error"]
    fetch.assert_not_awaited()
