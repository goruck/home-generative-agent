# ruff: noqa: S101
"""A phone on the charger raises no low-battery alert from its last level."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Any

import pytest
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant.common import MockConfigEntry

from custom_components.home_generative_agent.sentinel.dynamic_rules import (
    evaluate_dynamic_rules,
)
from custom_components.home_generative_agent.sentinel.rules.phone_battery_low_at_night import (
    PhoneBatteryLowAtNightRule,
)
from custom_components.home_generative_agent.snapshot.builder import (
    async_build_full_state_snapshot,
)

if TYPE_CHECKING:
    from freezegun.api import FrozenDateTimeFactory
    from homeassistant.core import HomeAssistant

    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
        SnapshotEntity,
    )

LEVEL = "sensor.lindos_iphone_battery_level"
BATTERY_STATE = "sensor.lindos_iphone_battery_state"
WEBHOOK = "b2585fea7a3030cfdbe00ad660806cac971f27b195f9c0ae46caffc0577e309c"


def _register_phone(
    hass: HomeAssistant,
    *,
    name: str = "lindos_iphone",
    platform: str = "mobile_app",
    sensors: tuple[str, ...] = ("battery_level", "battery_state"),
) -> str:
    """Register a phone the way mobile app does: "<webhook id>_<sensor id>"."""
    webhook_id = f"{WEBHOOK}{name}"
    owner = MockConfigEntry(domain=platform, data={"webhook_id": webhook_id})
    owner.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=owner.entry_id, identifiers={(platform, name)}
    )
    registry = er.async_get(hass)
    for key in sensors:
        registry.async_get_or_create(
            "sensor",
            platform,
            f"{webhook_id}_{key}",
            suggested_object_id=f"{name}_{key}",
            config_entry=owner,
            device_id=device.id,
        )
    return device.id


def _set_level(hass: HomeAssistant, level: str, entity_id: str = LEVEL) -> None:
    hass.states.async_set(
        entity_id,
        level,
        {"device_class": "battery", "unit_of_measurement": "%"},
    )


def _entity(snapshot: FullStateSnapshot, entity_id: str = LEVEL) -> SnapshotEntity:
    return next(e for e in snapshot["entities"] if e["entity_id"] == entity_id)


def _low_battery_rule(*sensor_ids: str) -> dict[str, Any]:
    return {
        "rule_id": "candidate_phone_battery_staleness_check",
        "template_id": "low_battery_sensors",
        "params": {"sensor_entity_ids": list(sensor_ids or (LEVEL,)), "threshold": 40},
        "severity": "low",
        "confidence": 0.7,
        "is_sensitive": False,
        "suggested_actions": ["check_sensor"],
    }


def _alerted(snapshot: FullStateSnapshot, *sensor_ids: str) -> list[list[str]]:
    findings = evaluate_dynamic_rules(snapshot, [_low_battery_rule(*sensor_ids)])
    return [f.triggering_entities for f in findings]


def _night_alerts(snapshot: FullStateSnapshot) -> list[list[str]]:
    snapshot["derived"]["is_night"] = True
    snapshot["derived"]["anyone_home"] = True
    return [
        f.triggering_entities for f in PhoneBatteryLowAtNightRule().evaluate(snapshot)
    ]


@pytest.mark.parametrize("state", ["Charging", "Full", "charging", "full"])
async def test_a_charging_phone_raises_no_low_battery_alert(
    hass: HomeAssistant, state: str
) -> None:
    """
    The box's case: 35% reported, then plugged in.

    The app sent no new level for 20 minutes while the phone charged, and the
    35% alerted at 67%. The battery state already said Charging.
    """
    _register_phone(hass)
    _set_level(hass, "15")
    hass.states.async_set(BATTERY_STATE, state)
    snapshot = await async_build_full_state_snapshot(hass)
    assert _entity(snapshot).get("device_charging") is True
    assert _alerted(snapshot) == []
    assert _night_alerts(snapshot) == []


@pytest.mark.parametrize(
    "state", ["Not Charging", "not_charging", "discharging", "unavailable", "unknown"]
)
async def test_a_phone_off_the_charger_still_alerts(
    hass: HomeAssistant, state: str
) -> None:
    _register_phone(hass)
    _set_level(hass, "15")
    hass.states.async_set(BATTERY_STATE, state)
    snapshot = await async_build_full_state_snapshot(hass)
    assert "device_charging" not in _entity(snapshot)
    assert _alerted(snapshot) == [[LEVEL]]
    assert _night_alerts(snapshot) == [[LEVEL]]


async def test_a_renamed_battery_state_sensor_still_counts(
    hass: HomeAssistant,
) -> None:
    """Matched on the registry unique id, not the entity id."""
    _register_phone(hass)
    er.async_get(hass).async_update_entity(
        BATTERY_STATE, new_entity_id="sensor.telefon_stav_baterie"
    )
    _set_level(hass, "15")
    hass.states.async_set("sensor.telefon_stav_baterie", "Charging")
    snapshot = await async_build_full_state_snapshot(hass)
    assert _alerted(snapshot) == []


async def test_a_battery_state_from_another_integration_is_not_read(
    hass: HomeAssistant,
) -> None:
    """Only the mobile app's battery state is read as charging text."""
    _register_phone(hass, platform="some_cloud")
    _set_level(hass, "15")
    hass.states.async_set(BATTERY_STATE, "Charging")
    snapshot = await async_build_full_state_snapshot(hass)
    assert _alerted(snapshot) == [[LEVEL]]


async def test_a_battery_charging_binary_sensor_is_not_read(
    hass: HomeAssistant,
) -> None:
    """
    Only the phone app's battery state counts.

    A battery_charging binary sensor (an EV's traction battery, a solar
    camera) says nothing about another battery on the device, such as a car's
    12 V one, so it does not hide it. Android's own is_charging is a plug.
    """
    owner = MockConfigEntry(domain="kia_uvo")
    owner.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=owner.entry_id, identifiers={("kia_uvo", "vin")}
    )
    registry = er.async_get(hass)
    for domain, key in (("sensor", "car_12v_battery"), ("binary_sensor", "charging")):
        registry.async_get_or_create(
            domain,
            "kia_uvo",
            f"vin_{key}",
            suggested_object_id=key,
            device_id=device.id,
        )
    _set_level(hass, "15", "sensor.car_12v_battery")
    hass.states.async_set(
        "binary_sensor.charging", "on", {"device_class": "battery_charging"}
    )
    snapshot = await async_build_full_state_snapshot(hass)
    assert "device_charging" not in _entity(snapshot, "sensor.car_12v_battery")
    assert _alerted(snapshot, "sensor.car_12v_battery") == [["sensor.car_12v_battery"]]


async def test_a_phone_charging_for_half_a_day_is_checked_again(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """A Charging state the app stopped updating hides a low level 12 h at most."""
    _register_phone(hass)
    _set_level(hass, "15")
    hass.states.async_set(BATTERY_STATE, "Charging")
    freezer.tick(timedelta(hours=11, minutes=59))
    snapshot = await async_build_full_state_snapshot(hass)
    assert _alerted(snapshot) == []

    freezer.tick(timedelta(minutes=1))
    snapshot = await async_build_full_state_snapshot(hass)
    assert "device_charging" not in _entity(snapshot)
    assert _alerted(snapshot) == [[LEVEL]]
    assert _night_alerts(snapshot) == [[LEVEL]]


async def test_a_charging_phone_stays_out_of_another_sensors_alert(
    hass: HomeAssistant,
) -> None:
    """The explanation reads the levels: the charging phone's stale one is left out."""
    _register_phone(hass)
    _set_level(hass, "8")
    _set_level(hass, "20", "sensor.front_door_lock_battery")
    hass.states.async_set(BATTERY_STATE, "Charging")
    snapshot = await async_build_full_state_snapshot(hass)
    findings = evaluate_dynamic_rules(
        snapshot, [_low_battery_rule(LEVEL, "sensor.front_door_lock_battery")]
    )
    assert [f.triggering_entities for f in findings] == [
        ["sensor.front_door_lock_battery"]
    ]
    evidence = findings[0].evidence
    assert evidence["sensor_levels"] == {"sensor.front_door_lock_battery": 20.0}
    assert evidence["sensor_states"][LEVEL] == "charging"


async def test_another_battery_state_on_the_phone_is_not_read(
    hass: HomeAssistant,
) -> None:
    """A watch's battery state the app put on the phone says nothing of the phone."""
    _register_phone(
        hass, sensors=("battery_level", "battery_state", "watch_battery_state")
    )
    _set_level(hass, "15")
    hass.states.async_set(BATTERY_STATE, "Not Charging")
    hass.states.async_set("sensor.lindos_iphone_watch_battery_state", "Charging")
    snapshot = await async_build_full_state_snapshot(hass)
    assert _alerted(snapshot) == [[LEVEL]]


async def test_a_charging_state_stamped_in_the_future_does_not_skip(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """The clock moved back: the cap cannot be stretched by the size of the step."""
    _register_phone(hass)
    _set_level(hass, "15")
    hass.states.async_set(BATTERY_STATE, "Charging")
    freezer.tick(timedelta(hours=-1))
    snapshot = await async_build_full_state_snapshot(hass)
    assert _alerted(snapshot) == [[LEVEL]]


async def test_another_device_on_the_charger_does_not_hide_this_one(
    hass: HomeAssistant,
) -> None:
    """One rule lists two phones: the charging one is skipped, the other fires."""
    _register_phone(hass)
    _register_phone(hass, name="anas_iphone")
    _set_level(hass, "15")
    _set_level(hass, "20", "sensor.anas_iphone_battery_level")
    hass.states.async_set(BATTERY_STATE, "Not Charging")
    hass.states.async_set("sensor.anas_iphone_battery_state", "Charging")
    snapshot = await async_build_full_state_snapshot(hass)
    assert "device_charging" not in _entity(snapshot)
    assert _alerted(snapshot, LEVEL, "sensor.anas_iphone_battery_level") == [[LEVEL]]
