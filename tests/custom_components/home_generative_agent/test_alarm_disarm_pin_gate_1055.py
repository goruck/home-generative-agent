# ruff: noqa: S101
"""
#1055: the default rules hold a garage door's tilt and stop, and a no-code disarm.

Disarming is held only for an alarm panel a call can disarm without knowing
its code: one with no code format, one with a default code set in its entity
settings, or one whose code cannot be read. A panel that asks for its own code
keeps using it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from homeassistant.const import STATE_UNAVAILABLE
from homeassistant.helpers import entity_registry as er

from custom_components.home_generative_agent.agent.automation_pin import (
    find_critical_automation_calls,
)
from custom_components.home_generative_agent.agent.graph import _is_critical_action
from custom_components.home_generative_agent.agent.rule_entities import (
    expand_critical_rules,
    panels_without_code,
)
from custom_components.home_generative_agent.const import (
    RECOMMENDED_CRITICAL_ACTIONS,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

RULES = RECOMMENDED_CRITICAL_ACTIONS
OPEN = "alarm_control_panel.open_panel"
CODED = "alarm_control_panel.coded"
TOOL = "mcp__call_service"


@pytest.fixture
async def home(hass: HomeAssistant) -> HomeAssistant:
    """Set up a panel that takes no code, one that does, a garage door, blinds."""
    hass.states.async_set(OPEN, "armed_away", {"code_format": None})
    hass.states.async_set(CODED, "armed_away", {"code_format": "number"})
    hass.states.async_set("cover.garage_door", "closed", {"device_class": "garage"})
    hass.states.async_set("cover.living_room_blinds", "closed")
    return hass


def _disarm(**target: Any) -> dict[str, Any]:
    return {"domain": "alarm_control_panel", "service": "alarm_disarm", **target}


def _held(hass: HomeAssistant, args: dict[str, Any]) -> bool:
    return _is_critical_action(args, expand_critical_rules(hass, RULES), TOOL, hass)


async def test_only_a_panel_without_a_code_is_listed(home: HomeAssistant) -> None:
    assert panels_without_code(home) == [OPEN]


async def test_a_default_code_lets_anyone_disarm(home: HomeAssistant) -> None:
    """Home Assistant fills the default code in when a call gives none."""
    registry = er.async_get(home)
    keypad = registry.async_get_or_create(
        "alarm_control_panel", "test", "keypad", suggested_object_id="keypad"
    ).entity_id
    home.states.async_set(keypad, "armed_away", {"code_format": "number"})
    assert keypad not in panels_without_code(home)
    registry.async_update_entity_options(
        keypad, "alarm_control_panel", {"default_code": "1234"}
    )
    assert panels_without_code(home) == [keypad, OPEN]


async def test_a_panel_whose_code_cannot_be_read_counts(hass: HomeAssistant) -> None:
    """Not set up yet, restored at startup or not reporting: an automation outlives that."""
    er.async_get(hass).async_get_or_create(
        "alarm_control_panel", "test", "later", suggested_object_id="later"
    )
    hass.states.async_set(
        "alarm_control_panel.restored", "armed_away", {"restored": True}
    )
    hass.states.async_set("alarm_control_panel.down", STATE_UNAVAILABLE)
    # Not reporting, whatever code format it still shows.
    hass.states.async_set(
        "alarm_control_panel.gone", STATE_UNAVAILABLE, {"code_format": "number"}
    )
    assert panels_without_code(hass) == [
        "alarm_control_panel.down",
        "alarm_control_panel.gone",
        "alarm_control_panel.later",
        "alarm_control_panel.restored",
    ]


async def test_a_disabled_panel_cannot_run(hass: HomeAssistant) -> None:
    er.async_get(hass).async_get_or_create(
        "alarm_control_panel",
        "test",
        "off",
        suggested_object_id="off",
        disabled_by=er.RegistryEntryDisabler.USER,
    )
    assert panels_without_code(hass) == []


@pytest.mark.parametrize(
    ("args", "held"),
    [
        (_disarm(entity_id=OPEN), True),
        ({"service": "alarm_disarm", "entity_id": [OPEN]}, True),
        ({"action": "alarm_control_panel.alarm_disarm", "entity_id": OPEN}, True),
        # Its own code still guards it.
        (_disarm(entity_id=CODED), False),
        ({"service": "alarm_disarm", "entity_id": [CODED]}, False),
        # An area may hold the panel without a code.
        (_disarm(area_id="hall"), True),
        # Arming is not held.
        (
            {
                "domain": "alarm_control_panel",
                "service": "alarm_arm_away",
                "entity_id": OPEN,
            },
            False,
        ),
    ],
)
async def test_a_service_call_disarming_a_panel_without_a_code_is_held(
    home: HomeAssistant,
    args: dict[str, Any],
    *,
    held: bool,
) -> None:
    assert _held(home, args) is held


async def test_with_only_coded_panels_no_disarm_is_held(hass: HomeAssistant) -> None:
    hass.states.async_set(CODED, "armed_away", {"code_format": "number"})
    assert expand_critical_rules(hass, RULES) == [
        rule for rule in RULES if rule["domain"] != "alarm_control_panel"
    ]
    assert not _held(hass, _disarm(area_id="hall"))
    assert not _held(hass, _disarm(entity_id=CODED))


def test_without_hass_every_disarm_is_held() -> None:
    """Nothing to read the panels from: fail closed."""
    assert _is_critical_action(_disarm(entity_id=CODED), RULES, TOOL, None)


@pytest.mark.parametrize(("entity_id", "held"), [(OPEN, True), (CODED, False)])
async def test_an_automation_disarming_a_panel_without_a_code_is_held(
    home: HomeAssistant,
    entity_id: str,
    *,
    held: bool,
) -> None:
    config = {
        "actions": [
            {
                "action": "alarm_control_panel.alarm_disarm",
                "target": {"entity_id": entity_id},
            }
        ]
    }
    found = find_critical_automation_calls(config, expand_critical_rules(home, RULES))
    assert bool(found) is held


@pytest.mark.parametrize(
    ("service", "entity_id", "held"),
    [
        ("open_cover_tilt", "cover.garage_door", True),
        ("stop_cover", "cover.garage_door", True),
        ("open_cover_tilt", "cover.living_room_blinds", False),
        ("stop_cover", "cover.living_room_blinds", False),
        ("close_cover", "cover.garage_door", False),
    ],
)
async def test_tilting_or_stopping_a_garage_door_is_held(
    home: HomeAssistant,
    service: str,
    entity_id: str,
    *,
    held: bool,
) -> None:
    args = {"domain": "cover", "service": service, "entity_id": entity_id}
    assert _held(home, args) is held
