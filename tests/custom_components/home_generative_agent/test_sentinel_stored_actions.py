# ruff: noqa: S101
"""
Sentinel auto-execution follows what an action starts (#831).

A template switch whose action opens the garage, or an automation started by
a switch turning on, runs when Sentinel turns that switch on. The PIN gate
follows these (#780, #814); Sentinel's own gate checked only the call, so an
allowlisted `switch.turn_on` could open the garage with nobody there.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pytest
from homeassistant.setup import async_setup_component

from custom_components.home_generative_agent.agent import indirect_pin
from custom_components.home_generative_agent.const import (
    ACTION_POLICY_AUTO_EXECUTE,
    CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES,
)
from custom_components.home_generative_agent.sentinel.execution import (
    SentinelExecutionService,
)

from .test_sentinel_autonomy_settings import _ACTING, _evaluate, _make_finding

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant


def _call(action: str, entity_id: str) -> dict[str, Any]:
    return {"action": action, "target": {"entity_id": entity_id}}


@pytest.fixture
async def garage(hass: HomeAssistant) -> HomeAssistant:
    """Set up a garage door, a template opener, and a switch an automation chains."""
    hass.states.async_set(
        "cover.garage_door",
        "closed",
        {"device_class": "garage", "friendly_name": "Garage Door"},
    )
    hass.states.async_set("switch.porch", "off")
    hass.states.async_set("switch.chained", "off")
    # Names and classes no Critical Action rule matches: only Sentinel's own
    # floor (alarm panels, covers, unlocking) holds them.
    hass.states.async_set("alarm_control_panel.home", "armed_away")
    hass.states.async_set("cover.ratgdo_main", "closed")
    hass.states.async_set("lock.shed", "locked")
    assert await async_setup_component(
        hass,
        "template",
        {
            "template": [
                {
                    "switch": [
                        {
                            "name": "Opener",
                            "unique_id": "opener",
                            "turn_on": [_call("cover.open_cover", "cover.garage_door")],
                            "turn_off": [],
                        },
                        {
                            "name": "Disarmer",
                            "unique_id": "disarmer",
                            "turn_on": [
                                _call(
                                    "alarm_control_panel.alarm_disarm",
                                    "alarm_control_panel.home",
                                )
                            ],
                            "turn_off": [],
                        },
                        {
                            "name": "Ratgdo Button",
                            "unique_id": "ratgdo_button",
                            "turn_on": [_call("cover.open_cover", "cover.ratgdo_main")],
                            "turn_off": [],
                        },
                        {
                            "name": "Shed Unlocker",
                            "unique_id": "shed_unlocker",
                            "turn_on": [_call("lock.unlock", "lock.shed")],
                            "turn_off": [],
                        },
                    ]
                }
            ]
        },
    )
    assert await async_setup_component(
        hass,
        "automation",
        {
            "automation": [
                {
                    "id": "chain",
                    "alias": "Open when chained turns on",
                    "triggers": [
                        {
                            "trigger": "state",
                            "entity_id": "switch.chained",
                            "to": "on",
                        }
                    ],
                    "actions": [_call("cover.open_cover", "cover.garage_door")],
                }
            ]
        },
    )
    await hass.async_block_till_done()
    return hass


@pytest.mark.parametrize(
    "entity",
    [
        "switch.opener",
        "switch.chained",
        # What Sentinel never runs itself, whatever the PIN rules say (#831).
        "switch.disarmer",
        "switch.ratgdo_button",
        "switch.shed_unlocker",
    ],
)
async def test_a_switch_that_starts_a_critical_action_never_runs_alone(
    garage: HomeAssistant, entity: str
) -> None:
    """Its template action, or the automation it starts, needs a person."""
    result = _evaluate(["switch.turn_on"], ["switch"], entities=[entity], hass=garage)

    assert result.block_reason == "critical_action"


async def test_an_ordinary_switch_still_runs(garage: HomeAssistant) -> None:
    result = _evaluate(
        ["switch.turn_on"], ["switch"], entities=["switch.porch"], hass=garage
    )

    assert result.action_policy_path == ACTION_POLICY_AUTO_EXECUTE


async def test_locking_a_door_still_runs(garage: HomeAssistant) -> None:
    """The check only follows what an action starts; lock.lock starts nothing."""
    garage.states.async_set("lock.front_door", "unlocked")

    result = _evaluate(
        ["lock.lock"], ["lock"], entities=["lock.front_door"], hass=garage
    )

    assert result.action_policy_path == ACTION_POLICY_AUTO_EXECUTE


async def test_a_failed_check_blocks_the_action(
    garage: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If what it starts cannot be checked, it does not run."""

    def _broken(*_args: Any, **_kwargs: Any) -> list[Any]:
        msg = "registry unreadable"
        raise RuntimeError(msg)

    monkeypatch.setattr(indirect_pin, "stored_action_calls", _broken)

    result = _evaluate(
        ["switch.turn_on"], ["switch"], entities=["switch.porch"], hass=garage
    )

    assert result.block_reason == "critical_action"


# ---------------------------------------------------------------------------
# What a started automation does that cannot be read ahead (#831 item 1)
# ---------------------------------------------------------------------------


async def _automation(hass: HomeAssistant, **automation: Any) -> None:
    assert await async_setup_component(
        hass,
        "automation",
        {"automation": [{"id": "reactor", "alias": "Kettle reactor", **automation}]},
    )
    await hass.async_block_till_done()


def _kettle_trigger() -> list[dict[str, Any]]:
    return [{"trigger": "state", "entity_id": "switch.kettle"}]


@pytest.fixture
async def kettle(hass: HomeAssistant) -> HomeAssistant:
    """Set up a plug, and a lock no Critical Action rule names."""
    hass.states.async_set("switch.kettle", "on")
    hass.states.async_set("lock.shed", "locked")
    return hass


@pytest.mark.parametrize(
    "step",
    [
        # A templated critical call: read ahead it is only a template.
        {"action": "{{ 'lock.unlock' }}", "target": {"entity_id": "lock.shed"}},
        {"action": "lock.{{ 'unlock' }}", "target": {"entity_id": "lock.shed"}},
        # An event it fires may start anything listening for it.
        {"event": "open_the_shed"},
    ],
)
async def test_an_unreadable_step_in_a_started_automation_holds_the_action(
    kettle: HomeAssistant, step: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    """Sentinel reads what the plug starts strictly: no one is there to ask."""
    await _automation(kettle, triggers=_kettle_trigger(), actions=[step])

    result = _evaluate(
        ["switch.turn_off"], ["switch"], entities=["switch.kettle"], hass=kettle
    )

    # Its own reason, and a warning naming the automation: the user would
    # otherwise never learn why the plug is not switched off.
    assert result.block_reason == "started_step_unreadable"
    assert [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and record.name.endswith("sentinel.execution")
        and "Kettle reactor" in record.getMessage()
    ]


async def test_the_pin_gate_still_reads_a_started_automation_leniently(
    kettle: HomeAssistant,
) -> None:
    """The strict reading is Sentinel's own; a person asking is not held."""
    await _automation(
        kettle,
        triggers=_kettle_trigger(),
        actions=[
            {"action": "{{ 'lock.unlock' }}", "target": {"entity_id": "lock.shed"}}
        ],
    )
    steps = [{"action": "switch.turn_off", "target": {"entity_id": "switch.kettle"}}]
    rules = [{"domain": "lock", "service": "unlock"}]

    assert indirect_pin.stored_action_calls(kettle, steps, rules) == []
    assert indirect_pin.stored_action_calls(kettle, steps, rules, strict=True)


async def test_an_execute_tap_reads_a_started_automation_as_the_pin_gate_does(
    kettle: HomeAssistant,
) -> None:
    """A tap is the user's own decision: a templated step does not refuse it."""
    await _automation(
        kettle,
        triggers=_kettle_trigger(),
        actions=[
            {"action": "{{ 'lock.unlock' }}", "target": {"entity_id": "lock.shed"}}
        ],
    )
    svc = SentinelExecutionService(
        {**_ACTING, CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES: ["switch"]},
        hass=kettle,
    )
    finding = _make_finding(
        confidence=0.9,
        suggested_actions=["switch.turn_off"],
        triggering_entities=["switch.kettle"],
    )

    assert svc.tap_block_reason(finding) is None


async def test_a_readable_started_automation_does_not_hold_the_action(
    kettle: HomeAssistant,
) -> None:
    """Strict reading holds what cannot be read, not every automation."""
    kettle.states.async_set("light.porch", "off")
    await _automation(
        kettle,
        triggers=_kettle_trigger(),
        actions=[{"action": "light.turn_on", "target": {"entity_id": "light.porch"}}],
    )

    result = _evaluate(
        ["switch.turn_off"], ["switch"], entities=["switch.kettle"], hass=kettle
    )

    assert result.action_policy_path == ACTION_POLICY_AUTO_EXECUTE


# ---------------------------------------------------------------------------
# Automations the service call itself starts (#831 item 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "event_data",
    [
        {"domain": "switch"},
        {"domain": "switch", "service": "turn_off"},
        {"service": "turn_off"},
        {},
    ],
)
async def test_a_call_service_automation_the_action_fires_holds_it(
    kettle: HomeAssistant, event_data: dict[str, Any]
) -> None:
    """The call's `call_service` event is reached from its target's domain."""
    await _automation(
        kettle,
        triggers=[
            {"trigger": "event", "event_type": "call_service", "event_data": event_data}
        ],
        actions=[{"action": "lock.unlock", "target": {"entity_id": "lock.shed"}}],
    )

    result = _evaluate(
        ["switch.turn_off"], ["switch"], entities=["switch.kettle"], hass=kettle
    )

    assert result.block_reason == "critical_action"


async def test_a_call_service_automation_for_another_domain_does_not_hold_it(
    kettle: HomeAssistant,
) -> None:
    await _automation(
        kettle,
        triggers=[
            {
                "trigger": "event",
                "event_type": "call_service",
                "event_data": {"domain": "light"},
            }
        ],
        actions=[{"action": "lock.unlock", "target": {"entity_id": "lock.shed"}}],
    )

    result = _evaluate(
        ["switch.turn_off"], ["switch"], entities=["switch.kettle"], hass=kettle
    )

    assert result.action_policy_path == ACTION_POLICY_AUTO_EXECUTE


@pytest.mark.parametrize(
    "step",
    [
        # A `scene:` step is opened as `scene.turn_on`, as written out.
        {"scene": "scene.evening"},
        # `automation.trigger` runs steps the check reads.
        {"action": "automation.trigger", "target": {"entity_id": "automation.lights"}},
    ],
)
async def test_a_step_the_strict_check_can_open_does_not_hold_the_action(
    kettle: HomeAssistant, step: dict[str, Any]
) -> None:
    """Strict holds only what cannot be read, not what it can open (#831)."""
    kettle.states.async_set("light.porch", "off")
    assert await async_setup_component(
        kettle,
        "scene",
        {"scene": [{"name": "Evening", "entities": {"light.porch": "on"}}]},
    )
    assert await async_setup_component(
        kettle,
        "automation",
        {
            "automation": [
                {"id": "reactor", "triggers": _kettle_trigger(), "actions": [step]},
                {
                    "id": "lights",
                    "alias": "Lights",
                    "triggers": [{"trigger": "event", "event_type": "never_fired"}],
                    "actions": [
                        {
                            "action": "light.turn_on",
                            "target": {"entity_id": "light.porch"},
                        }
                    ],
                },
            ]
        },
    )
    await kettle.async_block_till_done()

    result = _evaluate(
        ["switch.turn_off"], ["switch"], entities=["switch.kettle"], hass=kettle
    )

    assert result.action_policy_path == ACTION_POLICY_AUTO_EXECUTE


async def test_a_triggered_automation_that_unlocks_still_holds_the_action(
    kettle: HomeAssistant,
) -> None:
    """Opening `automation.trigger` reads its steps: an unlock is critical."""
    assert await async_setup_component(
        kettle,
        "automation",
        {
            "automation": [
                {
                    "id": "reactor",
                    "triggers": _kettle_trigger(),
                    "actions": [
                        {
                            "action": "automation.trigger",
                            "target": {"entity_id": "automation.unlocker"},
                        }
                    ],
                },
                {
                    "id": "unlocker",
                    "alias": "Unlocker",
                    "triggers": [{"trigger": "event", "event_type": "never_fired"}],
                    "actions": [
                        {"action": "lock.unlock", "target": {"entity_id": "lock.shed"}}
                    ],
                },
            ]
        },
    )
    await kettle.async_block_till_done()

    result = _evaluate(
        ["switch.turn_off"], ["switch"], entities=["switch.kettle"], hass=kettle
    )

    assert result.block_reason == "critical_action"


# ---------------------------------------------------------------------------
# An Undo's reverse call (#831 review)
# ---------------------------------------------------------------------------


async def test_turning_off_a_template_opener_runs_but_its_undo_needs_a_person(
    garage: HomeAssistant,
) -> None:
    """Its `turn_off` does nothing; its `turn_on`, which an Undo calls, opens."""
    svc = SentinelExecutionService(
        {**_ACTING, CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES: ["switch"]},
        hass=garage,
    )

    off = _evaluate(
        ["switch.turn_off"], ["switch"], entities=["switch.opener"], hass=garage
    )

    assert off.action_policy_path == ACTION_POLICY_AUTO_EXECUTE
    assert (
        svc.reverse_calls_block_reason({"switch.turn_on": ["switch.opener"]})
        == "critical_action"
    )
    assert svc.reverse_calls_block_reason({"switch.turn_on": ["switch.porch"]}) is None
    assert svc.reverse_calls_block_reason({"switch.turn_on": []}) == "malformed_action"


@pytest.mark.parametrize("service", ["turn_on", "toggle", "turn_off"])
@pytest.mark.parametrize("where", ["reactor", "template"])
async def test_switching_an_automation_on_or_off_still_holds_the_action(
    hass: HomeAssistant, service: str, where: str
) -> None:
    """
    Turning an automation on reads nothing, yet may enable one that unlocks.

    Strict reading opens only `automation.trigger`; the rest stay held, as
    the PIN gate holds them, whether a reacting automation or the plug's own
    template script makes the call (#831 review).
    """
    hass.states.async_set("lock.shed", "locked")
    step = {
        "action": f"automation.{service}",
        "target": {"entity_id": "automation.unlocker"},
    }
    if where == "template":
        assert await async_setup_component(
            hass,
            "template",
            {
                "template": [
                    {
                        "switch": [
                            {
                                "name": "Kettle",
                                "unique_id": "kettle",
                                "turn_on": [],
                                "turn_off": [step],
                            }
                        ]
                    }
                ]
            },
        )
    else:
        hass.states.async_set("switch.kettle", "on")
    automations: list[dict[str, Any]] = [
        {
            "id": "unlocker",
            "alias": "Unlocker",
            "triggers": [{"trigger": "event", "event_type": "never_fired"}],
            "actions": [
                {"action": "lock.unlock", "target": {"entity_id": "lock.shed"}}
            ],
        }
    ]
    if where == "reactor":
        automations.append(
            {"id": "reactor", "triggers": _kettle_trigger(), "actions": [step]}
        )
    assert await async_setup_component(hass, "automation", {"automation": automations})
    await hass.async_block_till_done()

    result = _evaluate(
        ["switch.turn_off"], ["switch"], entities=["switch.kettle"], hass=hass
    )

    # A reacting automation is read leniently by the PIN gate, which skips
    # the switch-on; the plug's own template script is read strictly by both.
    assert result.block_reason == (
        "started_step_unreadable" if where == "reactor" else "critical_action"
    )


@pytest.mark.parametrize(
    "step",
    [
        {"scene": "scene.evening"},
        {"action": "automation.trigger", "target": {"entity_id": "automation.lights"}},
    ],
)
async def test_the_strict_reading_is_never_weaker_than_the_pin_gates(
    hass: HomeAssistant, step: dict[str, Any]
) -> None:
    """
    A plug's own template script is read strictly by the PIN gate too.

    There it holds a `scene:` step or `automation.trigger` it does not open;
    the strict check opens them and finds nothing. The gate falls back to the
    PIN gate's result, so the action is still held (#831 review).
    """
    hass.states.async_set("light.porch", "off")
    assert await async_setup_component(
        hass,
        "scene",
        {"scene": [{"name": "Evening", "entities": {"light.porch": "on"}}]},
    )
    assert await async_setup_component(
        hass,
        "automation",
        {
            "automation": [
                {
                    "id": "lights",
                    "alias": "Lights",
                    "triggers": [{"trigger": "event", "event_type": "never_fired"}],
                    "actions": [
                        {
                            "action": "light.turn_on",
                            "target": {"entity_id": "light.porch"},
                        }
                    ],
                }
            ]
        },
    )
    assert await async_setup_component(
        hass,
        "template",
        {
            "template": [
                {
                    "switch": [
                        {
                            "name": "Kettle",
                            "unique_id": "kettle",
                            "turn_on": [],
                            "turn_off": [step],
                        }
                    ]
                }
            ]
        },
    )
    await hass.async_block_till_done()
    steps = [{"action": "switch.turn_off", "target": {"entity_id": "switch.kettle"}}]
    rules = [{"domain": "lock", "service": "unlock"}]

    # The two readings differ here: strict alone would be weaker.
    assert indirect_pin.stored_action_calls(hass, steps, rules)
    assert not indirect_pin.stored_action_calls(hass, steps, rules, strict=True)
    result = _evaluate(
        ["switch.turn_off"], ["switch"], entities=["switch.kettle"], hass=hass
    )

    assert result.block_reason == "critical_action"
