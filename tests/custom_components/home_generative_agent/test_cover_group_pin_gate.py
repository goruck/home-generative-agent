# ruff: noqa: S101
"""
Garage covers are held by device class and through groups (#773).

The recommended cover rules match `door`, `gate` or `garage` in the entity id
only. A cover whose device class is garage but whose id is plain, and a group
(cover group or old-style group) holding a garage door, opened with no PIN.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import MockConfigEntry

from custom_components.home_generative_agent.agent import graph as graph_module
from custom_components.home_generative_agent.agent import tools as tools_module
from custom_components.home_generative_agent.agent.automation_pin import (
    find_critical_automation_calls,
)
from custom_components.home_generative_agent.agent.graph import (
    _is_critical_action,
    _prepare_tool_args,
)
from custom_components.home_generative_agent.agent.helpers import (
    CRITICAL_RULE_EXACT_ENTITY,
    matches_critical_rule,
    resolve_critical_action_policy,
)
from custom_components.home_generative_agent.agent.indirect_pin import (
    runs_critical_action,
)
from custom_components.home_generative_agent.agent.rule_entities import (
    expand_critical_rules,
)
from custom_components.home_generative_agent.agent.tools import (
    _maybe_require_pin_for_automation,
)
from custom_components.home_generative_agent.const import (
    CONF_CRITICAL_ACTION_PIN_ENABLED,
    CONF_CRITICAL_ACTION_PIN_HASH,
    CONF_CRITICAL_ACTION_PIN_SALT,
    CONF_CRITICAL_ACTIONS,
    RECOMMENDED_CRITICAL_ACTIONS,
)
from custom_components.home_generative_agent.core.utils import hash_pin
from custom_components.home_generative_agent.snapshot import network as network_module
from custom_components.home_generative_agent.snapshot.network import (
    AutomationInput,
    HaNativeInputs,
    NetworkBuildContext,
    _collect_critical_actions,
    ha_native_adapter,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

RULES = RECOMMENDED_CRITICAL_ACTIONS


@pytest.fixture
async def home(hass: HomeAssistant) -> HomeAssistant:
    """
    Set up covers a name match misses.

    A garage opener with a plain id, a gate whose device class is only in the
    registry, blinds, a cover group and old-style groups (one nested) holding
    the opener, a group of blinds only, and scenes opening the groups.
    """
    hass.states.async_set(
        "cover.msg100_abc", "closed", {"device_class": "garage", "friendly_name": "Q"}
    )
    hass.states.async_set(
        "cover.living_room_blinds", "closed", {"device_class": "shade"}
    )
    hass.states.async_set("cover.study_blinds", "closed")
    entry = er.async_get(hass).async_get_or_create(
        "cover",
        "test",
        "yard",
        suggested_object_id="yard_1",
        original_device_class="gate",
    )
    hass.states.async_set(entry.entity_id, "closed")
    hass.states.async_set(
        "cover.all_covers",
        "closed",
        {
            "entity_id": ["cover.living_room_blinds", "cover.msg100_abc"],
            "friendly_name": "All Covers",
        },
    )
    hass.states.async_set(
        "cover.all_blinds",
        "closed",
        {"entity_id": ["cover.living_room_blinds", "cover.study_blinds"]},
    )
    hass.states.async_set(
        "group.openers", "closed", {"entity_id": ["cover.msg100_abc"]}
    )
    hass.states.async_set("group.outside", "closed", {"entity_id": ["group.openers"]})
    hass.states.async_set("light.porch", "off")
    assert await async_setup_component(
        hass,
        "scene",
        {
            "scene": [
                {"name": "Open Everything", "entities": {"cover.all_covers": "open"}},
                {"name": "Open Blinds", "entities": {"cover.all_blinds": "open"}},
            ]
        },
    )
    await hass.async_block_till_done()
    return hass


def _open(entity_id: str) -> dict[str, Any]:
    return {"domain": "cover", "service": "open_cover", "entity_id": entity_id}


@pytest.mark.parametrize(
    ("entity_id", "held_before"),
    [
        # Device class garage in the state, id with no rule word.
        ("cover.msg100_abc", False),
        # Device class gate only in the registry.
        ("cover.yard_1", False),
        # A cover group.
        ("cover.all_covers", False),
        # An old-style group, and a group of groups: already held, since the
        # screen cannot tell what a `group.*` target reaches.
        ("group.openers", True),
        ("group.outside", True),
    ],
)
async def test_opening_a_garage_cover_however_named_is_held(
    home: HomeAssistant, entity_id: str, *, held_before: bool
) -> None:
    rules = expand_critical_rules(home, RULES)
    assert _is_critical_action(_open(entity_id), rules, "mcp__call_service", home)
    assert (
        _is_critical_action(_open(entity_id), RULES, "mcp__call_service", home)
        is held_before
    )


@pytest.mark.parametrize(
    "entity_id", ["cover.living_room_blinds", "cover.study_blinds", "cover.all_blinds"]
)
async def test_blinds_and_a_group_of_blinds_are_not_held(
    home: HomeAssistant, entity_id: str
) -> None:
    rules = expand_critical_rules(home, RULES)
    assert not _is_critical_action(_open(entity_id), rules, "mcp__call_service", home)


async def test_turning_on_a_garage_cover_group_by_name_is_held(
    home: HomeAssistant,
) -> None:
    """The agent's usual intent reaches the group through the same rules."""
    rules = expand_critical_rules(home, RULES)
    args = {"name": "All Covers"}
    assert _is_critical_action(args, rules, "intent__HassTurnOn", home)
    assert not _is_critical_action(args, RULES, "intent__HassTurnOn", home)


async def test_closing_a_garage_cover_group_is_not_held(home: HomeAssistant) -> None:
    rules = expand_critical_rules(home, RULES)
    args = {**_open("cover.all_covers"), "service": "close_cover"}
    assert not _is_critical_action(args, rules, "mcp__call_service", home)


async def test_a_scene_opening_a_group_with_a_garage_door_is_held(
    home: HomeAssistant,
) -> None:
    """The scene screen checks the group by the extended rules too."""
    rules = expand_critical_rules(home, RULES)
    assert runs_critical_action(home, "scene.open_everything", rules)
    assert not runs_critical_action(home, "scene.open_blinds", rules)


async def test_an_automation_opening_the_group_is_held(home: HomeAssistant) -> None:
    rules = expand_critical_rules(home, RULES)
    config = {
        "actions": [
            {"action": "cover.open_cover", "target": {"entity_id": "cover.all_covers"}}
        ]
    }
    assert find_critical_automation_calls(config, rules)
    assert not find_critical_automation_calls(config, RULES)


async def test_the_gate_holds_a_garage_cover_for_a_pin(home: HomeAssistant) -> None:
    """End to end: the tool-call gate extends the rules itself."""
    pending: dict[str, dict[str, Any]] = {}
    ctx = cast(
        "Any",
        SimpleNamespace(
            hass=home,
            config={"configurable": {"thread_id": "t1"}},
            critical_actions=RULES,
            pin_enabled=True,
            pin_hash="hash",
            pin_salt="salt",
            pending_actions=pending,
        ),
    )
    redirect, _ = _prepare_tool_args(
        "mcp__call_service", _open("cover.all_covers"), ctx, {"id": "call1"}
    )
    assert redirect is not None
    assert "requires_pin" in str(redirect.content)
    assert len(pending) == 1


async def test_a_user_rule_reaches_groups_holding_its_entity(
    home: HomeAssistant,
) -> None:
    """The workaround rule from the issue also covers the groups."""
    rules = expand_critical_rules(
        home, [{"domain": "cover", "service": "open_cover", "entity_match": "msg100"}]
    )
    assert _is_critical_action(
        _open("cover.all_covers"), rules, "mcp__call_service", home
    )


async def test_rules_without_entity_match_are_unchanged(home: HomeAssistant) -> None:
    rules = [{"domain": "lock", "service": "unlock"}]
    assert expand_critical_rules(home, rules) == rules


def test_without_hass_the_rules_are_copied_unchanged() -> None:
    expanded = expand_critical_rules(None, RULES)
    assert expanded == RULES
    assert expanded is not RULES
    assert all(a is not b for a, b in zip(expanded, RULES, strict=True))


@pytest.mark.parametrize("hass", [None, SimpleNamespace(states=None)])
def test_without_hass_a_warning_says_covers_match_by_id(
    hass: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """The fallback is logged, and only when a rule has an entity_match."""
    with caplog.at_level(logging.WARNING):
        expand_critical_rules(hass, [{"domain": "lock", "service": "unlock"}])
    assert not caplog.records
    with caplog.at_level(logging.WARNING):
        expand_critical_rules(hass, RULES)
    assert any("no Home Assistant instance" in r.getMessage() for r in caplog.records)


async def test_an_entity_already_named_by_the_rule_adds_nothing(
    hass: HomeAssistant,
) -> None:
    hass.states.async_set("cover.garage_door", "closed", {"device_class": "garage"})
    # With no alarm panel, the rule for panels without a code holds nothing.
    assert expand_critical_rules(hass, RULES) == [
        rule for rule in RULES if rule["domain"] != "alarm_control_panel"
    ]


def _reaches(hass: HomeAssistant, rules: Any = RULES) -> set[str]:
    """Return the entity ids the extended rules name beyond the given ones."""
    return {
        r[CRITICAL_RULE_EXACT_ENTITY]
        for r in expand_critical_rules(hass, rules)
        if CRITICAL_RULE_EXACT_ENTITY in r
    }


async def test_a_garage_cover_not_loaded_yet_is_held(hass: HomeAssistant) -> None:
    """At startup a registered cover has no state; an automation outlives that."""
    er.async_get(hass).async_get_or_create(
        "cover",
        "test",
        "opener",
        suggested_object_id="q1",
        original_device_class="garage",
    )
    assert "cover.q1" in _reaches(hass)


async def test_a_user_set_device_class_and_mixed_case_count(
    hass: HomeAssistant,
) -> None:
    entities = er.async_get(hass)
    entry = entities.async_get_or_create("cover", "test", "a", suggested_object_id="a1")
    entities.async_update_entity(entry.entity_id, device_class="gate")
    hass.states.async_set(entry.entity_id, "closed")
    hass.states.async_set("cover.b1", "closed", {"device_class": "Garage"})
    assert {"cover.a1", "cover.b1"} <= _reaches(hass)


async def test_a_garage_shown_as_a_blind_is_still_held(hass: HomeAssistant) -> None:
    """
    "Show as" changes the class HA reports, not what the integration says.

    A garage opener the user shows as a blind reports `blind`, which also
    turns off the name match; the integration's own class still says garage.
    """
    entities = er.async_get(hass)
    entry = entities.async_get_or_create(
        "cover",
        "test",
        "opener",
        suggested_object_id="msg200_abc",
        original_device_class="garage",
    )
    entities.async_update_entity(entry.entity_id, device_class="blind")
    hass.states.async_set(
        entry.entity_id,
        "closed",
        {"device_class": "blind", "friendly_name": "Garage Door"},
    )
    hass.states.async_set(
        "cover.downstairs", "closed", {"entity_id": [entry.entity_id]}
    )
    assert {entry.entity_id, "cover.downstairs"} <= _reaches(hass)


async def test_a_garage_door_relay_shown_as_a_blind_is_held_by_name(
    hass: HomeAssistant,
) -> None:
    """A user's "Show as" does not turn off the name match."""
    entities = er.async_get(hass)
    entry = entities.async_get_or_create(
        "cover", "test", "relay", suggested_object_id="relay_1"
    )
    entities.async_update_entity(entry.entity_id, device_class="blind")
    hass.states.async_set(
        entry.entity_id,
        "closed",
        {"device_class": "blind", "friendly_name": "Garage Door"},
    )
    assert entry.entity_id in _reaches(hass)


async def test_an_unloaded_cover_with_a_non_window_class_is_held(
    hass: HomeAssistant,
) -> None:
    """
    An MQTT or ZHA group not set up yet shows no members.

    Its class (shutter) does not say it is harmless, so it is held.
    """
    entities = er.async_get(hass)
    entities.async_get_or_create(
        "cover",
        "mqtt",
        "grp",
        suggested_object_id="all_covers",
        original_device_class="shutter",
    )
    entities.async_get_or_create(
        "cover",
        "mqtt",
        "blind",
        suggested_object_id="den",
        original_device_class="blind",
    )
    reached = _reaches(hass)
    assert "cover.all_covers" in reached
    assert "cover.den" not in reached


async def test_an_entity_that_cannot_be_read_is_held_alone(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One bad entity is held in its domain; the others are still read."""
    hass.states.async_set("cover.odd", "closed")
    hass.states.async_set("cover.study_shade", "closed", {"device_class": "shade"})
    hass.states.async_set("light.porch", "off")

    class _Broken:
        def get_entity(self, entity_id: str) -> None:
            if entity_id == "cover.odd":
                raise RuntimeError

    monkeypatch.setitem(hass.data, "cover", _Broken())
    reached = _reaches(hass)
    assert "cover.odd" in reached
    assert "cover.study_shade" not in reached


async def test_a_yaml_cover_customized_as_a_blind_keeps_its_name_match(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    With no registry entry, the integration's class is read from the entity.

    `customize: device_class: blind` changes the state, not the entity, so a
    YAML garage relay named "Garage Door" is still held; a YAML cover whose
    integration says blind is not matched by name.
    """
    hass.states.async_set(
        "cover.relay_1",
        "closed",
        {"device_class": "blind", "friendly_name": "Garage Door"},
    )
    hass.states.async_set(
        "cover.patio",
        "closed",
        {"device_class": "blind", "friendly_name": "French Door Blinds"},
    )
    own = {"cover.relay_1": None, "cover.patio": "blind"}

    class _Component:
        def get_entity(self, entity_id: str) -> SimpleNamespace | None:
            if entity_id not in own:
                return None
            return SimpleNamespace(device_class=own[entity_id], platform=None)

    monkeypatch.setitem(hass.data, "cover", _Component())
    reached = _reaches(hass)
    assert "cover.relay_1" in reached
    assert "cover.patio" not in reached


async def test_an_unreadable_entity_is_logged(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    hass.states.async_set("cover.odd", "closed")

    class _Broken:
        def get_entity(self, entity_id: str) -> None:
            raise RuntimeError

    monkeypatch.setitem(hass.data, "cover", _Broken())
    with caplog.at_level(logging.ERROR):
        _reaches(hass)
    assert any(
        r.levelno == logging.ERROR and "cover.odd" in r.getMessage()
        for r in caplog.records
    )


async def test_device_class_must_equal_the_word(hass: HomeAssistant) -> None:
    """A custom rule is not stretched over every device class containing it."""
    hass.states.async_set("switch.plug", "off", {"device_class": "outlet"})
    rules = [{"domain": "switch", "service": "turn_on", "entity_match": "out"}]
    assert _reaches(hass, rules) == set()


@pytest.mark.parametrize(
    ("name", "held"),
    [
        ("Garage Door", True),
        ("Back gate", True),
        ("Indoor Blinds", False),
        ("Garagekeeper", False),
        ("Driveway Gates", True),
        ("Barn-Doors", True),
    ],
)
async def test_a_cover_named_with_the_word_is_held(
    hass: HomeAssistant, name: str, *, held: bool
) -> None:
    """A relay cover with no device class is found by its name, as HA finds it."""
    hass.states.async_set("cover.shelly1_abc", "closed", {"friendly_name": name})
    assert ("cover.shelly1_abc" in _reaches(hass)) is held


async def test_an_alias_counts_as_a_name(hass: HomeAssistant) -> None:
    entities = er.async_get(hass)
    entry = entities.async_get_or_create("cover", "test", "r", suggested_object_id="r1")
    entities.async_update_entity(entry.entity_id, aliases=["garage"])
    hass.states.async_set(entry.entity_id, "closed")
    assert "cover.r1" in _reaches(hass)


async def test_a_group_listing_group_entities_is_held(hass: HomeAssistant) -> None:
    """MQTT and ZHA groups list their members as `group_entities`."""
    hass.states.async_set("cover.garage_door", "closed")
    hass.states.async_set(
        "cover.mqtt_group", "unavailable", {"group_entities": ["cover.garage_door"]}
    )
    assert "cover.mqtt_group" in _reaches(hass)


async def test_an_unavailable_group_helper_is_read_from_its_config(
    hass: HomeAssistant,
) -> None:
    """An unavailable group writes no members; its config entry still lists them."""
    entities = er.async_get(hass)
    for options, object_id in (
        ({"entities": ["cover.garage_door"]}, "garage_group"),
        ({"entities": ["cover.study_blinds"]}, "blind_group"),
    ):
        entry = MockConfigEntry(domain="group", options=options)
        entry.add_to_hass(hass)
        reg = entities.async_get_or_create(
            "cover",
            "group",
            object_id,
            config_entry=entry,
            suggested_object_id=object_id,
        )
        hass.states.async_set(reg.entity_id, "unavailable")
    hass.states.async_set("cover.garage_door", "closed")
    hass.states.async_set("cover.study_blinds", "closed")
    reached = _reaches(hass)
    assert "cover.garage_group" in reached
    assert "cover.blind_group" not in reached


async def test_a_group_helper_with_unreadable_members_is_held(
    hass: HomeAssistant,
) -> None:
    """With no member list anywhere, the group could hold the garage door."""
    reg = er.async_get(hass).async_get_or_create(
        "cover", "group", "x", suggested_object_id="mystery"
    )
    hass.states.async_set(reg.entity_id, "unavailable")
    assert "cover.mystery" in _reaches(hass)


async def test_groups_in_a_loop_and_a_long_chain_are_followed(
    hass: HomeAssistant,
) -> None:
    hass.states.async_set("cover.msg100_abc", "closed", {"device_class": "garage"})
    hass.states.async_set(
        "group.a", "on", {"entity_id": ["group.b", "cover.msg100_abc"]}
    )
    hass.states.async_set("group.b", "on", {"entity_id": ["group.a"]})
    # Outermost first, the order a level-by-level scan handles worst.
    for i in range(300):
        hass.states.async_set(
            f"group.chain{i}", "on", {"entity_id": [f"group.chain{i + 1}"]}
        )
    hass.states.async_set("group.chain300", "on", {"entity_id": ["cover.msg100_abc"]})
    reached = _reaches(hass)
    assert {"group.a", "group.b", "group.chain0", "group.chain300"} <= reached


async def test_scenes_and_scripts_are_not_followed_as_groups(
    home: HomeAssistant,
) -> None:
    """A scene lists its entities too; it is screened by what it sets instead."""
    assert not {e for e in _reaches(home) if e.startswith(("scene.", "script."))}


async def test_a_rule_with_no_domain_reaches_every_domain(hass: HomeAssistant) -> None:
    hass.states.async_set("switch.relay", "off", {"friendly_name": "Garage"})
    rules = [{"service": "turn_on", "entity_match": "garage"}]
    assert "switch.relay" in _reaches(hass, rules)


async def test_add_automation_holds_an_automation_opening_the_group(
    home: HomeAssistant,
) -> None:
    """The add_automation gate extends the rules itself."""
    hashed, salt = hash_pin("1234")
    pending: dict[str, Any] = {}
    cfg = cast(
        "Any",
        {
            "hass": home,
            "options": {
                CONF_CRITICAL_ACTION_PIN_ENABLED: True,
                CONF_CRITICAL_ACTION_PIN_HASH: hashed,
                CONF_CRITICAL_ACTION_PIN_SALT: salt,
            },
            "pending_actions": pending,
            "thread_id": "t1",
        },
    )
    validated = {
        "actions": [
            {"action": "cover.open_cover", "target": {"entity_id": "cover.all_covers"}}
        ]
    }
    out = _maybe_require_pin_for_automation(
        cfg=cfg, validated_config=validated, ha_automation_config=dict(validated)
    )
    assert out is not None
    assert "requires_pin" in out
    assert len(pending) == 1


async def test_the_audit_flags_a_webhook_automation_opening_the_group(
    home: HomeAssistant,
) -> None:
    context = NetworkBuildContext(options={})
    automation = {
        "triggers": [{"trigger": "webhook", "webhook_id": "x", "local_only": False}],
        "actions": [
            {"action": "cover.open_cover", "target": {"entity_id": "cover.all_covers"}}
        ],
    }
    automations = [AutomationInput("automation.open_all", automation)]
    inputs = HaNativeInputs(
        now=dt_util.utcnow(),
        automations=automations,
        critical_actions=_collect_critical_actions(home, context, automations),
    )
    ha = ha_native_adapter(inputs, [], context).ha_security
    assert ha["webhook_automations_critical"] == ["automation.open_all"]


async def test_the_audit_extends_nothing_without_a_public_webhook(
    home: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Most homes have no public webhook automation: no entity is read."""
    calls: list[object] = []

    def _record(*args: Any) -> list[dict[str, str]]:
        calls.append(args)
        return []

    monkeypatch.setattr(network_module, "expand_critical_rules", _record)
    context = NetworkBuildContext(options={})

    def _webhook(*, local_only: bool) -> dict[str, Any]:
        trigger = {"trigger": "webhook", "webhook_id": "x", "local_only": local_only}
        return {"triggers": [trigger], "actions": []}

    local = [AutomationInput("automation.l", _webhook(local_only=True))]
    assert _collect_critical_actions(home, context, None) is None
    assert _collect_critical_actions(home, context, []) is None
    assert _collect_critical_actions(home, context, local) is None
    assert calls == []
    public = [AutomationInput("automation.p", _webhook(local_only=False))]
    assert _collect_critical_actions(home, context, public) == []
    assert len(calls) == 1


async def test_the_collector_extends_the_rules_for_a_public_webhook(
    home: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The audit's collector passes the automations it read to the extension."""
    automation = {
        "triggers": [{"trigger": "webhook", "webhook_id": "x", "local_only": False}],
        "actions": [
            {"action": "cover.open_cover", "target": {"entity_id": "cover.all_covers"}}
        ],
    }
    monkeypatch.setattr(
        network_module,
        "_collect_automations",
        lambda _hass: [AutomationInput("automation.open_all", automation)],
    )
    context = NetworkBuildContext(options={})
    inputs = await network_module.async_collect_ha_native_inputs(
        home,
        context,
        [],
        now=dt_util.utcnow(),
        entity_device={},
        device_domains={},
    )
    assert inputs.critical_actions is not None
    ha = ha_native_adapter(inputs, [], context).ha_security
    assert ha["webhook_automations_critical"] == ["automation.open_all"]


async def test_a_rule_word_written_like_an_id_matches_a_name(
    hass: HomeAssistant,
) -> None:
    """The issue's workaround spells the word as in an id."""
    hass.states.async_set(
        "cover.shelly1_abc", "closed", {"friendly_name": "Garage Door"}
    )
    rules = [
        {"domain": "cover", "service": "open_cover", "entity_match": "garage_door"}
    ]
    assert "cover.shelly1_abc" in _reaches(hass, rules)


async def test_a_cover_not_loaded_is_known_by_its_device_name(
    hass: HomeAssistant,
) -> None:
    """An entity named by its device has no name of its own in the registry."""
    config_entry = MockConfigEntry(domain="test")
    config_entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=config_entry.entry_id,
        identifiers={("test", "relay")},
        name="Garage Door",
    )
    er.async_get(hass).async_get_or_create(
        "cover",
        "test",
        "relay",
        suggested_object_id="shelly_relay",
        device_id=device.id,
        original_device_class="shutter",
    )
    assert "cover.shelly_relay" in _reaches(hass)


@pytest.mark.parametrize(("device_class", "held"), [(None, True), ("shade", False)])
async def test_a_cover_not_loaded_with_no_device_class_is_held(
    hass: HomeAssistant, device_class: str | None, *, held: bool
) -> None:
    """Unloaded, it could be an MQTT or ZHA group whose members are unseen."""
    er.async_get(hass).async_get_or_create(
        "cover",
        "mqtt",
        "grp",
        suggested_object_id="all_covers",
        original_device_class=device_class,
    )
    assert ("cover.all_covers" in _reaches(hass)) is held


async def test_a_member_not_known_yet_is_matched_by_its_id(
    hass: HomeAssistant,
) -> None:
    """The garage door's integration is still loading; the group lists it."""
    hass.states.async_set(
        "cover.all_covers", "closed", {"entity_id": ["cover.garage_door"]}
    )
    assert "cover.all_covers" in _reaches(hass)


async def test_a_group_holds_what_a_direct_call_holds(hass: HomeAssistant) -> None:
    """
    A member's id is read as the rule reads a direct call's: anywhere in it.

    `cover.backdoor` is held when opened directly, so a group holding it is
    held too. So is a group of `cover.outdoor_awning`, which a direct call
    already holds for the `door` in it.
    """
    hass.states.async_set("cover.backdoor", "closed")
    hass.states.async_set("cover.outdoor_awning", "closed", {"device_class": "awning"})
    hass.states.async_set("cover.study_blinds", "closed", {"device_class": "blind"})
    hass.states.async_set(
        "cover.all_covers", "closed", {"entity_id": ["cover.backdoor"]}
    )
    hass.states.async_set(
        "cover.all_shades", "closed", {"entity_id": ["cover.outdoor_awning"]}
    )
    hass.states.async_set(
        "cover.all_blinds", "closed", {"entity_id": ["cover.study_blinds"]}
    )
    reached = _reaches(hass)
    assert {"cover.all_covers", "cover.all_shades"} <= reached
    assert "cover.all_blinds" not in reached


async def test_an_unavailable_yaml_cover_group_is_held(hass: HomeAssistant) -> None:
    """A YAML group has no registry entry; its platform says it is a group."""
    hass.states.async_set("cover.garage_door", "closed")
    assert await async_setup_component(
        hass,
        "cover",
        {"cover": [{"platform": "group", "name": "Yard", "entities": ["cover.x"]}]},
    )
    await hass.async_block_till_done()
    assert er.async_get(hass).async_get("cover.yard") is None
    hass.states.async_set("cover.yard", "unavailable")
    assert "cover.yard" in _reaches(hass)


async def test_an_unreadable_group_is_held_only_for_its_domain(
    hass: HomeAssistant,
) -> None:
    for domain in ("cover", "light"):
        reg = er.async_get(hass).async_get_or_create(
            domain, "group", domain, suggested_object_id="mystery"
        )
        hass.states.async_set(reg.entity_id, "unavailable")
    reached = _reaches(hass)
    assert "cover.mystery" in reached
    assert "light.mystery" not in reached


async def test_the_audit_falls_back_to_the_rules_when_extending_fails(
    home: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(*_args: Any) -> list[dict[str, str]]:
        raise RuntimeError

    monkeypatch.setattr(network_module, "expand_critical_rules", _fail)
    context = NetworkBuildContext(options={})
    automation = {
        "triggers": [{"trigger": "webhook", "webhook_id": "x", "local_only": False}],
        "actions": [
            {"action": "cover.open_cover", "target": {"entity_id": "cover.garage_x"}}
        ],
    }
    automations = [AutomationInput("automation.open", automation)]
    assert _collect_critical_actions(home, context, automations) is None
    inputs = HaNativeInputs(now=dt_util.utcnow(), automations=automations)
    ha = ha_native_adapter(inputs, [], context).ha_security
    assert ha["webhook_automations_critical"] == ["automation.open"]


async def test_a_disabled_cover_is_not_held_and_holds_no_neighbor(
    hass: HomeAssistant,
) -> None:
    """A disabled leftover cannot run; its id must not hold a similar one."""
    er.async_get(hass).async_get_or_create(
        "cover",
        "test",
        "old",
        suggested_object_id="living_room",
        disabled_by=er.RegistryEntryDisabler.USER,
    )
    hass.states.async_set(
        "cover.living_room_blinds", "closed", {"device_class": "shade"}
    )
    hass.states.async_set(
        "cover.all_blinds",
        "closed",
        {"entity_id": ["cover.living_room", "cover.living_room_blinds"]},
    )
    rules = expand_critical_rules(hass, RULES)
    for entity_id in ("cover.living_room_blinds", "cover.all_blinds"):
        assert not _is_critical_action(
            _open(entity_id), rules, "mcp__call_service", hass
        )


async def test_a_restored_placeholder_with_no_device_class_is_held(
    hass: HomeAssistant,
) -> None:
    """At startup HA writes `restored` states for entities not set up yet."""
    hass.states.async_set("cover.mqtt_grp", "unavailable", {"restored": True})
    # HA restores placeholders from the registry, so a restored entity has an
    # entry, which holds its integration's class.
    er.async_get(hass).async_get_or_create(
        "cover",
        "test",
        "study",
        suggested_object_id="study",
        original_device_class="blind",
    )
    hass.states.async_set(
        "cover.study", "unavailable", {"restored": True, "device_class": "blind"}
    )
    reached = _reaches(hass)
    assert "cover.mqtt_grp" in reached
    assert "cover.study" not in reached


async def test_a_member_ha_does_not_know_holds_its_group(hass: HomeAssistant) -> None:
    """The member's integration is not set up; its id says nothing."""
    hass.states.async_set(
        "cover.all_covers", "closed", {"entity_id": ["cover.msg100_abc"]}
    )
    assert "cover.all_covers" in _reaches(hass)


@pytest.mark.parametrize(
    ("name", "device_class", "held"),
    [
        ("Gate1", None, True),
        ("Garage2", None, True),
        ("Gatekeeper", None, False),
        ("French Door Blinds", "blind", False),
        ("Patio Door Shade", "shade", False),
        ("Garage Door", "shutter", True),
    ],
)
async def test_names_digits_and_window_coverings(
    hass: HomeAssistant, name: str, device_class: str | None, *, held: bool
) -> None:
    attributes = {"friendly_name": name}
    if device_class:
        attributes["device_class"] = device_class
    # The integration's class is in the registry (or the entity object).
    er.async_get(hass).async_get_or_create(
        "cover",
        "test",
        "relay",
        suggested_object_id="relay_7",
        original_device_class=device_class,
    )
    hass.states.async_set("cover.relay_7", "closed", attributes)
    assert ("cover.relay_7" in _reaches(hass)) is held


@pytest.mark.parametrize("source", ["name_by_user", "entity_name"])
async def test_a_user_given_name_counts(hass: HomeAssistant, source: str) -> None:
    config_entry = MockConfigEntry(domain="test")
    config_entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=config_entry.entry_id,
        identifiers={("test", "relay")},
        name="Relay Board",
    )
    entities = er.async_get(hass)
    entry = entities.async_get_or_create(
        "cover", "test", "relay", suggested_object_id="relay_1", device_id=device.id
    )
    if source == "name_by_user":
        dr.async_get(hass).async_update_device(device.id, name_by_user="Garage Door")
    else:
        entities.async_update_entity(entry.entity_id, name="Garage Door")
    hass.states.async_set(entry.entity_id, "closed", {"device_class": "damper"})
    assert "cover.relay_1" in _reaches(hass)


async def test_a_rule_made_for_one_entity_matches_only_that_entity(
    hass: HomeAssistant,
) -> None:
    """`cover.a` is held; `cover.awning`, whose id starts the same, is not."""
    hass.states.async_set("cover.a", "closed", {"device_class": "garage"})
    hass.states.async_set("cover.awning", "closed", {"device_class": "awning"})
    rules = expand_critical_rules(hass, RULES)
    assert _is_critical_action(_open("cover.a"), rules, "mcp__call_service", hass)
    assert not _is_critical_action(
        _open("cover.awning"), rules, "mcp__call_service", hass
    )
    joined = _open("cover.awning, cover.a")
    assert _is_critical_action(joined, rules, "mcp__call_service", hass)


def test_a_stored_rule_cannot_carry_the_exact_entity_marker() -> None:
    """A user rule is never narrowed to one entity by the internal key."""
    stored = [
        {"domain": "lock", "service": "unlock", CRITICAL_RULE_EXACT_ENTITY: "lock.x"}
    ]
    rules = resolve_critical_action_policy(
        {CONF_CRITICAL_ACTIONS: stored}
    ).critical_actions
    assert rules == [{"domain": "lock", "service": "unlock"}]
    assert matches_critical_rule(
        domain="lock",
        service="unlock",
        entity_ids=["lock.front"],
        critical_actions=rules,
    )


async def test_a_script_opening_the_garage_group_is_held(home: HomeAssistant) -> None:
    """The script screen reads the exact rules the same way scenes do."""
    assert await async_setup_component(
        home,
        "script",
        {
            "script": {
                "open_all": {
                    "sequence": [
                        {
                            "action": "cover.open_cover",
                            "target": {"entity_id": "cover.all_covers"},
                        }
                    ]
                }
            }
        },
    )
    await home.async_block_till_done()
    assert runs_critical_action(
        home, "script.open_all", expand_critical_rules(home, RULES)
    )
    assert not runs_critical_action(home, "script.open_all", RULES)


async def test_add_automation_fails_closed_when_extending_fails(
    home: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error in the extension stops the write; nothing is saved unchecked."""

    def _fail(*_args: Any) -> list[dict[str, str]]:
        raise RuntimeError

    monkeypatch.setattr(tools_module, "expand_critical_rules", _fail)
    hashed, salt = hash_pin("1234")
    cfg = cast(
        "Any",
        {
            "hass": home,
            "options": {
                CONF_CRITICAL_ACTION_PIN_ENABLED: True,
                CONF_CRITICAL_ACTION_PIN_HASH: hashed,
                CONF_CRITICAL_ACTION_PIN_SALT: salt,
            },
            "pending_actions": {},
            "thread_id": "t1",
        },
    )
    validated = {
        "actions": [
            {"action": "cover.open_cover", "target": {"entity_id": "cover.all_covers"}}
        ]
    }
    with pytest.raises(RuntimeError):
        _maybe_require_pin_for_automation(
            cfg=cfg, validated_config=validated, ha_automation_config=dict(validated)
        )


async def test_the_gate_fails_closed_when_extending_fails(
    home: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error in the extension stops the call; it never runs unchecked."""

    def _fail(*_args: Any) -> list[dict[str, str]]:
        raise RuntimeError

    monkeypatch.setattr(graph_module, "expand_critical_rules", _fail)
    ctx = cast(
        "Any",
        SimpleNamespace(
            hass=home,
            config={"configurable": {"thread_id": "t1"}},
            critical_actions=RULES,
            pin_enabled=True,
            pin_hash="hash",
            pin_salt="salt",
            pending_actions={},
        ),
    )
    with pytest.raises(RuntimeError):
        _prepare_tool_args(
            "mcp__call_service", _open("cover.all_covers"), ctx, {"id": "c"}
        )
