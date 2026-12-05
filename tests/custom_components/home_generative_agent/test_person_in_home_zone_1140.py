# ruff: noqa: S101
"""
A person in a zone inside the home zone is home (#1140).

Home Assistant names the smallest zone a person is in, so someone in a
"Garden" zone inside the home zone has the state "Garden". Sentinel read
only the literal ``home`` as home, so its away rules saw an empty house.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest
from homeassistant.core import State

from custom_components.home_generative_agent.const import (
    CONF_SENTINEL_AWAY_PLUGS,
    CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS,
)
from custom_components.home_generative_agent.sentinel.dynamic_rules import (
    evaluate_dynamic_rules,
)
from custom_components.home_generative_agent.sentinel.rules.network_common import (
    nobody_home_for_sure,
)
from custom_components.home_generative_agent.snapshot.derived import derive_context
from custom_components.home_generative_agent.snapshot.presence import (
    person_at_home,
    zone_states,
)

from .test_plug_on_while_away_789 import (
    _DRIER,
    _START,
    _engine,
    _rule,
    _snapshot,
    _state_event,
)

_HOME = (52.0, 4.0)
# About 30 m north of the home zone's centre, and about 55 km away.
_GARDEN = (52.00027, 4.0)
_WORK = (52.5, 4.0)
# About 1.1 km north of home.
_NEAR = (52.01, 4.0)


def _place(at: tuple[float, float], radius: float, name: str) -> dict[str, Any]:
    return {
        "latitude": at[0],
        "longitude": at[1],
        "radius": radius,
        "friendly_name": name,
    }


def _zone(slug: str, at: tuple[float, float], radius: float) -> State:
    return State(
        f"zone.{slug}",
        "0",
        {
            "latitude": at[0],
            "longitude": at[1],
            "radius": radius,
            "friendly_name": slug.replace("_", " ").title(),
        },
    )


_ZONES = [
    _zone("home", _HOME, 100),
    _zone("garden", _GARDEN, 10),
    _zone("work", _WORK, 200),
    # Centred on the house and far larger than the home zone.
    _zone("near_home", _HOME, 2000),
    # A place the user named "Home", shown as the state "Home", and a second
    # "Garage" far from the one at the house.
    State("zone.parents", "0", _place(_WORK, 100, "Home")),
    State("zone.garage", "0", _place(_GARDEN, 10, "Garage")),
    State("zone.work_garage", "0", _place(_WORK, 10, "Garage")),
    # Reaches into the home zone, centred outside it.
    State("zone.street", "0", _place((52.0015, 4.0), 120, "Street")),
]


def _person(state: str, **attributes: Any) -> State:
    return State("person.ann", state, {"device_trackers": ["x"], **attributes})


def _fix(
    at: tuple[float, float], gps_accuracy: int = 5, **attributes: Any
) -> dict[str, Any]:
    return {
        "latitude": at[0],
        "longitude": at[1],
        "gps_accuracy": gps_accuracy,
        **attributes,
    }


_IN_THE_GARDEN = [
    # Home Assistant 2026.12: every zone the fix is in, smallest first.
    _person("Garden", **_fix(_GARDEN, in_zones=["zone.garden", "zone.home"])),
    # An older Home Assistant: the coordinates alone.
    _person("Garden", **_fix(_GARDEN)),
    # No coordinates, and a list that names only the inner zone.
    _person("Garden", in_zones=["zone.garden"]),
    # Home Assistant's placement stands against coordinates that disagree.
    _person("Garden", **_fix(_WORK, in_zones=["zone.garden", "zone.home"])),
    # A coarse fix Home Assistant itself placed in the home zone.
    _person("Work", **_fix(_WORK, in_zones=["zone.work", "zone.home"])),
    # A legacy tracker lists no zones: the zone the state names decides.
    _person("Garden", **_fix(_GARDEN, in_zones=[])),
    _person("Garden", in_zones=[]),
    _person("Garden"),
    # A location name that is no zone: the fix itself, inside the home zone.
    _person("Driveway", **_fix(_GARDEN, in_zones=[])),
    # Two zones share the name: the fix says it is the one at the house.
    _person("Garage", **_fix(_GARDEN, in_zones=[])),
    # A legacy tracker names a zone centred outside home; the fix is inside.
    _person("Street", **_fix((52.0007, 4.0), in_zones=[])),
]
_AWAY = [
    _person("not_home"),
    _person("not_home", **_fix((52.2, 4.0), in_zones=[])),
    _person("Work", **_fix(_WORK, in_zones=["zone.work"])),
    # A larger zone centred on the house: they have left.
    _person("Near Home", **_fix(_NEAR, in_zones=["zone.near_home"])),
    _person("Near Home", **_fix(_NEAR, in_zones=[])),
    # A location name that is no zone, and a coarse fix that only overlaps.
    _person("Driveway", **_fix(_NEAR, gps_accuracy=1500, in_zones=[])),
    _person("Driveway", in_zones=[]),
    # A zone named "Home" elsewhere is not Home Assistant's `home`.
    _person("Home", **_fix(_WORK, in_zones=["zone.parents"])),
    _person("Home", in_zones=[]),
    # Two zones share the name: the one at work, or nothing to tell them apart.
    _person("Garage", **_fix(_WORK, in_zones=[])),
    _person("Garage", in_zones=[]),
    # not_home is away even when the fix is inside the home zone.
    _person("not_home", **_fix(_GARDEN, in_zones=[])),
    # A coarse fix that overlaps the home zone, which Home Assistant placed
    # in no zone (improved presence detection): its answer stands.
    _person("not_home", **_fix(_NEAR, gps_accuracy=1500, in_zones=[])),
    # Listed zones elsewhere, whatever the coordinates say.
    _person("Work", **_fix(_GARDEN, in_zones=["zone.work"])),
    # An older Home Assistant: an explicit not_home is never overruled.
    _person("not_home", **_fix(_NEAR, gps_accuracy=1500)),
    # A listed zone that no longer exists settles nothing: not home.
    _person("Shed", in_zones=["zone.shed"]),
    _person("unknown"),
    _person("unavailable"),
]


@pytest.mark.parametrize("person", _IN_THE_GARDEN)
def test_a_person_in_a_zone_inside_home_is_home(person: State) -> None:
    assert person_at_home(person, zone_states(_ZONES)) is True


@pytest.mark.parametrize("person", _AWAY)
def test_a_person_elsewhere_is_not_home(person: State) -> None:
    assert person_at_home(person, zone_states(_ZONES)) is False


def test_home_is_home_with_no_zones_at_all() -> None:
    assert person_at_home(_person("home"), {}) is True


def _derive(*states: State) -> dict[str, Any]:
    return dict(
        derive_context(
            now=datetime(2025, 1, 1, 12, tzinfo=UTC),
            timezone="UTC",
            sun_state=None,
            all_states=[*states, *_ZONES],
            area_lookup={},
        )
    )


def test_the_snapshot_counts_a_person_in_the_garden_as_home() -> None:
    derived = _derive(
        _IN_THE_GARDEN[0], State("person.bob", "Work", _fix(_WORK, in_zones=[]))
    )
    assert derived["anyone_home"] is True
    assert derived["people_home"] == ["person.ann"]
    assert derived["people_away"] == ["person.bob"]


def test_the_snapshot_still_counts_a_person_at_work_as_away() -> None:
    derived = _derive(_AWAY[2])
    assert derived["anyone_home"] is False
    assert derived["people_away"] == ["person.ann"]


def _garden_snapshot(minutes: int) -> Any:
    """Ann is in the garden: her state names the zone, the snapshot says home."""
    snapshot = _snapshot(minutes, people={"person.ann": "Garden"})
    snapshot["derived"]["people_home"] = ["person.ann"]
    snapshot["derived"]["people_away"] = []
    snapshot["derived"]["anyone_home"] = True
    return snapshot


def test_the_plug_rule_reports_nothing_while_someone_is_in_the_garden() -> None:
    rule = _rule(delay_min=0)
    assert rule.evaluate(_garden_snapshot(30)) == []
    assert rule.due_at() is None


def test_stepping_into_the_garden_ends_a_plug_trip() -> None:
    rule = _rule(delay_min=10)
    assert rule.evaluate(_snapshot(5)) == []
    assert rule.due_at() is not None
    assert rule.evaluate(_garden_snapshot(20)) == []
    assert rule.due_at() is None


def test_nobody_home_for_sure_is_false_with_someone_in_the_garden() -> None:
    assert nobody_home_for_sure(_garden_snapshot(0)) is False
    assert nobody_home_for_sure(_snapshot(0, people={"person.ann": "Garden"})) is True


def _hass(*people: State) -> Any:
    hass = MagicMock()
    by_domain = {"person": list(people), "zone": _ZONES}
    hass.states.async_all.side_effect = lambda domain: by_domain.get(domain, [])
    return hass


def test_a_plug_turning_on_with_someone_in_the_garden_does_not_wake_sentinel() -> None:
    engine = _engine(_hass(_IN_THE_GARDEN[0]), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    engine._on_state_changed(_state_event(_DRIER, "on"))
    assert engine._trigger_scheduler._queue == []


def test_a_plug_turning_on_with_everyone_at_work_still_wakes_sentinel() -> None:
    engine = _engine(_hass(_AWAY[2]), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    engine._on_state_changed(_state_event(_DRIER, "on"))
    assert [r.anomaly_type for r in engine._trigger_scheduler._queue] == [
        "plug_on_while_away"
    ]


def _person_event(person: State, changed: datetime) -> Any:
    event = _state_event("person.ann", person.state, old="not_home", changed=changed)
    event.data["new_state"].attributes = dict(person.attributes)
    return event


def test_a_person_arriving_in_the_garden_ends_the_trip_at_once() -> None:
    """Told by the state event, before any run sees it."""
    engine = _engine(_hass(), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    engine._plug_rule.evaluate(_snapshot(0))
    assert engine._plug_rule.due_at() is not None

    engine._on_state_changed(_person_event(_IN_THE_GARDEN[0], _START))
    assert engine._plug_rule.due_at() is None


def test_a_person_arriving_at_work_does_not_end_the_trip() -> None:
    engine = _engine(_hass(), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    engine._plug_rule.evaluate(_snapshot(0))

    engine._on_state_changed(_person_event(_AWAY[2], _START + timedelta(minutes=1)))
    assert engine._plug_rule.due_at() is not None


def test_a_return_with_no_change_of_state_still_ends_the_trip() -> None:
    """The event's own time counts, not when the state last changed."""
    engine = _engine(_hass(), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    engine._plug_rule.evaluate(_snapshot(60, left=30))
    assert engine._plug_rule.due_at() is not None

    # In "Work" since the start; only now does the fix list the home zone.
    event = _person_event(_IN_THE_GARDEN[4], _START)
    event.data["old_state"].state = "Work"
    event.data["new_state"].last_updated = _START + timedelta(minutes=61)
    engine._on_state_changed(event)
    assert engine._plug_rule.due_at() is None


def test_a_trip_is_never_dated_before_the_last_run_that_saw_someone_home() -> None:
    """Leaving with no change of state: the old change time is not the start."""
    rule = _rule(delay_min=10)
    assert rule.evaluate(_garden_snapshot(60)) == []
    # Still "Garden", last changed at the start, but no longer home.
    away = _snapshot(61, people={"person.ann": "Garden"})
    assert rule.evaluate(away) == []
    # Counted from this run: they left some time before it, nobody knows when.
    assert rule.due_at() == _START + timedelta(minutes=71)


def test_an_excluded_person_leaving_with_no_change_of_state_wakes_the_plug_rule() -> (
    None
):
    engine = _engine(
        _hass(),
        {
            CONF_SENTINEL_AWAY_PLUGS: [_DRIER],
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {
                "open_entry_while_away": ["person.ann"]
            },
        },
    )
    queue = engine._trigger_scheduler._queue
    home, away = _IN_THE_GARDEN[4], _AWAY[2]

    # A GPS update of someone who stays put wakes nothing (#481).
    event = _person_event(away, _START)
    event.data["old_state"] = away
    engine._on_state_changed(event)
    assert queue == []

    event = _person_event(away, _START)
    event.data["old_state"] = home
    engine._on_state_changed(event)
    assert [record.anomaly_type for record in queue] == ["plug_on_while_away"]


def _motion_rule_snapshot(person_state: str, people_home: list[str]) -> Any:
    snapshot = _snapshot(0, people={"person.ann": person_state}, plugs={})
    for entity_id, state in (
        ("alarm_control_panel.home", "disarmed"),
        ("binary_sensor.hall_motion", "on"),
    ):
        snapshot["entities"].append(
            {**snapshot["entities"][0], "entity_id": entity_id, "state": state}
        )
        snapshot["entities"][-1]["domain"] = entity_id.split(".", 1)[0]
    snapshot["derived"]["people_home"] = people_home
    return snapshot


_MOTION_RULE = {
    "rule_id": "motion_disarmed_home",
    "template_id": "motion_while_alarm_disarmed_and_home_present",
    "params": {
        "alarm_entity_id": "alarm_control_panel.home",
        "motion_entity_ids": ["binary_sensor.hall_motion"],
        "home_entity_ids": ["person.ann"],
    },
    "severity": "low",
    "confidence": 0.75,
    "is_sensitive": False,
    "suggested_actions": [],
}


def test_an_approved_home_rule_counts_a_person_in_the_garden() -> None:
    in_garden = _motion_rule_snapshot("Garden", ["person.ann"])
    assert len(evaluate_dynamic_rules(in_garden, [_MOTION_RULE])) == 1
    at_work = _motion_rule_snapshot("Work", [])
    assert evaluate_dynamic_rules(at_work, [_MOTION_RULE]) == []


def test_someone_already_away_changing_zone_does_not_date_the_trip() -> None:
    """Ann leaves with no change of state after Bob, long gone, moved zones."""
    rule = _rule(delay_min=10)
    both = {"person.ann": "Garden", "person.bob": "Work"}
    home = _snapshot(0, people=both, left=-60)
    home["derived"]["people_home"] = ["person.ann"]
    assert rule.evaluate(home) == []

    # Bob changed zones at minute 1; Ann is still "Garden", no longer home.
    away = _snapshot(15, people=both, left=-60)
    away["entities"][1]["last_changed"] = (_START + timedelta(minutes=1)).isoformat()
    assert rule.evaluate(away) == []
    assert rule.due_at() == _START + timedelta(minutes=25)
