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

from custom_components.home_generative_agent.const import CONF_SENTINEL_AWAY_PLUGS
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


def _zone(slug: str, at: tuple[float, float], radius: float) -> State:
    return State(
        f"zone.{slug}", "0", {"latitude": at[0], "longitude": at[1], "radius": radius}
    )


_ZONES = [
    _zone("home", _HOME, 100),
    _zone("garden", _GARDEN, 10),
    _zone("work", _WORK, 200),
]


def _person(state: str, **attributes: Any) -> State:
    return State("person.ann", state, {"device_trackers": ["x"], **attributes})


def _fix(at: tuple[float, float], **attributes: Any) -> dict[str, Any]:
    return {"latitude": at[0], "longitude": at[1], "gps_accuracy": 5, **attributes}


_IN_THE_GARDEN = [
    # Home Assistant 2026.12: every zone the fix is in, smallest first.
    _person("Garden", **_fix(_GARDEN, in_zones=["zone.garden", "zone.home"])),
    # An older Home Assistant: the coordinates alone.
    _person("Garden", **_fix(_GARDEN)),
    # No coordinates, and a list that names only the inner zone.
    _person("Garden", in_zones=["zone.garden"]),
]
_AWAY = [
    _person("not_home"),
    _person("not_home", **_fix((52.2, 4.0), in_zones=[])),
    _person("Work", **_fix(_WORK, in_zones=["zone.work"])),
    # A zone name with nothing to place it: as before, not home.
    _person("Garden"),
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
