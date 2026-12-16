# ruff: noqa: S101
"""
An approved Sentinel rule that cannot fire is named in Repairs (#960).

The log has named such a rule since 3.46.0. A rule that stays that way for an
hour now gets a Repairs issue listing it and the sensors it is missing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from homeassistant.helpers import issue_registry as ir

from custom_components.home_generative_agent.const import DOMAIN
from custom_components.home_generative_agent.core import rule_sensor_guard
from custom_components.home_generative_agent.core.rule_sensor_guard import (
    ISSUE_RULE_CANNOT_FIRE,
    RULE_UNRESOLVED_BEFORE_ISSUE_S,
    async_clear_rule_cannot_fire_issue,
    async_sync_rule_cannot_fire_issue,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

_ENTRY = "entry1"
_DEAD = {"unavailable_sensors_garage": ("sensor.garage_temp",)}


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def hour_later(self) -> None:
        self.now += RULE_UNRESOLVED_BEFORE_ISSUE_S


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(rule_sensor_guard, "_now", clock)
    monkeypatch.setattr(rule_sensor_guard, "_UNRESOLVED_SINCE", {})
    monkeypatch.setattr(rule_sensor_guard, "_RAISED", set())
    return clock


def _rules_shown(issue: ir.IssueEntry) -> str:
    placeholders = issue.translation_placeholders
    assert placeholders is not None
    return placeholders["rules"]


def _issues(hass: HomeAssistant, entry_id: str = _ENTRY) -> list[ir.IssueEntry]:
    prefix = f"{ISSUE_RULE_CANNOT_FIRE}_{entry_id}_"
    return [
        issue
        for (domain, issue_id), issue in ir.async_get(hass).issues.items()
        if domain == DOMAIN and issue_id.startswith(prefix)
    ]


def _raise(
    hass: HomeAssistant, clock: _Clock, rules: dict[str, tuple[str, ...]]
) -> None:
    async_sync_rule_cannot_fire_issue(hass, _ENTRY, rules)
    clock.hour_later()
    async_sync_rule_cannot_fire_issue(hass, _ENTRY, rules)


async def test_no_issue_before_the_hour(hass: HomeAssistant, clock: _Clock) -> None:
    async_sync_rule_cannot_fire_issue(hass, _ENTRY, _DEAD)
    clock.now += RULE_UNRESOLVED_BEFORE_ISSUE_S - 1
    async_sync_rule_cannot_fire_issue(hass, _ENTRY, _DEAD)
    assert _issues(hass) == []


async def test_issue_names_the_rule_and_its_sensors(
    hass: HomeAssistant, clock: _Clock
) -> None:
    _raise(hass, clock, _DEAD)
    (issue,) = _issues(hass)
    assert issue.translation_key == ISSUE_RULE_CANNOT_FIRE
    assert issue.severity is ir.IssueSeverity.WARNING
    assert issue.translation_placeholders == {
        "rules": "- `unavailable_sensors_garage`: `sensor.garage_temp`"
    }


async def test_a_rule_that_resolves_starts_its_hour_again(
    hass: HomeAssistant, clock: _Clock
) -> None:
    async_sync_rule_cannot_fire_issue(hass, _ENTRY, _DEAD)
    clock.now += RULE_UNRESOLVED_BEFORE_ISSUE_S - 1
    async_sync_rule_cannot_fire_issue(hass, _ENTRY, {})
    clock.now += 10
    async_sync_rule_cannot_fire_issue(hass, _ENTRY, _DEAD)
    assert _issues(hass) == []


async def test_issue_clears_when_the_rule_can_fire_again(
    hass: HomeAssistant, clock: _Clock
) -> None:
    _raise(hass, clock, _DEAD)
    async_sync_rule_cannot_fire_issue(hass, _ENTRY, {})
    assert _issues(hass) == []
    assert _ENTRY not in rule_sensor_guard._UNRESOLVED_SINCE


async def test_only_rules_past_the_hour_are_listed(
    hass: HomeAssistant, clock: _Clock
) -> None:
    _raise(hass, clock, _DEAD)
    both = {**_DEAD, "low_battery_hall": ("sensor.hall_battery",)}
    async_sync_rule_cannot_fire_issue(hass, _ENTRY, both)
    (issue,) = _issues(hass)
    assert "low_battery_hall" not in _rules_shown(issue)


async def test_ignore_survives_the_same_rules_and_another_missing_sensor(
    hass: HomeAssistant, clock: _Clock
) -> None:
    _raise(hass, clock, _DEAD)
    (issue,) = _issues(hass)
    ir.async_ignore_issue(hass, DOMAIN, issue.issue_id, ignore=True)
    async_sync_rule_cannot_fire_issue(
        hass, _ENTRY, {"unavailable_sensors_garage": ("sensor.a", "sensor.b")}
    )
    (issue,) = _issues(hass)
    assert issue.dismissed_version is not None
    assert "`sensor.a`, `sensor.b`" in _rules_shown(issue)


async def test_another_dead_rule_is_shown_despite_an_ignore(
    hass: HomeAssistant, clock: _Clock
) -> None:
    _raise(hass, clock, _DEAD)
    (first,) = _issues(hass)
    ir.async_ignore_issue(hass, DOMAIN, first.issue_id, ignore=True)
    both = {**_DEAD, "low_battery_hall": ("sensor.hall_battery",)}
    _raise(hass, clock, both)
    (issue,) = _issues(hass)
    assert issue.issue_id != first.issue_id
    assert issue.dismissed_version is None


async def test_reload_keeps_the_hour_and_clear_forgets_it(
    hass: HomeAssistant, clock: _Clock
) -> None:
    """The count is not the engine's: a new engine after a reload continues it."""
    _raise(hass, clock, _DEAD)
    async_sync_rule_cannot_fire_issue(hass, _ENTRY, _DEAD)
    assert len(_issues(hass)) == 1
    async_clear_rule_cannot_fire_issue(hass, _ENTRY)
    assert _issues(hass) == []
    async_sync_rule_cannot_fire_issue(hass, _ENTRY, _DEAD)
    assert _issues(hass) == []


async def test_entries_do_not_share_issues(hass: HomeAssistant, clock: _Clock) -> None:
    _raise(hass, clock, _DEAD)
    async_sync_rule_cannot_fire_issue(hass, "entry2", {})
    assert len(_issues(hass)) == 1
    async_clear_rule_cannot_fire_issue(hass, "entry2")
    assert len(_issues(hass)) == 1


async def test_long_lists_and_untidy_ids_are_cut(
    hass: HomeAssistant, clock: _Clock
) -> None:
    rules: dict[str, tuple[str, ...]] = {
        f"rule_{index:02d}": ("sensor.x",) for index in range(12)
    }
    rules["rule_00"] = tuple(f"sensor.s{index}" for index in range(7))
    rules["rule_01"] = ("sensor.`odd`\nname" + "x" * 200,)
    _raise(hass, clock, rules)
    (issue,) = _issues(hass)
    lines = _rules_shown(issue).split("\n")
    assert len(lines) == 11
    assert lines[0].endswith("`sensor.s4` (+2)")
    assert lines[1].startswith("- `rule_01`: `sensor.'odd' name")
    assert len(lines[1]) < 130
    assert lines[-1] == "- (+2)"


async def test_a_run_with_nothing_to_report_leaves_the_registry_alone(
    clock: _Clock,
) -> None:
    """Engine tests run with a stand-in for Home Assistant; so may a quiet run."""
    del clock
    not_hass: Any = object()
    async_sync_rule_cannot_fire_issue(not_hass, _ENTRY, {})
    async_sync_rule_cannot_fire_issue(not_hass, _ENTRY, _DEAD)
