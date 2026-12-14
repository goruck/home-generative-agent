# ruff: noqa: S101
"""
#1170: only a lock left unlocked for a real duration becomes "unlocked too long".

A bare "for", "since" or "long" made any lock proposal an `entity_state_duration`
rule with the 2 hour default: low-battery, away, jammed, offline proposals.
"""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.home_generative_agent.sentinel.discovery_semantic import (
    candidate_semantic_key,
)
from custom_components.home_generative_agent.sentinel.proposal_templates import (
    normalize_candidate,
)

LOCK = "lock.front_door_lock"


def _candidate(title: str, summary: str = "", *extra: str) -> dict[str, Any]:
    return {
        "candidate_id": "lock_candidate",
        "title": title,
        "summary": summary,
        "pattern": "",
        "suggested_type": "security",
        "confidence_hint": 0.8,
        "evidence_paths": [
            f"entities[entity_id={LOCK}].state",
            f"entities[entity_id={LOCK}].last_changed",
            *extra,
        ],
    }


@pytest.mark.parametrize(
    ("title", "hours"),
    [
        ("Front door lock unlocked for more than 2 hours", 2.0),
        ("Front door lock unlocked for 30 minutes", 0.5),
        ("Front door lock left unlocked for 1 day", 24.0),
        ("Front door lock unlocked for 3 h", 3.0),
        ("Front door lock left unlocked too long", 2.0),
        ("Front door lock unlocked for a long time", 2.0),
        ("Front door lock unlocked for several hours", 2.0),
        ("Front door lock unlocked for 1.5h", 1.5),
        ("Front door lock unlocked for 5-minute periods", 5 / 60),
        ("Front door lock unlocked for an hour", 1.0),
        ("Front door lock unlocked for half an hour", 0.5),
        ("Front door lock unlocked for 0 hours", 0.0),
        # Too long for a threshold (the evaluator's timedelta overflows).
        ("Front door lock unlocked for 1000000000 days", 2.0),
        # Not read as 5: the number is a whole token.
        ("Front door lock unlocked for .5 minutes, too long", 2.0),
        ("Front door lock unlocked for 1,5 minutes, too long", 2.0),
        ("Front door lock unlocked for -5 minutes, too long", 2.0),
        ("Front door lock unlocked for \u22125 minutes, too long", 2.0),
        ("Front door lock unlocked for 1 000 minutes, too long", 2.0),
        ("Front door lock unlocked for 1\u202f000 minutes, too long", 2.0),
        # A time in another sentence still counts when the lock's has none.
        ("Front door lock left unlocked. Alert after 4 hours", 4.0),
    ],
)
def test_an_unlock_held_for_a_duration_is_unlocked_too_long(
    title: str, hours: float
) -> None:
    rule = normalize_candidate(_candidate(title))
    assert rule is not None
    assert rule.template_id == "entity_state_duration"
    assert rule.params == {
        "entity_id": LOCK,
        "target_state": "unlocked",
        "threshold_hours": hours,
    }


@pytest.mark.parametrize(
    ("title", "summary"),
    [
        ("Front door lock unlocked while away", "Alert for safety when nobody is home"),
        ("Front door lock unlocked since this morning", ""),
        ("Lock jammed for 2 hours", "The front door lock is jammed."),
        ("Lock locked for 8 hours", "The front door lock stayed locked."),
        ("Front door lock offline for 2 hours", "The lock is not reporting."),
        # A time that is not how long it stays unlocked.
        ("Front door lock unlocked while away", "Battery replaced 2 days ago."),
        ("Front door lock unlocked 10 minutes after everyone leaves", ""),
        ("Front door lock unlocked while away", "Check lock.front_10h too."),
        ("Unlock the front door lock an hour after everyone leaves", ""),
        ("Front door lock takes longer than usual to unlock", ""),
    ],
)
def test_other_lock_proposals_are_not_unlocked_too_long(
    title: str, summary: str
) -> None:
    rule = normalize_candidate(_candidate(title, summary, "derived.anyone_home"))
    assert rule is None or rule.template_id != "entity_state_duration"


@pytest.mark.parametrize(
    ("title", "summary"),
    [
        ("Low battery alert for front door lock", "Battery is low."),
        ("Lock battery low for 3 days", "Front door lock battery below 20%."),
        (
            "Front door lock battery low",
            "Replace it before the lock stays unlocked for 2 hours.",
        ),
    ],
)
def test_a_low_battery_proposal_stays_a_battery_rule(title: str, summary: str) -> None:
    candidate = _candidate(
        title, summary, "entities[entity_id=sensor.front_door_lock_battery].state"
    )
    rule = normalize_candidate(candidate)
    assert rule is not None
    assert rule.template_id == "low_battery_sensors"
    # The duplicate key follows the rule it becomes (#1165), so an active
    # unlocked-too-long rule no longer hides it.
    key = candidate_semantic_key(candidate)
    assert key is not None
    assert "state_duration" not in key


def test_a_time_about_the_lock_wins() -> None:
    rule = normalize_candidate(
        _candidate(
            "Front door lock unlocked for 3 hours.",
            "Garage light on for 10 minutes.",
        )
    )
    assert rule is not None
    assert rule.params["threshold_hours"] == 3.0
