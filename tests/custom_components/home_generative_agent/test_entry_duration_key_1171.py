# ruff: noqa: S101
"""
#1171: an approved "door open too long" rule covers its own proposal.

A proposal such as "Back door open for 2 hours" becomes entity_state_duration
on the contact sensor, but was keyed as an entry-door "open" proposal, so the
active rule never covered it. It now keys as the rule it becomes, as a lock's
does (#1165).
"""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.home_generative_agent.sentinel.discovery_semantic import (
    candidate_semantic_key,
    rule_key_covers_candidate_key,
    rule_semantic_key,
)
from custom_components.home_generative_agent.sentinel.proposal_templates import (
    normalize_candidate,
)


def _candidate(title: str, *paths: str, summary: str = "") -> dict[str, Any]:
    return {
        "candidate_id": "entry_candidate",
        "title": title,
        "summary": summary,
        "pattern": "",
        "suggested_type": "security",
        "confidence_hint": 0.8,
        "evidence_paths": list(paths),
    }


def _rule_key(candidate: dict[str, Any]) -> str | None:
    rule = normalize_candidate(candidate)
    assert rule is not None
    return rule_semantic_key({"template_id": rule.template_id, "params": rule.params})


@pytest.mark.parametrize(
    ("title", "entity_id"),
    [
        ("Back door open for 2 hours", "binary_sensor.back_door"),
        ("Bedroom window open for too long", "binary_sensor.bedroom_window"),
        ("Garage door left open for 3 hours", "cover.garage_door"),
    ],
)
def test_an_open_too_long_proposal_keys_as_its_rule(title: str, entity_id: str) -> None:
    candidate = _candidate(title, f"entities[entity_id={entity_id}].state")
    key = candidate_semantic_key(candidate)
    rule_key = _rule_key(candidate)
    assert rule_key is not None
    assert key is not None
    assert "predicate=state_duration" in rule_key
    assert f"entities={entity_id}" in rule_key
    assert key == rule_key
    assert rule_key_covers_candidate_key(rule_key, key)


def test_an_open_proposal_without_a_duration_keeps_its_entry_key() -> None:
    candidate = _candidate(
        "Back door open while away",
        "entities[entity_id=binary_sensor.back_door].state",
        "derived.anyone_home",
    )
    key = candidate_semantic_key(candidate)
    assert key is not None
    assert "subject=entry_door" in key


def test_a_door_rule_does_not_cover_a_lock_duration_proposal() -> None:
    door = _candidate(
        "Back door open for 2 hours",
        "entities[entity_id=binary_sensor.back_door].state",
    )
    lock = _candidate(
        "Back door lock unlocked for 2 hours",
        "entities[entity_id=lock.back_door].state",
    )
    door_rule = _rule_key(door)
    lock_key = candidate_semantic_key(lock)
    assert door_rule is not None
    assert lock_key is not None
    assert not rule_key_covers_candidate_key(door_rule, lock_key)


def test_a_door_named_in_the_homes_language_keys_as_its_rule() -> None:
    """The normalizer finds the entry from the prose (#1171 review)."""
    candidate = _candidate(
        "Window open for 2 hours",
        "entities[entity_id=binary_sensor.kontakt].state",
        summary="The bedroom window has been open for 2 hours.",
    )
    rule_key = _rule_key(candidate)
    assert rule_key is not None
    assert "entities=binary_sensor.kontakt" in rule_key
    assert candidate_semantic_key(candidate) == rule_key
