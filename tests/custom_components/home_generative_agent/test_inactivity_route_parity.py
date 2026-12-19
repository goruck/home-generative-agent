# ruff: noqa: S101
"""Regression coverage for the inactivity routing mirrors (#1176)."""

from __future__ import annotations

import pytest

from custom_components.home_generative_agent.sentinel.discovery_semantic import (
    candidate_semantic_key,
)
from custom_components.home_generative_agent.sentinel.proposal_templates import (
    explain_normalize_candidate,
)

from .test_proposals_card_i18n import _run_card


@pytest.mark.parametrize(
    ("summary", "entity_ids", "template", "predicate"),
    [
        (
            "The hallway motion sensor has been quiet since noon near the front door; its battery is low.",
            [
                "binary_sensor.hallway_motion",
                "sensor.hallway_motion_battery",
                "binary_sensor.vchod",
            ],
            None,
            "inactivity",
        ),
        (
            "The hallway motion sensor has been quiet since noon; its battery is low.",
            ["binary_sensor.hallway_motion", "sensor.hallway_temperature"],
            None,
            "inactivity",
        ),
        (
            "The playroom door motion sensor has been quiet since noon; its battery is low.",
            [
                "binary_sensor.playroomdoor_vmd3_0",
                "binary_sensor.kontakt",
                "sensor.playroom_battery",
            ],
            "low_battery_sensors",
            "low_battery",
        ),
        (
            "The hallway motion sensor has been quiet since noon; check battery.",
            ["binary_sensor.hallway_motion", "sensor.hallway_battery"],
            "low_battery_sensors",
            "low_battery",
        ),
        (
            "The hallway motion sensor has been quiet since noon; its battery is low.",
            ["binary_sensor.hallway_motion", "sensor.hallway_baterie"],
            "low_battery_sensors",
            "low_battery",
        ),
    ],
)
def test_inactivity_route_parity(
    summary: str, entity_ids: list[str], template: str | None, predicate: str
) -> None:
    candidate = {
        "title": summary,
        "summary": "",
        "pattern": "",
        "suggested_type": "sensor",
        "evidence_paths": [
            f"entities[entity_id={entity_id}].state" for entity_id in entity_ids
        ],
    }
    normalized = explain_normalize_candidate(candidate).normalized
    assert (normalized.template_id if normalized else None) == template
    key = candidate_semantic_key(candidate)
    assert key is not None
    assert f"predicate={predicate}" in key
    out = _run_card({"language": "en"}, [("_inferRuleIdFromCandidate", [candidate])])
    assert out["results"] == [template]


def test_motionblinds_cover_is_an_entry() -> None:
    candidate = {
        "title": "Motion Blinds cover",
        "summary": "cover.motionblinds_bedroom_window has been idle for 3 days",
        "pattern": "",
        "evidence_paths": [
            "entities[entity_id=cover.motionblinds_bedroom_window].state"
        ],
    }
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == "entity_state_duration"
    key = candidate_semantic_key(candidate)
    assert key is not None
    assert "predicate=state_duration" in key
    out = _run_card({"language": "en"}, [("_inferRuleIdFromCandidate", [candidate])])
    assert not str(out["results"][0] or "").startswith("motion")


def _candidate(summary: str, entity_ids: list[str]) -> dict:
    return {
        "title": summary,
        "summary": "",
        "pattern": "",
        "suggested_type": "sensor",
        "evidence_paths": [
            f"entities[entity_id={entity_id}].state" for entity_id in entity_ids
        ],
    }


@pytest.mark.parametrize(
    ("summary", "entity_ids", "motion_id"),
    [
        (
            "The front door motion sensor has been quiet since noon while unlocked",
            ["sensor.front_door_last_motion", "lock.front_door"],
            "sensor.front_door_last_motion",
        ),
        (
            (
                "The back door motion sensor stayed off all day at night while "
                "nobody is home"
            ),
            ["event.back_door_motion", "binary_sensor.back_door"],
            "event.back_door_motion",
        ),
        (
            "Motion sensor stayed off all day; temperature above 30",
            ["sensor.hall_motion", "sensor.room_temperature"],
            "sensor.hall_motion",
        ),
    ],
)
def test_inactivity_refused_for_motion_outside_binary_sensor(
    summary: str, entity_ids: list[str], motion_id: str
) -> None:
    # Only covers are left out of the motion subjects (#1176 review).
    candidate = _candidate(summary, entity_ids)
    assert explain_normalize_candidate(candidate).normalized is None
    key = candidate_semantic_key(candidate)
    assert key is not None
    assert "subject=motion|predicate=inactivity" in key
    assert key.endswith(f"entities={motion_id}")
    out = _run_card({"language": "en"}, [("_inferRuleIdFromCandidate", [candidate])])
    assert out["results"] == [None]


def test_camera_named_motion_keeps_its_motion_key() -> None:
    candidate = _candidate(
        "Motion in the hall with no camera activity",
        ["binary_sensor.hall_motion", "camera.motion"],
    )
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == "motion_without_camera_activity"
    assert candidate_semantic_key(candidate) == (
        "v1|subject=motion|predicate=active|night=any|home=any|scope=any"
        "|entities=binary_sensor.hall_motion,camera.motion"
    )


def test_lock_inactivity_with_battery_keeps_its_lock_key() -> None:
    # The inactivity low-battery arm needs a motion subject and no lock
    # (#1176 review).
    candidate = _candidate(
        "Lock inactive for 24 hours; battery telemetry",
        ["lock.front", "sensor.remote_battery"],
    )
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == "unlocked_lock_when_home"
    key = candidate_semantic_key(candidate)
    assert key is not None
    assert "subject=lock|predicate=inactivity" in key
    assert key.endswith("entities=lock.front")
    out = _run_card({"language": "en"}, [("_inferRuleIdFromCandidate", [candidate])])
    assert out["results"] == ["unlocked_lock_when_home_lock_front"]


def test_motionblinds_cover_with_camera_is_not_a_camera_rule() -> None:
    candidate = _candidate(
        "Motion detected without camera activity",
        ["cover.motionblinds_hall", "camera.hall"],
    )
    assert explain_normalize_candidate(candidate).normalized is None
    out = _run_card({"language": "en"}, [("_inferRuleIdFromCandidate", [candidate])])
    assert out["results"] == [None]
