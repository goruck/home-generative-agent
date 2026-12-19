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
