# ruff: noqa: S101
"""An unknown-person camera proposal never becomes another rule (issue #1241)."""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.home_generative_agent.sentinel.discovery_semantic import (
    candidate_semantic_key,
    rule_key_covers_candidate_key,
    rule_semantic_key,
)
from custom_components.home_generative_agent.sentinel.evidence_paths import (
    states_unknown_person,
)
from custom_components.home_generative_agent.sentinel.proposal_templates import (
    explain_normalize_candidate,
)

from .test_proposals_card_i18n import _run_card

ALARM = "entities[entity_ids contains alarm_control_panel.home].state"
YARD = "camera_activity[camera_entity_id=camera.yard].recognized_people"
GATE = "camera_activity[camera_entity_id=camera.gate].recognized_people"
YARD_MOTION = "entities[entity_id=binary_sensor.yard_motion].state"
GATE_MOTION = "entities[entity_id=binary_sensor.gate_motion].state"
PERSON = "entities[entity_id=person.sam].state"
HOME = "derived.anyone_home"
AWAY = "not derived.anyone_home"
NIGHT = "derived.is_night"


def _candidate(title: str, paths: list[str], summary: str = "") -> dict[str, Any]:
    return {
        "candidate_id": "c1",
        "title": title,
        "summary": summary,
        "pattern": "",
        "suggested_type": "security",
        "evidence_paths": paths,
    }


def _card(candidate: dict[str, Any]) -> Any:
    out = _run_card({"language": "en"}, [("_inferRuleIdFromCandidate", [candidate])])
    return out["results"][0]


@pytest.mark.parametrize(
    ("title", "paths", "template_id"),
    [
        (
            "Unknown person detected in the yard at night while the alarm is disarmed",
            [YARD, ALARM, NIGHT, HOME],
            "unknown_person_camera_when_home",
        ),
        (
            "Unknown person on the yard camera while away and the alarm is disarmed",
            [YARD, ALARM, NIGHT, AWAY],
            "unknown_person_camera_no_home",
        ),
        # The two alarm-and-motion branches run even earlier.
        (
            "Unknown person and motion at night while the alarm is disarmed",
            [YARD, YARD_MOTION, ALARM, NIGHT, HOME],
            "unknown_person_camera_when_home",
        ),
        (
            "Unknown person and motion while the alarm is disarmed",
            [YARD, YARD_MOTION, ALARM, PERSON, HOME],
            "unknown_person_camera_when_home",
        ),
        # "home with armed_home is not a mismatch" refused it outright.
        (
            "Unknown person in the yard while the alarm is armed_home",
            [YARD, ALARM, HOME],
            "unknown_person_camera_when_home",
        ),
        # "window" as in a time window made it an open-window rule.
        (
            "Unknown person seen within a short window at night while away",
            [YARD, NIGHT, AWAY],
            "unknown_person_camera_no_home",
        ),
    ],
)
def test_unknown_person_proposal_makes_the_unknown_person_rule(
    title: str, paths: list[str], template_id: str
) -> None:
    candidate = _candidate(title, paths)
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == template_id
    assert normalized.params == {"camera_entity_id": "camera.yard"}
    # The rule covers its own proposal, "at night" and "disarmed" included.
    key = candidate_semantic_key(candidate)
    rule_key = rule_semantic_key(
        {"template_id": normalized.template_id, "params": normalized.params}
    )
    assert key is not None
    assert rule_key is not None
    assert rule_key_covers_candidate_key(rule_key, key)
    assert _card(candidate) is None


def test_text_only_camera_with_an_alarm_takes_the_any_camera_rule() -> None:
    candidate = _candidate(
        "Unknown person on camera while home and the alarm is disarmed", [ALARM, HOME]
    )
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == "unknown_person_camera_when_home"
    assert normalized.params == {"camera_selector": "any"}


@pytest.mark.parametrize(
    ("title", "paths"),
    [
        (
            "Outdoor motion detected with unknown person while alarm is disarmed",
            [YARD_MOTION, GATE_MOTION, YARD, GATE, ALARM],
        ),
        ("Motion detected with an unknown person", [YARD_MOTION, YARD]),
        ("Unknown person while the alarm is disarmed", [YARD, ALARM]),
        (
            "Unknown person and motion at night while the alarm is disarmed",
            [YARD, YARD_MOTION, ALARM, NIGHT],
        ),
    ],
)
def test_unknown_person_without_occupancy_is_refused(
    title: str, paths: list[str]
) -> None:
    candidate = _candidate(title, paths)
    result = explain_normalize_candidate(candidate)
    assert result.normalized is None
    assert result.reason_code == "unsupported_pattern"
    # Its key is no rule's, so no alarm or motion rule can hide it.
    assert candidate_semantic_key(candidate) == (
        "v1|subject=camera|predicate=unknown_person|night=any|home=any|scope=any|"
        "entities=camera.yard"
    )
    assert _card(candidate) is None


def test_motion_without_camera_takes_one_camera() -> None:
    title = "Motion detected without camera activity"
    one = _candidate(title, [YARD_MOTION, YARD])
    several = _candidate(title, [YARD_MOTION, YARD, GATE])
    normalized = explain_normalize_candidate(one).normalized
    assert normalized is not None
    assert normalized.template_id == "motion_without_camera_activity"
    assert _card(one) == "motion_without_camera_camera_yard"

    result = explain_normalize_candidate(several)
    assert result.normalized is None
    assert result.reason_code == "unsupported_pattern"
    assert _card(several) is None
    # The refused one must not suppress the good one.
    assert candidate_semantic_key(several) != candidate_semantic_key(one)


@pytest.mark.parametrize(
    ("title", "paths", "template_id"),
    [
        (
            "Alarm disarmed while home",
            [ALARM, HOME, YARD],
            "alarm_state_mismatch",
        ),
        (
            "Motion at night while the alarm is disarmed",
            [YARD_MOTION, ALARM, NIGHT, YARD],
            "motion_detected_at_night_while_alarm_disarmed",
        ),
        (
            "Unknown person on camera while the front door is unlocked",
            ["entities[entity_id=lock.front].state", YARD, HOME],
            "unlocked_lock_when_home",
        ),
        (
            "Unknown person on camera while the door is open and the alarm disarmed",
            ["entities[entity_id=binary_sensor.front_door].state", ALARM, YARD, HOME],
            "alarm_disarmed_open_entry",
        ),
    ],
)
def test_other_proposals_keep_their_rules(
    title: str, paths: list[str], template_id: str
) -> None:
    normalized = explain_normalize_candidate(_candidate(title, paths)).normalized
    assert normalized is not None
    assert normalized.template_id == template_id


@pytest.mark.parametrize(
    "camera", ["entities[entity_id=camera.yard].state", YARD], ids=["named", "people"]
)
@pytest.mark.parametrize(
    "title",
    [
        "Alarm disarmed while home; camera interface status is unknown",
        "Alarm disarmed while home; person.sam tracker state is unknown",
        "Alarm disarmed while home; state unknown person.sam",
        "Alarm disarmed while home; state unknown person.1234",
        "Alarm disarmed while home; no unknown person was detected by the camera",
        "Alarm disarmed while home without any unidentified people on camera",
    ],
)
def test_incidental_words_do_not_take_an_alarm_proposal(
    title: str, camera: str
) -> None:
    candidate = _candidate(title, [ALARM, camera, HOME])
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == "alarm_state_mismatch"


@pytest.mark.parametrize(
    ("title", "paths", "template_id"),
    [
        (
            "Low battery below 20%; unknown person seen",
            [YARD, "entities[entity_id=sensor.camera_battery].state"],
            "low_battery_sensors",
        ),
        (
            "Temperature above 30 with an unknown person",
            [YARD, "entities[entity_id=sensor.yard_temperature].state"],
            "sensor_threshold_condition",
        ),
        (
            "Unknown person and motion at night while away",
            [YARD, YARD_MOTION, NIGHT, AWAY],
            "motion_detected_at_night_while_away",
        ),
        (
            "Unknown person on camera while the front door is unlocked",
            ["entities[entity_id=lock.front].state", YARD, HOME],
            "unlocked_lock_when_home",
        ),
    ],
)
def test_a_proposal_sent_elsewhere_keys_as_that_rule(
    title: str, paths: list[str], template_id: str
) -> None:
    candidate = _candidate(title, paths)
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == template_id
    key = candidate_semantic_key(candidate)
    assert key == rule_semantic_key(
        {"template_id": normalized.template_id, "params": normalized.params}
    )


def test_card_does_not_hide_a_stranger_behind_a_battery_rule() -> None:
    candidate = _candidate(
        "Unknown person seen; low battery below 20%",
        [YARD, "entities[entity_id=sensor.camera_battery].state", HOME],
    )
    candidate["candidate_id"] = "low_battery_sensors"
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == "unknown_person_camera_when_home"
    assert _card(candidate) is None


@pytest.mark.parametrize(
    "paths", [[], [YARD], ["entities[entity_id=camera.yard].state"]]
)
def test_card_reads_unknown_person_wording_as_the_server_does(paths: list[str]) -> None:
    texts = [
        "Unknown person in the yard",
        "unrecognized adult face",
        "A stranger at the gate",
        "person seen is unidentified",
        "camera interface status is unknown",
        "state unknown person.sam",
        "state unknown person.1234",
        "an unknown person.",
        "no unknown person was detected",
        "without an unrecognized face",
        "unknown_person label",
    ]
    out = _run_card(
        {"language": "en"},
        [("_statesUnknownPerson", [_candidate(text, paths), paths]) for text in texts],
    )
    expected = [states_unknown_person(text.lower(), paths) for text in texts]
    assert out["results"] == expected
    assert expected[:3] == [True] * 3
    assert expected[3] is (paths == [YARD])
    assert expected[4:7] == [False] * 3
    assert expected[7:] == [True, False, False, True]
