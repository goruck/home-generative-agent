# ruff: noqa: S101
"""
One table of inactivity examples for the server and the proposals card.

``inactivity_signal`` in ``sentinel/evidence_paths.py`` decides whether a
motion proposal asks to alert on the *absence* of motion (issues #1162,
#1166); ``_inactivitySignal`` in ``www/hga-proposals-card.js`` mirrors it.
Every example below runs through both, so the two cannot drift apart.
"""

from __future__ import annotations

import pytest

from custom_components.home_generative_agent.sentinel.evidence_paths import (
    candidate_inactivity_signal,
    inactivity_signal,
)

from .test_proposals_card_i18n import _run_card

# (lowercased prose, asks to alert on a lack of motion)
CASES: list[tuple[str, bool]] = [
    # Inactivity, with a duration in the same sentence (#1162).
    ("no motion for 24 hours", True),
    ("alert if motion is not detected for an hour", True),
    ("sensor does not detect motion for 2 hours", True),
    ("no activity for 24 hours on the motion sensor while away.", True),
    (
        "no motion for 24 hours; normally motion is detected several times a day",
        True,
    ),
    ("no motion for 24 hours while away. the hallway light turns on at dusk", True),
    ("alert on motion inactivity for 24 hours while away", True),
    ("alert if there is a lack of detected motion for 24 hours while away", True),
    ("alert on an absence of motion for 3 days", True),
    # Inactivity without a duration (#1166).
    ("motion hasn’t been detected today", True),  # noqa: RUF001
    ("motion has not been detected since the morning", True),
    ("the hallway sensor has been quiet", True),
    ("motion sensor stayed off all day while away.", True),
    (
        "binary_sensor.hallway_motion reports no motion while nobody is home.",
        True,
    ),
    ("binary_sensor.hallway_motion has been idle since the morning.", True),
    ("the motion sensor is inactive while the house is empty", True),
    (
        (
            "hallway inactivity while away. flags inactivity on "
            "binary_sensor.hallway_motion for 6 hours when away."
        ),
        True,
    ),
    ("hallway inactivity on the motion sensor while away", True),
    # A negated trigger is not a trigger; "lack" and "absence" negate.
    ("motion sensor never detects motion while away", True),
    ("alert on an absence of detected motion while away", True),
    ("alert if there is a lack of detected motion while away", True),
    # "turns on" with a light as its subject is not a motion trigger.
    ("no motion while away. the hallway light turns on at dusk", True),
    # Motion rules: the negation is about presence, the alarm or the camera.
    ("motion when residents aren't home", False),
    ("motion when residents aren’t home", False),  # noqa: RUF001
    ("night motion when alarm isn't armed", False),
    ("motion during night when the alarm is inactive", False),
    ("motion sensor trips but the camera shows no activity", False),
    ("motion sensor fires while the camera sees no motion", False),
    ("motion sensor fires but camera stays quiet", False),
    ("no camera activity when motion is detected", False),
    ("the camera sees no motion while away", False),
    ("camera.porch_motion shows no motion overnight", False),
    # Motion rules: a baseline, then a trigger that is not negated.
    ("no motion expected; flag any motion events", False),
    (
        "no motion is expected while away; any motion should trigger an alert",
        False,
    ),
    (
        (
            "no motion is expected at night. alert if the alarm is not armed "
            "and motion is detected"
        ),
        False,
    ),
    ("no motion expected; alert when the sensor detects motion", False),
    ("no motion expected. motion sensor active at night", False),
    ("no motion expected. the motion sensor reports motion at night", False),
    (
        (
            "unexpected motion while away. no motion is expected while away. "
            "alert if motion is detected more than 10 minutes after everyone leaves."
        ),
        False,
    ),
    ("motion detected while away", False),
    # No motion subject: a light, the alarm or a bare "inactive".
    ("the hallway light stays off while away", False),
    ("the alarm stays off overnight", False),
    ("inactive alarm while away", False),
    # #1167 review, round 3: "no motion" after another subject is still a
    # negation; only a camera takes it over.
    (
        "alert when the alarm is disarmed with no motion for 24 hours at night",
        True,
    ),
    # A duration in another sentence, and a habit that is not a trigger.
    (
        (
            "no motion while away. normally the sensor detects motion. "
            "alert after 24 hours of silence while away."
        ),
        True,
    ),
    # A negation that states a baseline is not inactivity.
    (
        (
            "unexpected motion while away. "
            "no motion is expected in the hallway while everyone is away."
        ),
        False,
    ),
    (
        (
            "motion while away is unusual since there should be no motion "
            "when no one is home."
        ),
        False,
    ),
    (
        "no movement is normal while away, so motion indicates a possible intruder.",
        False,
    ),
    (
        (
            "the hallway should have no motion while nobody is home; "
            "alert when it changes to on."
        ),
        False,
    ),
    (
        (
            "motion at night while the alarm is disarmed; "
            "no motion is expected after midnight."
        ),
        False,
    ),
    # Triggers next to a negation that counts.
    ("no motion while away; alert if the hallway sensor detects anything", False),
    ("no motion while away. suspicious movement means an intruder.", False),
    ("no motion while away, so motion indicates an intruder", False),
    ("no motion while away; alert when the hallway sensor changes to on", False),
    # A state word with a duration does not outweigh a trigger.
    (
        (
            "alert when motion is detected in the hallway while away, "
            "after the motion sensor has been off for 8 hours."
        ),
        False,
    ),
    (
        (
            "motion detected while away. the hallway sensor normally stays "
            "clear for 8 hours when the house is empty."
        ),
        False,
    ),
]


@pytest.mark.parametrize(("text", "expected"), CASES)
def test_inactivity_signal(text: str, expected: bool) -> None:  # noqa: FBT001
    assert inactivity_signal(text) is expected


def test_card_inactivity_signal_matches_table() -> None:
    """The proposals card gives the same answer for every example."""
    out = _run_card(
        {"language": "en"}, [("_inactivitySignal", [text]) for text, _ in CASES]
    )
    mismatches = [
        (text, expected, got)
        for (text, expected), got in zip(CASES, out["results"], strict=True)
        if got is not expected
    ]
    assert not mismatches


# A baseline in the title and a trigger in the summary: joined with a plain
# space, "no motion expected motion detected" reads the trigger as negated.
_SPLIT_FIELDS = {
    "suggested_type": "motion",
    "title": "No motion expected",
    "summary": "Motion detected in the hallway while away",
    "pattern": "state_change",
}


def test_candidate_fields_do_not_run_together() -> None:
    """Each field is its own sentence, on the server and in the card."""
    assert candidate_inactivity_signal(_SPLIT_FIELDS) is False
    out = _run_card(
        {"language": "en"}, [("_candidateInactivitySignal", [_SPLIT_FIELDS])]
    )
    assert out["results"] == [False]


_MOTION_PATH = "entities[entity_ids contains binary_sensor.hallway_motion].state"
_ALARM_PATH = "entities[entity_id=alarm_control_panel.home_alarm].state"
_AWAY_PATH = "not derived.anyone_home"

# (title, summary, evidence paths, recorded device classes, expected)
CANDIDATE_CASES: list[tuple[str, str, tuple[str, ...], dict[str, str] | None, bool]] = [
    # A bare "inactivity" counts when the candidate cites a motion entity.
    (
        "Hallway inactivity while away",
        (
            "Hallway inactivity for 24 hours while nobody is home "
            "(binary_sensor.hallway_motion)."
        ),
        (_MOTION_PATH, _AWAY_PATH),
        None,
        True,
    ),
    (
        "Prolonged inactivity while away",
        (
            "binary_sensor.hallway_motion: prolonged inactivity of 12 hours "
            "while nobody is home"
        ),
        (_MOTION_PATH, _AWAY_PATH),
        None,
        True,
    ),
    # ...or a binary sensor recorded as motion, whatever its name.
    (
        "Flur inactivity while away",
        "Flur inactivity for 24 hours while nobody is home.",
        ("entities[entity_ids contains binary_sensor.flur].state", _AWAY_PATH),
        {"binary_sensor.flur": "motion"},
        True,
    ),
    # Without one, the noun has no subject and does not count.
    (
        "Hallway inactivity while away",
        "Hallway inactivity for 24 hours while nobody is home.",
        (_AWAY_PATH,),
        None,
        False,
    ),
    # A camera or the alarm in the clause keeps the noun from counting.
    (
        "Camera inactivity while away",
        "Alert on camera inactivity while nobody is home.",
        (_MOTION_PATH, _AWAY_PATH),
        None,
        False,
    ),
    # The negation in the title, the duration in the summary.
    (
        "No motion while away",
        "Alert after 24 hours while nobody is home.",
        (_MOTION_PATH, _AWAY_PATH),
        None,
        True,
    ),
    # The alarm-only proposal from the review still reads as inactivity; its
    # key keeps the alarm predicate (test_discovery_semantic.py).
    (
        "Alarm disarmed while away",
        "The alarm is disarmed while nobody is home and no motion is detected",
        (_ALARM_PATH, _AWAY_PATH),
        None,
        True,
    ),
]


def _candidate(
    title: str,
    summary: str,
    paths: tuple[str, ...],
    classes: dict[str, str] | None,
) -> dict[str, object]:
    candidate: dict[str, object] = {
        "candidate_id": "candidate",
        "title": title,
        "summary": summary,
        "pattern": "state_change",
        "evidence_paths": list(paths),
    }
    if classes is not None:
        candidate["evidence_device_classes"] = classes
    return candidate


@pytest.mark.parametrize(
    ("title", "summary", "paths", "classes", "expected"), CANDIDATE_CASES
)
def test_candidate_inactivity_signal(
    title: str,
    summary: str,
    paths: tuple[str, ...],
    classes: dict[str, str] | None,
    expected: bool,  # noqa: FBT001
) -> None:
    candidate = _candidate(title, summary, paths, classes)
    assert candidate_inactivity_signal(candidate) is expected


def test_card_candidate_inactivity_signal_matches_table() -> None:
    """The card reads the candidate's evidence the same way."""
    candidates = [
        _candidate(title, summary, paths, classes)
        for title, summary, paths, classes, _ in CANDIDATE_CASES
    ]
    out = _run_card(
        {"language": "en"},
        [("_candidateInactivitySignal", [candidate]) for candidate in candidates],
    )
    assert out["results"] == [expected for *_, expected in CANDIDATE_CASES]


def test_long_text_is_capped() -> None:
    """Only the first 2048 characters are read, on the server and in the card."""
    text = "x " * 1100 + "no motion for 24 hours"
    out = _run_card({"language": "en"}, [("_inactivitySignal", [text])])
    assert inactivity_signal(text) is False
    assert out["results"] == [False]
    assert inactivity_signal("no motion for 24 hours " + text) is True


def test_card_matches_python_on_unicode_words() -> None:
    """Python regex word classes are Unicode-aware; the card's must be too."""
    cases = [
        # "ý" is a letter, so the "no" after it is not a word of its own.
        "žádnýno motion for 24 hours",
        "pohyb: no motion for 24 hours v chodbě",
        "čidlo hlásí no motion while away",
        "no zjištěné motion for 24 hours",
    ]
    out = _run_card(
        {"language": "en"}, [("_inactivitySignal", [text]) for text in cases]
    )
    assert out["results"] == [inactivity_signal(text) for text in cases]
