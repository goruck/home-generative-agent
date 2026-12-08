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
    _INACTIVITY_DURATION_PATTERN,
    _NEGATED_MOTION_PATTERN,
    candidate_inactivity_signal,
    inactivity_signal,
)

from .test_proposals_card_i18n import _run_card

# The #1166 and #1169 wordings: refused.
NEWLY_REFUSED: list[str] = [
    "no activity for 24 hours on the motion sensor while away.",
    "no activity on binary_sensor.hallway_motion all day",
    "motion sensor stayed off all day while away.",
    "binary_sensor.hallway_motion reports no motion while nobody is home.",
    "binary_sensor.hallway_motion has been idle since the morning.",
    "notify if no motion is detected in the hallway",
    "no motion for 24 hours while away",
]

# Wordings from the #1167 reviews that main refuses: still refused.
STILL_REFUSED: list[str] = [
    (
        "unusual lack of motion for 12 hours on binary_sensor.hallway_motion "
        "while nobody is home."
    ),
    "no motion for 24 hours is unusual while away",
    "should alert after 24 hours with no motion",
    "flag no motion while away alert after 24 hours.",
    "vmd inactivity for 24 hours while away",
    (
        "the disarmed alarm reports that motion has not been detected for "
        "24 hours at night."
    ),
    "no motion for 24 hours; normally motion is detected several times a day",
    "no motion for 24 hours while away. the hallway light turns on at dusk",
    "alert on motion inactivity for 24 hours while away",
    "alert if there is a lack of detected motion for 24 hours while away",
    "alert when the alarm is disarmed with no motion for 24 hours at night",
    (
        "hallway inactivity for 24 hours while nobody is home "
        "(binary_sensor.hallway_motion)."
    ),
    (
        "binary_sensor.hallway_motion: prolonged inactivity of 12 hours "
        "while nobody is home"
    ),
    (
        "no motion while away. normally the sensor detects motion. "
        "alert after 24 hours of silence while away."
    ),
    # The two lower-priority false refusals from #1166 fail safe, as on main.
    (
        "no motion is expected while away. alert if motion is detected more "
        "than 10 minutes after everyone leaves."
    ),
    "motion sensor active but no camera motion detected within 5 minutes.",
    # A negation far into the text counts: there is no length cap.
    "motion while away. " + "the hallway is quiet. " * 120 + "no motion for 24 hours",
]

# Genuine motion wordings that main maps: still mapped.
STILL_MAPPED: list[str] = [
    "motion while away (unoccupied, no activity)",
    "motion in the garage while away. motion sensor stays off otherwise.",
    ("no motion has been observed while away; notify me if the sensor becomes active."),
    "binary_sensor.hallway_motion detects motion while no one is home.",
    "motion when residents aren't home",
    "motion when residents aren\u2019t home",
    "night motion when alarm isn't armed",
    "motion during night when the alarm is inactive",
    "motion sensor trips but the camera shows no activity",
    "the camera sees no motion while away",
    "no activity on camera.porch_motion all day",
    "no motion expected; flag any motion events",
    (
        "the hallway should have no motion while nobody is home; "
        "alert when it changes to on."
    ),
    (
        "alert when motion is detected in the hallway while away, "
        "after the motion sensor has been off for 8 hours."
    ),
    (
        "motion detected while away. the hallway sensor normally stays "
        "clear for 8 hours when the house is empty."
    ),
    # Left as on main for the follow-up (#1174): no duration and no
    # attached subject.
    "motion hasn\u2019t been detected today",
    "the motion sensor is inactive while the house is empty",
    "alert on an absence of detected motion while away",
]

CASES: list[tuple[str, bool]] = [
    *((text, True) for text in NEWLY_REFUSED + STILL_REFUSED),
    *((text, False) for text in STILL_MAPPED),
]


def _main_refuses(text: str) -> bool:
    """Apply the #1163 rule as it is on main."""
    return bool(
        _NEGATED_MOTION_PATTERN.search(text)
        and _INACTIVITY_DURATION_PATTERN.search(text)
    )


@pytest.mark.parametrize(("text", "expected"), CASES)
def test_inactivity_signal(text: str, expected: bool) -> None:  # noqa: FBT001
    assert inactivity_signal(text) is expected


@pytest.mark.parametrize(("text", "_expected"), CASES)
def test_never_removes_a_refusal(text: str, _expected: bool) -> None:  # noqa: FBT001
    """Anything main refuses stays refused, so no refusal becomes a motion rule."""
    if _main_refuses(text):
        assert inactivity_signal(text) is True


def test_still_refused_group_is_refused_on_main() -> None:
    """The second group holds only wordings main already refuses."""
    assert all(_main_refuses(text) for text in STILL_REFUSED)
    assert not any(_main_refuses(text) for text in NEWLY_REFUSED[:-1])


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


def test_card_matches_python_whitespace_and_digits() -> None:
    r"""Python's \s and \d are Unicode-aware; the card spells them out."""
    cases = [
        "no\u00a0motion for 24 hours",
        "no motion for \u0662\u0664 hours",
        "no motion for 24\u0085hours",
        "no motion for 24\ufeffhours",
        "binary_sensor.hallway_motion\u2003stayed off",
        "\u0101motion sensor stayed off",
    ]
    out = _run_card(
        {"language": "en"}, [("_inactivitySignal", [text]) for text in cases]
    )
    assert out["results"] == [inactivity_signal(text) for text in cases]


_CANDIDATE = {
    "suggested_type": "motion",
    "title": "Hallway quiet while away",
    "summary": "Motion sensor stayed off all day while away.",
    "pattern": "",
    "evidence_paths": [
        "entities[entity_ids contains binary_sensor.hallway_motion].state",
        "not derived.anyone_home",
    ],
}


def test_candidate_signal_reads_the_normalizer_text() -> None:
    """Server and card read the fields the normalizer reads, in its order."""
    motion = {**_CANDIDATE, "summary": "Motion detected in the hallway while away."}
    assert candidate_inactivity_signal(_CANDIDATE) is True
    assert candidate_inactivity_signal(motion) is False
    out = _run_card(
        {"language": "en"},
        [
            ("_candidateInactivitySignal", [_CANDIDATE]),
            ("_candidateInactivitySignal", [motion]),
        ],
    )
    assert out["results"] == [True, False]


def test_card_infers_no_motion_rule_for_inactivity() -> None:
    """The card previews no motion rule for an inactivity proposal (#1166)."""
    motion = {**_CANDIDATE, "summary": "Motion detected in the hallway while away."}
    out = _run_card(
        {"language": "en"},
        [
            ("_inferRuleIdFromCandidate", [_CANDIDATE]),
            ("_inferRuleIdFromCandidate", [motion]),
        ],
    )
    inactivity_id, motion_id = out["results"]
    assert motion_id == "motion_detected_while_away"
    assert not str(inactivity_id or "").startswith("motion_detected")
