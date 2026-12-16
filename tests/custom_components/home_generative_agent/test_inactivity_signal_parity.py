# ruff: noqa: S101
"""
One table of inactivity examples for the server and the proposals card.

``inactivity_signal`` in ``sentinel/evidence_paths.py`` decides whether a
motion proposal asks to alert on the *absence* of motion (issues #1162,
#1166); ``_inactivitySignal`` in ``www/hga-proposals-card.js`` mirrors it.
Every example below runs through both, so the two cannot drift apart.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

from custom_components.home_generative_agent.explain.discovery_prompts import (
    USER_PROMPT_TEMPLATE,
)
from custom_components.home_generative_agent.sentinel.discovery_engine import (
    _candidate_text_entity_mismatches,
)
from custom_components.home_generative_agent.sentinel.discovery_semantic import (
    candidate_semantic_key,
)
from custom_components.home_generative_agent.sentinel.evidence_paths import (
    _INACTIVITY_DURATION_PATTERN,
    _NEGATED_MOTION_PATTERN,
    candidate_inactivity_signal,
    candidate_pattern_prose,
    candidate_states_motion_absent,
    inactivity_signal,
)
from custom_components.home_generative_agent.sentinel.proposal_templates import (
    explain_normalize_candidate,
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
    # Each alternative of the attached-absence phrases.
    "the garage pir sensor remained idle overnight.",
    "binary_sensor.hallway_occupancy have been quiet since noon.",
    "binary_sensor.hallway_motion registers no motion while away.",
    "the movement sensor sees no motion while away.",
    "unless no motion has been detected, do nothing; whenever no motion was detected alert.",
    "no activity overnight from the hallway motion sensor while away",
    "no activity today by binary_sensor.hallway_motion",
    # Longer and decimal durations before the sensor (#1167 review).
    "no activity for more than 24 hours on the motion sensor while away",
    "no activity in the last 24 hours on the motion sensor while away",
    "no activity for 2.5 hours on the motion sensor while away",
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
    # "No activity" without a time span is a baseline statement, as on main
    # (#1167 round-4 review).
    (
        "normally there is no activity from the motion sensor while away, "
        "so any motion is suspicious."
    ),
    "no activity is expected on the hallway motion sensor; alert on motion.",
    "no activity on binary_sensor.hallway_motion while away",
    # A camera is not a motion subject.
    "camera.porch_motion stayed off all day",
    "camera.porch_motion reports no motion while away",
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


# Main's #1163 rule, copied as it is on main (608a9f3), so the tests below
# do not move with the module's patterns.
_MAIN_NEGATED_MOTION = re.compile(
    r"\b(?:no|without|zero|lack of|absence of)[\s-]+(?:[\w\u2019']+\s+){0,2}?"
    r"(?:motion|movement)\b"
    r"|\b(?:motion|movement)\s+(?:[\w\u2019']+\s+){0,2}?"
    r"(?:not|never|\w+n[\u2019']t)\b"
    r"|(?:\bnot|\bnever|n[\u2019']t)\s+(?:been\s+)?"
    r"(?:detect|report|sens|see|seen|register|trigger)\w*\s+"
    r"(?:[\w\u2019']+\s+){0,2}?(?:motion|movement)\b"
    r"|\binactiv(?:e|ity)\b|\bmotionless\b"
)
_MAIN_DURATION = re.compile(
    r"\b(?:\d+(?:\.\d+)?|an?|one|two|three|four|five|six|eight|ten|twelve"
    r"|several|many|few|couple(?:\s+of)?)\s*-?\s*"
    r"(?:min(?:ute)?s?|h|hrs?|hours?|days?|weeks?)\b"
    r"|\bsince\s+(?:yesterday|last\s+\w+|this\s+\w+|\d)"
)


def _main_refuses(text: str) -> bool:
    """Apply the #1163 rule as it is on main."""
    return bool(_MAIN_NEGATED_MOTION.search(text) and _MAIN_DURATION.search(text))


def test_module_keeps_mains_rule() -> None:
    """The module's copy of the #1163 rule is main's, unchanged."""
    assert _NEGATED_MOTION_PATTERN.pattern == _MAIN_NEGATED_MOTION.pattern
    assert _INACTIVITY_DURATION_PATTERN.pattern == _MAIN_DURATION.pattern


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
    # Every #1166 wording but main's own example is new.
    assert not any(
        _main_refuses(text)
        for text in NEWLY_REFUSED
        if text != "no motion for 24 hours while away"
    )


def test_long_motion_token_is_linear() -> None:
    """A long run of motion words is scanned once, not once per occurrence."""
    # The old [\w.]*motion[\w.]* subject took 11 s for 24,000 characters
    # and grows with the square of the length; this input would take hours.
    texts = [
        "motion" * 40000,
        "motion." * 40000,
        "no activity on " + "motion" * 40000,
        # Main's duration pattern backtracks over a long run of spaces; the
        # text is collapsed first.
        "no activity on motion sensor all day; 1" + " " * 40000 + "x",
        "no motion; 1" + " " * 40000 + "x",
    ]
    start = time.perf_counter()
    for text in texts:
        inactivity_signal(text)
    assert time.perf_counter() - start < 5  # gstack-timing-ok: hours vs ~0.1 s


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


def test_card_previews_no_rule_for_inactivity_beside_a_door() -> None:
    """
    The card previews no rule for an inactivity proposal that cites a door.

    Mirrors the normalizer's early refusal (#1167 round-4 review): it used to
    preview alarm_disarmed_open_entry, as the server registered.
    """
    candidate = {
        "suggested_type": "alarm",
        "title": "Hallway motion sensor stayed off while alarm disarmed",
        "summary": "binary_sensor.hallway_motion stayed off at night.",
        "pattern": "",
        "evidence_paths": [
            "entities[entity_id=binary_sensor.hallway_motion].state",
            "entities[entity_id=alarm_control_panel.house].state",
            "entities[entity_id=binary_sensor.front_door].state",
            "derived.is_night",
        ],
    }
    unavailable = {
        **candidate,
        "suggested_type": "availability",
        "title": "Hallway motion sensor unavailable",
        "summary": "binary_sensor.hallway_motion has not reported motion for 2 hours.",
        "evidence_paths": ["entities[entity_id=binary_sensor.hallway_motion].state"],
    }
    baseline = {
        **_CANDIDATE,
        "summary": (
            "Normally there is no activity from the motion sensor while away, "
            "so any motion is suspicious."
        ),
    }
    out = _run_card(
        {"language": "en"},
        [
            ("_inferRuleIdFromCandidate", [candidate]),
            ("_candidateInactivitySignal", [unavailable]),
            ("_inferRuleIdFromCandidate", [baseline]),
        ],
    )
    door_id, unavailable_inactive, baseline_id = out["results"]
    assert door_id is None
    # Inactive, but exempt: the card does not refuse it on that ground.
    assert unavailable_inactive is True
    assert baseline_id == "motion_detected_while_away"


# ---- The direction a candidate states in its pattern field (issue #1174) ----

_PATH_MOTION = "entities[entity_ids contains binary_sensor.hallway_motion].state"

# Group 1 of #1174: lack-of-motion wordings the prose rules do not catch.
UNCAUGHT_INACTIVITY: list[str] = [
    "Motion hasn't been detected today.",
    "The hallway sensor has been quiet.",
    "The motion sensor is inactive while the house is empty.",
    "Motion sensor never detects motion while away.",
    "Alert on an absence of detected motion while away.",
    "No motion while away. The hallway light turns on at dusk.",
    "Pohybové čidlo v chodbě je celý den bez pohybu.",
]


def _motion_candidate(summary: str, pattern: str) -> dict[str, object]:
    return {
        "candidate_id": "hallway_motion_while_away",
        "suggested_type": "motion",
        "title": "Hallway motion while away",
        "summary": summary,
        "pattern": pattern,
        "confidence_hint": 0.5,
        "evidence_paths": [_PATH_MOTION, "not derived.anyone_home"],
    }


def _rule(candidate: dict[str, object]) -> str | None:
    result = explain_normalize_candidate(dict(candidate))
    return result.normalized.template_id if result.normalized else None


@pytest.mark.parametrize("summary", UNCAUGHT_INACTIVITY)
def test_absent_pattern_refuses_what_the_prose_misses(summary: str) -> None:
    """A candidate labelled motion_absent_when gets no motion rule."""
    labelled = _motion_candidate(summary, "motion_absent_when")
    assert candidate_inactivity_signal(labelled) is True
    assert _rule(labelled) is None
    key = candidate_semantic_key(labelled)
    assert key is not None
    assert "predicate=inactivity" in key


@pytest.mark.parametrize(("text", "_expected"), CASES)
def test_detected_pattern_changes_nothing(text: str, _expected: bool) -> None:  # noqa: FBT001
    """motion_detected_when lifts no refusal and adds no rule: it is a label."""
    plain = _motion_candidate(text, "")
    labelled = _motion_candidate(text, "motion_detected_when")
    assert candidate_inactivity_signal(labelled) is candidate_inactivity_signal(plain)
    assert _rule(labelled) == _rule(plain)
    assert candidate_semantic_key(labelled) == candidate_semantic_key(plain)


@pytest.mark.parametrize(("text", "_expected"), CASES)
def test_absent_pattern_only_adds_refusals(text: str, _expected: bool) -> None:  # noqa: FBT001
    """motion_absent_when never turns a refused proposal into a rule."""
    plain = _motion_candidate(text, "")
    labelled = _motion_candidate(text, "motion_absent_when")
    assert candidate_inactivity_signal(labelled) is True
    assert _rule(labelled) in (None, _rule(plain))
    assert not str(_rule(labelled) or "").startswith("motion_detected")


def test_direction_label_is_not_prose() -> None:
    """
    The label alone does not make a sensor a motion sensor by its class.

    A motion-class sensor named in the home's language counts only when the
    text says "motion" (#961). The label must not be that text: a proposal
    in Czech would become a motion rule on the model's word.
    """
    czech = {
        **_motion_candidate("Čidlo v chodbě hlásí pohyb, když nikdo není doma.", ""),
        "title": "Pohyb v chodbě",
        "candidate_id": "pohyb_chodba",
        "suggested_type": "",
        "evidence_paths": [
            "entities[entity_ids contains binary_sensor.chodba_pohyb].state",
            "not derived.anyone_home",
        ],
        "evidence_device_classes": {"binary_sensor.chodba_pohyb": "motion"},
    }
    labelled = {**czech, "pattern": "motion_detected_when"}
    assert _rule(labelled) == _rule(czech)
    assert candidate_semantic_key(labelled) == candidate_semantic_key(czech)
    assert "motion" not in candidate_pattern_prose(labelled).lower()
    assert candidate_pattern_prose({"pattern": "Motion_Detected_When at night"}) == (
        "  at night"
    )


def test_pattern_label_needs_its_own_token() -> None:
    """Only the exact token counts, and both directions together mean absent."""
    assert candidate_states_motion_absent({"pattern": "MOTION_ABSENT_WHEN"}) is True
    assert (
        candidate_states_motion_absent(
            {"pattern": "motion_detected_when / motion_absent_when"}
        )
        is True
    )
    assert candidate_states_motion_absent({"pattern": "xmotion_absent_when"}) is False
    assert candidate_states_motion_absent({"pattern": "motion absent when"}) is False
    assert candidate_states_motion_absent({"pattern": None}) is False
    # The label lives in pattern only, not in the title or summary.
    assert (
        candidate_states_motion_absent({"pattern": "", "summary": "motion_absent_when"})
        is False
    )


def test_absent_pattern_keeps_exempt_routes() -> None:
    """An unavailable motion sensor keeps its availability rule."""
    unavailable = {
        **_motion_candidate(
            "binary_sensor.hallway_motion is unavailable.", "motion_absent_when"
        ),
        "title": "Hallway motion sensor unavailable",
        "suggested_type": "availability",
        "evidence_paths": [_PATH_MOTION],
    }
    plain = {**unavailable, "pattern": ""}
    assert _rule(plain) is not None
    assert _rule(unavailable) == _rule(plain)


def test_card_reads_the_direction_label_like_the_server() -> None:
    """The card mirrors the label: signal, preview and the stripped prose."""
    candidates = [
        _motion_candidate(summary, pattern)
        for summary in (*UNCAUGHT_INACTIVITY, "Motion detected in the hallway.")
        for pattern in ("", "motion_absent_when", "motion_detected_when")
    ]
    calls: list[tuple[str, list[object]]] = [
        (method, [candidate])
        for method in ("_candidateInactivitySignal", "_inferRuleIdFromCandidate")
        for candidate in candidates
    ]
    out = _run_card({"language": "en"}, calls)
    signals = out["results"][: len(candidates)]
    previews = out["results"][len(candidates) :]
    assert signals == [candidate_inactivity_signal(c) for c in candidates]
    for candidate, preview in zip(candidates, previews, strict=True):
        if _rule(candidate) is None:
            assert not str(preview or "").startswith("motion_detected"), candidate
        else:
            assert preview == _rule(candidate), candidate


def test_prompt_states_the_motion_rule() -> None:
    """The discovery prompt asks for the label and discourages absence ideas."""
    assert "motion_detected_when" in USER_PROMPT_TEMPLATE
    assert "motion_absent_when" in USER_PROMPT_TEMPLATE
    assert "do not propose one" in USER_PROMPT_TEMPLATE


_CZECH_MOTION = {
    "candidate_id": "chodba_bez_pohybu",
    "title": "Čidlo v chodbě nehlásí pohyb",
    "summary": "Čidlo v chodbě je celý den bez pohybu.",
    "pattern": "motion_absent_when",
    "confidence_hint": 0.5,
    "evidence_paths": [
        "entities[entity_ids contains binary_sensor.chodba].state",
        "entities[entity_ids contains sensor.room_temperature].state",
    ],
    "evidence_device_classes": {
        "binary_sensor.chodba": "motion",
        "sensor.room_temperature": "temperature",
    },
}


def test_absent_label_refuses_a_locale_named_motion_sensor() -> None:
    """
    A labelled proposal in the home's language is refused, not rerouted.

    Its prose has no "motion", so the sensor Home Assistant classes as a
    motion sensor did not count, and the proposal became a baseline rule on
    the temperature sensor it also cites (review of #1174).
    """
    assert _rule(_CZECH_MOTION) is None
    key = candidate_semantic_key(dict(_CZECH_MOTION))
    assert key is not None
    assert "predicate=inactivity" in key
    out = _run_card(
        {"language": "en"}, [("_inferRuleIdFromCandidate", [_CZECH_MOTION])]
    )
    assert out["results"] == [None]


@pytest.mark.parametrize("label", ["motion_absent_when", "motion_detected_when"])
def test_label_does_not_set_a_network_direction(label: str) -> None:
    """The label's "absent" is not a network candidate's direction."""
    network = {
        "candidate_id": "device_connected_other_offline",
        "title": "Device is connected while another is offline",
        "summary": "A device is connected while another is offline.",
        "pattern": "",
        "confidence_hint": 0.5,
        "evidence_paths": ["network.clients[key=3fa2c1b0].connected"],
    }
    labelled = {**network, "pattern": label}
    plain_result = explain_normalize_candidate(dict(network))
    labelled_result = explain_normalize_candidate(dict(labelled))
    assert labelled_result.normalized == plain_result.normalized
    assert labelled_result.reason_code == plain_result.reason_code
    assert candidate_semantic_key(labelled) == candidate_semantic_key(network)


def test_label_is_read_and_removed_on_the_same_text() -> None:
    """A token that is no label once lowercased is left in the prose."""
    kelvin = {"pattern": "\u212amotion_detected_when"}
    assert "motion_detected_when" in candidate_pattern_prose(kelvin)
    assert candidate_pattern_prose({"pattern": "MOTION_ABSENT_WHEN"}).strip() == ""
    out = _run_card(
        {"language": "en"},
        [
            ("_candidatePatternProse", [kelvin]),
            ("_candidatePatternProse", [{"pattern": "MOTION_ABSENT_WHEN x"}]),
            ("_candidatePatternProse", [{"pattern": "a motion_absent_when"}]),
        ],
    )
    assert out["results"] == [
        candidate_pattern_prose(kelvin),
        candidate_pattern_prose({"pattern": "MOTION_ABSENT_WHEN x"}),
        candidate_pattern_prose({"pattern": "a motion_absent_when"}),
    ]


def test_label_is_not_an_entity_description() -> None:
    """The label's "motion" does not complete an uncited sensor's name."""
    candidate = {
        "candidate_id": "hall_power_deviation",
        "title": "Hall power deviation",
        "summary": "Power differs from normal",
        "pattern": "motion_detected_when",
        "evidence_paths": ["entities[entity_ids contains sensor.hall_power].state"],
    }
    index = {
        "sensor.hall_power": frozenset({"hall", "power"}),
        "sensor.hall_motion_power": frozenset({"hall", "motion", "power"}),
    }
    assert not _candidate_text_entity_mismatches(
        candidate, {"sensor.hall_power"}, index
    )


def test_card_has_no_lookbehind() -> None:
    """Safari before 16.4 cannot parse one, and the card would not load."""
    source = (
        Path(__file__).parents[3]
        / "custom_components/home_generative_agent/www/hga-proposals-card.js"
    ).read_text(encoding="utf-8")
    code = "\n".join(
        line for line in source.splitlines() if not line.lstrip().startswith("//")
    )
    assert "(?<" not in code
