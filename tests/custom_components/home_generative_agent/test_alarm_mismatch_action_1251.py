# ruff: noqa: S101
"""alarm_state_mismatch never suggests disarming (issue #1251)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest

from custom_components.home_generative_agent.explain.prompts import SYSTEM_PROMPT
from custom_components.home_generative_agent.notify.actions import (
    _build_execute_prompt,
)
from custom_components.home_generative_agent.sentinel.dynamic_rules import (
    evaluate_dynamic_rule,
)
from custom_components.home_generative_agent.sentinel.models import AnomalyFinding
from custom_components.home_generative_agent.sentinel.proposal_templates import (
    alarm_mismatch_suggested_actions,
    explain_normalize_candidate,
)

if TYPE_CHECKING:
    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
    )

ALARM = "alarm_control_panel.home_alarm"
ARM_AWAY = "alarm_control_panel.alarm_arm_away"
ARM_HOME = "alarm_control_panel.alarm_arm_home"
DISARM = "alarm_control_panel.alarm_disarm"


def _snapshot(alarm_state: str, *, anyone_home: bool) -> FullStateSnapshot:
    snapshot: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": "2026-12-21T12:00:00+00:00",
        "entities": [
            {
                "entity_id": ALARM,
                "domain": "alarm_control_panel",
                "state": alarm_state,
                "friendly_name": "Home Alarm",
                "area": None,
                "attributes": {},
                "last_changed": "2026-12-21T11:00:00+00:00",
                "last_updated": "2026-12-21T11:00:00+00:00",
            }
        ],
        "camera_activity": [],
        "derived": {
            "now": "2026-12-21T12:00:00+00:00",
            "timezone": "UTC",
            "is_night": False,
            "anyone_home": anyone_home,
            "people_home": [],
            "people_away": [],
            "last_motion_by_area": {},
        },
    }
    return cast("FullStateSnapshot", snapshot)


def _stored_rule(alarm_state: str, presence: str) -> dict[str, Any]:
    """Return a rule as approved before #1251, whose stored action is disarm."""
    return {
        "rule_id": "alarm_armed_home_no_occupants",
        "template_id": "alarm_state_mismatch",
        "params": {
            "alarm_entity_id": ALARM,
            "alarm_state": alarm_state,
            "expected_presence": presence,
        },
        "severity": "low",
        "confidence": 0.95,
        "is_sensitive": False,
        "suggested_actions": [DISARM],
    }


@pytest.mark.parametrize(
    ("alarm_state", "presence", "expected"),
    [
        # Only two mismatches have a fix.
        ("disarmed", "away", [ARM_AWAY]),
        ("armed_away", "home", [ARM_HOME]),
        ("armed_vacation", "home", [ARM_HOME]),
        # Home modes while away: often on purpose (pets); a reminder only.
        ("armed_home", "away", []),
        ("armed_night", "away", []),
        ("armed_custom_bypass", "away", []),
        # Disarmed with people home is the usual state.
        ("disarmed", "home", []),
        # Intended states and the rest.
        ("armed_away", "away", []),
        ("armed_vacation", "away", []),
        ("armed_home", "home", []),
        ("armed_night", "home", []),
        ("armed_custom_bypass", "home", []),
        ("triggered", "away", []),
        ("triggered", "home", []),
        ("pending", "away", []),
        ("pending", "home", []),
        ("armed_home", "any", []),
        (None, "away", []),
    ],
)
def test_suggested_action_follows_the_mismatch(
    alarm_state: str | None, presence: str, expected: list[str]
) -> None:
    actions = alarm_mismatch_suggested_actions(alarm_state, presence)
    assert actions == expected
    assert DISARM not in actions


def test_stored_disarm_on_old_rule_is_replaced() -> None:
    """
    The push that reported #1251: armed_home while away said 'disarm now'.

    It stays a reminder: no action, so the push offers no Execute.
    """
    findings = evaluate_dynamic_rule(
        _snapshot("armed_home", anyone_home=False),
        _stored_rule("armed_home", "away"),
    )
    assert len(findings) == 1
    assert findings[0].suggested_actions == []


def test_stored_disarm_on_disarmed_rule_is_replaced() -> None:
    """Disarming an alarm that is already off was suggested too."""
    findings = evaluate_dynamic_rule(
        _snapshot("disarmed", anyone_home=False),
        _stored_rule("disarmed", "away"),
    )
    assert len(findings) == 1
    assert findings[0].suggested_actions == [ARM_AWAY]


def test_stored_rule_dict_is_not_mutated() -> None:
    rule = _stored_rule("armed_home", "away")
    evaluate_dynamic_rule(_snapshot("armed_home", anyone_home=False), rule)
    assert rule["suggested_actions"] == [DISARM]


@pytest.mark.parametrize(
    ("state_text", "presence_path", "expected"),
    [
        ("armed_home", "anyone_home == false", []),
        ("armed_night", "anyone_home == false", []),
        ("disarmed", "anyone_home == false", [ARM_AWAY]),
        ("disarmed", "", []),
        ("armed_away", "anyone_home == true", [ARM_HOME]),
    ],
)
def test_new_proposals_never_suggest_disarm(
    state_text: str, presence_path: str, expected: list[str]
) -> None:
    pattern = f"alarm_state == {state_text}"
    if presence_path:
        pattern += f" AND {presence_path}"
    result = explain_normalize_candidate(
        {
            "candidate_id": f"alarm_{state_text}_check",
            "title": f"Alarm {state_text}",
            "summary": f"The security alarm is {state_text}.",
            "pattern": pattern,
            "confidence_hint": 0.9,
            "evidence_paths": [
                f"entities[entity_id={ALARM}].state",
                "derived.anyone_home",
            ],
        }
    )
    assert result.normalized is not None, result.details
    assert result.normalized.template_id == "alarm_state_mismatch"
    assert result.normalized.suggested_actions == expected


@pytest.mark.parametrize("alarm_state", ["armed_away", "armed_vacation"])
def test_away_mode_while_away_never_fires(alarm_state: str) -> None:
    """A stored rule on the intended away state no longer alerts."""
    findings = evaluate_dynamic_rule(
        _snapshot(alarm_state, anyone_home=False),
        _stored_rule(alarm_state, "away"),
    )
    assert findings == []


def test_away_mode_while_away_is_not_proposed() -> None:
    result = explain_normalize_candidate(
        {
            "candidate_id": "alarm_armed_away_while_away",
            "title": "Alarm armed_away while nobody is home",
            "summary": "The security alarm is armed_away.",
            "pattern": "alarm_state == armed_away AND anyone_home == false",
            "confidence_hint": 0.6,
            "evidence_paths": [
                f"entities[entity_id={ALARM}].state",
                "derived.anyone_home",
            ],
        }
    )
    assert result.normalized is None
    assert result.reason_code == "unsupported_pattern"


def test_disarmed_while_home_still_fires_without_action() -> None:
    """An approved rule keeps alerting, but offers nothing to Execute."""
    findings = evaluate_dynamic_rule(
        _snapshot("disarmed", anyone_home=True),
        _stored_rule("disarmed", "home"),
    )
    assert len(findings) == 1
    assert findings[0].suggested_actions == []


def test_explain_prompt_never_disarms_home_mode_while_away() -> None:
    for state in ("armed_home", "armed_night", "armed_custom_bypass"):
        assert f"alarm_state='{state}'" in SYSTEM_PROMPT
    assert "with expected_presence='away'" in SYSTEM_PROMPT
    assert "to disarm it or to change the mode" in SYSTEM_PROMPT


@pytest.mark.parametrize(
    ("presence", "anyone_home", "needle"),
    [
        ("away", False, "if anyone is, do not change the alarm"),
        ("home", True, "if nobody is, do not change the alarm"),
    ],
)
def test_execute_prompt_rechecks_who_is_home(
    presence: str,
    anyone_home: bool,  # noqa: FBT001
    needle: str,
) -> None:
    """Someone may arrive between the alert and the tap (#1251 review)."""
    state = "disarmed" if presence == "away" else "armed_away"
    findings = evaluate_dynamic_rule(
        _snapshot(state, anyone_home=anyone_home), _stored_rule(state, presence)
    )
    prompt = _build_execute_prompt(findings[0])
    assert needle in prompt
    assert DISARM not in prompt


def test_execute_prompt_unchanged_for_other_rules() -> None:
    finding = AnomalyFinding(
        anomaly_id="x",
        type="appliance_power_duration",
        severity="low",
        confidence=0.5,
        triggering_entities=["sensor.fridge_power"],
        evidence={"template_id": "appliance_power_duration"},
        suggested_actions=["check_appliance"],
        is_sensitive=False,
    )
    assert "who is home" not in _build_execute_prompt(finding)
