# ruff: noqa: S101
"""alarm_state_mismatch never suggests disarming (issue #1251)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest

from custom_components.home_generative_agent.sentinel.dynamic_rules import (
    evaluate_dynamic_rule,
)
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
        ("armed_home", "away", [ARM_AWAY]),
        ("armed_night", "away", [ARM_AWAY]),
        ("disarmed", "away", [ARM_AWAY]),
        ("armed_custom_bypass", "away", [ARM_AWAY]),
        ("armed_away", "away", []),
        ("armed_vacation", "away", []),
        ("triggered", "away", []),
        ("pending", "away", []),
        ("disarmed", "home", [ARM_HOME]),
        ("armed_away", "home", [ARM_HOME]),
        ("armed_vacation", "home", [ARM_HOME]),
        ("armed_home", "home", []),
        ("armed_night", "home", []),
        ("triggered", "home", []),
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
    """The push that reported #1251: armed_home while away said 'disarm now'."""
    findings = evaluate_dynamic_rule(
        _snapshot("armed_home", anyone_home=False),
        _stored_rule("armed_home", "away"),
    )
    assert len(findings) == 1
    assert findings[0].suggested_actions == [ARM_AWAY]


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
        ("armed_home", "anyone_home == false", [ARM_AWAY]),
        ("armed_night", "anyone_home == false", [ARM_AWAY]),
        ("disarmed", "anyone_home == false", [ARM_AWAY]),
        ("disarmed", "", [ARM_HOME]),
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
