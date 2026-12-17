# ruff: noqa: S101
"""
A rule whose entity lost its state after approval says so (#1224).

#960 covered the rules that list sensors. The other templates looked their
entity up and returned nothing, so a rule on a renamed lock, a re-paired
sensor or a removed camera went quiet with no log line and no Repairs notice.
"""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.home_generative_agent.sentinel.dynamic_rules import (
    _RULE_ENTITY_PARAMS,
    evaluate_dynamic_rules,
)
from custom_components.home_generative_agent.sentinel.proposal_templates import (
    LOW_BATTERY_SENSORS_TEMPLATE,
    SUPPORTED_TEMPLATES,
)

from .test_dynamic_rules import _base_entity, _snapshot

_DERIVED = {
    "now": "2026-02-01T12:00:00+00:00",
    "timezone": "UTC",
    "is_night": False,
    "anyone_home": True,
    "people_home": [],
    "people_away": [],
    "last_motion_by_area": {},
}
_GONE = "sensor.gone"
_GONE_TOO = "binary_sensor.gone_too"
_HERE = "binary_sensor.here"


def _rule(template_id: str, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "rule_id": f"rule_{template_id}",
        "template_id": template_id,
        "params": params,
        "severity": "low",
        "confidence": 0.8,
        "is_sensitive": False,
        "suggested_actions": [],
    }


def _missing(
    template_id: str, params: dict[str, Any], *present: str, **derived: Any
) -> dict[str, tuple[str, ...]]:
    snapshot = _snapshot(
        [
            _base_entity(entity_id, entity_id.split(".")[0], "off")
            for entity_id in present
        ],
        [],
        {**_DERIVED, **derived},
    )
    log: dict[str, tuple[str, ...]] = {}
    evaluate_dynamic_rules(snapshot, [_rule(template_id, params)], unresolved_log=log)
    return log


def _params_naming(template_id: str, entity_id: str) -> dict[str, Any]:
    """Params with *entity_id* under every param the template reads."""
    return {
        name: [entity_id] if name.endswith("_ids") else entity_id
        for name in _RULE_ENTITY_PARAMS[template_id]
    }


@pytest.mark.parametrize("template_id", sorted(_RULE_ENTITY_PARAMS))
def test_every_template_reports_its_missing_entity(template_id: str) -> None:
    """Each template that names an entity reports one with no state."""
    log = _missing(template_id, _params_naming(template_id, _GONE))
    assert log == {f"rule_{template_id}": (_GONE,)}


@pytest.mark.parametrize("template_id", sorted(_RULE_ENTITY_PARAMS))
def test_a_rule_with_all_its_entities_reports_nothing(template_id: str) -> None:
    assert _missing(template_id, _params_naming(template_id, _HERE), _HERE) == {}


def test_every_entity_template_is_covered() -> None:
    """
    A new template must be listed, or named here as reading no entity.

    Without this a template added later goes quiet on a missing entity again.
    """
    reads_no_entity = {
        "open_any_window_at_night_while_away",
        "lambda",
        "network_client_present_when",
        "network_client_absent_when",
        "network_posture_equals",
    }
    listed_sensors = {
        LOW_BATTERY_SENSORS_TEMPLATE,
        "unavailable_sensors",
        "unavailable_sensors_while_home",
    }
    assert set(_RULE_ENTITY_PARAMS) == (
        SUPPORTED_TEMPLATES - reads_no_entity - listed_sensors
    )


def test_a_night_only_rule_is_reported_by_day() -> None:
    """
    The check does not wait for the rule's own conditions.

    Noted only at night, the rule would drop out of the record each morning
    and the hour before the Repairs notice would start again.
    """
    log = _missing(
        "sensor_threshold_condition",
        {"sensor_entity_id": _GONE, "threshold": 5, "require_night": True},
        is_night=False,
    )
    assert log == {"rule_sensor_threshold_condition": (_GONE,)}


def test_one_missing_door_of_several_is_reported() -> None:
    """The rule still watches the other door, and the lost one is named."""
    log = _missing(
        "open_entry_while_away",
        {"entry_entity_ids": [_HERE, _GONE_TOO]},
        _HERE,
    )
    assert log == {"rule_open_entry_while_away": (_GONE_TOO,)}


def test_every_missing_entity_of_a_rule_is_listed() -> None:
    log = _missing(
        "alarm_disarmed_open_entry",
        {
            "alarm_entity_id": "alarm_control_panel.gone",
            "entry_entity_ids": [_HERE, _GONE_TOO],
        },
        _HERE,
    )
    assert log == {
        "rule_alarm_disarmed_open_entry": (
            "alarm_control_panel.gone",
            _GONE_TOO,
        )
    }


def test_a_rule_for_any_camera_reports_nothing() -> None:
    """With no camera named there is none to lose."""
    assert _missing("unknown_person_camera_no_home", {"camera_selector": "any"}) == {}


def test_a_camera_id_that_is_not_text_still_means_any_camera() -> None:
    """The evaluator falls back to every camera, so nothing is lost."""
    params = {"camera_selector": "any", "camera_entity_id": 5}
    assert _missing("unknown_person_camera_when_home", params) == {}


def test_an_id_that_is_not_text_is_reported_not_raised() -> None:
    log = _missing("open_entry_when_home", {"entry_entity_ids": [_HERE, 5]}, _HERE)
    assert log == {"rule_open_entry_when_home": ("5",)}


def test_a_preview_records_and_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snapshot = _snapshot([], [], dict(_DERIVED))
    rule = _rule("entity_staleness", {"entity_id": _GONE})
    assert evaluate_dynamic_rules(snapshot, [rule]) == []
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_the_log_names_the_rule_and_entity_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snapshot = _snapshot([], [], dict(_DERIVED))
    rule = _rule("unlocked_lock_while_away", {"lock_entity_id": "lock.gone"})
    log: dict[str, tuple[str, ...]] = {}
    evaluate_dynamic_rules(snapshot, [rule], unresolved_log=log)
    evaluate_dynamic_rules(snapshot, [rule], unresolved_log=log)
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "rule_unlocked_lock_while_away" in warnings[0]
    assert "lock.gone" in warnings[0]
