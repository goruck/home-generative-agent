# ruff: noqa: S101
"""Sensors named in the home's language, told apart by device class (#961, #962)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from custom_components.home_generative_agent.sentinel.discovery_engine import (
    SentinelDiscoveryEngine,
    _record_evidence_device_classes,
)
from custom_components.home_generative_agent.sentinel.discovery_schema import (
    DISCOVERY_OUTPUT_SCHEMA,
    DISCOVERY_SCHEMA_VERSION,
)
from custom_components.home_generative_agent.sentinel.discovery_semantic import (
    candidate_semantic_key,
    rule_key_covers_candidate_key,
    rule_semantic_key,
    sanitize_environmental_candidate,
)
from custom_components.home_generative_agent.sentinel.evidence_paths import (
    evidence_device_classes,
)
from custom_components.home_generative_agent.sentinel.proposal_templates import (
    explain_normalize_candidate,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from custom_components.home_generative_agent.sentinel.discovery_store import (
        DiscoveryStore,
    )

_MOTION = {
    "candidate_id": "hallway_motion_while_away",
    "title": "Motion in the hallway while away",
    "summary": "The hallway motion sensor is active while nobody is home.",
    "pattern": "motion while away",
    "confidence_hint": 0.7,
    "evidence_paths": [
        "entities[entity_id=binary_sensor.chodba].state",
        "not derived.anyone_home",
    ],
}
_MOTION_CLASSES = {"binary_sensor.chodba": "motion"}

# Entity ID and prose both in Czech: no English word names the reading.
_TEMPERATURE = {
    "candidate_id": "podkrovi_teplota_odchylka",
    "title": "Neobvyklá teplota v podkroví",
    "summary": "Teplota v podkroví se odchyluje od běžných hodnot.",
    "pattern": "statistical_baseline_deviation",
    "confidence_hint": 0.6,
    "evidence_paths": ["entities[entity_id=sensor.podkrovi_teplota].state"],
}
_TEMPERATURE_CLASSES = {"sensor.podkrovi_teplota": "temperature"}


def _with(candidate: dict[str, Any], classes: dict[str, Any]) -> dict[str, Any]:
    return {**candidate, "evidence_device_classes": classes}


def _assert_rule_covers(candidate: dict[str, Any]) -> None:
    """Check that the rule a candidate registers covers a later copy of it."""
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    rule_key = rule_semantic_key(normalized.as_dict())
    candidate_key = candidate_semantic_key(candidate)
    assert rule_key is not None
    assert candidate_key is not None
    assert rule_key_covers_candidate_key(rule_key, candidate_key)


class _States:
    def __init__(self, classes: dict[str, Any]) -> None:
        self._classes = classes
        self.asked: list[str] = []

    def get(self, entity_id: str) -> Any:
        self.asked.append(entity_id)
        if entity_id not in self._classes:
            return None
        return SimpleNamespace(
            state="on", attributes={"device_class": self._classes[entity_id]}
        )


def _hass(classes: dict[str, Any]) -> HomeAssistant:
    return cast("HomeAssistant", SimpleNamespace(states=_States(classes)))


def _engine(hass: HomeAssistant) -> SentinelDiscoveryEngine:
    store = SimpleNamespace()
    return SentinelDiscoveryEngine(
        hass=hass,
        options={},
        model=None,
        store=cast("DiscoveryStore", store),
    )


# --- motion (#961) ---------------------------------------------------------


def test_locale_named_motion_sensor_without_class_stays_unsupported() -> None:
    """Nothing recorded: the candidate fails as it did before."""
    result = explain_normalize_candidate(_MOTION)
    assert result.normalized is None
    assert result.reason_code == "missing_required_entities"


def test_locale_named_motion_sensor_becomes_an_away_motion_rule() -> None:
    candidate = _with(_MOTION, _MOTION_CLASSES)
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == "motion_detected_while_away"
    assert normalized.params == {"motion_entity_ids": ["binary_sensor.chodba"]}
    assert candidate_semantic_key(candidate) == (
        "v1|subject=motion|predicate=active|night=any|home=0|scope=any|"
        "entities=binary_sensor.chodba"
    )
    _assert_rule_covers(candidate)


def test_locale_named_motion_sensor_at_night() -> None:
    candidate = _with(
        {**_MOTION, "evidence_paths": [*_MOTION["evidence_paths"], "derived.is_night"]},
        _MOTION_CLASSES,
    )
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == "motion_detected_at_night_while_away"
    _assert_rule_covers(candidate)


def test_locale_named_motion_sensor_with_alarm() -> None:
    candidate = _with(
        {
            **_MOTION,
            "title": "Motion at night while the alarm is disarmed",
            "summary": "Hallway motion at night with the alarm disarmed.",
            "pattern": "motion with alarm disarmed",
            "evidence_paths": [
                "entities[entity_id=binary_sensor.chodba].state",
                "entities[entity_id=alarm_control_panel.dum].state",
                "derived.is_night",
            ],
        },
        _MOTION_CLASSES,
    )
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == "motion_detected_at_night_while_alarm_disarmed"
    assert normalized.params["motion_entity_ids"] == ["binary_sensor.chodba"]


def test_motion_class_sensor_is_not_promoted_to_a_door() -> None:
    """Door wording must not turn a motion sensor into a door contact."""
    candidate = _with(
        {
            **_MOTION,
            "title": "Door left open while away",
            "summary": "The hallway door is open while nobody is home.",
            "pattern": "open entry while away",
        },
        _MOTION_CLASSES,
    )
    result = explain_normalize_candidate(candidate)
    assert result.normalized is None
    # Without the class the text fallback takes the sensor for the door.
    plain = explain_normalize_candidate(
        {k: v for k, v in candidate.items() if k != "evidence_device_classes"}
    ).normalized
    assert plain is not None
    assert plain.template_id == "open_entry_while_away"


def test_motion_class_sensor_named_in_prose_only() -> None:
    """An index path resolves nothing; the prose names the sensor (#518)."""
    candidate = _with(
        {
            **_MOTION,
            "summary": "binary_sensor.chodba reports motion while nobody is home.",
            "evidence_paths": ["entities[31].state", "not derived.anyone_home"],
        },
        _MOTION_CLASSES,
    )
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.params == {"motion_entity_ids": ["binary_sensor.chodba"]}
    _assert_rule_covers(candidate)


# --- environmental (#962) --------------------------------------------------


def test_locale_named_temperature_without_class_stays_unsupported() -> None:
    result = explain_normalize_candidate(_TEMPERATURE)
    assert result.normalized is None
    assert result.reason_code == "unsupported_pattern"


def test_locale_named_temperature_becomes_a_baseline_rule() -> None:
    candidate = _with(_TEMPERATURE, _TEMPERATURE_CLASSES)
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == "baseline_deviation"
    assert normalized.params == {"entity_id": "sensor.podkrovi_teplota"}
    _assert_rule_covers(candidate)


def test_locale_named_illuminance_is_judged_per_hour() -> None:
    candidate = _with(
        {
            **_TEMPERATURE,
            "evidence_paths": ["entities[entity_id=sensor.obyvak_jas].state"],
        },
        {"sensor.obyvak_jas": "illuminance"},
    )
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == "time_of_day_anomaly"
    _assert_rule_covers(candidate)


def test_locale_named_temperature_low_side_threshold() -> None:
    candidate = _with(
        {**_TEMPERATURE, "summary": "Podkroví: the reading drops below 5 degrees."},
        _TEMPERATURE_CLASSES,
    )
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.template_id == "sensor_threshold_condition"
    assert normalized.params["sensor_entity_id"] == "sensor.podkrovi_teplota"
    assert normalized.params["below"] is True
    _assert_rule_covers(candidate)


def test_class_picks_the_measurement_sensor_over_a_context_sensor() -> None:
    """The rule lands on the classed sensor, not the first in the alphabet."""
    candidate = _with(
        {
            **_TEMPERATURE,
            "summary": "Podkroví: the reading drops below 5 degrees.",
            "evidence_paths": [
                "entities[entity_id=sensor.a_stav].state",
                "entities[entity_id=sensor.podkrovi_teplota].state",
            ],
        },
        _TEMPERATURE_CLASSES,
    )
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.params["sensor_entity_id"] == "sensor.podkrovi_teplota"
    _assert_rule_covers(candidate)


def test_sanitizer_keeps_the_recorded_classes() -> None:
    candidate = _with(
        {
            **_TEMPERATURE,
            "evidence_paths": [*_TEMPERATURE["evidence_paths"], "derived.is_night"],
        },
        _TEMPERATURE_CLASSES,
    )
    sanitized = sanitize_environmental_candidate(candidate)
    assert sanitized is not None
    assert sanitized["evidence_paths"] == _TEMPERATURE["evidence_paths"]
    assert sanitized["evidence_device_classes"] == _TEMPERATURE_CLASSES


# --- the recorded field ----------------------------------------------------


@pytest.mark.parametrize(
    "recorded",
    [
        {"binary_sensor.chodba": "door"},
        {"binary_sensor.chodba": "temperature"},
        {"binary_sensor.chodba": 1},
        {"sensor.chodba": "motion"},
        {"lock.chodba": "motion"},
        {1: "motion"},
        ["binary_sensor.chodba"],
        "motion",
        None,
    ],
)
def test_entries_the_engine_would_not_write_are_ignored(recorded: Any) -> None:
    candidate = _with(_MOTION, recorded)
    assert evidence_device_classes(candidate) == {}
    assert explain_normalize_candidate(candidate).normalized is None
    assert candidate_semantic_key(candidate) == candidate_semantic_key(_MOTION)


def test_engine_records_motion_and_environmental_classes_only() -> None:
    hass = _hass(
        {
            "binary_sensor.chodba": "motion",
            "binary_sensor.okno": "window",
            "sensor.podkrovi_teplota": "temperature",
            "sensor.zasuvka": "power",
            "sensor.jina": "temperature",
        }
    )
    candidate = {
        **_MOTION,
        "summary": "Motion near sensor.podkrovi_teplota while nobody is home.",
        "evidence_paths": [
            "entities[entity_id=binary_sensor.chodba].state",
            "entities[entity_ids contains binary_sensor.okno].state",
            "sensor.zasuvka.state",
            "entities[entity_id=binary_sensor.neznamy].state",
        ],
    }
    recorded = _record_evidence_device_classes(hass, candidate)
    assert recorded["evidence_device_classes"] == {
        "binary_sensor.chodba": "motion",
        "sensor.podkrovi_teplota": "temperature",
    }
    # Only what the candidate names is looked up, and the input is not changed.
    assert "sensor.jina" not in cast("Any", hass).states.asked
    assert "evidence_device_classes" not in candidate


def test_engine_drops_a_field_the_model_supplied() -> None:
    forged = _with(_MOTION, _MOTION_CLASSES)
    recorded = _record_evidence_device_classes(_hass({}), forged)
    assert "evidence_device_classes" not in recorded
    replaced = _record_evidence_device_classes(
        _hass({"binary_sensor.chodba": "occupancy"}), forged
    )
    assert "evidence_device_classes" not in replaced


def test_engine_leaves_a_candidate_with_nothing_to_record_alone() -> None:
    assert _record_evidence_device_classes(_hass({}), _MOTION) is _MOTION


def test_filter_stores_the_classes_and_keys_with_them() -> None:
    engine = _engine(_hass(_MOTION_CLASSES))
    forged = {"binary_sensor.chodba": "motion", "binary_sensor.jiny": "motion"}
    filtered, dropped = engine._filter_novel_candidates([_with(_MOTION, forged)], set())
    assert dropped == []
    record = filtered[0]
    assert record["evidence_device_classes"] == _MOTION_CLASSES
    assert record["semantic_key"] == (
        "v1|subject=motion|predicate=active|night=any|home=0|scope=any|"
        "entities=binary_sensor.chodba"
    )
    # The same idea proposed again is a duplicate of the stored one.
    again, dropped_again = engine._filter_novel_candidates(
        [dict(_MOTION)], {record["semantic_key"]}
    )
    assert again == []
    assert [item["dedupe_reason"] for item in dropped_again] == [
        "existing_semantic_key"
    ]


def test_schema_round_trips_the_recorded_classes() -> None:
    payload = {
        "schema_version": DISCOVERY_SCHEMA_VERSION,
        "generated_at": "2026-12-07T00:00:00+00:00",
        "model": "test",
        "candidates": [_with(_MOTION, _MOTION_CLASSES)],
    }
    validated = cast("dict[str, Any]", DISCOVERY_OUTPUT_SCHEMA(payload))
    assert validated["candidates"][0]["evidence_device_classes"] == _MOTION_CLASSES
