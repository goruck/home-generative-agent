# ruff: noqa: S101
"""Sensors named in the home's language, told apart by device class (#961, #962)."""

from __future__ import annotations

from pathlib import Path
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


# --- a class counts only where the English name would (review) -------------


def _without_classes(candidate: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in candidate.items() if k != "evidence_device_classes"}


def _assert_same_as_without_classes(candidate: dict[str, Any]) -> None:
    plain = _without_classes(candidate)
    assert explain_normalize_candidate(candidate) == explain_normalize_candidate(plain)
    assert candidate_semantic_key(candidate) == candidate_semantic_key(plain)


@pytest.mark.parametrize(
    "candidate",
    [
        {
            "candidate_id": "low_battery_attic_thermometer",
            "title": "Low battery on attic thermometer",
            "summary": "Battery level is below 20% on the attic thermometer.",
            "pattern": "low_battery",
        },
        {
            "candidate_id": "podkrovi_low_battery",
            "title": "Slaba baterie v podkrovi",
            "summary": "Baterie klesla pod 20 %.",
            "pattern": "low_battery",
        },
    ],
)
def test_low_battery_candidate_is_not_routed_by_a_thermometer_class(
    candidate: dict[str, Any],
) -> None:
    """The rule must not land on the thermometer the battery belongs to."""
    full = _with(
        {
            **candidate,
            "confidence_hint": 0.6,
            "evidence_paths": [
                "entities[entity_id=sensor.podkrovi_teplota].state",
                "entities[entity_id=sensor.podkrovi_baterie].state",
            ],
        },
        _TEMPERATURE_CLASSES,
    )
    assert explain_normalize_candidate(full).normalized is None
    _assert_same_as_without_classes(full)


def test_power_candidate_stays_on_the_power_named_sensor() -> None:
    candidate = _with(
        {
            "candidate_id": "heater_power_high",
            "title": "Heater power high",
            "summary": "Heater power draw above 1500 W while the attic is warm.",
            "pattern": "threshold",
            "confidence_hint": 0.6,
            "evidence_paths": [
                "entities[entity_id=sensor.topeni_power].state",
                "entities[entity_id=sensor.podkrovi_teplota].state",
            ],
        },
        _TEMPERATURE_CLASSES,
    )
    normalized = explain_normalize_candidate(candidate).normalized
    assert normalized is not None
    assert normalized.params["sensor_entity_id"] == "sensor.topeni_power"
    assert normalized.params["threshold_unit"] == "W"
    assert explain_normalize_candidate(candidate) == explain_normalize_candidate(
        _without_classes(candidate)
    )


@pytest.mark.parametrize(
    ("summary", "paths"),
    [
        (
            "Attic temperature below 5.",
            [
                "entities[entity_id=sensor.podkrovi_teplota].state",
                "entities[entity_id=binary_sensor.chodba].state",
            ],
        ),
        (
            "Attic temperature above 30, away; binary_sensor.chodba stayed off.",
            ["entities[entity_id=sensor.podkrovi_teplota].state"],
        ),
        (
            "Attic temperature changes with activity.",
            [
                "entities[entity_id=sensor.podkrovi_teplota].state",
                "entities[entity_id=binary_sensor.chodba].state",
            ],
        ),
    ],
)
def test_motion_class_is_context_when_the_text_is_not_about_motion(
    summary: str, paths: list[str]
) -> None:
    """A cited motion sensor must not key a temperature proposal as motion."""
    candidate = _with(
        {
            "candidate_id": "attic_reading",
            "title": "Attic reading",
            "summary": summary,
            "pattern": "threshold",
            "confidence_hint": 0.6,
            "evidence_paths": paths,
        },
        {**_TEMPERATURE_CLASSES, **_MOTION_CLASSES},
    )
    assert explain_normalize_candidate(candidate).normalized is not None
    key = candidate_semantic_key(candidate)
    assert key is not None
    assert "subject=motion" not in key
    _assert_same_as_without_classes(candidate)


@pytest.mark.parametrize(
    ("title", "contact", "template"),
    [
        ("Window open at night", "binary_sensor.obyvak_okno", "open_entry_at_night"),
        (
            "Garage door open at night while away",
            "cover.garaz",
            "open_entry_at_night_while_away",
        ),
    ],
)
def test_open_entry_candidate_keeps_its_conditions_next_to_a_thermometer(
    title: str, contact: str, template: str
) -> None:
    """The environmental route must not take a locale-named contact's proposal."""
    candidate = {
        "candidate_id": "okno_open_at_night",
        "title": title,
        "summary": f"{title}.",
        "pattern": "open entry",
        "confidence_hint": 0.7,
        "evidence_paths": [
            f"entities[entity_id={contact}].state",
            "entities[entity_id=sensor.obyvak_teplota].state",
            "derived.is_night",
        ],
    }
    engine = _engine(_hass({"sensor.obyvak_teplota": "temperature"}))
    filtered, dropped = engine._filter_novel_candidates([dict(candidate)], set())
    assert dropped == []
    stored = filtered[0]
    assert "evidence_device_classes" not in stored
    assert "environmental_context_stripped" not in stored
    for field in ("candidate_id", "title", "summary", "evidence_paths"):
        assert stored[field] == candidate[field]
    normalized = explain_normalize_candidate(stored).normalized
    assert normalized is not None
    assert normalized.template_id == template
    assert stored["semantic_key"] == candidate_semantic_key(candidate)


def test_card_mirrors_the_motion_class_gate() -> None:
    """The card has no test harness: pin the guards its mirror depends on."""
    card = (
        Path(__file__).parents[3]
        / "custom_components/home_generative_agent/www/hga-proposals-card.js"
    ).read_text(encoding="utf-8")
    assert "candidate?.evidence_device_classes" in card
    assert 'recordedClasses[entityId] === "motion"' in card
    # The motion_absent_when label counts too: it only refuses (#1174).
    assert (
        'text.includes("motion") ||\n      text.includes("vmd") ||\n'
        "      this._candidateStatesMotionAbsent(candidate)\n"
        "        ? allMotionClassIds" in card
    )
    assert "!allMotionClassIds.has(entityId)" in card
    assert "motionClassIds.has(entityId)" in card
    assert "!isMotionSensorId(entityId)" in card
    assert "entityIds.filter(isMotionSubjectId)" in card
    assert "if (isMotionSubjectId(proseId))" in card


def test_card_mirrors_the_inactivity_gate() -> None:
    """Pin the card's inactivity gate on its motion and camera routes (#1166)."""
    card = (
        Path(__file__).parents[3]
        / "custom_components/home_generative_agent/www/hga-proposals-card.js"
    ).read_text(encoding="utf-8")
    assert "const inactive = this._candidateInactivitySignal(candidate);" in card
    assert (
        '(text.includes("motion") || text.includes("vmd")) &&\n      !inactive &&'
        in card
    )
    assert "motionSensorIds.length > 0 &&" + "\n      !inactive &&" in card.replace(
        "\r\n", "\n"
    )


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
            "binary_sensor.kuchyn": "motion",
            "binary_sensor.okno": "window",
            "sensor.podkrovi_teplota": "temperature",
            "sensor.jina": "temperature",
            "sensor.sklep": "humidity",
            "sensor.chodba": "temperature",
        }
    )
    candidate = {
        **_MOTION,
        # A sensor named only in prose is not looked up; a binary sensor is.
        "summary": "Motion at binary_sensor.kuchyn near sensor.sklep while away.",
        "evidence_paths": [
            "entities[entity_id=binary_sensor.chodba].state",
            "entities[entity_ids contains binary_sensor.okno].state",
            "sensor.podkrovi_teplota.state",
            "entities[entity_id=binary_sensor.neznamy].state",
            "not derived.anyone_home",
        ],
    }
    recorded = _record_evidence_device_classes(hass, candidate)
    assert recorded["evidence_device_classes"] == {
        "binary_sensor.chodba": "motion",
        "binary_sensor.kuchyn": "motion",
    }
    # The thermometer is not recorded: the candidate cites other entities.
    asked = cast("Any", hass).states.asked
    # Only what the candidate names is looked up, and "sensor.chodba" is not
    # read out of "binary_sensor.chodba".
    assert "sensor.jina" not in asked
    assert "sensor.sklep" not in asked
    assert "sensor.chodba" not in asked
    assert "evidence_device_classes" not in candidate


@pytest.mark.parametrize(
    "written",
    ["binary_sensor.Chodba", "binary_sensor.\u212aitchen", "Binary_Sensor.chodba"],
)
def test_engine_ignores_an_id_that_is_not_lower_case_ascii(written: str) -> None:
    """Such an ID names no entity; a rule on it would never resolve."""
    candidate = {
        **_MOTION,
        "evidence_paths": [f"entities[entity_id={written}].state"],
    }
    hass = _hass({"binary_sensor.chodba": "motion", "binary_sensor.kitchen": "motion"})
    assert _record_evidence_device_classes(hass, candidate) is candidate


@pytest.mark.parametrize(
    "candidate",
    [
        # Already a rule without the classes: each stays exactly as it was.
        {
            "candidate_id": "attic_cold",
            "title": "Attic temperature below 5",
            "summary": "The hallway motion sensor is contextual evidence.",
            "pattern": "unusual",
            "evidence_paths": [
                "entities[entity_id=sensor.attic_temperature].state",
                "entities[entity_id=binary_sensor.chodba].state",
            ],
        },
        {
            "candidate_id": "outlet_power",
            "title": "Outlet power above 1500 W",
            "summary": "",
            "pattern": "threshold",
            "evidence_paths": [
                "entities[entity_id=sensor.a_zasuvka].state",
                "entities[entity_id=sensor.z_teplota].state",
            ],
        },
        {
            "candidate_id": "window_open",
            "title": "Window open at night while away",
            "summary": "",
            "pattern": "open entry",
            "evidence_paths": [
                "entities[31].state",
                "entities[entity_id=sensor.z_teplota].state",
                "derived.is_night",
                "not derived.anyone_home",
            ],
        },
        {
            "candidate_id": "hall_temperature",
            "title": "Unusual temperature in hallway",
            "summary": "Near motion sensor binary_sensor.chodba.",
            "pattern": "",
            "evidence_paths": ["entities[entity_id=sensor.hall_temperature].state"],
        },
        # Refused without the classes, and not about the classed sensor:
        # something else is cited too, which the proposal may be about.
        {
            "candidate_id": "alarm_triggered",
            "title": "Alarm triggered while nobody is home",
            "summary": "",
            "pattern": "",
            "evidence_paths": [
                "entities[entity_id=alarm_control_panel.maison].state",
                "entities[entity_id=sensor.z_teplota].state",
                "not derived.anyone_home",
            ],
        },
        {
            "candidate_id": "washer_indexed",
            "title": "Washing machine draws over 2000 W",
            "summary": "",
            "pattern": "",
            "evidence_paths": [
                "entities[31].state",
                "entities[entity_id=sensor.z_teplota].state",
            ],
        },
        {
            "candidate_id": "spotreba_mixed_case",
            "title": "Spotreba v kuchyni",
            "summary": "Neobvykla spotreba",
            "pattern": "",
            "evidence_paths": [
                "entities[entity_id=sensor.Kuchyne_Spotreba].state",
                "entities[entity_id=sensor.z_teplota].state",
            ],
        },
        {
            "candidate_id": "spotreba_no_domain",
            "title": "Spotreba v kuchyni",
            "summary": "Neobvykla spotreba",
            "pattern": "",
            "evidence_paths": [
                "entities[entity_id=kuchyne_spotreba].state",
                "entities[entity_id=sensor.z_teplota].state",
            ],
        },
        {
            "candidate_id": "sklep_teplomer_baterie",
            "title": "Battery of basement thermometer at 12%",
            "summary": "Baterie teplomeru ve sklepe je na 12%.",
            "pattern": "",
            "evidence_paths": [
                "entities[entity_id=sensor.sklep_teplomer_baterie].state",
                "entities[entity_id=sensor.z_teplota].state",
            ],
        },
        {
            "candidate_id": "pracka_v_noci",
            "title": "Washing machine draws over 2000 W",
            "summary": "Pracka bezi dlouho.",
            "pattern": "",
            "evidence_paths": [
                "entities[entity_id=sensor.pracka_spotreba].state",
                "entities[entity_id=sensor.z_teplota].state",
            ],
        },
        {
            "candidate_id": "pracka_bezi_kdyz_nikdo_doma",
            "title": "Pracka bezi",
            "summary": "Pracka bezi, when nobody is home.",
            "pattern": "",
            "evidence_paths": [
                "entities[entity_id=sensor.pracka_spotreba].state",
                "entities[entity_id=sensor.z_teplota].state",
                "derived.anyone_home",
            ],
        },
    ],
)
def test_engine_leaves_a_candidate_the_classes_should_not_change(
    candidate: dict[str, Any],
) -> None:
    """Stored text, key and rule are what they are with no classes at all."""
    candidate = {**candidate, "confidence_hint": 0.7}
    classes = {
        "binary_sensor.chodba": "motion",
        "sensor.attic_temperature": "temperature",
        "sensor.hall_temperature": "temperature",
        "sensor.z_teplota": "temperature",
        "sensor.a_zasuvka": "power",
        "sensor.pracka_spotreba": "power",
        "sensor.sklep_teplomer_baterie": "battery",
    }
    with_classes, _ = _engine(_hass(classes))._filter_novel_candidates(
        [dict(candidate)], set()
    )
    without, _ = _engine(_hass({}))._filter_novel_candidates([dict(candidate)], set())
    assert with_classes == without
    assert all("evidence_device_classes" not in item for item in with_classes)


@pytest.mark.parametrize("paths", [None, ["entities[31].state", 5, None], "x"])
def test_engine_tolerates_evidence_paths_the_schema_would_reject(paths: Any) -> None:
    candidate = {
        "candidate_id": "j",
        "title": "Motion binary_sensor.chodba while away",
        "summary": "nobody home",
        "pattern": "",
        "evidence_paths": paths,
    }
    assert _record_evidence_device_classes(_hass(_MOTION_CLASSES), candidate) is (
        candidate
    )


@pytest.mark.parametrize(
    "hass",
    [
        SimpleNamespace(),
        SimpleNamespace(states=SimpleNamespace(get=lambda _entity_id: None)),
        SimpleNamespace(states=SimpleNamespace(get=lambda _entity_id: object())),
        SimpleNamespace(
            states=SimpleNamespace(
                get=lambda _entity_id: SimpleNamespace(attributes="motion")
            )
        ),
    ],
)
def test_engine_records_nothing_without_readable_state(hass: Any) -> None:
    assert _record_evidence_device_classes(hass, _MOTION) is _MOTION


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
