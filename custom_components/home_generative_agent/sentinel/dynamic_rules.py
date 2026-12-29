"""Deterministic evaluation for generated rules."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any, cast

from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.const import (
    LOW_BATTERY_SENSORS_TEMPLATE,
    RECOMMENDED_SENTINEL_BASELINE_DOW_MIN_SAMPLES,
    RECOMMENDED_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT,
    SENTINEL_OCCUPANCY_ARMED_STATES,
)
from custom_components.home_generative_agent.snapshot.schema import entity_last_heard

from .baseline import (
    evaluate_baseline_deviation,
    evaluate_time_of_day_anomaly,
    is_attended_appliance,
)
from .models import (
    APPLIANCE_AWAY_EVIDENCE_KEY,
    SEVERITY_RANK,
    AnomalyFinding,
    Severity,
    build_anomaly_id,
    hashable_evidence,
    is_appliance_away,
    unknown_person_sighting_is_actionable,
)
from .power_units import is_power_unit, watts_per_unit
from .proposal_templates import (
    ALARM_AWAY_ARMED_STATES,
    SUPPORTED_TEMPLATES,
    alarm_mismatch_suggested_actions,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from datetime import datetime

    from custom_components.home_generative_agent.snapshot.schema import (
        CameraActivity,
        FullStateSnapshot,
        SnapshotEntity,
    )

LOGGER = logging.getLogger(__name__)

# How much of a rule's missing sensor IDs one warning shows (#960). The IDs
# are stored rule parameters a model proposed, so they are capped and quoted.
_UNRESOLVED_ID_MAX_CHARS = 100
_UNRESOLVED_IDS_SHOWN = 10

# Evidence a low-battery finding shows but does not hash into its anomaly id.
# The id marks which sensors are low. Hashing the readings gave one low battery
# a new id at every 1% it lost, and whenever another listed sensor changed its
# reading or dropped off the network, so the pending prompt never held.
_LOW_BATTERY_UNHASHED_EVIDENCE = frozenset({"sensor_states", "sensor_levels"})
# Shown in place of a skipped phone's stale level in a low-battery alert.
_CHARGING_STATE = "charging"
# States a low-battery rule waits out: the sensor may read again (#1064).
_LOW_BATTERY_TRANSIENT_STATES = frozenset({"unavailable", "unknown"})
# How long a listed battery sensor may stay unavailable or unknown before the
# rule says in the log that it is not being checked (#1082).
_LOW_BATTERY_UNREADABLE_WARN_AFTER = timedelta(hours=24)
# Kinds of unreadable battery sensor, the second part of an unreadable_log key.
_UNREADABLE_NOT_A_NUMBER = "not_a_number"
_UNREADABLE_FOR_LONG = "unreadable_for_long"

_SEVERITIES = {"low", "medium", "high"}
# HA covers report "open"/"closed" rather than binary_sensor's "on"/"off";
# both count as an open entry (issue #504 adversarial review).
_OPEN_ENTRY_STATES = frozenset({"on", "open"})
# What a duration rule treats as a lock or entry of the house: these device
# classes ("lock" is a binary_sensor that is on when unlocked), or a
# binary_sensor/cover whose id names a door, window or entry, which is how
# proposal_templates picks the entity for "entry open too long".
_ENTRY_DEVICE_CLASSES = frozenset({"door", "window", "opening", "garage_door", "lock"})
_ENTRY_ID_TOKENS = ("door", "window", "entry")
_ENTRY_STATES_KEY = frozenset({"entry_states"})


@dataclass
class RuleSensorLogs:
    """
    The engine's record of rules it has logged as unable to check a sensor.

    *unresolved* holds rules that name an entity with no state (#960, #1224),
    *unreadable* low-battery rules with a sensor they cannot read (#1082).
    Pass them to evaluate_dynamic_rules as unresolved_log and unreadable_log.
    """

    unresolved: dict[str, tuple[str, ...]] = field(default_factory=dict)
    unreadable: dict[tuple[str, str], tuple[str, ...]] = field(default_factory=dict)

    def clear(self) -> None:
        """Forget every rule, as when no dynamic rule is left."""
        self.unresolved.clear()
        self.unreadable.clear()


@dataclass
class _UnreadableRun:
    """What one run saw of low-battery rules' sensors (#1082)."""

    # Low-battery rules evaluated this run, even those stopped by a sensor
    # with no state: their record is kept, not forgotten.
    rules: set[str] = field(default_factory=set)
    # Sensors with a reading, by rule: these leave the record.
    readable: dict[str, set[str]] = field(default_factory=dict)
    # Sensors each rule lists now, for rules that resolved: a sensor taken
    # out of a rule leaves its record.
    listed: dict[str, set[str]] = field(default_factory=dict)
    # Sensors that cannot be checked, by (rule, kind).
    unreadable: dict[tuple[str, str], set[str]] = field(default_factory=dict)


def _away_vehicle(entity: SnapshotEntity) -> bool:
    """
    Return True for an entity on a device whose GPS tracker is away from home.

    A car's door, window, lid or lock while the car is out is not a way into
    the house, so the entry and lock templates skip it (#1088, #1089), even
    for a rule approved for that one entity. Parked at home, it still alerts.
    """
    if not entity.get("device_away_from_home"):
        return False
    LOGGER.debug(
        "Skipping %s: its device's GPS tracker is away from home.",
        entity.get("entity_id"),
    )
    return True


def evaluate_dynamic_rules(  # noqa: PLR0913
    snapshot: FullStateSnapshot,
    rules: Iterable[dict[str, Any]],
    baselines: dict[str, dict[str, float]] | None = None,
    dow_data: dict[str, dict[str, tuple[float, int]]] | None = None,
    dow_min_samples: int = RECOMMENDED_SENTINEL_BASELINE_DOW_MIN_SAMPLES,
    global_drift_pct: float = RECOMMENDED_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT,
    unresolved_log: dict[str, tuple[str, ...]] | None = None,
    unreadable_log: dict[tuple[str, str], tuple[str, ...]] | None = None,
    away_since: datetime | None = None,
) -> list[AnomalyFinding]:
    """
    Evaluate generated rules deterministically.

    *away_since* is when the caller first saw the home empty on this trip. It
    makes an appliance left running one anomaly per trip (#1270).

    *unresolved_log* is the caller's record of rules that name an entity
    with no state, ``{rule_id: missing entity IDs}``. The Sentinel engine passes
    its own, and each such rule is then logged once while it stays that way
    (#960). Without it nothing is logged or recorded, which is what a preview
    of a rule that is not active yet needs.

    *unreadable_log* does the same for low-battery rules that list a sensor
    they cannot check (#1082), ``{(rule_id, kind): sensor IDs}``: one whose
    state is text that is no level, or one that has been unavailable, unknown
    or not finite for a day. Each such sensor is logged once.

    *baselines* is an optional mapping ``{entity_id: {metric: float}}``
    populated by ``SentinelBaselineUpdater``.  When ``None``, baseline-driven
    templates (``baseline_deviation``, ``time_of_day_anomaly``) return empty
    lists silently.

    *dow_data* is an optional mapping ``{entity_id: {metric_key: (value, count)}}``
    for DOW (day-of-week) per-slot baselines.  When provided, ``time_of_day_anomaly``
    rules use a weighted blend of the DOW mean and the global hourly mean.
    """
    _baselines: dict[str, dict[str, float]] = baselines or {}
    entity_map = {entity["entity_id"]: entity for entity in snapshot["entities"]}
    camera_map = {
        activity["camera_entity_id"]: activity
        for activity in snapshot["camera_activity"]
    }
    run_unresolved: dict[str, set[str]] = {}
    run_unreadable = _UnreadableRun()
    try:
        now = dt_util.parse_datetime(snapshot["derived"]["now"]) or dt_util.utcnow()
    except (KeyError, TypeError, ValueError):
        # Only the low-battery check needs it here; templates that read the
        # time parse it themselves.
        now = dt_util.utcnow()
    template_evaluators = {
        "alarm_disarmed_open_entry": lambda rule: _eval_alarm_disarmed_open_entry(
            snapshot, rule, entity_map
        ),
        LOW_BATTERY_SENSORS_TEMPLATE: lambda rule: _eval_low_battery_sensors(
            rule, entity_map, run_unresolved, run_unreadable, now
        ),
        "motion_detected_at_night_while_alarm_disarmed": (
            lambda rule: _eval_motion_detected_at_night_while_alarm_disarmed(
                snapshot, rule, entity_map
            )
        ),
        "motion_detected_at_night_while_away": (
            lambda rule: _eval_motion_while_away_common(
                snapshot, rule, entity_map, require_night=True
            )
        ),
        "motion_detected_while_away": (
            lambda rule: _eval_motion_while_away_common(
                snapshot, rule, entity_map, require_night=False
            )
        ),
        "motion_while_alarm_disarmed_and_home_present": (
            lambda rule: _eval_motion_while_alarm_disarmed_and_home_present(
                snapshot, rule, entity_map
            )
        ),
        "open_any_window_at_night_while_away": (
            lambda rule: _eval_open_any_window_at_night_while_away(
                snapshot, rule, entity_map
            )
        ),
        "unlocked_lock_when_home": lambda rule: _eval_unlocked_lock_when_home(
            snapshot, rule, entity_map
        ),
        "open_entry_when_home": lambda rule: _eval_open_entry_with_context(
            snapshot,
            rule,
            entity_map,
            require_home=True,
            require_away=False,
            require_night=False,
        ),
        "open_entry_while_away": lambda rule: _eval_open_entry_with_context(
            snapshot,
            rule,
            entity_map,
            require_home=False,
            require_away=True,
            require_night=False,
        ),
        "open_entry_at_night_when_home": lambda rule: _eval_open_entry_with_context(
            snapshot,
            rule,
            entity_map,
            require_home=True,
            require_away=False,
            require_night=True,
        ),
        "open_entry_at_night_while_away": lambda rule: _eval_open_entry_with_context(
            snapshot,
            rule,
            entity_map,
            require_home=False,
            require_away=True,
            require_night=True,
        ),
        # Presence-agnostic night template (issue #504): fires whenever an
        # entry is open at night, regardless of occupancy.
        "open_entry_at_night": lambda rule: _eval_open_entry_with_context(
            snapshot,
            rule,
            entity_map,
            require_home=False,
            require_away=False,
            require_night=True,
        ),
        "motion_without_camera_activity": (
            lambda rule: _eval_motion_without_camera_activity(
                snapshot, rule, entity_map, camera_map
            )
        ),
        "unknown_person_camera_no_home": (
            lambda rule: _eval_unknown_person_camera_no_home(snapshot, rule, camera_map)
        ),
        "unknown_person_camera_when_home": (
            lambda rule: _eval_unknown_person_camera_when_home(
                snapshot, rule, camera_map
            )
        ),
        "unavailable_sensors_while_home": (
            lambda rule: _eval_unavailable_sensors_while_home(
                snapshot, rule, entity_map, run_unresolved
            )
        ),
        "unavailable_sensors": lambda rule: _eval_unavailable_sensors(
            snapshot, rule, entity_map, run_unresolved
        ),
        # Issue #265 — baseline-driven detectors
        "baseline_deviation": (
            lambda rule: evaluate_baseline_deviation(snapshot, rule, _baselines)
        ),
        "time_of_day_anomaly": (
            lambda rule: evaluate_time_of_day_anomaly(
                snapshot,
                rule,
                _baselines,
                dow_data=dow_data,
                dow_min_samples=dow_min_samples,
                global_drift_pct=global_drift_pct,
            )
        ),
        # Flexible templates
        "unlocked_lock_while_away": lambda rule: _eval_unlocked_lock_while_away(
            snapshot, rule, entity_map
        ),
        "alarm_state_mismatch": lambda rule: _eval_alarm_state_mismatch(
            snapshot, rule, entity_map
        ),
        "entity_state_duration": lambda rule: _eval_entity_state_duration(
            snapshot, rule, entity_map
        ),
        "sensor_threshold_condition": lambda rule: _eval_sensor_threshold_condition(
            snapshot, rule, entity_map, away_since
        ),
        "entity_staleness": lambda rule: _eval_entity_staleness(
            snapshot, rule, entity_map
        ),
        "network_client_present_when": lambda rule: _eval_network_client_when(
            snapshot, rule, present=True
        ),
        "network_client_absent_when": lambda rule: _eval_network_client_when(
            snapshot, rule, present=False
        ),
        "network_posture_equals": lambda rule: _eval_network_posture_equals(
            snapshot, rule
        ),
        "multiple_entries_open_count": lambda rule: _eval_multiple_entries_open_count(
            snapshot, rule, entity_map
        ),
    }

    findings: list[AnomalyFinding] = []
    for rule in rules:
        template_id = str(rule.get("template_id", ""))
        if template_id not in SUPPORTED_TEMPLATES:
            LOGGER.debug("Skipping unsupported dynamic template: %s", template_id)
            continue
        evaluator = template_evaluators.get(template_id)
        if evaluator is None:
            continue
        _note_missing_entities(rule, template_id, entity_map, run_unresolved)
        findings.extend(evaluator(rule))
    if unresolved_log is not None:
        _report_unresolved_sensors(unresolved_log, run_unresolved)
    if unreadable_log is not None:
        _report_unreadable_battery_sensors(unreadable_log, run_unreadable)
    # Overlapping night + day away-motion rules on the same sensors emit two
    # findings for a night motion event. Deduplicating HERE was tried and
    # reverted (issue #518 verification round 5): the evaluator runs before
    # snooze/exclusion/pending-prompt suppression, so dropping the day
    # finding while the night rule is snoozed silently loses the alert
    # entirely. Both are returned; the correlator groups findings that share
    # a triggering entity, so they go out as one alert (#963).
    return findings


def evaluate_dynamic_rule(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    baselines: dict[str, dict[str, float]] | None = None,
) -> list[AnomalyFinding]:
    """Evaluate a single generated rule deterministically."""
    return evaluate_dynamic_rules(snapshot, [rule], baselines=baselines)


def _eval_alarm_disarmed_open_entry(
    _snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
) -> list[AnomalyFinding]:
    params = _rule_params(rule)
    alarm_id = params.get("alarm_entity_id")
    entry_ids = params.get("entry_entity_ids")
    if not alarm_id or not isinstance(entry_ids, list):
        return []
    alarm = entity_map.get(alarm_id)
    if not alarm or alarm.get("state") != "disarmed":
        return []

    findings: list[AnomalyFinding] = []
    for entry_id in entry_ids:
        entry = entity_map.get(entry_id)
        if not entry or entry.get("state") not in _OPEN_ENTRY_STATES:
            continue
        if _away_vehicle(entry):
            continue
        evidence = {
            "rule_id": rule.get("rule_id"),
            "template_id": rule.get("template_id"),
            "alarm_entity_id": alarm_id,
            "entry_entity_id": entry_id,
            "entry_state": entry.get("state"),
            "alarm_state": alarm.get("state"),
            "entry_last_changed": entry.get("last_changed"),
            "alarm_last_changed": alarm.get("last_changed") or None,
        }
        findings.append(_build_finding(rule, [alarm_id, entry_id], evidence))
    return findings


def _eval_motion_while_alarm_disarmed_and_home_present(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
) -> list[AnomalyFinding]:
    params = _rule_params(rule)
    alarm_id = params.get("alarm_entity_id")
    motion_ids = params.get("motion_entity_ids")
    home_ids = params.get("home_entity_ids")
    if (
        not alarm_id
        or not isinstance(motion_ids, list)
        or not motion_ids
        or not isinstance(home_ids, list)
        or not home_ids
    ):
        return []

    alarm = entity_map.get(alarm_id)
    if alarm is None or alarm.get("state") != "disarmed":
        return []

    motion_entities = _resolve_required_entities(motion_ids, entity_map)
    home_entities = _resolve_required_entities(home_ids, entity_map)
    if motion_entities is None or home_entities is None:
        return []

    if any(motion.get("state") != "on" for motion in motion_entities):
        return []

    # A person in a zone inside the home zone is home (#1140).
    people_home = set(snapshot["derived"].get("people_home") or ())
    if any(
        home_entity.get("state") != "home"
        and home_entity.get("entity_id") not in people_home
        for home_entity in home_entities
    ):
        return []

    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "alarm_entity_id": alarm_id,
        "alarm_state": alarm.get("state"),
        "motion_entity_ids": list(motion_ids),
        "motion_states": {
            motion_id: motion.get("state")
            for motion_id, motion in zip(motion_ids, motion_entities, strict=False)
        },
        "home_entity_ids": list(home_ids),
        "home_states": {
            home_id: home_entity.get("state")
            for home_id, home_entity in zip(home_ids, home_entities, strict=False)
        },
    }
    return [_build_finding(rule, [alarm_id, *motion_ids, *home_ids], evidence)]


def _eval_motion_detected_at_night_while_alarm_disarmed(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
) -> list[AnomalyFinding]:
    params = _rule_params(rule)
    alarm_id = params.get("alarm_entity_id")
    motion_ids = params.get("motion_entity_ids")
    required_ids = params.get("required_entity_ids", [])
    if (
        not alarm_id
        or not isinstance(motion_ids, list)
        or not motion_ids
        or not isinstance(required_ids, list)
    ):
        return []

    if not snapshot["derived"]["is_night"]:
        return []

    alarm = entity_map.get(alarm_id)
    if alarm is None or alarm.get("state") != "disarmed":
        return []

    motion_entities = _resolve_required_entities(motion_ids, entity_map)
    required_entities = _resolve_required_entities(required_ids, entity_map)
    if motion_entities is None or required_entities is None:
        return []

    if not any(motion.get("state") == "on" for motion in motion_entities):
        return []

    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "is_night": snapshot["derived"]["is_night"],
        "alarm_entity_id": alarm_id,
        "alarm_state": alarm.get("state"),
        "motion_entity_ids": list(motion_ids),
        "motion_states": {
            motion_id: motion.get("state")
            for motion_id, motion in zip(motion_ids, motion_entities, strict=False)
        },
        "required_entity_ids": list(required_ids),
        "required_states": {
            required_id: required_entity.get("state")
            for required_id, required_entity in zip(
                required_ids, required_entities, strict=False
            )
        },
    }
    return [_build_finding(rule, [alarm_id, *motion_ids, *required_ids], evidence)]


def _eval_motion_while_away_common(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
    *,
    require_night: bool,
) -> list[AnomalyFinding]:
    """
    Motion while nobody is home, optionally gated to night hours.

    Shared by ``motion_detected_at_night_while_away`` (issue #516,
    ``require_night=True``) and ``motion_detected_while_away`` (issue #518,
    ``require_night=False``). The day-agnostic variant omits ``is_night``
    from the evidence so a finding that persists across the night boundary
    keeps a stable anomaly ID.
    """
    params = _rule_params(rule)
    motion_ids = params.get("motion_entity_ids")
    if not isinstance(motion_ids, list) or not motion_ids:
        return []

    if require_night and not snapshot["derived"]["is_night"]:
        return []
    if snapshot["derived"]["anyone_home"]:
        return []

    # Any-of semantics: resolve per entity rather than all-or-nothing — a
    # renamed or removed sensor must not silently disable the remaining
    # sensors (issue #516 cross-model review). Fails closed only when no
    # configured sensor resolves in the snapshot.
    resolved: dict[str, SnapshotEntity] = {}
    unresolved: list[str] = []
    for motion_id in motion_ids:
        entity = entity_map.get(motion_id) if isinstance(motion_id, str) else None
        if entity is None:
            unresolved.append(str(motion_id))
        else:
            resolved[motion_id] = entity
    if not resolved:
        return []

    # Only sensors actually reporting motion are triggering entities: the
    # engine's exclusion filter drops a finding when ANY triggering entity
    # is user-excluded, so listing an idle sensor would let its exclusion
    # silently kill a genuine alert from the sensor that fired (issue #518
    # Codex P1; applies to the night template too). Notifications name the
    # first sensor reporting motion (models.motion_subject, #731).
    triggering = [
        motion_id
        for motion_id, motion in resolved.items()
        if motion.get("state") == "on"
    ]
    if not triggering:
        return []

    evidence: dict[str, Any] = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
    }
    if require_night:
        # Keyed in this position so existing night-template findings keep
        # their anomaly IDs (build_anomaly_id hashes evidence in insertion
        # order).
        evidence["is_night"] = snapshot["derived"]["is_night"]
    evidence.update(
        {
            "anyone_home": snapshot["derived"]["anyone_home"],
            "motion_entity_ids": [str(motion_id) for motion_id in motion_ids],
            "motion_states": {
                motion_id: motion.get("state") for motion_id, motion in resolved.items()
            },
            "unresolved_entity_ids": unresolved,
        }
    )
    if (
        not require_night
        and snapshot["derived"]["is_night"]
        and str(rule.get("severity") or "low") == "low"
    ):
        # Night motion while away carries at least the night template's
        # severity judgment: the recommended quiet-hours config suppresses
        # "low" overnight, which would otherwise mute the flagship 2am
        # intrusion signal for users whose only motion coverage is this
        # day-agnostic rule (issue #518 red-team review). A floor, not an
        # override — a user-configured "high" is preserved. Severity is not
        # hashed into the anomaly ID, so finding identity stays stable
        # across the night boundary.
        rule = {**rule, "severity": "medium"}
    return [_build_finding(rule, triggering, evidence)]


def _eval_unlocked_lock_when_home(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
) -> list[AnomalyFinding]:
    if not snapshot["derived"]["anyone_home"]:
        return []
    params = _rule_params(rule)
    lock_id = params.get("lock_entity_id")
    if not lock_id:
        return []
    lock = entity_map.get(lock_id)
    if not lock or lock.get("state") != "unlocked" or _away_vehicle(lock):
        return []
    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "lock_entity_id": lock_id,
        "lock_state": lock.get("state"),
        "anyone_home": snapshot["derived"]["anyone_home"],
        "last_changed": lock.get("last_changed") or None,
    }
    return [_build_finding(rule, [lock_id], evidence)]


def _eval_motion_without_camera_activity(
    _snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
    camera_map: Mapping[str, CameraActivity],
) -> list[AnomalyFinding]:
    params = _rule_params(rule)
    motion_ids = params.get("motion_entity_ids")
    camera_id = params.get("camera_entity_id")
    if not camera_id or not isinstance(motion_ids, list):
        return []
    camera = camera_map.get(camera_id)
    if not camera or camera.get("last_activity"):
        return []

    findings: list[AnomalyFinding] = []
    for motion_id in motion_ids:
        motion = entity_map.get(motion_id)
        if not motion or motion.get("state") != "on":
            continue
        evidence = {
            "rule_id": rule.get("rule_id"),
            "template_id": rule.get("template_id"),
            "motion_entity_id": motion_id,
            "motion_state": motion.get("state"),
            "camera_entity_id": camera_id,
            "camera_last_activity": camera.get("last_activity"),
            "last_changed": motion.get("last_changed"),
        }
        findings.append(_build_finding(rule, [motion_id, camera_id], evidence))
    return findings


def _unknown_person_camera_evidence(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    params: dict[str, Any],
    camera_id: str,
    camera: CameraActivity,
) -> dict[str, Any]:
    return {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "camera_entity_id": camera_id,
        "camera_selector": params.get("camera_selector"),
        "area": camera.get("area"),
        "last_activity": camera.get("last_activity"),
        "recognition_last_event": camera.get("recognition_last_event"),
        "recognized_people": list(camera.get("recognized_people") or []),
        "motion_entities": camera.get("motion_entities", []),
        "vmd_entities": camera.get("vmd_entities", []),
        "anyone_home": snapshot["derived"]["anyone_home"],
        "is_night": snapshot["derived"]["is_night"],
    }


def _eval_unknown_person_camera_no_home(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    camera_map: Mapping[str, CameraActivity],
) -> list[AnomalyFinding]:
    if snapshot["derived"]["anyone_home"]:
        return []
    params = _rule_params(rule)
    generated_at = snapshot["generated_at"]
    findings: list[AnomalyFinding] = []
    for camera_id, camera in _iter_target_cameras(params, camera_map):
        # Fresh, unaccompanied stranger sighting — see the models helper for
        # the full predicate rationale.
        if not unknown_person_sighting_is_actionable(camera, generated_at):
            continue
        evidence = _unknown_person_camera_evidence(
            snapshot, rule, params, camera_id, camera
        )
        findings.append(_build_finding(rule, [camera_id], evidence))
    return findings


def _eval_unknown_person_camera_when_home(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    camera_map: Mapping[str, CameraActivity],
) -> list[AnomalyFinding]:
    if not snapshot["derived"]["anyone_home"]:
        return []
    params = _rule_params(rule)
    generated_at = snapshot["generated_at"]
    findings: list[AnomalyFinding] = []
    for camera_id, camera in _iter_target_cameras(params, camera_map):
        # Fresh, unaccompanied stranger sighting — see the models helper for
        # the full predicate rationale.
        if not unknown_person_sighting_is_actionable(camera, generated_at):
            continue
        evidence = _unknown_person_camera_evidence(
            snapshot, rule, params, camera_id, camera
        )
        findings.append(_build_finding(rule, [camera_id], evidence))
    return findings


def _iter_target_cameras(
    params: dict[str, Any],
    camera_map: Mapping[str, CameraActivity],
) -> list[tuple[str, CameraActivity]]:
    camera_id = params.get("camera_entity_id")
    if isinstance(camera_id, str) and camera_id:
        camera = camera_map.get(camera_id)
        if camera is None:
            return []
        return [(camera_id, camera)]
    if params.get("camera_selector") == "any":
        return list(camera_map.items())
    return []


def _eval_unavailable_sensors_while_home(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
    unresolved: dict[str, set[str]],
) -> list[AnomalyFinding]:
    params = _rule_params(rule)
    sensor_ids = params.get("sensor_entity_ids")
    if not isinstance(sensor_ids, list):
        return []

    # Before the presence check, so a rule that cannot fire is reported while
    # the home is empty too, and is not reported afresh at every return.
    resolved = _resolve_listed_sensors(rule, sensor_ids, entity_map, unresolved)
    if resolved is None or not snapshot["derived"]["anyone_home"]:
        return []
    resolved_sensor_ids, required_entities = resolved

    findings: list[AnomalyFinding] = []
    for sensor_id, sensor in zip(resolved_sensor_ids, required_entities, strict=False):
        if sensor.get("state") != "unavailable":
            continue
        evidence = {
            "rule_id": rule.get("rule_id"),
            "template_id": rule.get("template_id"),
            "sensor_entity_id": sensor_id,
            "sensor_state": sensor.get("state"),
            "anyone_home": snapshot["derived"]["anyone_home"],
            "last_changed": sensor.get("last_changed"),
        }
        findings.append(_build_finding(rule, [sensor_id], evidence))
    return findings


def _eval_unavailable_sensors(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
    unresolved: dict[str, set[str]],
) -> list[AnomalyFinding]:
    params = _rule_params(rule)
    sensor_ids = params.get("sensor_entity_ids")
    if not isinstance(sensor_ids, list):
        return []

    resolved = _resolve_listed_sensors(rule, sensor_ids, entity_map, unresolved)
    if resolved is None:
        return []
    resolved_sensor_ids, required_entities = resolved

    if not required_entities:
        return []
    if any(entity.get("state") != "unavailable" for entity in required_entities):
        return []

    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "sensor_entity_ids": resolved_sensor_ids,
        "sensor_states": {
            sensor_id: entity.get("state")
            for sensor_id, entity in zip(
                resolved_sensor_ids, required_entities, strict=False
            )
        },
        "anyone_home": snapshot["derived"]["anyone_home"],
    }
    return [_build_finding(rule, resolved_sensor_ids, evidence)]


def _eval_low_battery_sensors(
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
    unresolved: dict[str, set[str]],
    unreadable: _UnreadableRun,
    now: datetime,
) -> list[AnomalyFinding]:
    """
    Fire when a listed battery sensor reads at or below the threshold.

    A sensor with no usable reading ("unavailable", "unknown", text, "nan")
    is left out and the rest are still checked: a dead battery is a common reason for
    a sensor to drop off the network, which is when the others most need
    watching (#1064). A sensor with no state at all keeps the whole rule from
    firing, as it does for the unavailable-sensors rules, and is reported.

    A sensor that is left out is noted in *unreadable* for the caller to
    report (#1082) when it will not read again by waiting: its state is some
    other text ("locked", "low"), or it has been unavailable, unknown or a
    number that is not finite ("nan", "inf") for a day.
    """
    params = _rule_params(rule)
    sensor_ids = params.get("sensor_entity_ids")
    if not isinstance(sensor_ids, list) or not sensor_ids:
        return []

    rule_id = str(rule.get("rule_id"))
    unreadable.rules.add(rule_id)
    resolved = _resolve_listed_sensors(rule, sensor_ids, entity_map, unresolved)
    if resolved is None:
        # Still note who reads a number, so a sensor that recovers while
        # another one has no state leaves the record.
        unreadable.readable[rule_id] = {
            resolved_id
            for sensor_id in sensor_ids
            if (resolved_id := _resolve_sensor_entity_id(sensor_id, entity_map))
            and _battery_reading(entity_map[resolved_id].get("state")) is not None
        }
        return []
    resolved_ids, entities = resolved
    unreadable.listed[rule_id] = set(resolved_ids)

    threshold = _coerce_float(params.get("threshold"), default=40.0)
    readings: dict[str, float] = {}
    states: dict[str, Any] = {}
    for sensor_id, entity in zip(resolved_ids, entities, strict=True):
        states[sensor_id] = entity.get("state")
        value = _battery_reading(entity.get("state"))
        if value is not None:
            readings[sensor_id] = value
            continue
        kind = _unreadable_battery_kind(
            entity, now, number=_coerce_optional_float(entity.get("state"))
        )
        if kind is not None:
            unreadable.unreadable.setdefault((rule_id, kind), set()).add(sensor_id)
    unreadable.readable[rule_id] = set(readings)

    by_id = dict(zip(resolved_ids, entities, strict=True))
    low_ids = [sensor_id for sensor_id, value in readings.items() if value <= threshold]
    charging = {
        sensor_id for sensor_id in low_ids if _charging_device(by_id[sensor_id])
    }
    triggering_ids = [sensor_id for sensor_id in low_ids if sensor_id not in charging]
    if not triggering_ids:
        return []

    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "sensor_entity_ids": resolved_ids,
        # A charging phone's stale level stays out of what the explanation
        # reads, so another sensor's alert does not call the phone low.
        "sensor_states": {
            k: _CHARGING_STATE if k in charging else v for k, v in states.items()
        },
        "sensor_levels": {k: v for k, v in readings.items() if k not in charging},
        "threshold": threshold,
    }
    return [
        _build_finding(
            rule, triggering_ids, evidence, unhashed=_LOW_BATTERY_UNHASHED_EVIDENCE
        )
    ]


def _charging_device(entity: SnapshotEntity) -> bool:
    """
    Return True for a battery sensor on a device that reports it is charging.

    A phone's app sends a new level only now and then, so the last one can sit
    well below the charge the phone has gained since it was plugged in: a
    35% reading 20 minutes into charging alerted at 67%. A phone whose app
    says it is charging or full is not low (the low-battery rules skip it).
    """
    if not entity.get("device_charging"):
        return False
    LOGGER.debug(
        "Skipping %s: its device reports it is charging.", entity.get("entity_id")
    )
    return True


def _battery_reading(state: Any) -> float | None:
    """Return a battery state as a finite number, or None if it is none."""
    value = _coerce_optional_float(state)
    return value if value is not None and math.isfinite(value) else None


def _unreadable_battery_kind(
    entity: SnapshotEntity, now: datetime, *, number: float | None
) -> str | None:
    """
    Say why a battery sensor with no reading will not be checked, if it won't.

    *number* is the state read as a number, if it is one (here: not finite).
    None for a sensor that is unavailable, unknown or not finite for less than
    a day, or since a time that cannot be read: it is skipped quietly, as it
    may read again. The clock restarts when Home Assistant restarts and
    whenever the state changes.
    """
    if number is None and entity.get("state") not in _LOW_BATTERY_TRANSIENT_STATES:
        return _UNREADABLE_NOT_A_NUMBER
    try:
        since = dt_util.parse_datetime(str(entity.get("last_changed") or ""))
        if since is None or now - since < _LOW_BATTERY_UNREADABLE_WARN_AFTER:
            return None
    except (TypeError, ValueError):
        # An impossible date, or one with no time zone, must not stop the
        # run and silence every other rule with it.
        return None
    return _UNREADABLE_FOR_LONG


def _report_unreadable_battery_sensors(
    logged: dict[tuple[str, str], tuple[str, ...]], run: _UnreadableRun
) -> None:
    """
    Log each sensor a low-battery rule cannot check, once while that lasts.

    A sensor is named once, when it joins its rule's record, and stays there
    until it reads a number, is taken out of the rule or its rule leaves the
    run; then it is reported again if it stops reading again. Dropping off
    the network for a while, failing in the other way (text, then unavailable
    for a day), or the rule being stopped by another sensor with no state
    (#960) does not make it a new one.
    """
    kept: dict[tuple[str, str], set[str]] = {}
    for (rule_id, kind), sensor_ids in logged.items():
        if rule_id not in run.rules:
            continue
        still = set(sensor_ids) - run.readable.get(rule_id, set())
        if rule_id in run.listed:
            still &= run.listed[rule_id]
        if still:
            kept[(rule_id, kind)] = still
    for (rule_id, kind), sensor_ids in sorted(run.unreadable.items()):
        named: set[str] = set()
        for (other_rule, other_kind), other_ids in kept.items():
            if other_rule == rule_id:
                named |= other_ids
                if other_kind != kind:
                    other_ids.difference_update(sensor_ids)
        added = sorted(sensor_ids - named)
        kept[(rule_id, kind)] = kept.get((rule_id, kind), set()) | sensor_ids
        if not added:
            continue
        shown = ", ".join(
            repr(sensor_id[:_UNRESOLVED_ID_MAX_CHARS])
            for sensor_id in added[:_UNRESOLVED_IDS_SHOWN]
        )
        if len(added) > _UNRESOLVED_IDS_SHOWN:
            shown += f" and {len(added) - _UNRESOLVED_IDS_SHOWN} more"
        if kind == _UNREADABLE_NOT_A_NUMBER:
            LOGGER.warning(
                "Sentinel low-battery rule %r does not check %s: its state is "
                "not a battery level, so it cannot read low. The rule still "
                "checks its other sensors. If the state stays like this, "
                "deactivate the rule in the Sentinel card and approve a new "
                "one for the battery level sensors (#1082).",
                rule_id[:_UNRESOLVED_ID_MAX_CHARS],
                shown,
            )
        else:
            LOGGER.warning(
                "Sentinel low-battery rule %r has not checked %s for a day or "
                "more: the sensor is unavailable, unknown or reports no "
                "finite number, which can mean its battery is dead. The rule "
                "still checks its other sensors and checks this one again once "
                "it reads. An unavailable-sensors rule for it alerts while it "
                "is unavailable; for one stuck at unknown, an entity-staleness "
                "rule can alert (#1082).",
                rule_id[:_UNRESOLVED_ID_MAX_CHARS],
                shown,
            )
    logged.clear()
    logged.update({key: tuple(sorted(ids)) for key, ids in kept.items() if ids})


def _resolve_sensor_entity_id(
    sensor_id: Any, entity_map: Mapping[str, SnapshotEntity]
) -> str | None:
    if not isinstance(sensor_id, str) or not sensor_id:
        return None
    if sensor_id in entity_map:
        return sensor_id
    if "." in sensor_id:
        return None
    for candidate in (f"sensor.{sensor_id}", f"binary_sensor.{sensor_id}"):
        if candidate in entity_map:
            return candidate
    return None


def _resolve_listed_sensors(
    rule: dict[str, Any],
    sensor_ids: list[Any],
    entity_map: Mapping[str, SnapshotEntity],
    unresolved: dict[str, set[str]],
) -> tuple[list[str], list[SnapshotEntity]] | None:
    """
    Resolve every sensor a rule lists, or none of them.

    One listed sensor with no state (renamed, re-paired under a new ID,
    disabled, removed) keeps the whole rule from firing; that is deliberate.
    It used to do so with nothing said, so an approved rule could be dead for
    good and nobody knew (#960). The missing sensors are noted in
    *unresolved* under the rule's ID for the caller to report.
    """
    resolved_ids: list[str] = []
    entities: list[SnapshotEntity] = []
    missing: list[str] = []
    for sensor_id in sensor_ids:
        resolved_id = _resolve_sensor_entity_id(sensor_id, entity_map)
        if resolved_id is None:
            missing.append(str(sensor_id))
            continue
        resolved_ids.append(resolved_id)
        entities.append(entity_map[resolved_id])
    if not missing:
        return resolved_ids, entities
    # An ID that is not text (an old or hand-edited store) is still reported.
    unresolved.setdefault(str(rule.get("rule_id")), set()).update(missing)
    return None


# The params that name the entities a rule reads, per template (#1224). The
# sensor-list templates are not here: _resolve_listed_sensors notes theirs,
# with its own reading of an ID that has no domain. Templates that name no
# entity (any open window, any camera, the network ones) have nothing to lose.
_ENTRY_PARAMS = ("entry_entity_ids",)
_MOTION_PARAMS = ("motion_entity_ids",)
_RULE_ENTITY_PARAMS: dict[str, tuple[str, ...]] = {
    "alarm_disarmed_open_entry": ("alarm_entity_id", "entry_entity_ids"),
    "motion_detected_at_night_while_alarm_disarmed": (
        "alarm_entity_id",
        "motion_entity_ids",
        "required_entity_ids",
    ),
    "motion_detected_at_night_while_away": _MOTION_PARAMS,
    "motion_detected_while_away": _MOTION_PARAMS,
    "motion_while_alarm_disarmed_and_home_present": (
        "alarm_entity_id",
        "motion_entity_ids",
        "home_entity_ids",
    ),
    "open_entry_when_home": _ENTRY_PARAMS,
    "open_entry_while_away": _ENTRY_PARAMS,
    "open_entry_at_night": _ENTRY_PARAMS,
    "open_entry_at_night_when_home": _ENTRY_PARAMS,
    "open_entry_at_night_while_away": _ENTRY_PARAMS,
    "unlocked_lock_when_home": ("lock_entity_id",),
    "unlocked_lock_while_away": ("lock_entity_id",),
    "motion_without_camera_activity": ("motion_entity_ids", "camera_entity_id"),
    "unknown_person_camera_no_home": ("camera_entity_id",),
    "unknown_person_camera_when_home": ("camera_entity_id",),
    "baseline_deviation": ("entity_id",),
    "time_of_day_anomaly": ("entity_id",),
    "alarm_state_mismatch": ("alarm_entity_id",),
    "entity_state_duration": ("entity_id",),
    "sensor_threshold_condition": ("sensor_entity_id",),
    "entity_staleness": ("entity_id",),
    "multiple_entries_open_count": _ENTRY_PARAMS,
}


def _note_missing_entities(
    rule: dict[str, Any],
    template_id: str,
    entity_map: Mapping[str, SnapshotEntity],
    unresolved: dict[str, set[str]],
) -> None:
    """
    Note the entities a rule names that Home Assistant has no state for.

    The evaluators look an entity up and return nothing, or skip it, when it
    is not in the snapshot, so a rule whose lock, sensor or camera was
    renamed, re-paired, disabled or removed after approval went quiet with
    nothing said (#1224). This runs beside the evaluator, not in it: a rule
    that only applies at night or while away is then reported at any hour,
    and the hour the Repairs notice waits is not restarted each morning.

    The snapshot holds every entity with a state, cameras included, so one
    lookup serves every kind.
    """
    param_names = _RULE_ENTITY_PARAMS.get(template_id)
    if param_names is None:
        return
    params = _rule_params(rule)
    missing: set[str] = set()
    for name in param_names:
        value = params.get(name)
        if (
            name == "camera_entity_id"
            and not isinstance(value, str)
            and params.get("camera_selector") == "any"
        ):
            # _iter_target_cameras reads this as a rule for any camera.
            continue
        for entity_id in value if isinstance(value, list) else [value]:
            if entity_id is None or entity_id == "":
                continue
            # An ID that is not text (an old or hand-edited store) matches
            # nothing and is reported as it is stored.
            if not isinstance(entity_id, str) or entity_id not in entity_map:
                missing.add(str(entity_id))
    if missing:
        unresolved.setdefault(str(rule.get("rule_id")), set()).update(missing)


def _report_unresolved_sensors(
    logged: dict[str, tuple[str, ...]], run_unresolved: dict[str, set[str]]
) -> None:
    """
    Log each rule that names an entity with no state, once while that lasts.

    *logged* is replaced by this run's result, so a rule that resolved, was
    deactivated or was removed is forgotten and is reported again if it
    breaks again.
    """
    current = {
        rule_id: tuple(sorted(missing)) for rule_id, missing in run_unresolved.items()
    }
    for rule_id, missing in current.items():
        if logged.get(rule_id) == missing:
            continue
        shown = ", ".join(
            repr(sensor_id[:_UNRESOLVED_ID_MAX_CHARS])
            for sensor_id in missing[:_UNRESOLVED_IDS_SHOWN]
        )
        if len(missing) > _UNRESOLVED_IDS_SHOWN:
            shown += f" and {len(missing) - _UNRESOLVED_IDS_SHOWN} more"
        LOGGER.warning(
            "Sentinel rule %r names an entity Home Assistant has no state "
            "for: %s. Most rules need every entity they name and cannot fire "
            "until each has a state again; a rule for open doors or windows, "
            "or for motion while everyone is away, goes on watching only its "
            "other sensors (a renamed, re-paired, disabled or removed entity "
            "has no state). Restore "
            "the entity, or deactivate the rule in the Sentinel card and "
            "approve a new one for the current entities (#960, #1224).",
            rule_id[:_UNRESOLVED_ID_MAX_CHARS],
            shown,
        )
    logged.clear()
    logged.update(current)


def _resolve_required_entities(
    entity_ids: list[str], entity_map: Mapping[str, SnapshotEntity]
) -> list[SnapshotEntity] | None:
    entities: list[SnapshotEntity] = []
    for entity_id in entity_ids:
        entity = entity_map.get(entity_id)
        if entity is None:
            return None
        entities.append(entity)
    return entities


def _eval_open_entry_with_context(  # noqa: PLR0913
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
    *,
    require_home: bool,
    require_away: bool,
    require_night: bool,
) -> list[AnomalyFinding]:
    anyone_home = bool(snapshot["derived"]["anyone_home"])
    is_night = bool(snapshot["derived"]["is_night"])
    if require_home and not anyone_home:
        return []
    if require_away and anyone_home:
        return []
    if require_night and not is_night:
        return []

    params = _rule_params(rule)
    entry_ids = params.get("entry_entity_ids")
    if not isinstance(entry_ids, list):
        return []

    findings: list[AnomalyFinding] = []
    for entry_id in entry_ids:
        entry = entity_map.get(entry_id)
        if not entry or entry.get("state") not in _OPEN_ENTRY_STATES:
            continue
        if _away_vehicle(entry):
            continue
        evidence = {
            "rule_id": rule.get("rule_id"),
            "template_id": rule.get("template_id"),
            "entry_entity_id": entry_id,
            "entry_state": entry.get("state"),
            "anyone_home": anyone_home,
            "is_night": is_night,
            "last_changed": entry.get("last_changed"),
        }
        findings.append(_build_finding(rule, [entry_id], evidence))
    return findings


def _eval_open_any_window_at_night_while_away(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
) -> list[AnomalyFinding]:
    if snapshot["derived"]["anyone_home"]:
        return []
    if not snapshot["derived"]["is_night"]:
        return []
    window_ids = _find_open_window_entity_ids(entity_map)
    findings: list[AnomalyFinding] = []
    for window_id in window_ids:
        window = entity_map.get(window_id)
        if window is None:
            continue
        evidence = {
            "rule_id": rule.get("rule_id"),
            "template_id": rule.get("template_id"),
            "entry_selector": "window",
            "entry_entity_id": window_id,
            "entry_state": window.get("state"),
            "anyone_home": snapshot["derived"]["anyone_home"],
            "is_night": snapshot["derived"]["is_night"],
            "last_changed": window.get("last_changed"),
        }
        findings.append(_build_finding(rule, [window_id], evidence))
    return findings


def _find_open_window_entity_ids(
    entity_map: Mapping[str, SnapshotEntity],
) -> list[str]:
    window_ids: list[str] = []
    for entity_id, entity in entity_map.items():
        if entity.get("state") != "on":
            continue
        domain = entity.get("domain")
        if domain not in {"binary_sensor", "sensor"}:
            continue
        device_class = str(entity.get("attributes", {}).get("device_class", ""))
        is_window = device_class == "window" or "window" in entity_id
        if is_window and not _away_vehicle(entity):
            window_ids.append(entity_id)
    return sorted(set(window_ids))


def _eval_unlocked_lock_while_away(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
) -> list[AnomalyFinding]:
    if snapshot["derived"]["anyone_home"]:
        return []
    params = _rule_params(rule)
    lock_id = params.get("lock_entity_id")
    if not lock_id:
        return []
    lock = entity_map.get(lock_id)
    if not lock or lock.get("state") != "unlocked" or _away_vehicle(lock):
        return []
    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "lock_entity_id": lock_id,
        "lock_state": lock.get("state"),
        "anyone_home": snapshot["derived"]["anyone_home"],
        "last_changed": lock.get("last_changed") or None,
    }
    return [_build_finding(rule, [lock_id], evidence)]


def _eval_alarm_state_mismatch(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
) -> list[AnomalyFinding]:
    params = _rule_params(rule)
    alarm_id = params.get("alarm_entity_id")
    alarm_state = params.get("alarm_state")
    expected_presence = params.get("expected_presence")
    if not alarm_id or not alarm_state or not expected_presence:
        return []
    # armed_home / armed_night are designed for occupancy — never anomalous when
    # expected_presence is "home", since that is their intended operating
    # condition. Away modes are made for an empty home, so the same holds for
    # them with "away": a rule approved before #1251 alerted on that pairing.
    if (
        alarm_state in SENTINEL_OCCUPANCY_ARMED_STATES and expected_presence == "home"
    ) or (alarm_state in ALARM_AWAY_ARMED_STATES and expected_presence == "away"):
        return []
    anyone_home = snapshot["derived"]["anyone_home"]
    if expected_presence == "away" and anyone_home:
        return []
    if expected_presence == "home" and not anyone_home:
        return []
    alarm = entity_map.get(alarm_id)
    if not alarm or alarm.get("state") != alarm_state:
        return []
    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "alarm_entity_id": alarm_id,
        "alarm_state": alarm.get("state"),
        "expected_presence": expected_presence,
        "anyone_home": anyone_home,
    }
    # The stored action is ignored: rules approved before #1251 all say
    # alarm_disarm, whatever the mismatch.
    rule = {
        **rule,
        "suggested_actions": alarm_mismatch_suggested_actions(
            alarm_state, expected_presence
        ),
    }
    return [_build_finding(rule, [alarm_id], evidence)]


def _is_lock_or_entry(entity: SnapshotEntity) -> bool:
    """Return True for a lock or a door, window or lid sensor."""
    domain = entity.get("domain")
    if domain == "lock":
        return True
    device_class = entity.get("attributes", {}).get("device_class")
    if isinstance(device_class, str) and device_class in _ENTRY_DEVICE_CLASSES:
        return True
    entity_id = str(entity.get("entity_id", ""))
    return domain in {"binary_sensor", "cover"} and any(
        token in entity_id for token in _ENTRY_ID_TOKENS
    )


def _eval_entity_state_duration(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
) -> list[AnomalyFinding]:
    params = _rule_params(rule)
    entity_id = params.get("entity_id")
    target_state = params.get("target_state")
    threshold_hours = _coerce_float(params.get("threshold_hours"), default=2.0)
    if not entity_id or not target_state:
        return []
    entity = entity_map.get(entity_id)
    # "Lock unlocked too long" and "entry open too long" are house-entry rules
    # (proposal_templates routes both here): an away car's lock or doors are
    # skipped as in the other entry templates (#1089).
    if not entity or (
        entity.get("device_away_from_home")
        and _is_lock_or_entry(entity)
        and _away_vehicle(entity)
    ):
        return []
    state = entity.get("state")
    # Target "on" also matches covers, which report "open" for the same
    # physical condition (issue #504 Codex review).
    if state != target_state and not (
        target_state == "on" and state in _OPEN_ENTRY_STATES
    ):
        return []
    now = dt_util.parse_datetime(snapshot["derived"]["now"]) or dt_util.utcnow()
    last_changed = dt_util.parse_datetime(str(entity.get("last_changed") or ""))
    if last_changed is None:
        return []
    if (now - last_changed) < timedelta(hours=threshold_hours):
        return []
    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "entity_id": entity_id,
        "state": entity.get("state"),
        "target_state": target_state,
        "threshold_hours": threshold_hours,
        # Grows every cycle; DISPLAY_ONLY_EVIDENCE_KEYS keeps it out of the id.
        "duration_hours": (now - last_changed).total_seconds() / 3600,
        "last_changed": entity.get("last_changed"),
    }
    return [_build_finding(rule, [entity_id], evidence)]


# Below this limit a rule may be about standby draw, so its finding does not
# say that the appliance is running.
_RUNNING_MIN_LIMIT_W = 5.0
# What changes while one appliance runs through one trip: the reading, and
# night falling. Kept out of the anomaly id, or each is a new alert (#1270).
_APPLIANCE_AWAY_UNHASHED = frozenset({"sensor_value", "is_night", "power_w"})


def _appliance_away_evidence(
    sensor: SnapshotEntity,
    value: float,
    limit_w: float | None,
    away_since: datetime | None,
) -> dict[str, Any]:
    """Return the evidence that an appliance runs in an empty home, or nothing."""
    attributes = sensor.get("attributes") or {}
    unit = attributes.get("unit_of_measurement")
    factor = watts_per_unit(unit) if is_power_unit(unit) else None
    name = str(sensor.get("friendly_name") or "")
    if factor is None or not is_attended_appliance(sensor["entity_id"], name):
        return {}
    power_w = value * factor
    # A limit with no unit was compared in the sensor's own.
    if not math.isfinite(power_w) or limit_w is None or limit_w < _RUNNING_MIN_LIMIT_W:
        return {}
    return {
        APPLIANCE_AWAY_EVIDENCE_KEY: True,
        "power_w": power_w,
        "friendly_name": name or None,
        **({"away_since": away_since.isoformat()} if away_since else {}),
    }


def _eval_sensor_threshold_condition(  # noqa: PLR0911
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
    away_since: datetime | None = None,
) -> list[AnomalyFinding]:
    params = _rule_params(rule)
    sensor_id = params.get("sensor_entity_id")
    threshold = _coerce_float(params.get("threshold"), default=0.0)
    require_night = bool(params.get("require_night", False))
    require_away = bool(params.get("require_away", False))
    require_home = bool(params.get("require_home", False))
    # Only a stored True is the low side: every rule from before #958 has
    # no such param and stays a high-side rule.
    below = params.get("below") is True
    if not sensor_id:
        return []
    if require_night and not snapshot["derived"]["is_night"]:
        return []
    anyone_home = snapshot["derived"]["anyone_home"]
    if require_away and anyone_home:
        return []
    if require_home and not anyone_home:
        return []
    sensor = entity_map.get(sensor_id)
    if not sensor:
        return []
    value = _coerce_optional_float(sensor.get("state"))
    if value is None or not math.isfinite(value):
        return []
    # A threshold with a power unit is compared in watts (#957): "above 100
    # W" on a sensor reporting kW never fired. A sensor with no unit, or
    # with one that is not a power unit (VA, say), is compared as it was,
    # number against number: guessing watts for it could silence the rule.
    threshold_unit = params.get("threshold_unit")
    sensor_unit = (sensor.get("attributes") or {}).get("unit_of_measurement")
    reading, limit, converted = value, threshold, False
    if isinstance(threshold_unit, str) and threshold_unit:
        threshold_factor = watts_per_unit(threshold_unit)
        sensor_factor = (
            watts_per_unit(sensor_unit) if is_power_unit(sensor_unit) else None
        )
        if threshold_factor is not None and sensor_factor is not None:
            reading = value * sensor_factor
            limit = threshold * threshold_factor
            converted = True
    if reading >= limit if below else reading <= limit:
        return []
    if converted and math.isclose(reading, limit, rel_tol=1e-9):
        # Equal but for the rounding of the conversion: 2.007 kW is not
        # over 2007 W.
        return []
    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "sensor_entity_id": sensor_id,
        "sensor_value": value,
        "threshold": threshold,
        # Only when the units were used, so other findings keep their id.
        **(
            {"threshold_unit": threshold_unit, "sensor_unit": sensor_unit}
            if converted
            else {}
        ),
        # Only on a low-side finding: a high-side finding keeps the evidence,
        # and so the alert id, it had before #958.
        **({"below": True} if below else {}),
        "require_night": require_night,
        "require_away": require_away,
        "require_home": require_home,
        "anyone_home": anyone_home,
        "is_night": snapshot["derived"]["is_night"],
    }
    if require_away and not below:
        sensor_factor = watts_per_unit(sensor_unit)
        limit_w = (
            limit
            if converted
            else (threshold * sensor_factor if sensor_factor is not None else None)
        )
        appliance = _appliance_away_evidence(sensor, value, limit_w, away_since)
        if appliance:
            return [
                _build_finding(
                    rule,
                    [sensor_id],
                    {**evidence, **appliance},
                    unhashed=_APPLIANCE_AWAY_UNHASHED,
                )
            ]
    return [_build_finding(rule, [sensor_id], evidence)]


def drop_covered_by_appliance_away(
    findings: list[AnomalyFinding], is_silenced: Callable[[AnomalyFinding], bool]
) -> list[AnomalyFinding]:
    """
    Let the away rule speak for an appliance several threshold rules match.

    With nobody home, "running while away" already says what a rule with no
    away condition ("above 50 W at night") would say of the same sensor, and
    each rule has its own reminder clock, so one wash alerted for both (#1270).
    A more severe finding stays, and so does another away rule: its higher
    limit is a different message. An away finding the user silenced covers
    nothing.
    """
    covering: dict[str, int] = {}
    for finding in findings:
        if is_appliance_away(finding) and not is_silenced(finding):
            sensor_id = finding.triggering_entities[0]
            covering[sensor_id] = max(
                covering.get(sensor_id, 0), SEVERITY_RANK[finding.severity]
            )
    if not covering:
        return findings

    def _covered(finding: AnomalyFinding) -> bool:
        evidence = finding.evidence
        return (
            evidence.get("template_id") == "sensor_threshold_condition"
            and not evidence.get("require_away")
            and evidence.get("below") is not True
            and SEVERITY_RANK[finding.severity]
            <= covering.get(str(evidence.get("sensor_entity_id")), -1)
        )

    return [finding for finding in findings if not _covered(finding)]


def _eval_entity_staleness(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
) -> list[AnomalyFinding]:
    params = _rule_params(rule)
    entity_id = params.get("entity_id")
    max_stale_hours = _coerce_float(params.get("max_stale_hours"), default=24.0)
    if not entity_id:
        return []
    entity = entity_map.get(entity_id)
    if not entity:
        return []
    now = dt_util.parse_datetime(snapshot["derived"]["now"]) or dt_util.utcnow()
    # When it last reported, not when its value last changed: an always-on
    # power sensor's last_changed is when its current run started (#982).
    last_heard = dt_util.parse_datetime(entity_last_heard(entity) or "")
    if last_heard is None:
        return []
    age_hours = (now - last_heard).total_seconds() / 3600
    if age_hours <= max_stale_hours:
        return []
    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "entity_id": entity_id,
        "friendly_name": entity.get("friendly_name") or None,
        "state": entity.get("state"),
        "max_stale_hours": max_stale_hours,
        # Grows every cycle; DISPLAY_ONLY_EVIDENCE_KEYS keeps it out of the id.
        "age_hours": age_hours,
    }
    if entity.get("last_reported"):
        # An enriched power sensor's last_changed is when its run started, not
        # when it went quiet: the last report marks this outage, so a second
        # one in the same run is a new finding (#982).
        evidence["last_heard"] = entity_last_heard(entity)
    else:
        evidence["last_changed"] = entity.get("last_changed")
    return [_build_finding(rule, [entity_id], evidence)]


def _eval_multiple_entries_open_count(
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    entity_map: Mapping[str, SnapshotEntity],
) -> list[AnomalyFinding]:
    params = _rule_params(rule)
    entry_ids = params.get("entry_entity_ids")
    min_count = int(_coerce_float(params.get("min_count"), default=2.0))
    require_home = bool(params.get("require_home", False))
    require_away = bool(params.get("require_away", False))
    if not isinstance(entry_ids, list) or not entry_ids:
        return []
    anyone_home = snapshot["derived"]["anyone_home"]
    if require_home and not anyone_home:
        return []
    if require_away and anyone_home:
        return []
    triggering: list[str] = []
    states: dict[str, Any] = {}
    for entry_id in entry_ids:
        entity = entity_map.get(entry_id)
        # An away car's openings neither count nor enter the hashed evidence,
        # so its doors opening and closing on a drive do not churn the id.
        if not entity or _away_vehicle(entity):
            continue
        states[entry_id] = entity.get("state")
        if entity.get("state") in _OPEN_ENTRY_STATES:
            triggering.append(entry_id)
    if len(triggering) < min_count:
        return []
    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "entry_entity_ids": list(entry_ids),
        "triggering_entity_ids": triggering,
        "open_count": len(triggering),
        "min_count": min_count,
        "entry_states": states,
        "anyone_home": anyone_home,
    }
    # The open entries already pin the id (triggering_entities); the states of
    # the closed ones, and an away car dropping out of them, must not churn it.
    return [_build_finding(rule, triggering, evidence, unhashed=_ENTRY_STATES_KEY)]


def _network_context_matches(
    snapshot: FullStateSnapshot, params: Mapping[str, Any]
) -> bool:
    """Return whether the rule's occupancy / night conditions hold now."""
    derived = snapshot["derived"]
    if params.get("require_away") and derived.get("anyone_home"):
        return False
    if params.get("require_home") and not derived.get("anyone_home"):
        return False
    return not (params.get("require_night") and not derived.get("is_night"))


def _network_context_phrase(params: Mapping[str, Any]) -> str:
    parts = []
    if params.get("require_away"):
        parts.append("while nobody is home")
    elif params.get("require_home"):
        parts.append("while someone is home")
    if params.get("require_night"):
        parts.append("at night")
    return " ".join(parts)


def _eval_network_client_when(
    snapshot: FullStateSnapshot, rule: dict[str, Any], *, present: bool
) -> list[AnomalyFinding]:
    """
    Report a router client connected (or not) under the rule's conditions.

    ``network_client_present_when`` reports the client when it is connected
    and the context holds (a device that should not be there while nobody
    is home); ``network_client_absent_when`` reports it when the router
    lists it as not connected and the context holds (a device that should
    be there). A client the run does not list at all is unknown, not
    absent: a source withheld this run (a failed poll) must not read as a
    device that left. The client is addressed by its pseudonymized key, so
    the rule survives a rename and never stores an address.
    """
    from custom_components.home_generative_agent.snapshot.network import (  # noqa: PLC0415
        CAP_CLIENTS,
    )

    from .rules.network_unknown_device_joined import describe_client  # noqa: PLC0415

    params = _rule_params(rule)
    key = params.get("client_key")
    if not isinstance(key, str) or not key:
        return []
    section = snapshot.get("network") or {}
    if CAP_CLIENTS not in (section.get("capabilities") or []):
        return []
    if not _network_context_matches(snapshot, params):
        return []
    client = next(
        (c for c in section.get("clients") or [] if c.get("key") == key), None
    )
    if client is None or bool(client.get("connected")) != present:
        return []
    context = _network_context_phrase(params)
    tail = f" {context}" if context else ""
    verb = "is connected to the network" if present else "is not on the network"
    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "client_key": key,
        # No occupancy or night flag here: the identity must not change
        # when the context flips while the condition itself stands.
        "summary": f"{describe_client(client)} {verb}{tail}.",
    }
    tracker = client.get("tracker_entity_id")
    return [_build_finding(rule, [str(tracker)] if tracker else [], evidence)]


def _eval_network_posture_equals(
    snapshot: FullStateSnapshot, rule: dict[str, Any]
) -> list[AnomalyFinding]:
    """Report a router setting at the value the rule watches for."""
    params = _rule_params(rule)
    key = params.get("posture_key")
    expected = params.get("expected")
    if not isinstance(key, str) or not key or not isinstance(expected, bool):
        return []
    section = snapshot.get("network") or {}
    posture = section.get("posture") or {}
    value = posture.get(key)
    if not isinstance(value, bool) or value != expected:
        return []
    label = key.removesuffix("_enabled").replace("_", " ")
    state = "on" if value else "off"
    evidence = {
        "rule_id": rule.get("rule_id"),
        "template_id": rule.get("template_id"),
        "posture_key": key,
        "value": value,
        "summary": f"The router's {label} setting is {state}.",
    }
    twin = posture.get(f"{key}_entity_id")
    return [_build_finding(rule, [str(twin)] if twin else [], evidence)]


def _build_finding(
    rule: dict[str, Any],
    triggering_entities: list[str],
    evidence: dict[str, Any],
    *,
    unhashed: frozenset[str] = frozenset(),
) -> AnomalyFinding:
    """
    Build the finding for *rule*.

    *unhashed* names evidence keys this rule keeps out of the anomaly id, on
    top of the display-only keys every rule leaves out.
    """
    rule_id = str(rule.get("rule_id") or "dynamic_rule")
    severity_value = str(rule.get("severity") or "low")
    severity: Severity
    if severity_value in _SEVERITIES:
        severity = cast("Severity", severity_value)
    else:
        severity = "low"
    confidence = _coerce_float(rule.get("confidence"), default=0.5)
    suggested_actions = rule.get("suggested_actions") or []
    if not isinstance(suggested_actions, list):
        suggested_actions = []
    is_sensitive = bool(rule.get("is_sensitive", False))
    anomaly_id = build_anomaly_id(
        rule_id,
        triggering_entities,
        {k: v for k, v in hashable_evidence(evidence).items() if k not in unhashed},
    )
    return AnomalyFinding(
        anomaly_id=anomaly_id,
        type=rule_id,
        severity=severity,
        confidence=confidence,
        triggering_entities=list(triggering_entities),
        evidence=evidence,
        suggested_actions=list(suggested_actions),
        is_sensitive=is_sensitive,
    )


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_optional_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _rule_params(rule: dict[str, Any]) -> dict[str, Any]:
    """Return normalized params from a dynamic rule payload."""
    params = rule.get("params")
    if isinstance(params, dict):
        return params
    return {}
