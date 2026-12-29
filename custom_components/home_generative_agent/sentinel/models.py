"""Sentinel models for anomaly findings."""

from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, cast

from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.const import (
    RESERVED_IDENTITY_LABELS,
    SENTINEL_CAMERA_ACTIVITY_STALENESS_MINUTES,
    UNKNOWN_PERSON_LABEL,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

LOGGER = logging.getLogger(__name__)

Severity = Literal["low", "medium", "high"]

_UNKNOWN_PERSON_NORMALIZED = UNKNOWN_PERSON_LABEL.lower()

# A sighting timestamp this far in the future is a clock-skew or spoofed
# value, not freshness evidence: without this bound a camera publishing a
# far-future timestamp would keep its persisted sighting "fresh" until wall
# time caught up (adversarial review). Small skew is tolerated.
_FUTURE_SKEW_TOLERANCE_MINUTES = 2.0


def has_unknown_person(names: Iterable[str]) -> bool:
    """
    Return True when face recognition saw a person it could not identify.

    The snapshot's recognized_people list mixes enrolled names with reserved
    pipeline labels; "Unknown Person" is the positive stranger signal.
    Matching is normalized (strip + lowercase) because legacy gallery rows
    may carry variants like "unknown person".
    """
    return any(str(n).strip().lower() == _UNKNOWN_PERSON_NORMALIZED for n in names)


def enrolled_people(names: Iterable[str]) -> list[str]:
    """
    Return only the names that denote enrolled identities.

    Filters the reserved pipeline labels ("Unknown Person", "Indeterminate",
    legacy "None", empty) that the recognition pipeline emits alongside real
    enrolled names. Rules that mean "a known person was recognized" must use
    this instead of truthiness of recognized_people — the raw list is
    effectively never empty on a face-recognition install.
    """
    return [
        str(n) for n in names if str(n).strip().lower() not in RESERVED_IDENTITY_LABELS
    ]


def minutes_between(earlier_iso: str | None, later_iso: str | None) -> float | None:
    """
    Return elapsed minutes from *earlier_iso* to *later_iso*, or None.

    Both values are normalized to aware UTC before subtraction — a tz-naive
    string from a third-party camera attribute is interpreted as local time
    (HA convention) instead of raising TypeError, which on the dynamic-rule
    path would escape every exception boundary and kill the Sentinel run
    loop. A timestamp more than a small skew tolerance in the FUTURE returns
    None (freshness cannot be proven from a clock ahead of the snapshot);
    small negative deltas clamp to 0.
    """
    if not earlier_iso or not later_iso:
        return None
    t_earlier = dt_util.parse_datetime(earlier_iso)
    t_later = dt_util.parse_datetime(later_iso)
    if t_earlier is None or t_later is None:
        return None
    delta_minutes = (
        dt_util.as_utc(t_later) - dt_util.as_utc(t_earlier)
    ).total_seconds() / 60.0
    if delta_minutes < -_FUTURE_SKEW_TOLERANCE_MINUTES:
        return None
    return max(0.0, delta_minutes)


def sighting_timestamp(activity: Mapping[str, Any]) -> str | None:
    """
    Return the timestamp of the camera's face-recognition sighting.

    recognition_last_event is stamped by this integration's image entity from
    the same signal that carries recognized_people, so it dates the sighting
    itself. last_activity is only a fallback: on integrations that expose
    motion attributes it dates the latest MOTION, which pets or wind can
    refresh long after the recognized_people labels went stale.
    """
    return activity.get("recognition_last_event") or activity.get("last_activity")


def unknown_person_sighting_is_actionable(
    activity: Mapping[str, Any], generated_at: str
) -> bool:
    """
    Return True for a fresh, unaccompanied stranger sighting.

    Fire only on a positive "Unknown Person" label: the raw recognized_people
    list mixes in reserved labels ("Indeterminate" on every analyzed event),
    so truthiness would suppress unknown-person rules forever on
    face-recognition installs — and a real stranger writes "Unknown Person",
    which must fire the rule, not veto it.

    A stranger alongside an enrolled name is treated as the genuine-companion
    signal (a resident with a guest) and suppressed. Note the list is a
    batch-level union, not per-frame co-occurrence, so an identity-merge
    refusal (the same face flapping between a known name and "Unknown
    Person", issue #543) also lands here — suppressing it is deliberate,
    because firing on refused merges would re-create the phantom-stranger
    alerts that #543 eliminated.

    The staleness gate exists because recognized_people persists on the image
    entity until the next analyzed event; without it one sighting would
    re-fire for hours. A missing or unparseable timestamp cannot prove
    freshness and is skipped (logged at debug so the drop is observable).
    """
    people = activity.get("recognized_people") or []
    if not has_unknown_person(people):
        return False
    if enrolled_people(people):
        return False
    age_minutes = minutes_between(sighting_timestamp(activity), generated_at)
    if age_minutes is None:
        LOGGER.debug(
            "Unknown-person sighting on %s dropped: no provable freshness "
            "(sighting timestamp missing, unparseable, or in the future).",
            activity.get("camera_entity_id"),
        )
        return False
    return age_minutes <= SENTINEL_CAMERA_ACTIVITY_STALENESS_MINUTES


def _as_iso(value: datetime) -> str:
    return dt_util.as_utc(value).isoformat()


def _jsonify(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, datetime):
        return _as_iso(value)
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonify(v) for v in value]
    return str(value)


# Display-only evidence fields excluded from the anomaly-id hash so IDs (and
# therefore snooze/suppression state) stay stable when presentation metadata
# is added or temporarily unavailable.  Single authority for what every
# evaluator leaves out — do not fork this set per call site.  A rule whose
# own evidence carries live readings leaves those out as well, by name, where
# it builds the finding (dynamic_rules ``_build_finding(unhashed=...)``, used
# by the low-battery rule): the same key is identity for another rule
# (``sensor_states`` for unavailable_sensors), so it cannot go in this set.
DISPLAY_ONLY_EVIDENCE_KEYS: frozenset[str] = frozenset(
    # "summary" is the pre-rendered sentence the network / HA-security rules
    # attach for the notifier; its figures (days idle, minutes offline)
    # change every cycle and must not churn the anomaly id.  "duration_hours"
    # (entity_state_duration) and "age_hours" (entity_staleness) are elapsed
    # times that grow every cycle of one episode (last_changed, or last_heard
    # for an enriched power sensor, already marks the episode); hashing them
    # minted a new id per cycle, so the pending prompt never matched and a
    # standing condition re-alerted every type cooldown (issue #723).
    # "hvac_context" (#922) is added after the id is minted and carries live
    # temperatures.
    {
        "friendly_name",
        "unit_of_measurement",
        "device_class",
        "summary",
        "duration_hours",
        "age_hours",
        "hvac_context",
    }
)


# Evidence flag on a threshold finding that says an appliance draws power in
# an empty home (#1270). Rule code sets it; the notifier words the alert by it.
APPLIANCE_AWAY_EVIDENCE_KEY = "appliance_running_while_away"


def is_appliance_away(finding: AnomalyFinding) -> bool:
    """Return True for a threshold finding about an appliance on while away."""
    return finding.evidence.get(APPLIANCE_AWAY_EVIDENCE_KEY) is True


def hashable_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """Return *evidence* without the display-only fields, for anomaly-id hashing."""
    return {k: v for k, v in evidence.items() if k not in DISPLAY_ONLY_EVIDENCE_KEYS}


def build_anomaly_id(
    anomaly_type: str, triggering_entities: list[str], evidence: dict[str, Any]
) -> str:
    """Create a stable hash for a finding."""
    payload = {
        "type": anomaly_type,
        "entities": sorted(triggering_entities),
        "evidence": _jsonify(evidence),
    }
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FindingAction:
    """
    A service call a finding's rule proposes, with the entities it acts on.

    Built by rule code only. A finding's ``suggested_actions`` are advice for
    the user and the explanation; nothing in them is ever called (#789). The
    targets are named here because they are often not the triggering
    entities: a power sensor triggers, the plug behind it is switched off.
    """

    service: str
    entity_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        """Keep the targets as a tuple, whatever sequence a rule passed."""
        if isinstance(self.entity_ids, list):
            object.__setattr__(self, "entity_ids", tuple(self.entity_ids))

    def as_dict(self) -> dict[str, Any]:
        """Serialize the action for the audit record."""
        return {"service": self.service, "entity_ids": list(self.entity_ids)}


@dataclass(frozen=True)
class AnomalyFinding:
    """Structured anomaly finding."""

    anomaly_id: str
    type: str
    severity: Severity
    confidence: float
    triggering_entities: list[str]
    evidence: dict[str, Any]
    suggested_actions: list[str]
    is_sensitive: bool
    detected_at: datetime = field(default_factory=dt_util.utcnow)
    # What Sentinel may call by itself for this finding, gates permitting.
    actions: tuple[FindingAction, ...] = ()
    # Set by rule code for a condition that holds (a plug still on): how long
    # ago its entities last changed says how long it has held, not that the
    # data is old, so the action gate does not read their age (#789).
    standing_condition: bool = False

    def as_dict(self) -> dict[str, Any]:
        """Serialize the finding for storage/notifications."""
        return {
            "anomaly_id": self.anomaly_id,
            "type": self.type,
            "severity": self.severity,
            "confidence": self.confidence,
            "triggering_entities": list(self.triggering_entities),
            "evidence": _jsonify(self.evidence),
            "suggested_actions": list(self.suggested_actions),
            "is_sensitive": self.is_sensitive,
            "detected_at": _as_iso(self.detected_at),
            # Only when there are some: a stored finding keeps its shape.
            **(
                {"actions": [action.as_dict() for action in self.actions]}
                if self.actions
                else {}
            ),
        }


# The evidence key naming the inventory ids a Trust device tap trusts.
TRUST_DEVICE_IDS_KEY = "device_ids"
# The evidence key naming the plugs of a plug alert switched from off to on
# again since an alert about them went out, each with that change of state
# (#789). A new event of the same anomaly: see ``occurrence_key``.
SWITCHED_ON_AGAIN_EVIDENCE_KEY = "switched_on_again"

# A custom (lambda) rule's condition is free-form, so its template label
# ("Custom rule alert") says nothing about what fired: the rule's own name is
# its only description, so notification and explanation labels prefer it
# whenever it has words in it.
RULE_NAMED_TEMPLATES: frozenset[str] = frozenset({"lambda"})
# Rule ids slugged from a semantic key ("v1|subject=...") are not names.
SEMANTIC_KEY_SLUG_PREFIX = "v1_subject_"

# Severity order, lowest first.
SEVERITY_RANK: dict[Severity, int] = {"low": 0, "medium": 1, "high": 2}


# Rules, built-in and dynamic templates alike, for a stranger on camera.
_STRANGER_SIGHTING_RULES = frozenset(
    {
        "unknown_person_camera_no_home",
        "unknown_person_camera_night_home",
        "unknown_person_camera_when_home",
    }
)


def is_stranger_sighting(finding: AnomalyFinding) -> bool:
    """
    Return True for a finding about an unidentified person on camera.

    By rule, not by ``recognized_people``: other findings carry that evidence
    too, and an alarm left disarmed during the same visit is not the sighting.
    A dynamic rule is judged by its template, since its id may be anything.
    """
    return (
        finding.evidence.get("template_id") or finding.type
    ) in _STRANGER_SIGHTING_RULES


def anomaly_finding_from_dict(data: Mapping[str, Any]) -> AnomalyFinding:
    """
    Rebuild a finding saved with ``AnomalyFinding.as_dict``.

    Raises KeyError, TypeError or ValueError when ``data`` is not one.
    Its ``actions`` are not restored: a saved finding describes the past, so
    one read back is told to the user and never acted on (#789).
    """
    severity = data["severity"]
    if severity not in SEVERITY_RANK:
        msg = f"unknown severity {severity!r}"
        raise ValueError(msg)
    entities, evidence, actions = (
        data["triggering_entities"],
        data["evidence"],
        data["suggested_actions"],
    )
    if not (
        isinstance(entities, list)
        and isinstance(evidence, dict)
        and isinstance(actions, list)
    ):
        msg = "triggering_entities, evidence and suggested_actions are malformed"
        raise TypeError(msg)
    detected_at = dt_util.parse_datetime(str(data["detected_at"]))
    if detected_at is None:
        msg = f"unreadable detected_at {data['detected_at']!r}"
        raise ValueError(msg)
    return AnomalyFinding(
        anomaly_id=str(data["anomaly_id"]),
        type=str(data["type"]),
        severity=severity,
        confidence=float(data["confidence"]),
        triggering_entities=[str(e) for e in cast("list[object]", entities)],
        evidence=dict(cast("dict[str, Any]", evidence)),
        suggested_actions=[str(a) for a in cast("list[object]", actions)],
        is_sensitive=bool(data["is_sensitive"]),
        detected_at=dt_util.as_utc(detected_at),
    )


def _max_severity(findings: list[AnomalyFinding]) -> Severity:
    """Return the highest severity across a list of findings."""
    return max((f.severity for f in findings), key=lambda s: SEVERITY_RANK[s])


def _merge_evidence(findings: list[AnomalyFinding]) -> dict[str, Any]:
    """Merge evidence dicts from constituent findings into a single dict."""
    merged: dict[str, Any] = {}
    for i, finding in enumerate(findings):
        for k, v in finding.evidence.items():
            key = f"{finding.type}.{k}" if k in merged else k
            merged[key] = v
        # Always store per-finding evidence under a namespaced key
        merged[f"constituent_{i}"] = _jsonify(finding.evidence)
    return merged


@dataclass(frozen=True)
class CompoundFinding:
    """
    A correlated group of related AnomalyFinding objects.

    Produced by SentinelCorrelator for findings detected in the same
    ``_run_once()`` call.  The object is frozen (immutable) once created.
    """

    compound_id: str
    constituent_findings: tuple[AnomalyFinding, ...]
    merged_evidence: dict[str, Any]
    severity: Severity
    confidence: float
    triggering_entities: tuple[str, ...]
    is_sensitive: bool

    @classmethod
    def from_findings(cls, findings: list[AnomalyFinding]) -> CompoundFinding:
        """Build a :class:`CompoundFinding` from a non-empty list of findings."""
        if not findings:
            msg = "CompoundFinding requires at least one constituent finding."
            raise ValueError(msg)
        all_entities: list[str] = []
        for f in findings:
            all_entities.extend(f.triggering_entities)
        return cls(
            compound_id=str(uuid.uuid4()),
            constituent_findings=tuple(findings),
            merged_evidence=_merge_evidence(findings),
            severity=_max_severity(findings),
            confidence=sum(f.confidence for f in findings) / len(findings),
            triggering_entities=tuple(dict.fromkeys(all_entities)),
            is_sensitive=any(f.is_sensitive for f in findings),
        )

    def as_dict(self) -> dict[str, Any]:
        """Serialize the compound finding for storage/notifications."""
        return {
            "compound_id": self.compound_id,
            "constituent_findings": [f.as_dict() for f in self.constituent_findings],
            "merged_evidence": _jsonify(self.merged_evidence),
            "severity": self.severity,
            "confidence": self.confidence,
            "triggering_entities": list(self.triggering_entities),
            "is_sensitive": self.is_sensitive,
        }


# Convenience union type used in the engine pipeline.
type Finding = AnomalyFinding | CompoundFinding


def subject_entity(finding: AnomalyFinding) -> str | None:
    """
    Return the device *finding* is about, or None.

    The entry an open-entry or alarm-disarmed finding names, the entity a
    duration finding watches, the motion sensor a motion finding saw (#731),
    else the single triggering entity. The alarm panel an alarm-disarmed or
    motion-while-disarmed finding also carries is context, not subject.
    Shared by the notifier's fallback copy, the explainer's compact fallback
    and the Ask/Execute prompts, so every text about one finding names the
    same device.
    """
    evidence = finding.evidence
    for key in ("entry_entity_id", "entity_id"):
        value = evidence.get(key)
        if isinstance(value, str) and value:
            return value
    if (motion := motion_subject(finding)) is not None:
        return motion
    if len(finding.triggering_entities) == 1:
        return finding.triggering_entities[0]
    return None


def motion_subject(finding: AnomalyFinding) -> str | None:
    """
    Return the motion sensor a motion finding is about, or None.

    The templates that watch motion (at night while the alarm is disarmed,
    while away, while home) carry their sensors as `motion_entity_ids` with
    `motion_states`: the first sensor that is on, else the first listed
    among the triggering entities, else the first listed. Only string ids
    count, so a stored rule's odd evidence cannot raise here or name a
    device that is not one. A finding without that evidence is not a
    motion finding.
    """
    raw = finding.evidence.get("motion_entity_ids")
    ids = [i for i in raw if isinstance(i, str) and i] if isinstance(raw, list) else []
    if not ids:
        return None
    states = finding.evidence.get("motion_states")
    if isinstance(states, dict):
        for motion_id in ids:
            if states.get(motion_id) == "on":
                return motion_id
    triggering = set(finding.triggering_entities)
    return next((i for i in ids if i in triggering), ids[0])


def trust_device_ids(finding: AnomalyFinding) -> list[str]:
    """
    Return the inventory ids a trust finding names, strings only.

    One predicate for both halves of the Trust device rule: the notifier
    offers the button only when this has exactly one entry, and the action
    handler trusts only then.
    """
    return [
        str(d)
        for d in finding.evidence.get(TRUST_DEVICE_IDS_KEY) or []
        if isinstance(d, str)
    ]


# The call that puts back what an automatic action did, per service, and the
# state its targets report once the action worked. A service with no entry
# here gets no Undo button and no check afterwards (#789).
REVERSE_SERVICE: dict[str, str] = {"switch.turn_off": "switch.turn_on"}
STATE_AFTER_SERVICE: dict[str, str] = {
    "switch.turn_off": "off",
    "switch.turn_on": "on",
}


def occurrence_key(finding: AnomalyFinding) -> str:
    """
    Return the anomaly id, told apart for each new event of the same anomaly.

    A plug switched on again on the same trip is the same anomaly with a new
    event (#789): the notifier's repeat window and triage's remembered answer
    must not take it for the alert already sent or judged.
    """
    switched = finding.evidence.get(SWITCHED_ON_AGAIN_EVIDENCE_KEY)
    if not isinstance(switched, dict) or not switched:
        return finding.anomaly_id
    events = ",".join(sorted(f"{plug}@{at}" for plug, at in switched.items()))
    return f"{finding.anomaly_id}|{events}"
