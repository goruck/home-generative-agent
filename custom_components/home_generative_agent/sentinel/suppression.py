"""Suppression and cooldown handling for sentinel findings — Issue #260."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import TYPE_CHECKING, Any, cast

from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.const import (
    SNOOZE_7D,
    SNOOZE_24H,
    SNOOZE_PERMANENT,
)
from custom_components.home_generative_agent.core.stop_latch import StopLatch
from custom_components.home_generative_agent.sentinel.models import (
    CHANGED_AT_EVIDENCE_KEY,
)

if TYPE_CHECKING:
    from datetime import datetime

    from homeassistant.core import HomeAssistant

    from .models import AnomalyFinding

STORE_VERSION = 1
STORE_KEY = "home_generative_agent_sentinel_suppression"

# Current in-memory schema version.  Increment when new fields are added.
SUPPRESSION_STATE_VERSION = 5

# Maximum factor by which learned feedback can extend the base entity cooldown.
MAX_COOLDOWN_MULTIPLIER = 8

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Suppression reason codes
# ---------------------------------------------------------------------------

SUPPRESSION_REASON_NOT_SUPPRESSED = "not_suppressed"
SUPPRESSION_REASON_PENDING_PROMPT = "pending_prompt"
SUPPRESSION_REASON_TYPE_COOLDOWN = "type_cooldown"
SUPPRESSION_REASON_ENTITY_COOLDOWN = "entity_cooldown"
SUPPRESSION_REASON_QUIET_HOURS = "quiet_hours"
SUPPRESSION_REASON_PRESENCE_GRACE = "presence_grace"
SUPPRESSION_REASON_USER_SNOOZE_24H = "user_snooze_24h"
SUPPRESSION_REASON_USER_SNOOZE_7D = "user_snooze_7d"
SUPPRESSION_REASON_USER_SNOOZE_PERMANENT = "user_snooze_permanent"
# Findings that passed should_suppress() but were suppressed downstream by
# LLM triage. Distinct from SUPPRESSION_REASON_NOT_SUPPRESSED so the audit
# store's eviction logic can correctly treat them as evictable. Older audit
# records also carry "policy_blocked", from an execution policy path that no
# longer exists (#789); the audit store still reads it.
SUPPRESSION_REASON_TRIAGE_SUPPRESSED = "triage_suppressed"
# Finding types that name several devices in one alert, each of which may be
# new: the entity cooldown holds one only while it holds all of them, and the
# type cooldown does not apply, since the rule makes one alert per area and
# a type cooldown would space the areas out (#789).
_ANY_NEW_ENTITY_TYPES = frozenset({"plug_on_while_away"})
# A device of such a finding whose state changed after its last alert (a plug
# turned off and on again while everyone is away) is held for this long at
# most, not the whole entity cooldown: it is a new event, not the standing
# one already told (#789). As long as the notifier's own repeat window for
# the same anomaly, which would drop an earlier push anyway. A False Alarm
# lengthens it as it lengthens the entity cooldown.
REOCCURRED_ENTITY_COOLDOWN = timedelta(minutes=30)
# Autonomy level 0 (passive): found and audited, never notified (#783).
SUPPRESSION_REASON_AUTONOMY_PASSIVE = "autonomy_passive"
# The notifier dropped the push as a repeat of the same anomaly within its own
# cooldown, so this finding did not reach the user (the earlier push did).
SUPPRESSION_REASON_NOTIFIER_DUPLICATE = "notifier_duplicate"
# An automatic action ran and its alert has not gone out yet: the record is
# written at once, and given its final reason when the alert is sent (#789).
SUPPRESSION_REASON_ACTION_BEFORE_NOTICE = "action_before_notice"
# A finding whose action was due, and whose condition had ended by the time
# the action was to run: neither run nor sent, and left for the next run.
SUPPRESSION_REASON_NO_LONGER_DUE = "no_longer_due"
PENDING_PROMPT_DEFAULT_TTL = timedelta(hours=4)

# Finding types considered presence-sensitive.  These are suppressed when a
# person is within their departure/arrival grace window.  Matched against
# both finding.type and the dynamic-rule template_id in the finding evidence
# — dynamic rules carry per-candidate rule IDs, so type alone would miss
# them (issue #516 adversarial review).
_PRESENCE_SENSITIVE_TYPES: frozenset[str] = frozenset(
    {
        "open_entry_while_away",
        "unknown_person_camera_no_home",
        "motion_detected_at_night_while_away",
        "motion_detected_while_away",
    }
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuppressionDecision:
    """Structured suppression decision."""

    suppress: bool
    reason_code: str
    context: dict[str, Any] = field(default_factory=dict)


def _mapping(value: object) -> dict[str, Any]:
    """Return ``value`` if it is a dict, else an empty one (a malformed save)."""
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


@dataclass
class SuppressionState:
    """Persistent suppression state (v5 schema)."""

    last_by_type: dict[str, str] = field(default_factory=dict)
    last_by_entity: dict[str, dict[str, str]] = field(default_factory=dict)
    pending_prompts: dict[str, str] = field(default_factory=dict)

    # v2 additions
    version: int = field(default=SUPPRESSION_STATE_VERSION)
    # Finding type → {"until": ISO-str or "permanent", "code": reason_code}
    snoozed_until: dict[str, dict[str, str]] = field(default_factory=dict)
    # Person entity ID → ISO expiry string
    presence_grace_until: dict[str, str] = field(default_factory=dict)

    # v4 additions; v5 corrects key scheme from bare entity_id to rule_type:entity_id.
    # "{rule_type}:{entity_id}" maps to an int multiplier (1=base, capped at MAX).
    # Incremented by record_cooldown_feedback() on each dismiss/snooze.
    learned_cooldown_multipliers: dict[str, int] = field(default_factory=dict)

    # Change alerts held at autonomy level 0 or held back by a cooldown, quiet
    # hours or a pending prompt, owed until one reaches the user even if the
    # change is undone meanwhile (#799, #801): kind -> its findings as
    # ``AnomalyFinding.as_dict`` saved them (see sentinel/owed.py). Optional
    # and additive, so the schema version is unchanged: an older build drops
    # the key, where a version bump would load this file read-only there
    # (forcing level 0).
    owed_change_alerts: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # Kind of owed alert whose rule is not running -> {"days": the days
    # Sentinel ran without it, "last": the last such day (ISO date, UTC)}, so
    # an alert waiting on a rule that stopped is visible (#802). Optional and
    # additive, like the above.
    owed_rule_idle: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Anomaly id -> the pending-prompt time a False Alarm press wrote (#1084).
    # The hold is a dismissal only while pending_prompts still holds that same
    # time: a new push, an answer or expiry replaces or removes it. Optional
    # and additive, like the above.
    dismissed_prompts: dict[str, str] = field(default_factory=dict)
    # Automatic actions stopped by lowering the autonomy level under 2 while
    # the configured level allows them (#789): {"at": ISO time, "base": the
    # configured level then}. Empty when not stopped. Kept here so the stop
    # outlives the override's duration and a restart. Optional and additive,
    # like the above.
    actions_stopped: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SuppressionState:
        """Create suppression state from persisted data."""
        return cls(
            last_by_type=dict(data.get("last_by_type", {})),
            last_by_entity={
                key: dict(value)
                for key, value in data.get("last_by_entity", {}).items()
            },
            pending_prompts=dict(data.get("pending_prompts", {})),
            version=int(data.get("version", SUPPRESSION_STATE_VERSION)),
            snoozed_until={
                k: dict(v) for k, v in data.get("snoozed_until", {}).items()
            },
            presence_grace_until=dict(data.get("presence_grace_until", {})),
            learned_cooldown_multipliers={
                k: int(v)
                for k, v in data.get("learned_cooldown_multipliers", {}).items()
            },
            owed_change_alerts={
                str(kind): [dict(f) for f in findings if isinstance(f, dict)]
                for kind, findings in _mapping(data.get("owed_change_alerts")).items()
                if isinstance(findings, list)
            },
            owed_rule_idle={
                str(kind): dict(idle)
                for kind, idle in _mapping(data.get("owed_rule_idle")).items()
                if isinstance(idle, dict)
            },
            dismissed_prompts={
                str(anomaly_id): str(at)
                for anomaly_id, at in _mapping(data.get("dismissed_prompts")).items()
            },
            actions_stopped=dict(_mapping(data.get("actions_stopped"))),
        )

    def as_dict(self) -> dict[str, Any]:
        """Convert suppression state to persisted data."""
        return {
            "last_by_type": dict(self.last_by_type),
            "last_by_entity": {
                key: dict(value) for key, value in self.last_by_entity.items()
            },
            "pending_prompts": dict(self.pending_prompts),
            "version": self.version,
            "snoozed_until": {k: dict(v) for k, v in self.snoozed_until.items()},
            "presence_grace_until": dict(self.presence_grace_until),
            "learned_cooldown_multipliers": dict(self.learned_cooldown_multipliers),
            "owed_change_alerts": {
                kind: [dict(f) for f in findings]
                for kind, findings in self.owed_change_alerts.items()
            },
            "owed_rule_idle": {
                kind: dict(idle) for kind, idle in self.owed_rule_idle.items()
            },
            "dismissed_prompts": dict(self.dismissed_prompts),
            "actions_stopped": dict(self.actions_stopped),
        }


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------


def _migrate_suppression_state(data: dict[str, Any]) -> dict[str, Any]:
    """
    Migrate persisted suppression state to the current version in-place.

    v1 → v2: add ``snoozed_until``, ``presence_grace_until``, ``version``.
    v2 → v3: drop ``presence_grace_until`` keys that are not ``person.*``
             entity IDs (previously keyed by friendly name).
    v3 → v4: add ``learned_cooldown_multipliers`` (empty dict).
    v4 → v5: discard bare ``entity_id`` keys in ``learned_cooldown_multipliers``
             (wrong key scheme — should be ``{rule_type}:{entity_id}``).
             In production the dict was always empty since the feedback signal
             was never wired, but any manually-set or dev-build entries are
             discarded with a warning rather than silently migrated to an
             ambiguous compound key.

    Returns the same dict object (mutations are in-place).
    """
    stored_version = int(data.get("version", 1))
    original_version = stored_version
    if stored_version >= SUPPRESSION_STATE_VERSION:
        return data

    # v1 → v2
    if stored_version < 2:  # noqa: PLR2004
        data.setdefault("snoozed_until", {})
        data.setdefault("presence_grace_until", {})
        data["version"] = 2
        stored_version = 2

    # v2 → v3: presence_grace_until keys must be person entity IDs
    if stored_version < 3:  # noqa: PLR2004
        stale_keys = [
            k
            for k in data.get("presence_grace_until", {})
            if not k.startswith("person.")
        ]
        for key in stale_keys:
            LOGGER.warning(
                "Dropping stale presence_grace_until key %r "
                "(not a person entity ID — was written using friendly name).",
                key,
            )
            del data["presence_grace_until"][key]
        data["version"] = 3
        stored_version = 3

    # v3 → v4: learned per-entity cooldown multipliers
    if stored_version < 4:  # noqa: PLR2004
        data.setdefault("learned_cooldown_multipliers", {})
        data["version"] = 4
        stored_version = 4

    # v4 → v5: fix key scheme (entity_id only → {rule_type}:{entity_id})
    if stored_version < 5:  # noqa: PLR2004
        stale = {
            k: v
            for k, v in data.get("learned_cooldown_multipliers", {}).items()
            if ":" not in k
        }
        if stale:
            for key in stale:
                del data["learned_cooldown_multipliers"][key]
            LOGGER.warning(
                "Suppression state v4→v5: discarded %d bare entity_id key(s) "
                "from learned_cooldown_multipliers (wrong key scheme; "
                "expected '{rule_type}:{entity_id}').",
                len(stale),
            )
            LOGGER.debug("Discarded learned cooldown keys: %s", sorted(stale))
        data["version"] = 5
        stored_version = 5

    LOGGER.info(
        "Suppression state migrated from v%d to v%d.",
        original_version,
        stored_version,
    )

    return data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    return dt_util.parse_datetime(value)


def _is_pending_prompt_expired(
    last_seen: datetime | None,
    now: datetime,
    *,
    pending_prompt_ttl: timedelta,
) -> bool:
    """Return True when a pending prompt timestamp is missing/invalid/expired."""
    if last_seen is None or last_seen.tzinfo is None:
        return True
    try:
        return (now - last_seen) >= pending_prompt_ttl
    except TypeError:
        return True


def _check_pending_prompt(
    state: SuppressionState,
    finding: AnomalyFinding,
    now: datetime,
    *,
    pending_prompt_ttl: timedelta,
) -> SuppressionDecision | None:
    """
    Return a suppression decision for a pending prompt, if still active.

    Entries with missing/invalid timestamps are treated as expired and removed.
    """
    pending_prompt_last_seen = state.pending_prompts.get(finding.anomaly_id)
    if pending_prompt_last_seen is None:
        return None
    if (
        finding.type in _ANY_NEW_ENTITY_TYPES
        and finding.anomaly_id not in state.dismissed_prompts
        and any(
            _changed_since_alert(state, finding, entity_id)
            for entity_id in finding.triggering_entities
        )
    ):
        # A plug on again since its alert is a new event under the same
        # anomaly id (the same plugs, the same trip): the prompt about the
        # last one does not hold it, its entity cooldown does. A False Alarm
        # press still holds it for the prompt's whole duration (#789).
        return None

    parsed_last_seen = _parse_dt(pending_prompt_last_seen)
    if _is_pending_prompt_expired(
        parsed_last_seen,
        now,
        pending_prompt_ttl=pending_prompt_ttl,
    ):
        del state.pending_prompts[finding.anomaly_id]
        return None

    return SuppressionDecision(
        suppress=True,
        reason_code=SUPPRESSION_REASON_PENDING_PROMPT,
        context={
            "anomaly_id": finding.anomaly_id,
            "last_seen": pending_prompt_last_seen,
        },
    )


def purge_expired_prompts(
    state: SuppressionState,
    now: datetime,
    *,
    pending_prompt_ttl: timedelta,
) -> int:
    """
    Remove expired pending prompts in-place.

    Also drops False Alarm marks whose prompt is gone or was replaced (see
    ``prompt_is_dismissal``); a mark left until the next save is inert.
    Returns the number of pending prompts removed (0 when nothing was purged).
    """
    expired: list[str] = []
    for anomaly_id, last_seen_iso in state.pending_prompts.items():
        last_seen = _parse_dt(last_seen_iso)
        if _is_pending_prompt_expired(
            last_seen,
            now,
            pending_prompt_ttl=pending_prompt_ttl,
        ):
            expired.append(anomaly_id)

    for anomaly_id in expired:
        del state.pending_prompts[anomaly_id]
    for anomaly_id in [
        anomaly_id
        for anomaly_id in state.dismissed_prompts
        if not prompt_is_dismissal(state, anomaly_id)
    ]:
        del state.dismissed_prompts[anomaly_id]
    return len(expired)


def _check_snooze(
    state: SuppressionState, finding: AnomalyFinding, now: datetime
) -> str | None:
    """
    Return the snooze reason code if *finding* is actively snoozed, else None.

    Expired snooze entries are cleaned up in-place.
    """
    entry = state.snoozed_until.get(finding.type)
    if entry is None:
        return None

    until = entry.get("until", "")
    code = entry.get("code", SUPPRESSION_REASON_USER_SNOOZE_PERMANENT)

    if until == SNOOZE_PERMANENT:
        return code

    expiry = _parse_dt(until)
    if expiry is not None and now < expiry:
        return code

    # Expired — clean up
    del state.snoozed_until[finding.type]
    return None


def _check_presence_grace(
    state: SuppressionState, finding: AnomalyFinding, now: datetime
) -> bool:
    """
    Return True if any person is in their grace window.

    The finding must be presence-sensitive. Expired entries are cleaned up in-place.
    """
    template_id = str(finding.evidence.get("template_id") or "")
    if (
        finding.type not in _PRESENCE_SENSITIVE_TYPES
        and template_id not in _PRESENCE_SENSITIVE_TYPES
    ):
        return False

    expired_keys: list[str] = []
    in_grace = False

    for person_id, expiry_iso in state.presence_grace_until.items():
        expiry = _parse_dt(expiry_iso)
        if expiry is None or now >= expiry:
            expired_keys.append(person_id)
            continue
        in_grace = True

    for key in expired_keys:
        del state.presence_grace_until[key]

    return in_grace


def _is_quiet_hours(  # noqa: PLR0913
    now: datetime,
    *,
    start_hour: int | None,
    end_hour: int | None,
    timezone: str | None,
    severity: str,
    quiet_severities: list[str],
) -> bool:
    """
    Return True if *now* falls within the configured quiet-hours window for *severity*.

    ``start_hour`` and ``end_hour`` are local hours (0-23).  When
    ``start_hour > end_hour`` the window wraps midnight
    (e.g. start=22, end=7 means 22:00-07:00).  When ``start_hour ==
    end_hour`` the window covers the full 24 hours.

    Returns False when quiet-hours config is absent or incomplete.
    """
    if start_hour is None or end_hour is None:
        return False
    if severity not in quiet_severities:
        return False
    if start_hour == end_hour:
        return True

    import zoneinfo  # noqa: PLC0415

    try:
        tz = zoneinfo.ZoneInfo(timezone or "UTC")
    except (zoneinfo.ZoneInfoNotFoundError, KeyError, ValueError):
        LOGGER.warning(
            "Quiet hours: unknown timezone %r, falling back to UTC", timezone
        )
        tz = zoneinfo.ZoneInfo("UTC")

    local_now = now.astimezone(tz)
    local_hour = local_now.hour

    if start_hour <= end_hour:
        return start_hour <= local_hour < end_hour
    # Wraps midnight
    return local_hour >= start_hour or local_hour < end_hour


# ---------------------------------------------------------------------------
# Core suppression logic
# ---------------------------------------------------------------------------


def should_suppress(  # noqa: PLR0911, PLR0913
    state: SuppressionState,
    finding: AnomalyFinding,
    now: datetime,
    cooldown_type: timedelta,
    cooldown_entity: timedelta,
    *,
    pending_prompt_ttl: timedelta = PENDING_PROMPT_DEFAULT_TTL,
    snapshot_timezone: str | None = None,
    quiet_hours_start: int | None = None,
    quiet_hours_end: int | None = None,
    quiet_hours_severities: list[str] | None = None,
) -> SuppressionDecision:
    """
    Determine whether a finding should be suppressed.

    Evaluation order
    ----------------
    1. Pending prompt
    2. Active snooze
    3. Presence grace window
    4. Quiet hours
    5. Type cooldown
    6. Entity cooldown
    """
    # 1. Pending prompt
    pending_prompt_decision = _check_pending_prompt(
        state,
        finding,
        now,
        pending_prompt_ttl=pending_prompt_ttl,
    )
    if pending_prompt_decision is not None:
        return pending_prompt_decision

    # 2. Snooze
    snooze_code = _check_snooze(state, finding, now)
    if snooze_code is not None:
        return SuppressionDecision(
            suppress=True,
            reason_code=snooze_code,
            context={"type": finding.type},
        )

    # 3. Presence grace
    if _check_presence_grace(state, finding, now):
        return SuppressionDecision(
            suppress=True,
            reason_code=SUPPRESSION_REASON_PRESENCE_GRACE,
            context={"type": finding.type},
        )

    # 4. Quiet hours
    if _is_quiet_hours(
        now,
        start_hour=quiet_hours_start,
        end_hour=quiet_hours_end,
        timezone=snapshot_timezone,
        severity=finding.severity,
        quiet_severities=quiet_hours_severities or [],
    ):
        return SuppressionDecision(
            suppress=True,
            reason_code=SUPPRESSION_REASON_QUIET_HOURS,
            context={"severity": finding.severity},
        )

    # 5. Type cooldown
    last_type = _parse_dt(state.last_by_type.get(finding.type))
    if (
        last_type is not None
        and now - last_type < cooldown_type
        and finding.type not in _ANY_NEW_ENTITY_TYPES
    ):
        return SuppressionDecision(
            suppress=True,
            reason_code=SUPPRESSION_REASON_TYPE_COOLDOWN,
            context={
                "type": finding.type,
                "last_seen": state.last_by_type.get(finding.type),
            },
        )

    # 6. Entity cooldown (scaled by any learned multiplier for the rule+entity pair)
    entity_decision = _check_entity_cooldown(state, finding, now, cooldown_entity)
    if entity_decision is not None:
        return entity_decision

    return SuppressionDecision(
        suppress=False,
        reason_code=SUPPRESSION_REASON_NOT_SUPPRESSED,
        context={},
    )


def _check_entity_cooldown(
    state: SuppressionState,
    finding: AnomalyFinding,
    now: datetime,
    cooldown_entity: timedelta,
    *,
    learned_only: bool = False,
) -> SuppressionDecision | None:
    if finding.type in _ANY_NEW_ENTITY_TYPES:
        # One alert names several devices: it is held only while every one of
        # them is, so a plug that comes on later is told (#789).
        decisions = [
            _entity_cooldown_any(
                state,
                replace(finding, triggering_entities=[entity_id]),
                now,
                (
                    min(cooldown_entity, REOCCURRED_ENTITY_COOLDOWN)
                    if _changed_since_alert(state, finding, entity_id)
                    else cooldown_entity
                ),
                learned_only,
            )
            for entity_id in finding.triggering_entities
        ]
        if decisions and all(decisions):
            return decisions[0]
        return None
    return _entity_cooldown_any(state, finding, now, cooldown_entity, learned_only)


def _changed_since_alert(
    state: SuppressionState, finding: AnomalyFinding, entity_id: str
) -> bool:
    """
    Return True when the device's state changed after its last alert.

    Read from the last change the finding carries for it: a plug turned off
    and on again has a later one than the alert that reported it on. A
    restart gives every device a new last change, so a plug still on through
    a restart counts as changed too. Without either time, False.
    """
    changed_at = finding.evidence.get(CHANGED_AT_EVIDENCE_KEY)
    if not isinstance(changed_at, dict):
        return False
    value = changed_at.get(entity_id)
    changed = _parse_dt(value) if isinstance(value, str) else None
    alerted = _parse_dt(state.last_by_entity.get(entity_id, {}).get(finding.type))
    return (
        changed is not None
        and alerted is not None
        # A time with no zone cannot be compared with one that has a zone.
        and changed.tzinfo is not None
        and alerted.tzinfo is not None
        and changed > alerted
    )


def _entity_cooldown_any(
    state: SuppressionState,
    finding: AnomalyFinding,
    now: datetime,
    cooldown_entity: timedelta,
    learned_only: bool,  # noqa: FBT001
) -> SuppressionDecision | None:
    for entity_id in finding.triggering_entities:
        multiplier = min(
            state.learned_cooldown_multipliers.get(f"{finding.type}:{entity_id}", 1),
            MAX_COOLDOWN_MULTIPLIER,
        )
        if learned_only and multiplier <= 1:
            continue
        effective_cooldown = cooldown_entity * multiplier
        last_entity = _parse_dt(
            state.last_by_entity.get(entity_id, {}).get(finding.type)
        )
        if last_entity is not None and now - last_entity < effective_cooldown:
            return SuppressionDecision(
                suppress=True,
                reason_code=SUPPRESSION_REASON_ENTITY_COOLDOWN,
                context={
                    "entity_id": entity_id,
                    "type": finding.type,
                    "last_seen": state.last_by_entity.get(entity_id, {}).get(
                        finding.type
                    ),
                    "multiplier": multiplier,
                },
            )
    return None


def false_alarm_cooldown(
    state: SuppressionState,
    finding: AnomalyFinding,
    now: datetime,
    cooldown_entity: timedelta,
) -> SuppressionDecision | None:
    """
    Return the entity cooldown False Alarm lengthened for ``finding``, if any.

    Only pairs whose learned multiplier is above 1: the plain entity cooldown
    is renewed by every alert of the type, as the type cooldown is.
    """
    return _check_entity_cooldown(
        state, finding, now, cooldown_entity, learned_only=True
    )


# ---------------------------------------------------------------------------
# Registration helpers
# ---------------------------------------------------------------------------


def register_finding(
    state: SuppressionState, finding: AnomalyFinding, now: datetime
) -> None:
    """Register a finding occurrence for cooldown tracking."""
    iso = dt_util.as_utc(now).isoformat()
    state.last_by_type[finding.type] = iso
    for entity_id in finding.triggering_entities:
        per_entity = state.last_by_entity.setdefault(entity_id, {})
        per_entity[finding.type] = iso


def register_device_cooldown(
    state: SuppressionState, finding: AnomalyFinding, now: datetime
) -> None:
    """
    Start a finding's cooldown for its own devices only.

    For a finding held at autonomy level 0 (#783): a different device with a
    finding of the same type still alerts once the level rises. A finding
    with no device falls back to its type.
    """
    iso = dt_util.as_utc(now).isoformat()
    if not finding.triggering_entities:
        state.last_by_type[finding.type] = iso
        return
    for entity_id in finding.triggering_entities:
        state.last_by_entity.setdefault(entity_id, {})[finding.type] = iso


def cooldown_stamps(
    state: SuppressionState, finding: AnomalyFinding
) -> tuple[str | None, dict[str, str | None]]:
    """Return a finding's type and per-device cooldown stamps, to restore."""
    return state.last_by_type.get(finding.type), {
        entity_id: state.last_by_entity.get(entity_id, {}).get(finding.type)
        for entity_id in finding.triggering_entities
    }


def restore_cooldown_stamps(
    state: SuppressionState,
    finding: AnomalyFinding,
    stamps: tuple[str | None, dict[str, str | None]],
) -> None:
    """Put back the stamps ``cooldown_stamps`` read, undoing a registration."""
    by_type, by_entity = stamps
    if by_type is None:
        state.last_by_type.pop(finding.type, None)
    else:
        state.last_by_type[finding.type] = by_type
    for entity_id, stamp in by_entity.items():
        per_entity = state.last_by_entity.setdefault(entity_id, {})
        if stamp is None:
            per_entity.pop(finding.type, None)
            if not per_entity:
                state.last_by_entity.pop(entity_id, None)
        else:
            per_entity[finding.type] = stamp


def register_prompt(
    state: SuppressionState, finding: AnomalyFinding, now: datetime
) -> None:
    """Register an active prompt to avoid duplicates."""
    state.pending_prompts[finding.anomaly_id] = dt_util.as_utc(now).isoformat()


def resolve_prompt(state: SuppressionState, anomaly_id: str) -> None:
    """Resolve an active prompt once user responds."""
    state.pending_prompts.pop(anomaly_id, None)
    state.dismissed_prompts.pop(anomaly_id, None)


def renew_prompt(state: SuppressionState, anomaly_id: str, now: datetime) -> None:
    """
    Restart the pending-prompt hold for *anomaly_id* from *now*.

    For a False Alarm press (#1084): the alert stays quiet for the whole
    pending-prompt TTL after the press, as long as an unanswered alert does,
    instead of coming back when the shorter cooldowns end. The hold is marked
    as a dismissal, so a grouped push does not name the alert as a reminder
    while it runs (see ``prompt_is_dismissal``).
    """
    iso = dt_util.as_utc(now).isoformat()
    state.pending_prompts[anomaly_id] = iso
    state.dismissed_prompts[anomaly_id] = iso


def prompt_is_live(
    state: SuppressionState,
    anomaly_id: str,
    now: datetime,
    *,
    pending_prompt_ttl: timedelta,
) -> bool:
    """
    Return True while *anomaly_id*'s pending prompt still holds it.

    The engine purges an expired prompt only on its next run, so a prompt
    still stored may already have ended.
    """
    last_seen = _parse_dt(state.pending_prompts.get(anomaly_id))
    return last_seen is not None and not _is_pending_prompt_expired(
        last_seen, now, pending_prompt_ttl=pending_prompt_ttl
    )


def prompt_is_dismissal(state: SuppressionState, anomaly_id: str) -> bool:
    """Return True when *anomaly_id*'s pending prompt is a False Alarm hold."""
    at = state.dismissed_prompts.get(anomaly_id)
    return at is not None and state.pending_prompts.get(anomaly_id) == at


def register_snooze(
    state: SuppressionState,
    finding_type: str,
    duration: str,
    now: datetime,
) -> None:
    """
    Register a snooze for *finding_type*.

    *duration* must be one of ``SNOOZE_24H``, ``SNOOZE_7D``, or
    ``SNOOZE_PERMANENT``.  Callers are responsible for obtaining explicit user
    confirmation before writing a permanent snooze.
    """
    if duration == SNOOZE_24H:
        expiry = dt_util.as_utc(now + timedelta(hours=24)).isoformat()
        code = SUPPRESSION_REASON_USER_SNOOZE_24H
    elif duration == SNOOZE_7D:
        expiry = dt_util.as_utc(now + timedelta(days=7)).isoformat()
        code = SUPPRESSION_REASON_USER_SNOOZE_7D
    elif duration == SNOOZE_PERMANENT:
        expiry = SNOOZE_PERMANENT
        code = SUPPRESSION_REASON_USER_SNOOZE_PERMANENT
    else:
        LOGGER.warning("Unknown snooze duration %r; ignoring.", duration)
        return

    state.snoozed_until[finding_type] = {"until": expiry, "code": code}
    LOGGER.info(
        "Snooze registered for finding type %s (duration=%s, code=%s).",
        finding_type,
        duration,
        code,
    )


def record_cooldown_feedback(
    state: SuppressionState, entity_id: str, rule_type: str
) -> int:
    """
    Increment the learned cooldown multiplier for *rule_type*:*entity_id* by one.

    Call this when a user signals that a rule+entity combination is generating
    too many alerts (e.g. via a snooze or dismiss action).  The multiplier is
    keyed by ``"{rule_type}:{entity_id}"`` so that different rules for the same
    entity accumulate independent multipliers.

    The multiplier is capped at ``MAX_COOLDOWN_MULTIPLIER`` and applied to the
    base entity cooldown in :func:`should_suppress`.

    Returns the new multiplier value.
    """
    compound_key = f"{rule_type}:{entity_id}"
    current = state.learned_cooldown_multipliers.get(compound_key, 1)
    new_value = min(current + 1, MAX_COOLDOWN_MULTIPLIER)
    state.learned_cooldown_multipliers[compound_key] = new_value
    LOGGER.debug(
        "Learned cooldown multiplier for %s updated: %d → %d.",
        compound_key,
        current,
        new_value,
    )
    return new_value


def register_presence_grace(
    state: SuppressionState,
    person_entity_id: str,
    now: datetime,
    grace_minutes: int = 10,
) -> None:
    """
    Open a presence-grace window for *person_entity_id*.

    Called when a person's state changes (departure or arrival) so that
    transient presence-sensitive findings are suppressed during the
    transition period.
    """
    expiry = dt_util.as_utc(now + timedelta(minutes=grace_minutes)).isoformat()
    state.presence_grace_until[person_entity_id] = expiry


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


class SuppressionManager:
    """Manage suppression persistence for sentinel findings."""

    def __init__(self, hass: HomeAssistant) -> None:
        """Initialize persistent suppression state management."""
        self._store = Store(hass, STORE_VERSION, STORE_KEY)
        self._state = SuppressionState()
        self._read_only = False
        self._load_failed = False
        self._latch = StopLatch("Sentinel")

    @property
    def load_failed(self) -> bool:
        """
        Return True when the stored state could not be read at load.

        What was stored is then unknown, a stop of automatic actions
        included, and the next save replaces it (#789).
        """
        return self._load_failed

    @property
    def state(self) -> SuppressionState:
        """Return current suppression state."""
        return self._state

    @property
    def is_read_only(self) -> bool:
        """
        Return True when the store was loaded in read-only compatibility mode.

        This occurs when the persisted schema version is newer than the
        current code version (e.g. after a downgrade).  No new writes are
        accepted in this mode.
        """
        return self._read_only

    async def async_load(self) -> None:
        """Load suppression state from storage."""
        try:
            data = await self._store.async_load()
        except (HomeAssistantError, OSError, ValueError):
            LOGGER.warning("Sentinel suppression state could not be read.")
            self._load_failed = True
            return
        if not isinstance(data, dict):
            return

        stored_version = int(data.get("version", 1))
        if stored_version > SUPPRESSION_STATE_VERSION:
            # Newer schema than we understand — load read-only, force Level 0.
            LOGGER.warning(
                "Suppression state version %d is newer than supported version %d. "
                "Loading in read-only compatibility mode; sentinel forced to Level 0.",
                stored_version,
                SUPPRESSION_STATE_VERSION,
            )
            self._read_only = True
            # Still load what we can with safe defaults for unknown fields.
            self._state = SuppressionState.from_dict(data)
            return

        migrated = _migrate_suppression_state(data)
        self._state = SuppressionState.from_dict(migrated)

    def close(self, latch: StopLatch | None = None) -> None:
        """
        Refuse later saves; called once the engine has stopped (#988).

        A run that outlived the stop must not save over the state the
        reloaded entry's manager loads from the same store.
        """
        if latch is not None:
            # The owner's latch, so one stop logs one warning.
            self._latch = latch
        self._latch.close()

    async def async_save(self) -> bool:
        """Persist suppression state to storage; return True when it was written."""
        if self._latch.refuses("suppression state save"):
            return False
        if self._read_only:
            LOGGER.debug("Suppression state is read-only; skipping save.")
            return False
        try:
            await self._store.async_save(self._state.as_dict())
        except (HomeAssistantError, OSError, ValueError):
            return False
        return True
