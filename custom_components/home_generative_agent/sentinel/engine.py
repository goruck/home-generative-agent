"""Sentinel engine for proactive anomaly detection."""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

from homeassistant.const import (
    EVENT_STATE_CHANGED,
    STATE_HOME,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
)
from homeassistant.core import Context, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.event import async_track_point_in_utc_time
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.audit.store import NOT_TRIED_STATUSES
from custom_components.home_generative_agent.const import (
    ACTION_POLICY_AUTO_EXECUTE,
    CONF_EXPLAIN_ENABLED,
    CONF_SENTINEL_APPLIANCE_DURATION_MIN,
    CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W,
    CONF_SENTINEL_AUTH_IP_RETENTION_DAYS,
    CONF_SENTINEL_AUTO_EXEC_CANARY_MODE,
    CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES,
    CONF_SENTINEL_AUTONOMY_LEVEL,
    CONF_SENTINEL_AWAY_PLUG_DELAY_MIN,
    CONF_SENTINEL_AWAY_PLUGS,
    CONF_SENTINEL_BASELINE_DOW_MIN_SAMPLES,
    CONF_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT,
    CONF_SENTINEL_BASELINE_SUSTAINED_MINUTES,
    CONF_SENTINEL_BASELINE_WEEKLY_PATTERNS,
    CONF_SENTINEL_CAMERA_ENTRY_LINKS,
    CONF_SENTINEL_COOLDOWN_MINUTES,
    CONF_SENTINEL_ENABLED,
    CONF_SENTINEL_ENTITY_COOLDOWN_MINUTES,
    CONF_SENTINEL_HA_TOKEN_STALE_DAYS,
    CONF_SENTINEL_INTERVAL_SECONDS,
    CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH,
    CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT,
    CONF_SENTINEL_NETWORK_AUDIT_SHARE_DETAILS,
    CONF_SENTINEL_NETWORK_ENABLED,
    CONF_SENTINEL_NETWORK_GUEST_IDLE_DAYS,
    CONF_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN,
    CONF_SENTINEL_NETWORK_UNKNOWN_DEVICE_GRACE_MIN,
    CONF_SENTINEL_OUTDOOR_TEMPERATURE_ENTITY,
    CONF_SENTINEL_PENDING_PROMPT_TTL_MINUTES,
    CONF_SENTINEL_PRESENCE_GRACE_MINUTES,
    CONF_SENTINEL_QUIET_HOURS_END,
    CONF_SENTINEL_QUIET_HOURS_SEVERITIES,
    CONF_SENTINEL_QUIET_HOURS_START,
    CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS,
    CONF_SENTINEL_RUNTIME_OVERRIDE_TTL_MINUTES,
    CONF_SENTINEL_TRIAGE_MAX_PER_RUN,
    RECOMMENDED_SENTINEL_APPLIANCE_DURATION_MIN,
    RECOMMENDED_SENTINEL_APPLIANCE_POWER_THRESHOLD_W,
    RECOMMENDED_SENTINEL_AUTH_IP_RETENTION_DAYS,
    RECOMMENDED_SENTINEL_AUTO_EXEC_CANARY_MODE,
    RECOMMENDED_SENTINEL_AWAY_PLUG_DELAY_MIN,
    RECOMMENDED_SENTINEL_BASELINE_DOW_MIN_SAMPLES,
    RECOMMENDED_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT,
    RECOMMENDED_SENTINEL_BASELINE_SUSTAINED_MINUTES,
    RECOMMENDED_SENTINEL_BASELINE_WEEKLY_PATTERNS,
    RECOMMENDED_SENTINEL_ENABLED,
    RECOMMENDED_SENTINEL_HA_TOKEN_STALE_DAYS,
    RECOMMENDED_SENTINEL_NETWORK_AUDIT_SHARE_DETAILS,
    RECOMMENDED_SENTINEL_NETWORK_ENABLED,
    RECOMMENDED_SENTINEL_NETWORK_GUEST_IDLE_DAYS,
    RECOMMENDED_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN,
    RECOMMENDED_SENTINEL_NETWORK_UNKNOWN_DEVICE_GRACE_MIN,
    RECOMMENDED_SENTINEL_OUTDOOR_TEMPERATURE_ENTITY,
    RECOMMENDED_SENTINEL_PENDING_PROMPT_TTL_MINUTES,
    RECOMMENDED_SENTINEL_PRESENCE_GRACE_MINUTES,
    RECOMMENDED_SENTINEL_QUIET_HOURS_SEVERITIES,
    RECOMMENDED_SENTINEL_TRIAGE_MAX_PER_RUN,
    SENTINEL_SEVERITIES,
    SENTINEL_TRIAGE_CALL_GAP_S,
    SIGNAL_SENTINEL_RUN_COMPLETE,
)
from custom_components.home_generative_agent.core.rule_sensor_guard import (
    async_sync_rule_cannot_fire_issue,
)
from custom_components.home_generative_agent.core.stop_latch import StopLatch
from custom_components.home_generative_agent.core.utils import (
    EXCLUSION_ENTRY_MAX_LEN,
    cancel_and_wait,
    cancel_requested,
    sentinel_calls_gated,
    valid_exclusion_entry,
    verify_pin,
    wait_sentinel_call_gap,
)
from custom_components.home_generative_agent.snapshot.builder import (
    async_build_full_state_snapshot,
)
from custom_components.home_generative_agent.snapshot.network import (
    CAP_CLIENTS,
    CAP_COUNTER_BASELINES,
    NetworkBuildContext,
    async_collect_auth_observation,
    radio_cap,
)
from custom_components.home_generative_agent.snapshot.presence import (
    person_at_home,
    zone_states,
)
from custom_components.home_generative_agent.snapshot.radio import (
    is_z2m_permit_join_entry,
)
from custom_components.home_generative_agent.snapshot.upnp import (
    POSTURE_MEMORY_KEYS,
)

from . import owed as owed_alerts
from .alarm_enrichment import async_enrich_alarm_last_changed
from .autonomy import autonomy_level, override_minutes
from .baseline import is_cyclical
from .correlator import SentinelCorrelator
from .dynamic_rules import (
    RuleSensorLogs,
    drop_covered_by_appliance_away,
    evaluate_dynamic_rules,
)
from .execution import (
    MIN_AUTO_EXECUTE_LEVEL,
    ExecutionState,
    SentinelExecutionService,
    executable_actions,
    is_callable_action,
    level_increase_pin_required,
)
from .hvac_context import apply_hvac_context
from .lock_enrichment import async_enrich_lock_last_changed
from .logging_utils import RepeatingLogLimiter
from .models import (
    SEVERITY_RANK,
    STATE_AFTER_SERVICE,
    AnomalyFinding,
    CompoundFinding,
    FindingAction,
)
from .network_audit import NetworkAuditReport, build_report, empty_report
from .network_inventory import (
    ROUTER_SOURCE,
    SOURCE_LABELS,
    client_key,
    client_observation,
)
from .notifier import (
    AlsoPartners,
    action_line,
    any_call_made,
    canary_line,
    is_security_copy,
    related_findings_line,
)
from .power_enrichment import PowerOnSince, async_enrich_power_last_changed
from .rules.alarm_disarmed_external_threat import AlarmDisarmedDuringExternalThreatRule
from .rules.appliance_power_duration import AppliancePowerDurationRule
from .rules.camera_entry_unsecured import CameraEntryUnsecuredRule
from .rules.camera_missing_snapshot import CameraMissingSnapshotRule
from .rules.ha_addon_exposed_port import HaAddonExposedPortRule
from .rules.ha_addon_unprotected import HaAddonUnprotectedRule
from .rules.ha_cloud_remote_ui_enabled import HaCloudRemoteUiEnabledRule
from .rules.ha_failed_logins import HaFailedLoginsRule
from .rules.ha_http_proxy_misconfigured import HaHttpProxyMisconfiguredRule
from .rules.ha_long_lived_token_stale import HaLongLivedTokenStaleRule
from .rules.ha_new_admin_or_token import HaNewAdminOrTokenRule
from .rules.ha_sensitive_entity_exposed_without_pin import (
    HaSensitiveEntityExposedWithoutPinRule,
)
from .rules.ha_trusted_networks_bypass_login import HaTrustedNetworksBypassLoginRule
from .rules.ha_webhook_automation_public import HaWebhookAutomationPublicRule
from .rules.network_client_usage_anomaly import (
    NetworkClientUsageAnomalyRule,
    hour_metrics,
    usage_coverage,
)
from .rules.network_common import CHANGE_ALERT_RULE_TYPES, NETWORK_RULE_TYPES
from .rules.network_guest_client_present import NetworkGuestClientPresentRule
from .rules.network_public_ip_changed import NetworkPublicIpChangedRule
from .rules.network_router_posture import (
    NetworkDdnsEnabledRule,
    NetworkGuestNetworkIdleRule,
    NetworkProtectionDisabledRule,
    NetworkWpa3DisabledRule,
)
from .rules.network_router_update_pending import NetworkRouterUpdatePendingRule
from .rules.network_unconfigured_discovered_device import (
    NetworkUnconfiguredDiscoveredDeviceRule,
)
from .rules.network_unknown_device_joined import NetworkUnknownDeviceJoinedRule
from .rules.network_upnp_enabled import NetworkUpnpEnabledRule
from .rules.network_upnp_port_mapping_added import NetworkUpnpPortMappingAddedRule
from .rules.open_entry_while_away import OpenEntryWhileAwayRule
from .rules.pet_detected_at_night_no_occupancy import PetDetectedAtNightNoOccupancyRule
from .rules.phone_battery_low_at_night import PhoneBatteryLowAtNightRule
from .rules.plug_on_while_away import PlugOnWhileAwayRule
from .rules.radio_coordinator_update_pending import RadioCoordinatorUpdatePendingRule
from .rules.radio_new_device_joined import RadioNewDeviceJoinedRule
from .rules.security_device_unavailable import SecurityDeviceUnavailableRule
from .rules.unknown_person_camera_night_home import UnknownPersonAtNightWhileHomeRule
from .rules.unknown_person_camera_no_home import UnknownPersonCameraNoHomeRule
from .rules.unlocked_lock_at_night import UnlockedLockAtNightRule
from .rules.vehicle_detected_near_camera import VehicleDetectedNearCameraRule
from .rules.zigbee_permit_join_open import ZigbeePermitJoinOpenRule
from .rules.zwave_inclusion_active import ZwaveInclusionActiveRule
from .rules.zwave_insecure_security_class import ZwaveInsecureSecurityClassRule
from .suppression import (
    SUPPRESSION_REASON_ACTION_BEFORE_NOTICE,
    SUPPRESSION_REASON_AUTONOMY_PASSIVE,
    SUPPRESSION_REASON_ENTITY_COOLDOWN,
    SUPPRESSION_REASON_NO_LONGER_DUE,
    SUPPRESSION_REASON_NOT_SUPPRESSED,
    SUPPRESSION_REASON_NOTIFIER_DUPLICATE,
    SUPPRESSION_REASON_PENDING_PROMPT,
    SUPPRESSION_REASON_TRIAGE_SUPPRESSED,
    SUPPRESSION_REASON_TYPE_COOLDOWN,
    SUPPRESSION_REASON_USER_SNOOZE_7D,
    SUPPRESSION_REASON_USER_SNOOZE_24H,
    SUPPRESSION_REASON_USER_SNOOZE_PERMANENT,
    SuppressionManager,
    cooldown_stamps,
    false_alarm_cooldown,
    is_snoozed,
    prompt_is_dismissal,
    purge_expired_prompts,
    register_device_cooldown,
    register_finding,
    register_presence_grace,
    register_prompt,
    resolve_prompt,
    restore_cooldown_stamps,
    should_suppress,
)
from .triage import (
    TRIAGE_HEALTH_KEYS,
    TRIAGE_REASON_CAP,
    TRIAGE_REASON_DEFERRED,
    TRIAGE_SUPPRESS,
    SentinelTriageService,
    TriageDecision,
    battery_at_floor,
    triage_memo_key,
)
from .trigger_scheduler import SentinelTriggerScheduler, TriggerRecord

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from homeassistant.core import Event, EventStateChangedData, HomeAssistant, State

    from custom_components.home_generative_agent.audit.store import AuditStore
    from custom_components.home_generative_agent.explain.llm_explain import LLMExplainer
    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
    )

    from .auth_inventory import AuthInventory, ObservedUser
    from .baseline import SentinelBaselineUpdater
    from .network_inventory import NetworkInventory
    from .notifier import SentinelNotifier
    from .pseudonymizer import Pseudonymizer
    from .rule_registry import RuleRegistry
    from .rules import StaticRule
    from .suppression import SuppressionDecision

LOGGER = logging.getLogger(__name__)

# Note carried by the ``disabled`` audit report; the tool echoes it verbatim.
NETWORK_AUDIT_DISABLED_NOTE = (
    "The network and Home Assistant security audit is turned off in the "
    "Sentinel options (option 'Enable network and Home Assistant security "
    "audit'). Turn it on to run these checks."
)


# What may hold a constituent, its pending prompt set aside, when only its own
# reminder clock does: a grouped push may name it and restart the clock
# (issue #736).
_REMINDER_CLOCK_REASONS: frozenset[str] = frozenset(
    {
        SUPPRESSION_REASON_NOT_SUPPRESSED,
        SUPPRESSION_REASON_TYPE_COOLDOWN,
        SUPPRESSION_REASON_ENTITY_COOLDOWN,
    }
)

# Why a finding was stopped, when that stop is the user's or triage's final
# word rather than a timing matter: a new-device alert stopped this way is
# settled, while a cooldown or quiet hours only postpone it.
_FINAL_SUPPRESSION_REASONS: frozenset[str] = frozenset(
    {
        SUPPRESSION_REASON_USER_SNOOZE_24H,
        SUPPRESSION_REASON_USER_SNOOZE_7D,
        SUPPRESSION_REASON_USER_SNOOZE_PERMANENT,
        SUPPRESSION_REASON_TRIAGE_SUPPRESSED,
    }
)

# Change rules that compare against the engine's posture memory, mapped to
# the memory keys they read: the value and the entity it was read from (see
# snapshot/upnp.py), held back together.
# The counter-baseline read runs on the detection path: bounded so a slow
# database never holds the cycle (the rule is then listed as not run).
COUNTER_BASELINE_FETCH_TIMEOUT_S = 5.0
COUNTER_BASELINES_PARTIAL_NOTE = (
    "Usage baselines cover {covered} of {reporting} devices reporting today's "
    "traffic; the others need more samples before they are checked."
)

_POSTURE_MEMORY_RULES: dict[str, tuple[str, ...]] = {
    NetworkPublicIpChangedRule.rule_id: ("public_ip_key", "public_ip_entity_id"),
    NetworkUpnpPortMappingAddedRule.rule_id: (
        "upnp_port_mapping_count",
        "upnp_port_mapping_entity_id",
    ),
}

# Rules that alert once on a change and stay owed until the alert reaches the
# user (the auth and network inventories, posture memory). Held at autonomy
# level 0 they start no cooldown, so they alert once the level rises
# (#783); held back by a cooldown, quiet hours or a pending prompt at any
# level they are owed too (#801). They are audited once per cooldown
# meanwhile, not every cycle.
_CHANGE_ALERT_RULES: frozenset[str] = CHANGE_ALERT_RULE_TYPES


@dataclass
class GatedEvaluation:
    """Outcome of one capability-gated pass over a set of static rules."""

    capabilities: set[str]
    findings: list[AnomalyFinding] = field(default_factory=list)
    evaluated_rules: list[str] = field(default_factory=list)
    # rule_id -> the capability paths the snapshot lacks
    inactive_rules: dict[str, list[str]] = field(default_factory=dict)
    # rule_ids whose ``evaluate`` raised
    failed_rules: list[str] = field(default_factory=list)


# Module-level in-memory store for runtime autonomy-level overrides.
# Maps entry_id -> (level: int, expires_at: datetime)
_AUTONOMY_OVERRIDES: dict[str, tuple[int, datetime]] = {}
# The configured level each override was set over (#783). An override is
# relative to that level: once the configured level changes, it no longer
# applies, so a level-3 override cannot outlive a lowered configuration and a
# muted one cannot outlive a raised one.
_OVERRIDE_BASES: dict[str, int] = {}
# entry_id -> what the hourly action limit and the idempotency window count.
# Here, like the overrides, so an options save (a reload) does not start the
# hour again (#789). In memory only: a restart does.
_EXECUTION_STATES: dict[str, ExecutionState] = {}


def forget_entry(entry_id: str) -> None:
    """Drop what is kept per entry across reloads, once the entry is removed."""
    _AUTONOMY_OVERRIDES.pop(entry_id, None)
    _OVERRIDE_BASES.pop(entry_id, None)
    _EXECUTION_STATES.pop(entry_id, None)


# ---------------------------------------------------------------------------
# Entity → anomaly-type mapping for event-driven triggering
# ---------------------------------------------------------------------------

# Domains always mapped to a specific anomaly type.
_DOMAIN_TO_ANOMALY_TYPE: dict[str, str] = {
    "lock": "unlocked_lock_at_night",
    "camera": "camera_entry_unsecured",
    "person": "open_entry_while_away",
    "alarm_control_panel": "alarm_disarmed_during_external_threat",
}

# Binary-sensor device classes mapped to anomaly types.
_DEVICE_CLASS_TO_ANOMALY_TYPE: dict[str, str] = {
    "door": "open_entry_while_away",
    "window": "open_entry_while_away",
    "gate": "open_entry_while_away",
    "motion": "camera_entry_unsecured",
    "occupancy": "unknown_person_camera_no_home",
}


def _anomaly_type_for_state(entity_id: str, new_state: State) -> str | None:
    """
    Return the sentinel anomaly type for an entity state change.

    Returns None if the entity is not relevant for event-driven triggering.
    """
    domain = entity_id.split(".", maxsplit=1)[0] if "." in entity_id else ""

    if domain in _DOMAIN_TO_ANOMALY_TYPE:
        return _DOMAIN_TO_ANOMALY_TYPE[domain]

    if domain == "image":
        # This integration's Last Event image entities update when a
        # face-recognition result lands — minutes after the motion event that
        # started the analysis. The unknown-person rules gate on a 10-minute
        # sighting freshness window, so without this wake-up a sighting could
        # expire between polls on installs with a long
        # sentinel_interval_seconds. Gate on the attributes only our
        # LastEventImage entities carry: an unqualified image-domain match
        # would let chatty third-party image entities (robot-vacuum maps,
        # weather radar) drive near-continuous evaluations.
        attrs = new_state.attributes
        if "camera_id" in attrs and "recognized_people" in attrs:
            return "unknown_person_camera_no_home"
        return None

    if domain == "binary_sensor":
        device_class = new_state.attributes.get("device_class", "")
        return _DEVICE_CLASS_TO_ANOMALY_TYPE.get(device_class)

    return None


class SentinelEngine:
    """Periodic sentinel evaluation loop."""

    def __init__(  # noqa: PLR0913, PLR0915
        self,
        hass: HomeAssistant,
        options: dict[str, object],
        suppression: SuppressionManager,
        notifier: SentinelNotifier,
        audit_store: AuditStore,
        explainer: LLMExplainer | None = None,
        *,
        rule_registry: RuleRegistry | None = None,
        entry_id: str | None = None,
        triage_service: SentinelTriageService | None = None,
        baseline_updater: SentinelBaselineUpdater | None = None,
        run_stats: dict[str, Any] | None = None,
        auth_inventory: AuthInventory | None = None,
        pseudonymizer: Pseudonymizer | None = None,
        network_inventory: NetworkInventory | None = None,
    ) -> None:
        """Initialize sentinel dependencies and runtime state."""
        self._hass = hass
        self._options = options
        # Network / HA-security audit dependencies (docs/network-security-plan.md).
        self._auth_inventory = auth_inventory
        self._pseudonymizer = pseudonymizer
        self._network_inventory = network_inventory
        # Posture values remembered from the previous run for the change rules
        # (public IP, UPnP port-mapping count, and the sensors they came from).
        # Loaded from the device inventory store so a change across a restart
        # is still seen; in-process only when there is no store.
        self._network_posture_memory: dict[str, Any] = (
            dict(network_inventory.posture_memory)
            if network_inventory is not None
            else {}
        )
        # Suppression reason of the last finding _dispatch_item stopped (None
        # when it was delivered), read by callers that must tell a snooze from
        # a cooldown (the device inventory's pending alerts).
        self._last_dispatch_reason: str | None = None
        # Findings held (at level 0, or a change alert held back at any level,
        # #801): anomaly_id -> when last audited.
        self._passive_recorded: dict[str, datetime] = {}
        # Findings triage suppressed, by what the model was shown
        # (triage_memo_key) -> when to ask it again. Not saved: a restart costs
        # one more model call per finding.
        self._triage_suppressed: dict[tuple[str, str], datetime] = {}
        # Each 'on' power sensor's episode start, so a run reads only the
        # readings since the last one. Not saved: a restart walks back again.
        self._power_on_since: dict[str, PowerOnSince] = {}
        # Owed replays: when each kind last skipped its type cooldown, and the
        # ones delivered this run.
        self._replay_cooldown_skipped: dict[str, datetime] = {}
        self._owed_replayed: list[AnomalyFinding] = []
        # What the notifier returned for the last item sent (False: dropped as
        # a repeat).
        self._last_dispatch_sent: bool | None = None
        self._network_enabled = bool(
            options.get(
                CONF_SENTINEL_NETWORK_ENABLED, RECOMMENDED_SENTINEL_NETWORK_ENABLED
            )
        )
        self._network_audit_share_details = bool(
            options.get(
                CONF_SENTINEL_NETWORK_AUDIT_SHARE_DETAILS,
                RECOMMENDED_SENTINEL_NETWORK_AUDIT_SHARE_DETAILS,
            )
        )
        self._suppression = suppression
        self._notifier = notifier
        # The notifier flushes batches and sends the digest on its own clock:
        # it asks whether Sentinel is at level 0 first (#783).
        notifier.set_silence_check(self._is_passive)
        self._audit_store = audit_store
        self._explainer = explainer
        self._rule_registry = rule_registry
        # Dynamic rules last logged as unable to check a sensor (#960, #1082).
        self._rule_sensor_logs = RuleSensorLogs()
        self._entry_id = entry_id
        self._triage_service = triage_service
        # Explanations share the per-run model-call limit (#866): calls made
        # this run, the limit, and whether one was deferred to chat (then the
        # run's remaining explanations are skipped).
        self._explain_calls_this_run = 0
        self._explain_limit = RECOMMENDED_SENTINEL_TRIAGE_MAX_PER_RUN
        self._explain_deferred_this_run = False
        self._baseline_updater = baseline_updater
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._correlator = SentinelCorrelator()
        self._trigger_scheduler = SentinelTriggerScheduler()
        self._execution_service = SentinelExecutionService(
            dict(options),
            hass=hass,
            state=(
                _EXECUTION_STATES.setdefault(entry_id, ExecutionState())
                if entry_id
                else None
            ),
        )
        self._execution_service.is_stopped = self.actions_stopped
        # A stop or resume of automatic actions not yet written to storage.
        self._stop_unsaved = False
        self._log_limiter = RepeatingLogLimiter(LOGGER)
        self._rule_entity_exclusions = _parse_rule_entity_exclusions(
            options.get(CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS)
        )
        self._excluded_trigger_count = 0
        if self._rule_entity_exclusions:
            # One-time visibility that exclusions now also gate event-driven
            # triggering (#481) — upgrading users configured them when they
            # only filtered findings.
            LOGGER.info(
                "Sentinel entity exclusions active for %d anomaly type key(s); "
                "matching entities are excluded from findings and from "
                "event-driven triggering (evaluation falls back to polling).",
                len(self._rule_entity_exclusions),
            )
        # Kept by name: its plug list wakes the engine, and its trip schedules
        # one run for when the wait ends (#789).
        self._plug_rule = PlugOnWhileAwayRule(
            plugs=_text_items(options.get(CONF_SENTINEL_AWAY_PLUGS)),
            delay_min=_coerce_int(
                options.get(CONF_SENTINEL_AWAY_PLUG_DELAY_MIN),
                default=RECOMMENDED_SENTINEL_AWAY_PLUG_DELAY_MIN,
            ),
            is_entity_excluded=self._entity_excluded_for_type,
            dry_run_in_force=self._dry_run_in_force,
        )
        # When this trip's empty home was first seen, or None with someone
        # home: an appliance left running is one anomaly per trip (#1270).
        # In memory, so a restart during a trip starts a new one.
        self._away_since: datetime | None = None
        self._plug_wake: Callable[[], None] | None = None
        self._plug_wake_at: datetime | None = None
        # Contexts automations and scripts started lately, by id, with when:
        # a plug they switch on is not someone's new event (#789). An
        # automation a timer triggers has no parent context to tell.
        self._automated_contexts: dict[str, datetime] = {}
        self._rules: list[StaticRule] = []
        self._rules.extend(
            [
                UnlockedLockAtNightRule(),
                OpenEntryWhileAwayRule(),
                AppliancePowerDurationRule(
                    power_threshold_w=_coerce_float(
                        options.get(CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W),
                        RECOMMENDED_SENTINEL_APPLIANCE_POWER_THRESHOLD_W,
                    ),
                    duration_min=_coerce_int(
                        options.get(CONF_SENTINEL_APPLIANCE_DURATION_MIN),
                        default=RECOMMENDED_SENTINEL_APPLIANCE_DURATION_MIN,
                    ),
                ),
                self._plug_rule,
                CameraEntryUnsecuredRule(
                    camera_entry_links=cast(
                        "dict[str, list[str]]",
                        options.get(CONF_SENTINEL_CAMERA_ENTRY_LINKS) or {},
                    ),
                    is_entity_excluded=self._entity_excluded_for_type,
                ),
                UnknownPersonCameraNoHomeRule(),
                UnknownPersonAtNightWhileHomeRule(),
                VehicleDetectedNearCameraRule(),
                PetDetectedAtNightNoOccupancyRule(),
                CameraMissingSnapshotRule(),
                AlarmDisarmedDuringExternalThreatRule(),
                PhoneBatteryLowAtNightRule(),
                # Network / HA-security rules. Each declares ``requires`` and is
                # skipped (and reported on the health sensor) when the snapshot's
                # network section lacks a capability it needs.
                HaSensitiveEntityExposedWithoutPinRule(
                    is_entity_excluded=self._entity_excluded_for_type
                ),
                HaNewAdminOrTokenRule(),
                HaLongLivedTokenStaleRule(
                    stale_days=_coerce_int(
                        options.get(CONF_SENTINEL_HA_TOKEN_STALE_DAYS),
                        default=RECOMMENDED_SENTINEL_HA_TOKEN_STALE_DAYS,
                    )
                ),
                HaFailedLoginsRule(),
                HaCloudRemoteUiEnabledRule(),
                HaAddonExposedPortRule(),
                HaAddonUnprotectedRule(),
                HaWebhookAutomationPublicRule(
                    is_entity_excluded=self._entity_excluded_for_type
                ),
                HaTrustedNetworksBypassLoginRule(),
                HaHttpProxyMisconfiguredRule(),
                SecurityDeviceUnavailableRule(
                    offline_minutes=_coerce_int(
                        options.get(CONF_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN),
                        default=RECOMMENDED_SENTINEL_NETWORK_OFFLINE_DEVICE_MIN,
                    ),
                    is_entity_excluded=self._entity_excluded_for_type,
                ),
                NetworkUnconfiguredDiscoveredDeviceRule(),
                NetworkRouterUpdatePendingRule(
                    is_entity_excluded=self._entity_excluded_for_type
                ),
                NetworkUpnpEnabledRule(),
                NetworkPublicIpChangedRule(),
                NetworkUpnpPortMappingAddedRule(),
                NetworkGuestNetworkIdleRule(
                    idle_days=_coerce_int(
                        options.get(CONF_SENTINEL_NETWORK_GUEST_IDLE_DAYS),
                        default=RECOMMENDED_SENTINEL_NETWORK_GUEST_IDLE_DAYS,
                    ),
                ),
                NetworkWpa3DisabledRule(),
                NetworkProtectionDisabledRule(),
                NetworkDdnsEnabledRule(),
                RadioNewDeviceJoinedRule(),
                NetworkUnknownDeviceJoinedRule(
                    grace_minutes=_coerce_int(
                        options.get(CONF_SENTINEL_NETWORK_UNKNOWN_DEVICE_GRACE_MIN),
                        default=RECOMMENDED_SENTINEL_NETWORK_UNKNOWN_DEVICE_GRACE_MIN,
                    ),
                    is_entity_excluded=self._entity_excluded_for_type,
                ),
                NetworkGuestClientPresentRule(
                    is_entity_excluded=self._entity_excluded_for_type
                ),
                NetworkClientUsageAnomalyRule(
                    is_entity_excluded=self._entity_excluded_for_type
                ),
                ZwaveInsecureSecurityClassRule(),
                ZigbeePermitJoinOpenRule(
                    is_entity_excluded=self._entity_excluded_for_type
                ),
                ZwaveInclusionActiveRule(),
                RadioCoordinatorUpdatePendingRule(
                    is_entity_excluded=self._entity_excluded_for_type
                ),
            ]
        )
        # Per-type cooldown floors declared by posture rules (see const).
        self._rule_cooldown_floors: dict[str, timedelta] = {
            rule.rule_id: timedelta(minutes=rule.cooldown_minutes)
            for rule in self._rules
            if rule.cooldown_minutes > 0
        }
        # Per-entity cooldown floors: a rule that reports one finding per
        # device keeps each device quiet on its own, not the whole type.
        self._rule_entity_cooldown_floors: dict[str, timedelta] = {
            rule.rule_id: timedelta(minutes=minutes)
            for rule in self._rules
            if (minutes := getattr(rule, "entity_cooldown_minutes", 0)) > 0
        }
        # Event-driven triggering — unsubscribe callbacks.
        self._event_unsubscribers: list[Callable[[], None]] = []
        # Presence tracking for grace-window registration.
        # Stores the set of person entity IDs known to be home from the last run.
        self._last_people_home: set[str] = set()
        # Cyclical load sustained deviation gate (Sprint 4).
        # Maps (entity_id, deviation direction) -> datetime when the entity first
        # deviated that way in the current sustained episode.  Reset on engine stop.
        # Note: HA restart clears this dict; the first compressor-on cycle after
        # restart waits the full sustained_minutes before notifying (acceptable).
        self._cyclical_deviation_since: dict[tuple[str, str], datetime] = {}
        # Run telemetry exposed to SentinelHealthSensor.
        self.run_stats: dict[str, Any] = run_stats if run_stats is not None else {}
        # One-way latch set by stop(). An engine belongs to exactly one
        # config-entry setup, so once it has been stopped it must never run
        # again — see the note in start().
        self._stopped = False
        # Closed once stop() has stopped waiting for the run loop: a run that
        # outlived the wait (#985) then saves nothing (#988), through the
        # collaborators closed with it; its pushes still go out (see
        # _close_side_effects). Actions are refused from the stop's start.
        self._latch = StopLatch("Sentinel")
        # The on-demand run in progress (async_run_now), stopped with the loop.
        self._run_now_task: asyncio.Task[None] | None = None

    @property
    def network_audit_share_details(self) -> bool:
        """Whether the audit tool may hand the chat model the findings' details."""
        return self._network_audit_share_details

    @property
    def learned_suppressions_count(self) -> int:
        """
        Count of distinct ``{rule_type}:{entity_id}`` pairs with learned multipliers.

        Each entry represents a finding type+entity that was snoozed or dismissed,
        extending its cooldown.  Exposed on the health sensor as
        ``learned_suppressions_active``.
        """
        return len(self._suppression.state.learned_cooldown_multipliers)

    @property
    def cyclical_entities_gated_count(self) -> int:
        """
        Count of cyclical entities currently held by the sustained deviation gate.

        Each entry is an entity_id whose deviation finding is being suppressed
        while waiting for the sustained_minutes threshold to elapse.  Exposed on
        the health sensor as ``cyclical_entities_gated``.
        """
        return len({entity_id for entity_id, _ in self._cyclical_deviation_since})

    # ---------------------------------------------------------------------- #
    # Autonomy level management
    # ---------------------------------------------------------------------- #

    def set_autonomy_level(
        self, entry_id: str, level: int, pin: str | None = None
    ) -> None:
        """
        Set a runtime autonomy-level override (TTL-bounded).

        Raises HomeAssistantError if a PIN is required for a level increase and
        the supplied PIN is missing or does not match the stored hash. With the
        gate on, a call without the PIN cannot push a raised level's expiry
        later, so re-requesting the current level does not renew it (#762).
        """
        if self._stopped:
            # The service stays registered until the unload finishes; a write
            # from this engine's old options would carry into the reloaded one.
            msg = "Sentinel is reloading; try again in a moment."
            raise HomeAssistantError(msg)
        require_pin = level_increase_pin_required(self._options)
        current_level = self.get_autonomy_level(entry_id)
        base_level = self._base_autonomy_level()
        pin_verified = False
        # Ending a stop of automatic actions is an increase, whatever the
        # level in force says: the stop outlives the lowered level (#789).
        resuming = level >= MIN_AUTO_EXECUTE_LEVEL and self.actions_stopped()
        # Returning to the configured level after lowering it is not an increase.
        if require_pin and (level > max(current_level, base_level) or resuming):
            self._require_stored_pin()
            if not pin:
                msg = (
                    "A PIN is required to increase the autonomy level. "
                    "Provide 'pin' in the service call data."
                )
                raise HomeAssistantError(msg)
            self._verify_level_increase_pin(pin)
            pin_verified = True
        elif require_pin and pin and level >= current_level and level > base_level:
            # Renewing a raised level with the PIN gets a fresh TTL. A decrease
            # is never checked, so a stale PIN cannot block lowering the level.
            self._verify_level_increase_pin(pin)
            pin_verified = True
        # Bounded as the form bounds it: a legacy or hand-edited 0 would end
        # the override at once, and a huge value overflows the timedelta.
        ttl_minutes = override_minutes(
            self._options.get(CONF_SENTINEL_RUNTIME_OVERRIDE_TTL_MINUTES)
        )
        expires_at = dt_util.utcnow() + timedelta(minutes=ttl_minutes)
        existing = _AUTONOMY_OVERRIDES.get(entry_id)
        if require_pin and not pin_verified and level > base_level and existing:
            expires_at = min(expires_at, existing[1])
        _AUTONOMY_OVERRIDES[entry_id] = (level, expires_at)
        _OVERRIDE_BASES[entry_id] = base_level
        self._set_actions_stopped(level, base_level)
        if level < 1:
            # Triage stops with it; its notice must not stay up (#1195).
            self._hide_triage_issue()
        # Level 0 silences every finding alert until it ends: say so louder.
        LOGGER.log(
            logging.WARNING if level == 0 else logging.INFO,
            "Sentinel autonomy level set to %s for entry %s (expires %s).",
            level,
            entry_id,
            expires_at.isoformat(),
        )

    def _set_actions_stopped(self, level: int, base_level: int) -> None:
        """
        Stop automatic actions on a level under 2, resume them on 2 or 3.

        Lowering the level is the emergency stop. The lowered level ends
        after its duration, or with a restart, and the configured level 2 or
        3 would then act again with nobody having said so. So the stop is
        kept apart from the level and saved: alerts come back when the
        lowered level ends, actions only when a level of 2 or 3 is set by
        this service again, or the configured level is changed.
        """
        state = self._suppression.state
        if level < MIN_AUTO_EXECUTE_LEVEL <= base_level:
            stopped = {"at": dt_util.utcnow().isoformat(), "base": base_level}
        elif level >= MIN_AUTO_EXECUTE_LEVEL:
            stopped = {}
        else:
            return
        if stopped and self.actions_stopped():
            # Stopped again while stopped: the first time is kept. The stop
            # in force, not any record: one left from another configured
            # level must not keep a new stop from being set.
            return
        if not stopped and not state.actions_stopped:
            return
        was_stopped = self.actions_stopped()
        state.actions_stopped = stopped
        # Saved by the caller (see async_save_stop): this is not a coroutine.
        self._stop_unsaved = True
        if bool(stopped) != was_stopped:
            LOGGER.warning(
                "Sentinel automatic actions %s for entry %s.",
                "stopped until a level of 2 or 3 is set again"
                if stopped
                else "resumed",
                self._entry_id,
            )

    def actions_stopped(self) -> bool:
        """
        Return True while a stop of automatic actions is in force.

        A stop set over a configured level that has since changed no longer
        applies, like an override (#783): setting the level in the options
        is saying what Sentinel may do. A record whose level cannot be read
        (a hand-edited file) is in force at every level.
        """
        stopped = self._suppression.state.actions_stopped
        if not stopped:
            return False
        base = stopped.get("base")
        if isinstance(base, bool) or not isinstance(base, int):
            return True
        return base == self._base_autonomy_level()

    async def async_save_stop(self) -> bool:
        """
        Save a stop or resume of automatic actions; False when it was not saved.

        A stop that is not saved holds only until a restart, so the caller
        must say so. Tried again on every call until a save succeeds.
        """
        if not self._stop_unsaved:
            return True
        if await self._suppression.async_save():
            self._stop_unsaved = False
            return True
        LOGGER.error(
            "Sentinel could not save that automatic actions are %s for entry %s; "
            "a restart will forget it.",
            "stopped" if self.actions_stopped() else "resumed",
            self._entry_id,
        )
        return False

    def _settle_stop_at_start(self) -> None:
        """
        Bring the stored stop in line with the configured level, at start.

        A record left from another configured level is dropped: left there
        it would come back into force if the level were ever set back. When
        the stored state could not be read, a stop may have been lost with
        it, so one is set: the next save would replace the unread file.
        """
        state = self._suppression.state
        base = self._base_autonomy_level()
        if state.actions_stopped and not self.actions_stopped():
            state.actions_stopped = {}
            self._stop_unsaved = True
        elif (
            getattr(self._suppression, "load_failed", False)
            and base >= MIN_AUTO_EXECUTE_LEVEL
            and not state.actions_stopped
        ):
            state.actions_stopped = {
                "at": dt_util.utcnow().isoformat(),
                "base": base,
                "why": "state_unreadable",
            }
            self._stop_unsaved = True
            LOGGER.warning(
                "Sentinel's saved state could not be read, so a stop of "
                "automatic actions may have been lost: they are stopped for "
                "entry %s.",
                self._entry_id,
            )
        if self._stop_unsaved:
            self._hass.async_create_task(self.async_save_stop())

    def _require_stored_pin(self) -> tuple[str, str]:
        """
        Return the stored PIN hash and salt, or raise saying how to set one.

        The gate can be on with no PIN stored (an Advanced save before #762
        that checked the box with the PIN blank). Nothing can match then, so
        say what to change rather than asking the caller for a PIN.
        """
        pin_hash = str(self._options.get(CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH, ""))
        pin_salt = str(self._options.get(CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT, ""))
        if not pin_hash or not pin_salt:
            msg = (
                "Sentinel requires a PIN to raise the autonomy level, but none "
                "is set. Set one in Sentinel setup (Advanced), or turn off "
                "'Require PIN for autonomy level increases'."
            )
            raise HomeAssistantError(msg)
        return pin_hash, pin_salt

    def _verify_level_increase_pin(self, pin: str) -> None:
        """Raise HomeAssistantError unless ``pin`` matches the stored hash."""
        pin_hash, pin_salt = self._require_stored_pin()
        if not verify_pin(str(pin), hashed=pin_hash, salt=pin_salt):
            msg = "Invalid PIN for autonomy level increase."
            raise HomeAssistantError(msg)

    def get_autonomy_level(self, entry_id: str) -> int:
        """
        Return the current effective autonomy level.

        Checks the in-memory override (respecting TTL); falls back to the
        config value ``CONF_SENTINEL_AUTONOMY_LEVEL``, then the recommended
        default. An override set over a configured level that has since
        changed no longer applies, and is discarded (#783).
        """
        base = self._base_autonomy_level()
        override = _AUTONOMY_OVERRIDES.get(entry_id)
        if override is not None:
            level, expires_at = override
            set_over = _OVERRIDE_BASES.get(entry_id, base)
            if dt_util.utcnow() < expires_at and set_over == base:
                return level
            # Expired, or set over a configured level that has since changed:
            # clean up and fall through to the configured level. Not from a
            # stopped engine: during a reload its options are the old ones,
            # and the override may be the new engine's.
            if not self._stopped:
                del _AUTONOMY_OVERRIDES[entry_id]
                _OVERRIDE_BASES.pop(entry_id, None)
        return base

    def _base_autonomy_level(self) -> int:
        """Return the configured autonomy level, without any runtime override."""
        # Read as the form reads it; a hand-edited value outside the levels
        # reads as the default.
        return autonomy_level(self._options.get(CONF_SENTINEL_AUTONOMY_LEVEL))

    def _warn_idle_dry_run(self) -> None:
        """Say at start why a dry run that is on can report nothing (#789)."""
        if not self._options.get(CONF_SENTINEL_AUTO_EXEC_CANARY_MODE):
            return
        missing = [
            text
            for lacking, text in (
                (
                    self._base_autonomy_level() < MIN_AUTO_EXECUTE_LEVEL,
                    "the configured autonomy level is under 2",
                ),
                (
                    not self._options.get(CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES),
                    "no automatic action is allowed",
                ),
                (
                    not _text_items(self._options.get(CONF_SENTINEL_AWAY_PLUGS)),
                    "no plug is listed to watch while everyone is away",
                ),
            )
            if lacking
        ]
        if missing:
            LOGGER.warning(
                "Sentinel's dry run of automatic actions is on for entry %s but "
                "will report nothing: %s. See Sentinel's Advanced setup.",
                self._entry_id,
                "; ".join(missing),
            )

    def autonomy_status(self) -> dict[str, Any]:
        """
        Return the level in force and when an override of it ends, if one does.

        Shown on the health sensor, so a level-0 override that silences
        Sentinel is visible rather than only logged (#783).
        """
        if not self._entry_id:
            return {
                "autonomy_level": None,
                "autonomy_override_expires": None,
                "automatic_actions_stopped": False,
                "automatic_actions_allowed": False,
            }
        level = self.get_autonomy_level(self._entry_id)
        stopped = self.actions_stopped()
        override = _AUTONOMY_OVERRIDES.get(self._entry_id)
        # Only an override in force: a stopped engine keeps a stale one it
        # does not apply, and must not show its expiry next to another level.
        applies = (
            override is not None
            and override[0] == level
            and dt_util.utcnow() < override[1]
            and _OVERRIDE_BASES.get(self._entry_id) == self._base_autonomy_level()
        )
        return {
            "autonomy_level": level,
            "autonomy_override_expires": (
                override[1].isoformat() if override and applies else None
            ),
            "automatic_actions_stopped": stopped,
            # What the level in force, a stop and the saved state allow,
            # whatever the configured level: lowering a level raised only by the service
            # sets no saved stop, yet ends actions as surely (#789). The
            # allowed actions, the hourly limit and the dry run decide the
            # rest.
            "automatic_actions_allowed": (
                level >= MIN_AUTO_EXECUTE_LEVEL
                and not stopped
                # Saved state that cannot be written runs as level 0.
                and not self._suppression.is_read_only
            ),
        }

    def _end_triage_run(self) -> None:
        """Record the run's triage outcome; never let that end the run loop."""
        if self._triage_service is None:
            return
        try:
            self._triage_service.end_run()
            if self._triage_off():
                # Not running: no run would clear a notice from before (#1195).
                self._triage_service.hide_issue()
        except Exception:
            # Only bookkeeping: alerts went out either way (#1188).
            LOGGER.exception("Could not record how this run's triage went.")

    def _triage_off(self) -> bool:
        """Return True while the level in force runs no triage (under 1)."""
        if self._suppression.is_read_only:
            # Read-only saved state runs as level 0.
            return True
        return bool(self._entry_id) and self.get_autonomy_level(self._entry_id) < 1

    def _hide_triage_issue(self) -> None:
        """Take triage's notice down now that it is off; never raise (#1195)."""
        if self._triage_service is None:
            return
        try:
            self._triage_service.hide_issue()
        except Exception:
            LOGGER.exception("Could not clear the triage notice.")

    def triage_health(self) -> dict[str, Any]:
        """Return how triage's runs have been ending (#1188), None when off."""
        if self._triage_service is None:
            return dict.fromkeys(TRIAGE_HEALTH_KEYS)
        return self._triage_service.health()

    def owed_status(self) -> dict[str, Any]:
        """
        Return what is owed, by kind, and for how long its rule has not run (#802).

        Shown on the health sensor, so alerts waiting on a rule that no
        longer runs are visible: they are never dropped.
        """
        state = self._suppression.state
        return {
            "owed_change_alerts": {
                kind: owed_alerts.owed_count(kind, findings)
                for kind, findings in state.owed_change_alerts.items()
            },
            "owed_rules_idle_days": {
                kind: idle["days"]
                for kind, idle in state.owed_rule_idle.items()
                if isinstance(idle, dict) and isinstance(idle.get("days"), int)
            },
        }

    def _is_passive(self) -> bool:
        """
        Return True at autonomy level 0, set or overridden: no finding alerts.

        The level the user chose, not the read-only fallback to 0 after a
        downgrade, which only stops triage and actions: that must never mute
        security alerts.
        """
        return bool(self._entry_id) and self.get_autonomy_level(self._entry_id) == 0

    async def _hold_passive(
        self, findings: list[AnomalyFinding], now: datetime, window: timedelta
    ) -> bool:
        """
        Hold findings at level 0, or a held-back change; return True to audit.

        Nothing is lost (#783). At level 0 a standing condition starts its
        cooldown for its own devices, so it is not re-recorded every cycle and
        alerts again once that ends; another device's finding of the same type
        is not muted. A change alert, at level 0 or held back by a cooldown or
        quiet hours at any level (#801), starts no cooldown and stays owed, so
        it alerts once it can (see _send_owed_changes); it is audited once per
        ``window``.
        """
        # Forget holds older than any window, so the map does not grow.
        cutoff = now - max(window, timedelta(days=1))
        self._passive_recorded = {
            key: seen for key, seen in self._passive_recorded.items() if seen > cutoff
        }
        record = False
        changed = False
        state = self._suppression.state
        for finding in findings:
            # Audited once per window: a device cooldown can be far shorter
            # than a posture rule's day-long one.
            last = self._passive_recorded.get(finding.anomaly_id)
            if last is None or now - last >= window:
                self._passive_recorded[finding.anomaly_id] = now
                record = True
            if finding.type not in _CHANGE_ALERT_RULES:
                register_device_cooldown(state, finding, now)
                changed = True
            elif not finding.evidence.get(owed_alerts.SEEN_WHILE_SILENCED):
                # Kept, so it alerts even if the change is undone before it
                # can (a level rise, a cooldown or quiet hours ending; #799,
                # #801). A replay held again is not: what it tells is still
                # owed.
                changed = self._owe(finding) or changed
        if changed:
            await self._suppression.async_save()
        return record

    def _owe(self, finding: AnomalyFinding) -> bool:
        """Owe a held change alert; return True if what is owed changed."""
        owed = self._suppression.state.owed_change_alerts
        if not self._is_passive():
            # Held back above level 0 (a cooldown, quiet hours, a pending
            # prompt): the replay must not say Sentinel was silenced.
            finding = owed_alerts.held_back(finding)
        try:
            return owed_alerts.record(owed, finding)
        except (ValueError, TypeError, KeyError, AttributeError):
            # Saved state that cannot be read must not stop Sentinel.
            LOGGER.warning(
                "Dropping owed Sentinel %s alerts that could not be read.",
                finding.type,
            )
            owed.pop(finding.type, None)
            return owed_alerts.record(owed, finding)

    def _suppression_for(  # noqa: PLR0913
        self,
        decision: SuppressionDecision,
        finding: AnomalyFinding,
        now: datetime,
        window: timedelta,
        entity_window: timedelta,
        *,
        replay: bool,
    ) -> tuple[bool, str]:
        """
        Return (suppressed, reason), letting a replay past its type cooldown.

        A replay has already waited, and a live alert of its kind (often this
        very run) would otherwise renew the cooldown for as long as changes
        keep coming. Once per window per kind, so a churning kind cannot push
        every run. An entity cooldown False Alarm lengthened still holds it
        (the type check returns before the entity one); the plain one is
        renewed by every alert of the kind, as the type cooldown is.
        """
        if not (
            replay
            and decision.suppress
            and decision.reason_code == SUPPRESSION_REASON_TYPE_COOLDOWN
        ):
            return decision.suppress, decision.reason_code
        last = self._replay_cooldown_skipped.get(finding.type)
        if last is not None and now - last < window:
            return decision.suppress, decision.reason_code
        learned = false_alarm_cooldown(
            self._suppression.state, finding, now, entity_window
        )
        if learned is not None:
            return True, learned.reason_code
        self._replay_cooldown_skipped[finding.type] = now
        return False, SUPPRESSION_REASON_NOT_SUPPRESSED

    def _told_by_replay(self, live: AnomalyFinding) -> bool:
        """
        Return True when a replay delivered this run told ``live``'s change.

        By id: a replay carries the ids of the owed findings it told, and a
        live finding with one is that very change still standing. Or by
        content: every item it names, or more port mappings from the same
        baseline.
        """
        return any(
            live.anomaly_id in told.evidence.get(owed_alerts.MEMBER_IDS, ())
            or owed_alerts.covers(told, live)
            for told in self._owed_replayed
        )

    async def _send_owed_changes(  # noqa: PLR0913
        self,
        live: list[AnomalyFinding],
        settled: dict[str, bool | None],
        ran: set[str],
        snapshot: FullStateSnapshot,
        now: datetime,
        cooldown_type: timedelta,
        cooldown_entity: timedelta,
        *,
        explain_enabled: bool,
        trigger_source: str,
        failed: frozenset[str] = frozenset(),
    ) -> list[str]:
        """
        Send the owed change alerts once they can go out.

        One alert per kind (#799). What a live alert reported this run is
        settled with that alert, not sent twice: a whole owed finding it
        covers, or the devices, clients or accounts it named. Devices trusted
        since are dropped. The rest is told in one replay. Only kinds whose
        rule ran this run: one that did not (its source unreadable, or network
        auditing off) may still be reporting the change. An owed finding stays
        until it reaches the user or is stopped for good (a snooze, policy, or
        an exclusion added since); a cooldown or quiet hours only postpone it,
        and triage stopping the live alert sends the replay instead. Kinds
        whose rule did not run are counted first, at any level (see
        _track_idle_owed); ``failed`` holds the rules that raised, which are
        not idle. Returns the inventory keys of the devices and clients a
        replay settled, for the inventory commit.
        """
        owed = self._suppression.state.owed_change_alerts
        if self._suppression.is_read_only:
            return []
        # At level 0 too: a rule that runs while Sentinel is passive is not
        # idle.
        await self._track_idle_owed(ran | failed, now)
        if not owed or self._is_passive():
            return []
        inventory_keys: list[str] = []
        for kind in [kind for kind in owed if kind in ran]:
            try:
                await self._send_owed_kind(
                    kind,
                    live,
                    settled,
                    snapshot,
                    now,
                    cooldown_type,
                    cooldown_entity,
                    explain_enabled=explain_enabled,
                    trigger_source=trigger_source,
                    inventory_keys=inventory_keys,
                )
            except (ValueError, TypeError, KeyError, AttributeError):
                # Saved state that cannot be read must not stop Sentinel on
                # every run after it: drop that kind and go on.
                LOGGER.warning(
                    "Dropping owed Sentinel %s alerts that could not be sent.",
                    kind,
                )
                owed.pop(kind, None)
                self._suppression.state.owed_rule_idle.pop(kind, None)
                await self._suppression.async_save()
        return inventory_keys

    async def _track_idle_owed(self, alive: set[str], now: datetime) -> None:
        """
        Count the days owed kinds' rules did not run, and warn about them.

        An owed alert is told once its rule runs. One whose rule stops (network
        checks turned off, an integration broken or removed) waits; it is never
        dropped, since a security change you never saw matters more than a
        late one (#802). So the wait is visible: ``owed_status`` shows each
        idle kind's count on the health sensor, and a warning is logged every
        ``OWED_IDLE_WARN_DAYS`` such days. Only days Sentinel ran count, each
        once, and only moving forward: a shutdown or a clock set back cannot
        add to it. ``alive`` holds the rules that ran or raised.
        """
        state = self._suppression.state
        owed = state.owed_change_alerts
        today = dt_util.as_utc(now).date().isoformat()
        changed = False
        for kind in list(owed):
            if kind in alive:
                if state.owed_rule_idle.pop(kind, None) is not None:
                    changed = True
                continue
            idle = state.owed_rule_idle.get(kind)
            idle = idle if isinstance(idle, dict) else {}
            days = idle.get("days")
            days = days if isinstance(days, int) and days > 0 else 0
            last = idle.get("last")
            if last == today:
                continue  # counted today already
            if isinstance(last, str) and last > today:
                # Saved while the clock ran ahead: start from today, adding
                # nothing, so the count resumes tomorrow.
                state.owed_rule_idle[kind] = {"days": days, "last": today}
                changed = True
                continue
            days += 1
            state.owed_rule_idle[kind] = {"days": days, "last": today}
            changed = True
            if days % owed_alerts.OWED_IDLE_WARN_DAYS == 0:
                LOGGER.warning(
                    "Sentinel still owes %d %s alerts, but the rule has not run on "
                    "%d days Sentinel ran; they are told once it runs again.",
                    owed_alerts.owed_count(kind, owed[kind]),
                    kind,
                    days,
                )
        for kind in [k for k in state.owed_rule_idle if k not in owed]:
            del state.owed_rule_idle[kind]
            changed = True
        if changed:
            await self._suppression.async_save()

    async def _send_owed_kind(  # noqa: PLR0913
        self,
        kind: str,
        live: list[AnomalyFinding],
        settled: dict[str, bool | None],
        snapshot: FullStateSnapshot,
        now: datetime,
        cooldown_type: timedelta,
        cooldown_entity: timedelta,
        *,
        explain_enabled: bool,
        trigger_source: str,
        inventory_keys: list[str],
    ) -> None:
        """Settle or send the change alerts owed for one kind (see above)."""
        owed = self._suppression.state.owed_change_alerts
        members = owed_alerts.read_members(owed[kind])
        told = [f for f in live if f.type == kind and settled.get(f.anomaly_id)]
        # Live alerts still to be sent; one triage stopped is not one.
        waiting = [
            f
            for f in live
            if f.type == kind and settled.get(f.anomaly_id, False) is False
        ]
        # Live alerts triage stopped: the model's call on what was held back
        # above level 0, not on what was owed from level 0 (#783).
        triaged = [
            f
            for f in live
            if f.type == kind
            and f.anomaly_id in settled
            and settled[f.anomaly_id] is None
        ]
        told_items = self._add_trusted_items(
            kind, members, owed_alerts.told_items(kind, told)
        )
        waiting_items = owed_alerts.told_items(kind, waiting)
        kept: list[AnomalyFinding] = []
        pending: list[AnomalyFinding] = []
        for member in members:
            if any(owed_alerts.covers(f, member) for f in told) or (
                owed_alerts.is_held_back(member)
                and any(owed_alerts.covers(f, member) for f in triaged)
            ):
                continue
            if any(owed_alerts.covers(f, member) for f in waiting):
                kept.append(member)  # its live alert is waiting
                continue
            # The items a waiting live alert names stay owed with it; the
            # rest is told now, so nothing is told twice.
            if (part := owed_alerts.only(member, waiting_items)) is not None:
                kept.append(part)
            rest = owed_alerts.without(
                member, owed_alerts.merged(told_items, waiting_items)
            )
            if rest is not None:
                pending.append(rest)
        if self._rule_entity_exclusions:
            # An exclusion added since drops the excluded devices only, not
            # the rest of the alert they were seen with (#802).
            pending = [
                rest
                for member in pending
                if (
                    rest := owed_alerts.without(
                        member,
                        owed_alerts.excluded_items(
                            member,
                            lambda entity, kind=kind: self._entity_excluded_for_type(
                                entity, kind
                            ),
                        ),
                    )
                )
                is not None
            ]
            pending = self._filter_excluded_findings(pending)
        if pending and not await self._send_replay(
            owed_alerts.replay(kind, pending),
            snapshot,
            now,
            cooldown_type,
            cooldown_entity,
            explain_enabled=explain_enabled,
            trigger_source=trigger_source,
            inventory_keys=inventory_keys,
        ):
            kept.extend(pending)
        kept.sort(key=lambda member: member.detected_at)
        stored = [member.as_dict() for member in kept]
        if stored == owed[kind]:
            return
        if stored:
            owed[kind] = stored
        else:
            del owed[kind]
        # Saved per kind: a replay already pushed is not pushed again after a
        # restart.
        await self._suppression.async_save()

    def _add_trusted_items(
        self,
        kind: str,
        members: list[AnomalyFinding],
        told: dict[str, set[str]],
    ) -> dict[str, set[str]]:
        """Add to ``told`` the owed devices and clients trusted since."""
        inventory = self._network_inventory
        key = owed_alerts.INVENTORY_ITEM_KEYS.get(kind)
        if inventory is None or key is None:
            return told
        settled_items: set[str] = set()
        for member in members:
            for item in owed_alerts.items(member, key):
                row = inventory.row(owed_alerts.inventory_key(kind, item))
                # Trusted: the user recognized it. Not merely alerted: a live
                # alert triage stopped marks it alerted unseen.
                if row is not None and row.get("trusted"):
                    settled_items.add(item)
        return {**told, key: told.get(key, set()) | settled_items}

    async def _send_replay(  # noqa: PLR0913
        self,
        finding: AnomalyFinding,
        snapshot: FullStateSnapshot,
        now: datetime,
        cooldown_type: timedelta,
        cooldown_entity: timedelta,
        *,
        explain_enabled: bool,
        trigger_source: str,
        inventory_keys: list[str],
    ) -> bool:
        """Send one replay; return True once it is settled (sent or stopped)."""
        state = self._suppression.state
        stamps = cooldown_stamps(state, finding)
        self._last_dispatch_sent = None
        delivered = await self._dispatch_item(
            finding,
            snapshot,
            now,
            cooldown_type,
            cooldown_entity,
            explain_enabled,
            trigger_source=trigger_source,
            replay=True,
        )
        if self._replay_cooldown_skipped.get(finding.type) == now:
            # It skipped its kind's cooldown: put the stamps back, or the
            # replay would hold the next live alert of its kind a window more.
            restore_cooldown_stamps(state, finding, stamps)
            await self._suppression.async_save()
        if self._last_dispatch_sent is False:
            # The notifier dropped it as a repeat: never shown, still owed.
            return False
        if not delivered and self._last_dispatch_reason not in (
            _FINAL_SUPPRESSION_REASONS
        ):
            return False
        if delivered:
            self._owed_replayed.append(finding)
        # Told: the devices and clients are no longer new, even if one comes
        # back.
        key = owed_alerts.INVENTORY_ITEM_KEYS.get(finding.type)
        if key is not None:
            inventory_keys.extend(
                owed_alerts.inventory_key(finding.type, item)
                for item in owed_alerts.items(finding, key)
            )
        return True

    async def _passive_dispatch(  # noqa: PLR0913
        self,
        findings: list[AnomalyFinding],
        audited: AnomalyFinding | CompoundFinding,
        snapshot: FullStateSnapshot,
        now: datetime,
        window: timedelta,
        trigger_source: str,
        *,
        reason: str | None = None,
        audit: bool = True,
        constituent_reasons: dict[str, str] | None = None,
    ) -> bool:
        """
        Stop a dispatch (level 0, a suppression, or nothing due), return False.

        ``reason`` overrides the audit reason (a suppression's own, or a
        compound with no finding due); with nothing held, the stop is always
        audited. ``audit=False`` skips the audit entirely (an owed replay
        waiting out a cooldown). ``constituent_reasons`` is a compound's
        per-constituent reasons, audited with it (#732).
        """
        reason = reason or SUPPRESSION_REASON_AUTONOMY_PASSIVE
        held = await self._hold_passive(findings, now, window)
        if audit and (held or not findings):
            await _append_finding_audit(
                self._audit_store,
                snapshot,
                audited,
                None,
                reason,
                trigger_source=trigger_source,
                constituent_reasons=constituent_reasons,
            )
        self._last_dispatch_reason = reason
        return False

    async def _abandon_for_silence(  # noqa: PLR0913
        self,
        held: list[tuple[AnomalyFinding, tuple[str | None, dict[str, str | None]]]],
        prompt_id: str,
        audited: AnomalyFinding | CompoundFinding,
        snapshot: FullStateSnapshot,
        now: datetime,
        window: timedelta,
        trigger_source: str,
        *,
        constituent_reasons: dict[str, str] | None = None,
        audit: bool = True,
    ) -> bool:
        """
        Stop a dispatch that level 0 overtook, undoing what it already wrote.

        Never one whose action ran (``_announce_at_level_zero``).
        ``audit=False`` when an action's record already says so.

        The cooldowns and prompt were registered before triage and the
        explanation ran; left in place they would mute other devices of the
        type, delay an owed change alert, or (the prompt, after a restart)
        hold it back. They are put back and saved, then the findings are held
        as at level 0 (#783).
        """
        state = self._suppression.state
        for finding, stamps in held:
            restore_cooldown_stamps(state, finding, stamps)
        resolve_prompt(state, prompt_id)
        await self._suppression.async_save()
        return await self._passive_dispatch(
            [finding for finding, _stamps in held],
            audited,
            snapshot,
            now,
            window,
            trigger_source,
            constituent_reasons=constituent_reasons,
            audit=audit,
        )

    def _canary_kwargs(
        self, finding: AnomalyFinding, *, canary_would_execute: bool | None
    ) -> dict[str, str]:
        """Return the dry-run line for a finding canary mode would have run."""
        if not canary_would_execute:
            return {}
        return {
            "canary_line": canary_line(
                executable_actions(finding),
                self._hass,
                away_min=_away_minutes(finding),
            )
        }

    def _notice_kwargs(
        self,
        finding: AnomalyFinding,
        *,
        canary_would_execute: bool | None,
        action_outcome: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Return the lines saying what Sentinel would have done, or did (#789)."""
        kwargs: dict[str, Any] = dict(
            self._canary_kwargs(finding, canary_would_execute=canary_would_execute)
        )
        if action_outcome is not None:
            if (
                line := action_line(
                    action_outcome, self._hass, away_min=_away_minutes(finding)
                )
            ) is not None:
                kwargs["action_line"] = line
            if action_outcome["status"] == "success" and not any(
                result.get("not_confirmed") for result in action_outcome["actions"]
            ):
                # Every action ran and shows: the push offers no button to run
                # them again, and one to put them back.
                kwargs["acted"] = True
        return kwargs

    def leave_on(self, entity_ids: list[str]) -> None:
        """
        Leave devices an Undo turned back on alone, as the user asked.

        Only while everyone is away: with someone home there is no trip to
        leave them alone for, and the entry would carry into the next one.
        """
        if self._everyone_away_now():
            self._plug_rule.leave_on(entity_ids)

    def undo_allowed(self, away_since: str | None) -> bool:
        """
        Return False for an Undo of an action taken on an earlier trip.

        Everyone came home and left again since: turning the plug on now
        would be in an empty home the alert was not about. With someone home,
        or on the same trip, the Undo stands.
        """
        started = self._plug_rule.trip_start
        return started is None or started.isoformat() == away_since

    def undo_block_reason(self, calls: dict[str, list[str]]) -> str | None:
        """Return why an Undo may not make *calls*, or None (#831)."""
        return self._execution_service.reverse_calls_block_reason(calls)

    async def async_run_on_tap(
        self, finding: AnomalyFinding, user_id: str | None = None
    ) -> dict[str, Any]:
        """
        Make *finding*'s stored calls for an Execute tap (#789).

        The finding's own actions, not a model's reading of the alert: the
        targets an automatic action would have had. The tap is the user's
        decision, so the level, the allowlist, the hourly limit and the
        emergency stop do not apply, and nothing is counted against the
        limit. The floor does (``tap_block_reason``): what needs a person is
        left to the conversation, where the PIN gate can let it through.

        The alert may be hours old: its condition is read again from live
        state first (``_no_longer_due``), as the conversation agent did
        before it acted. Someone home, or a trip that has ended, means the
        alert is answered and nothing is called.

        Returns an action outcome; ``status`` is ``blocked`` when the floor
        refused it, ``no_longer_due`` when the alert no longer holds, each
        with a ``reason``.
        """

        def _not_run(status: str, reason: str) -> dict[str, Any]:
            # A refusal by the floor is worth a look; an alert that ended is
            # the expected answer to a late tap.
            LOGGER.log(
                logging.WARNING if status == "blocked" else logging.INFO,
                "Sentinel did not run the Execute tap on finding %s: %s.",
                finding.anomaly_id,
                reason,
            )
            return {
                "status": status,
                "reason": reason,
                **(
                    {"reason_code": _no_longer_due_code(reason)}
                    if status == "no_longer_due"
                    else {}
                ),
                "actions": [
                    {
                        "service": action.service,
                        "entity_ids": list(action.entity_ids),
                        "status": "stopped",
                        "error": f"not called: {reason}",
                    }
                    for action in executable_actions(finding)
                ],
            }

        if (reason := self._execution_service.tap_block_reason(finding)) is not None:
            return _not_run("blocked", reason)
        if (reason := self._no_longer_due(finding)) is not None:
            return _not_run("no_longer_due", reason)
        ended: list[str] = []

        def refuses(effect: str) -> bool:
            # A stopping engine (nothing may act on options being replaced,
            # #988), or the alert ended between the check and the call.
            if self._stopping(effect):
                return True
            if (reason := self._no_longer_due(finding)) is not None:
                ended.append(reason)
                return True
            return False

        outcome = await _auto_execute_finding(
            self._hass,
            finding,
            None,
            refuses=refuses,
            context=Context(user_id=user_id),
        )
        if ended:
            # Why the calls after it were not made.
            outcome["reason"] = ended[0]
            outcome["reason_code"] = _no_longer_due_code(ended[0])
            if not any_call_made(outcome):
                outcome["status"] = "no_longer_due"
        elif not any_call_made(outcome):
            # Sentinel stopping: with no phone to tell, the log says why.
            LOGGER.warning(
                "Sentinel did not run the Execute tap on finding %s: %s.",
                finding.anomaly_id,
                outcome.get("status"),
            )
        outcome["finished_at"] = dt_util.utcnow().isoformat()
        await self._confirm(outcome)
        return outcome

    async def _confirm(self, action_outcome: dict[str, Any] | None) -> None:
        """
        Note on *action_outcome* the targets that do not show the change (#789).

        A call Home Assistant answered is no proof the device acted. Read
        once the alert is about to go out, after the cooldown was saved, and
        once more after a short wait for a device that reports late. The
        alert then says so and keeps its Execute button.
        """
        if action_outcome is None:
            return

        def _pending() -> dict[int, list[str]]:
            pending: dict[int, list[str]] = {}
            for index, result in enumerate(action_outcome["actions"]):
                expected = STATE_AFTER_SERVICE.get(result.get("service", ""))
                if result.get("status") != "ok" or expected is None:
                    continue
                late = [
                    entity_id
                    for entity_id in result["entity_ids"]
                    if getattr(self._hass.states.get(entity_id), "state", None)
                    != expected
                ]
                if late:
                    pending[index] = late
            return pending

        if not _pending():
            return
        await asyncio.sleep(_ACTION_CONFIRM_WAIT_S)
        for index, late in _pending().items():
            action_outcome["actions"][index]["not_confirmed"] = late
            LOGGER.warning(
                "Sentinel ran %s, but %s did not report the change within %g s.",
                action_outcome["actions"][index]["service"],
                ", ".join(late),
                _ACTION_CONFIRM_WAIT_S,
            )

    def _no_longer_due(self, finding: AnomalyFinding) -> str | None:  # noqa: PLR0911
        """
        Return why *finding*'s action must not run now, or None (#789).

        The finding was built from the run's snapshot, and triage, an
        explanation and the notifier of earlier findings may all have run
        since. The plug rule's condition is read again from live state: with
        someone home, or someone whose location is not known, no plug is
        turned off, and the finding goes out as an alert.
        """
        if finding.type != PlugOnWhileAwayRule.rule_id:
            return None
        # Someone who came home and left again since the finding was built
        # ended its trip: the new one has its own wait.
        started = self._plug_rule.trip_start
        if started is None or started.isoformat() != finding.evidence.get("away_since"):
            return "the trip it was found on has ended"
        for action in executable_actions(finding):
            for entity_id in action.entity_ids:
                if self._plug_rule.is_left_on(entity_id):
                    return f"{entity_id} was turned back on with Undo"
        people = self._hass.states.async_all("person")
        zones = zone_states(self._hass.states.async_all("zone"))
        if not people:
            return "no person to tell that everyone is away"
        for person in people:
            if person.state in (STATE_UNKNOWN, STATE_UNAVAILABLE):
                return f"the location of {person.entity_id} is not known"
            if person_at_home(person, zones):
                return f"{person.entity_id} is home"
        return None

    def _ended(self, finding: AnomalyFinding) -> bool:
        """
        Return True when *finding*, about to be acted on, is no longer true.

        Its dispatch then stops with nothing run, sent or held: an alert
        saying everyone is away as someone walks in would be wrong, and its
        cooldown and pending prompt would keep the action from running once
        the condition holds again (a tracker that lost a person for a
        moment). The next run builds the finding again if it still applies.
        A dry run does the same, so it says only what live would do.
        """
        reason = self._no_longer_due(finding)
        if reason is not None:
            LOGGER.info(
                "Sentinel dropped finding %s before its action: %s.",
                finding.anomaly_id,
                reason,
            )
        return reason is not None

    def _ended_in_the_call(
        self, finding: AnomalyFinding, outcome: dict[str, Any]
    ) -> bool:
        """
        Return True when no call was made because *finding* had just ended.

        The condition is read once more inside each call (see
        ``_auto_execute``). When that refused every one, the finding is
        dropped like one that ended before its action (see ``_ended``).
        """
        return outcome["status"] == "stopped" and self._ended(finding)

    def _dry_run_in_force(self) -> bool:
        """
        Return True while a dry run can report what Sentinel would have done.

        Read at each run: a level lowered by service, one that ran out, or a
        stop of automatic actions ends it with no reload, and a plug the dry
        run held back is then a standing alert again.
        """
        return (
            # Read as the dispatch reads it, so the two cannot disagree.
            bool(
                self._options.get(
                    CONF_SENTINEL_AUTO_EXEC_CANARY_MODE,
                    RECOMMENDED_SENTINEL_AUTO_EXEC_CANARY_MODE,
                )
            )
            and self._entry_id is not None
            and self.get_autonomy_level(self._entry_id) >= MIN_AUTO_EXECUTE_LEVEL
            and not self.actions_stopped()
        )

    def _note_dry_run_sent(
        self, finding: AnomalyFinding, *, would_execute: bool | None, sent: object
    ) -> None:
        """
        Keep a plug the dry run reported from being reported again this trip.

        Live execution would have turned it off, and its alert could not come
        back. Only once the alert with the line went out: one the notifier
        dropped is built again by a later run.
        """
        if (
            would_execute
            and sent is not False
            and finding.type == PlugOnWhileAwayRule.rule_id
        ):
            self._plug_rule.note_dry_run(
                [
                    entity_id
                    for action in executable_actions(finding)
                    for entity_id in action.entity_ids
                ],
                finding.evidence.get("away_since"),
            )

    def _count_dry_run(
        self, exec_result: Any, now: datetime, *, would_execute: bool | None
    ) -> None:
        """
        Count an action a dry run would have run, once its line was shown.

        So the dry run meets the hourly limit and the repeat window as live
        execution would. Counted after the push, not where the action would
        have run: a line that never reached anyone (level 0 set meanwhile,
        the notifier dropping a repeat, a reload cancelling the run) must
        not spend a slot or mark its re-alert a repeat (#1194). A run
        dispatches its findings one at a time, so the next one is still
        judged with this one counted. Also from a run that outlived stop():
        its line was shown, and the engine that replaced this one shares the
        counts, so it must see it.
        """
        if would_execute and exec_result.idempotency_key is not None:
            self._execution_service.commit_auto_execute(
                exec_result.idempotency_key, now
            )

    async def _send_notice(  # noqa: PLR0913
        self,
        finding: AnomalyFinding,
        snapshot: FullStateSnapshot,
        explanation: str | None,
        exec_result: Any,
        now: datetime,
        *,
        canary_would_execute: bool | None,
        action_outcome: dict[str, Any] | None,
    ) -> bool:
        """
        Send *finding*'s alert, and note what was shown.

        A push the notifier dropped as a repeat showed nothing: no dry-run
        count, and the plug stays due (#1194). A notify service that raised
        (removed or renamed) after the full-text record was kept: the record
        is what was shown, so it counts as sent before the error goes on;
        with no record nothing was shown.
        """
        try:
            sent = await self._notifier.async_notify(
                finding,
                snapshot,
                explanation,
                **self._notice_kwargs(
                    finding,
                    canary_would_execute=canary_would_execute,
                    action_outcome=action_outcome,
                ),
            )
        except Exception:
            if self._notifier.last_record_kept:
                self._note_shown(
                    finding,
                    exec_result,
                    now,
                    canary_would_execute=canary_would_execute,
                    sent=True,
                )
            raise
        self._note_shown(
            finding,
            exec_result,
            now,
            canary_would_execute=canary_would_execute,
            sent=sent,
        )
        return sent

    def _note_shown(
        self,
        finding: AnomalyFinding,
        exec_result: Any,
        now: datetime,
        *,
        canary_would_execute: bool | None,
        sent: object,
    ) -> None:
        """Count the dry run and tell the plug rule, for an alert that was shown."""
        if sent is not False:
            self._count_dry_run(exec_result, now, would_execute=canary_would_execute)
        self._note_dry_run_sent(finding, would_execute=canary_would_execute, sent=sent)
        if sent is not False and finding.type == PlugOnWhileAwayRule.rule_id:
            # Only an alert that went out: a plug switched on again since is a
            # new event, one the notifier dropped is still owed (#789).
            self._plug_rule.note_alerted(
                finding.triggering_entities, finding.evidence.get("away_since")
            )

    async def _run_actions(
        self,
        finding: AnomalyFinding,
        execution_id: str | None,
        now: datetime,
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Run *finding*'s actions if they are still due, and count them."""
        if (reason := self._no_longer_due(finding)) is not None:
            LOGGER.info(
                "Sentinel did not run the action of finding %s: %s.",
                finding.anomaly_id,
                reason,
            )
            return {
                "status": "stopped",
                "actions": [
                    {
                        "service": action.service,
                        "entity_ids": list(action.entity_ids),
                        "status": "stopped",
                        "error": f"not called: {reason}",
                    }
                    for action in executable_actions(finding)
                ],
                "execution_id": execution_id,
            }
        outcome = await self._auto_execute(finding, execution_id)
        # When the calls were over: an Undo leaves alone a device that
        # changed again after this.
        outcome["finished_at"] = dt_util.utcnow().isoformat()
        if idempotency_key is not None and outcome_may_have_acted(outcome):
            self._execution_service.commit_auto_execute(idempotency_key, now)
        return outcome

    async def _record_action(  # noqa: PLR0913
        self,
        snapshot: FullStateSnapshot,
        audited: AnomalyFinding | CompoundFinding,
        exec_result: Any,
        action_outcome: dict[str, Any] | None,
        autonomy: int,
        trigger_source: str,
        **notification: Any,
    ) -> bool:
        """
        Write the record of an automatic action as soon as it was tried (#789).

        Before the cooldown save, the explanation and the push: a stop, or
        level 0 set meanwhile, then leaves the record of what was done. True
        when it was written; the dispatch finishes it once the alert is out.

        Kept in memory here and written with the next save (the store's close
        writes it too): nothing waits between the action and the cooldown
        being registered and saved, so a stop cannot land there and leave the
        reloaded engine to act again (#988).
        """
        if (
            action_outcome is None
            or exec_result.execution_id is None
            or action_outcome["status"] in NOT_TRIED_STATUSES
        ):
            return False
        await _append_finding_audit(
            self._audit_store,
            snapshot,
            audited,
            None,
            SUPPRESSION_REASON_ACTION_BEFORE_NOTICE,
            data_quality=exec_result.data_quality,
            action_policy_path=exec_result.action_policy_path,
            execution_id=exec_result.execution_id,
            action_outcome=action_outcome,
            autonomy_level_at_decision=autonomy,
            trigger_source=trigger_source,
            defer_save=True,
            **notification,
        )
        return True

    async def _abandon_after_action(
        self, execution_id: str | None, *, recorded: bool
    ) -> bool:
        """
        Finish an action's record when level 0 overtook its alert (#789).

        Only one whose calls were all refused before they were made: one
        that made a call is announced instead. Returns True when the record
        now says so, and no second one is due.
        """
        return recorded and await self._audit_store.async_complete_action_record(
            execution_id or "", None, SUPPRESSION_REASON_AUTONOMY_PASSIVE
        )

    @staticmethod
    def _announce_at_level_zero(
        finding: AnomalyFinding, action_outcome: dict[str, Any] | None
    ) -> bool:
        """
        Return True when an alert overtaken by level 0 still goes out (#789).

        When Sentinel made a call of its action (one that failed or got no
        answer may have acted too): the push is the record of what it did,
        with the Undo to put it back, not a new alert. Level 0 stops the
        actions after it, never the word about one that ran. A call refused
        before it was made did nothing, so that alert stays silent.
        """
        if not any_call_made(action_outcome):
            return False
        LOGGER.info(
            "Sentinel autonomy level 0 was set after the action of finding %s "
            "ran; sending its alert to say so.",
            finding.anomaly_id,
        )
        return True

    # ---------------------------------------------------------------------- #
    # Lifecycle
    # ---------------------------------------------------------------------- #

    def start(self) -> None:
        """Start the sentinel loop and subscribe to HA state-change events."""
        # A deferred start can still be in flight when the entry unloads.
        # async_unload_entry() calls stop() and then awaits several more times,
        # and Home Assistant runs the entry's on-unload callbacks only after it
        # returns — so EVENT_HOMEASSISTANT_STARTED landing in one of those
        # windows would resurrect this instance moments before HA deletes its
        # runtime_data, leaving an orphaned evaluation loop with stale options
        # running alongside the replacement entry: duplicate anomaly findings,
        # duplicate notifications, and duplicate actions. The listener cancel
        # cannot close that window; the latch can, because it is checked here
        # rather than at dispatch.
        if self._stopped:
            LOGGER.debug("SentinelEngine stopped; refusing to start.")
            return

        if self._task is not None:
            return
        self._stop_event.clear()

        if self._entry_id and self.get_autonomy_level(self._entry_id) == 0:
            # Level 0 silences every finding alert until it changes: say so at
            # start, whether set in the options or by a service call that a
            # reload kept (#783).
            override = _AUTONOMY_OVERRIDES.get(self._entry_id)
            LOGGER.warning(
                "Sentinel autonomy level 0 is in force for entry %s%s: findings "
                "are recorded but no alerts or daily digest are sent.",
                self._entry_id,
                f" until {override[1].isoformat()}" if override else "",
            )

        self._settle_stop_at_start()
        if self.actions_stopped():
            LOGGER.warning(
                "Sentinel automatic actions are stopped for entry %s (since %s): "
                "set autonomy level 2 or 3 with sentinel_set_autonomy_level to "
                "resume them.",
                self._entry_id,
                self._suppression.state.actions_stopped.get("at"),
            )
        self._warn_idle_dry_run()

        # Subscribe to state-change events for relevant entity domains.
        unsub = self._hass.bus.async_listen(EVENT_STATE_CHANGED, self._on_state_changed)
        self._event_unsubscribers.append(unsub)
        if self._plug_rule.plugs:
            # By name: importing the automation and script components would
            # make them dependencies of this integration.
            for event_type in _AUTOMATED_EVENTS:
                self._event_unsubscribers.append(
                    self._hass.bus.async_listen(event_type, self._on_automated)
                )

        self._task = self._hass.async_create_task(self._run_loop())

        # Start the baseline updater independently if configured.
        if self._baseline_updater is not None:
            self._baseline_updater.start()

    async def stop(self) -> None:
        """Stop the sentinel loop and unsubscribe from HA events."""
        # Latch before the not-started early return, not after: the entry that
        # never started is exactly the one whose deferred start is still armed.
        self._stopped = True
        # A raised autonomy level belongs to this setup: a reload (an options
        # save, or turning the PIN gate on) starts again at the configured level.
        # A lowered level is kept until its TTL, so a reload never undoes a
        # temporary reduction.
        override = _AUTONOMY_OVERRIDES.get(self._entry_id) if self._entry_id else None
        if override is not None and override[0] > self._base_autonomy_level():
            del _AUTONOMY_OVERRIDES[cast("str", self._entry_id)]
            _OVERRIDE_BASES.pop(cast("str", self._entry_id), None)
            if dt_util.utcnow() < override[1]:
                LOGGER.info(
                    "Sentinel autonomy level %s for entry %s ended by reload; "
                    "back to the configured level.",
                    override[0],
                    self._entry_id,
                )

        task = self._task
        run_now = self._run_now_task
        if run_now is not None:
            # At once, beside the loop's cancel: an on-demand run left to
            # finish during the loop's wait would act on old options.
            run_now.cancel()
        try:
            if task is not None:
                self._stop_event.set()
                # Bounded and repeated: a run that caught the first cancel
                # and kept working held HA's shutdown for minutes (#985). A
                # cancel of this caller gets through. The task is kept until
                # this returns, so a concurrent stop() (removing Sentinel
                # stops it twice) waits on it too instead of returning early,
                # and a stop() whose caller was cancelled can be retried.
                await cancel_and_wait(task, "Sentinel run loop")
                if self._task is task:
                    self._task = None
            # An on-demand run (approving a rule candidate, the run-now
            # service) is stopped the same way: bounded, cancelled again
            # if it catches the cancel.
            await cancel_and_wait(self._run_now_task, "Sentinel on-demand run")
        finally:
            # A stop whose caller was cancelled before reaching the wait
            # above still cancels the on-demand run (it is not waited for).
            if self._run_now_task is not None:
                self._run_now_task.cancel()
            # Always, even when this caller is cancelled or the loop died
            # with an error; a second stop() redoes whatever is left.
            for unsub in self._event_unsubscribers:
                unsub()
            self._event_unsubscribers.clear()
            self._cancel_plug_wake()
            # Once the wait is over, whether the run ended or was left behind:
            # a run that ended within it finished its writes; one left behind
            # must write and act no more (#988). Every save is refused, so
            # what such a run changes in memory is never stored, and the
            # reloaded entry starts from what was saved before.
            self._close_side_effects()
            if self._baseline_updater is not None:
                await self._baseline_updater.stop()

    def _close_side_effects(self) -> None:
        """
        Refuse this engine's later actions and writes (#988).

        The stores are closed first, then the notifier is stopped (nothing
        awaits in between, so no button press lands between the two): its
        button presses (snooze, dismiss, execute) write to the stores closed
        here, so they are no longer taken rather than half-saved; its held
        batch is sent and its digest timer ends. A left-behind run's own
        pushes still go out: its dispatch saved the cooldown before the
        explanation it was most likely stuck in, so a push refused now would
        be an alert nobody gets that the reloaded engine thinks was sent; a
        duplicate is the lesser failure.
        """
        # The latch first: nothing below may be skipped by a failing step.
        self._latch.close()
        # Calls Sentinel stopped waiting for must not act after the stop.
        try:
            cancel_outstanding_calls()
        except Exception:
            LOGGER.exception("Cancelling Sentinel's running action calls failed.")
        self._suppression.close(self._latch)
        self._audit_store.close()
        if self._auth_inventory is not None:
            self._auth_inventory.close(self._latch)
        if self._network_inventory is not None:
            self._network_inventory.close(self._latch)
        try:
            self._notifier.stop()
        except Exception:
            LOGGER.exception("Stopping the Sentinel notifier failed.")

    async def _auto_execute(
        self, finding: AnomalyFinding, execution_id: str | None
    ) -> dict[str, Any]:
        """
        Run the finding's actions, each only while the engine runs (#988).

        When the stop refused every one of them, the run ends here, before
        the finding's cooldown and audit are saved: the reloaded engine then
        sees the finding as new and runs the actions. Once one has run, the
        outcome is kept, so nothing is actuated twice.
        """

        def refuses(effect: str) -> bool:
            # Asked again right before each call is made: a person coming
            # home in between is seen (#789).
            if self._action_refused(effect):
                return True
            reason = self._no_longer_due(finding)
            if reason is not None:
                LOGGER.info(
                    "Sentinel did not run a %s of finding %s: %s.",
                    effect,
                    finding.anomaly_id,
                    reason,
                )
            return reason is not None

        outcome = await _auto_execute_finding(
            self._hass, finding, execution_id, refuses=refuses
        )
        # Only a stop ends the run. A level lowered before the first call
        # also leaves every action "stopped": that finding is then sent and
        # audited like any other, with nothing run (#789).
        if outcome["status"] == "stopped" and self._stopping("auto-execute action"):
            raise asyncio.CancelledError
        return outcome

    def _stopping(self, effect: str) -> bool:
        """
        Return True from the moment stop() begins (#988).

        Not only once the latch closes after its wait: a run still acting
        then is one that caught its cancel, and it would act on the options
        being replaced. A cancel that has not landed yet counts the same.
        """
        if self._stopped or cancel_requested():
            LOGGER.debug("Sentinel is stopping; not running a late %s.", effect)
            return True
        return self._latch.refuses(effect)

    def _action_refused(self, effect: str) -> bool:
        """
        Return True when an auto-execute action must not run.

        While the engine stops (see ``_stopping``), and once Sentinel may no
        longer act: the level was read once, before the finding's first
        action, a call can take seconds, and a level lowered meanwhile (or a
        raised one that ran out) must stop the actions after it (#789).
        """
        if self._stopping(effect):
            return True
        if self._suppression.is_read_only or (
            self._entry_id is not None
            and self.get_autonomy_level(self._entry_id) < MIN_AUTO_EXECUTE_LEVEL
        ):
            LOGGER.info(
                "Sentinel may no longer act (autonomy level below %d, or its "
                "state cannot be saved); not running a %s.",
                MIN_AUTO_EXECUTE_LEVEL,
                effect,
            )
            return True
        return False

    def _forget_run_now(self, task: asyncio.Task[None]) -> None:
        """Drop the finished on-demand run, once it has really ended."""
        if self._run_now_task is task:
            self._run_now_task = None

    # ---------------------------------------------------------------------- #
    # Event-driven triggering
    # ---------------------------------------------------------------------- #

    @callback
    def _on_state_changed(self, event: Event[EventStateChangedData]) -> None:
        """
        Handle a HA state-change event.

        Maps the changed entity to a sentinel anomaly type and enqueues a
        trigger in the scheduler.  Irrelevant entities are silently ignored.
        Entities the user excluded for the mapped anomaly type (or under the
        "*" wildcard key) via ``sentinel_rule_entity_exclusions`` do not wake
        the engine at all — the deliberate #481 trade-off that keeps chatty
        non-security camera/person entities from flooding the bounded trigger
        queue.  Because a wake-up evaluates every rule, suppressing it defers
        event-driven evaluation of ALL anomaly types involving that entity to
        the polling cadence (and to wake-ups from other entities), not just
        the excluded type.  Suppressions are counted in
        ``run_stats["triggers_excluded"]`` and logged at debug level.
        """
        entity_id: str = event.data.get("entity_id", "")
        new_state: State | None = event.data.get("new_state")
        if new_state is None:
            # Entity was removed — ignore.
            return

        came_home = (
            (self._plug_rule.plugs or self._away_since is not None)
            and new_state.domain == "person"
            and self._person_home_now(new_state)
        )
        if came_home:
            # Home and away again between two runs is a new trip (#1270).
            self._away_since = None
        if self._plug_rule.plugs and came_home:
            # Told now, not only at the next snapshot: someone who pops home
            # and leaves again between two runs still ends the trip (#789).
            # When this was reported, not when the state last changed: a
            # person can come home with no change of state (#1140).
            self._plug_rule.note_home(new_state.last_updated, entity_id)

        if entity_id in self._plug_rule.plugs:
            self._note_plug_switch(entity_id, event, new_state)

        if self._is_permit_join_turning_on(entity_id, new_state):
            anomaly_type: str | None = ZigbeePermitJoinOpenRule.rule_id
        elif (
            new_state.state == "on"
            and entity_id in self._plug_rule.plugs
            and getattr(event.data.get("old_state"), "state", None) != "on"
        ):
            # A listed plug turned on: if everyone is away, it is due now. Not
            # an update of one already on: plugs that push their power as
            # attributes every few seconds would keep Sentinel running. Nor
            # one turned on with someone home: it cannot be reported (#789).
            if not self._everyone_away_now():
                return
            anomaly_type = PlugOnWhileAwayRule.rule_id
        else:
            anomaly_type = _anomaly_type_for_state(entity_id, new_state)
        if anomaly_type is None:
            return

        # Image-entity wake-ups arrive from image.<slug>_last_event, but users
        # configure unknown-person exclusions against camera.* ids (#481
        # contract: excluded entities must not wake the engine). Resolve the
        # image entity to its camera so those exclusions keep working.
        exclusion_ids = [entity_id]
        camera_id = new_state.attributes.get("camera_id")
        if isinstance(camera_id, str) and camera_id:
            exclusion_ids.append(camera_id)
        if (
            any(
                self._entity_excluded_for_type(excl_id, anomaly_type)
                for excl_id in exclusion_ids
            )
            and new_state.domain == "person"
            and self._plug_rule.plugs
            # Not a GPS update of someone who stays put: #481 keeps those quiet.
            and self._person_moved(event.data.get("old_state"), new_state)
            and not self._entity_excluded_for_type(
                entity_id, PlugOnWhileAwayRule.rule_id
            )
        ):
            # A person kept from waking the open-entry rule still starts or
            # ends a plug trip, whose wait timer is set by a run (#789).
            anomaly_type = PlugOnWhileAwayRule.rule_id
        if any(
            self._entity_excluded_for_type(excl_id, anomaly_type)
            for excl_id in exclusion_ids
        ):
            self._excluded_trigger_count += 1
            LOGGER.debug(
                "Sentinel suppressed event trigger for %s (type=%s, user "
                "entity exclusion).",
                entity_id,
                anomaly_type,
            )
            return

        self._trigger_scheduler.enqueue(TriggerRecord(anomaly_type=anomaly_type))

    def _everyone_away_now(self) -> bool:
        """Return True when there are people and none of them is home now."""
        people = self._hass.states.async_all("person")
        zones = zone_states(self._hass.states.async_all("zone"))
        return bool(people) and not any(
            person_at_home(person, zones) for person in people
        )

    def _person_moved(self, old: State | None, new: State) -> bool:
        """Return True when a person's state, or whether they are home, changed."""
        if old is None or old.state != new.state:
            return True
        zones = zone_states(self._hass.states.async_all("zone"))
        return person_at_home(old, zones) != person_at_home(new, zones)

    def _person_home_now(self, person: State) -> bool:
        """Return True when *person* is home, a zone inside home included (#1140)."""
        if person.state == STATE_HOME:
            return True
        return person_at_home(person, zone_states(self._hass.states.async_all("zone")))

    @callback
    def _on_automated(self, event: Event) -> None:
        """Keep the context an automation or script runs under (#789)."""
        now = dt_util.utcnow()
        self._automated_contexts = {
            context_id: at
            for context_id, at in self._automated_contexts.items()
            if now - at < _AUTOMATED_CONTEXT_TTL
        }
        if len(self._automated_contexts) < _AUTOMATED_CONTEXT_MAX:
            self._automated_contexts[event.context.id] = now

    def _note_plug_switch(
        self, entity_id: str, event: Event[EventStateChangedData], new_state: State
    ) -> None:
        """
        Tell the plug rule of a switch from off to on, or that one no longer stands.

        Only a switch from off that no automation or script made is a new
        event: back from unavailable is the same event, and a plug an
        automation cycles (a heater on a schedule) is not reported each time.
        Turned off, or on by an automation, the last switch no longer stands.
        """
        old = getattr(event.data.get("old_state"), "state", None)
        context = new_state.context
        automated = (
            context.parent_id is not None or context.id in self._automated_contexts
        )
        if new_state.state == "on" and old == "off" and not automated:
            self._plug_rule.note_switched_on(entity_id, new_state.last_changed)
        elif new_state.state == "off" or (new_state.state == "on" and automated):
            self._plug_rule.forget_switch(entity_id)

    def _schedule_plug_wake(self) -> None:
        """
        Run once more when the plug rule's wait ends (#789).

        A person leaving wakes the engine, but the wait running out does not,
        so without this an alert (and later an action) comes up to one poll
        interval late. One timer at a time, replaced when the trip changes and
        cancelled between trips and on stop.
        """
        due = None if self._stopped else self._plug_rule.due_at()
        seen = self._plug_rule.evaluated_at
        if due is not None and seen is not None and due <= seen:
            # Due when the snapshot was taken: this run has reported it. One
            # that came due while the run built the snapshot is not reported
            # yet, and a time already past fires at once.
            due = None
        if due == self._plug_wake_at:
            return
        self._cancel_plug_wake()
        if due is None:
            return

        @callback
        def _wake(_now: datetime) -> None:
            self._plug_wake = None
            self._plug_wake_at = None
            if not self._stopped:
                self._trigger_scheduler.enqueue(
                    TriggerRecord(anomaly_type=PlugOnWhileAwayRule.rule_id)
                )

        self._plug_wake = async_track_point_in_utc_time(self._hass, _wake, due)
        self._plug_wake_at = due

    def _cancel_plug_wake(self) -> None:
        if self._plug_wake is not None:
            self._plug_wake()
        self._plug_wake = None
        self._plug_wake_at = None

    def _is_permit_join_turning_on(self, entity_id: str, new_state: State) -> bool:
        """
        Return True when a Zigbee2MQTT bridge's permit-join switch turns on.

        Checked against the entity registry on the event itself (a switch
        turning on is rare enough for one lookup) rather than a list from the
        last snapshot, so a bridge added or renamed since then still wakes
        the engine: a join window lasts at most 254 s, shorter than a poll.
        """
        if new_state.state != "on" or not entity_id.startswith("switch."):
            return False
        try:
            entry = er.async_get(self._hass).async_get(entity_id)
        except (KeyError, AttributeError, TypeError):
            return False
        return is_z2m_permit_join_entry(entry)

    def _entity_excluded_for_type(self, entity_id: str, anomaly_type: str) -> bool:
        """Return True when the entity is excluded for this anomaly type."""
        exclusions = self._rule_entity_exclusions
        if not exclusions:
            return False
        wildcard = exclusions.get("*")
        if wildcard is not None and wildcard.matches(entity_id):
            return True
        typed = exclusions.get(anomaly_type)
        return typed is not None and typed.matches(entity_id)

    # ---------------------------------------------------------------------- #
    # Run loop
    # ---------------------------------------------------------------------- #

    async def _run_loop(self) -> None:
        interval = _coerce_int(
            self._options.get(CONF_SENTINEL_INTERVAL_SECONDS), default=300
        )
        while not self._stop_event.is_set():
            # Check the trigger scheduler first.  If a queued trigger is ready
            # the single-flight lock inside the scheduler wraps _run_once().
            # When no trigger is ready (or the lock is already held) fall
            # through to the normal polling path, which also runs _run_once()
            # under the same single-flight guard so concurrent runs are
            # prevented regardless of the execution path taken.
            triggered = await self._trigger_scheduler.run_once_if_triggered(
                lambda: self._timed_run("event")
            )
            if not triggered:
                await self._trigger_scheduler.run_polling(
                    lambda: self._timed_run("poll")
                )
            # A run that catches this task's cancel somewhere (a library
            # mid-LLM-call, say) returns normally; without these checks the
            # loop would then wait out the full interval and hold up HA's
            # shutdown (#985).
            if cancel_requested():
                LOGGER.warning(
                    "A Sentinel run caught the stop request instead of "
                    "ending; it was stopped after the run finished. Please "
                    "report this with a debug log (issue #985)."
                )
                raise asyncio.CancelledError
            if self._stop_event.is_set():
                break
            try:
                # Wait for a new trigger or the polling interval — whichever
                # comes first.  Using wait_for_trigger() means the loop wakes
                # up immediately when _on_state_changed enqueues a record
                # instead of sleeping for the full interval.
                await asyncio.wait_for(
                    self._trigger_scheduler.wait_for_trigger(), timeout=interval
                )
            except TimeoutError:
                continue

    async def async_run_now(self) -> bool:
        """
        Run one sentinel evaluation cycle immediately if idle.

        Returns False when a run is in progress or the engine has stopped:
        approving a rule during a reload or shutdown must not run a cycle on
        the stopped engine with its old options (#986). Checked again under
        the scheduler lock, in case the stop landed meanwhile.
        """
        if self._stopped:
            LOGGER.debug("SentinelEngine stopped; not running on demand.")
            return False
        if self._run_now_task is not None:
            # A run whose caller was cancelled may still be going: one at a
            # time, so stop() can end it.
            return False
        ran = False

        async def _run() -> None:
            nonlocal ran
            if self._stopped:
                return
            # In a task of its own, so stop() cancels and waits for it like
            # the loop's run (#988) rather than leaving it to run on.
            task = asyncio.create_task(
                self._timed_run("on_demand"), name="Sentinel on-demand run"
            )
            # Forgotten when it ends, not when the caller stops waiting: a
            # run that caught its cancel is still one stop() must end.
            self._run_now_task = task
            task.add_done_callback(self._forget_run_now)
            try:
                await asyncio.wait([task])
            except asyncio.CancelledError:
                # The caller was cancelled: so is the run. Hold the scheduler
                # lock until it ends (bounded), so a scheduled run cannot
                # start beside one that caught the cancel.
                await cancel_and_wait(task, "Sentinel on-demand run")
                raise
            if task.cancelled():
                return  # stopped
            task.result()  # an error from the run reaches the caller
            ran = True

        accepted = await self._trigger_scheduler.run_now(_run)
        return accepted and ran

    async def _timed_run(self, trigger_source: str = "poll") -> None:
        """Record run timing, call _run_once, then fire the run-complete signal."""
        _start = dt_util.utcnow()
        self.run_stats["last_run_start"] = _start.isoformat()
        try:
            await self._run_once(trigger_source)
        finally:
            if not cancel_requested():
                # Before the run-complete signal, so the health sensor shows
                # it (#1188). A stopped run leaves no record: a cancel a
                # library turned into an error is no failure of the model.
                self._end_triage_run()
            _end = dt_util.utcnow()
            self.run_stats["last_run_end"] = _end.isoformat()
            self.run_stats["run_duration_ms"] = int(
                (_end - _start).total_seconds() * 1000
            )
            inactive = self.run_stats.get("inactive_rules") or {}
            self.run_stats["active_rule_count"] = (
                len(self._rules)
                - len(inactive)
                + (
                    len(self._rule_registry.list_rules())
                    if self._rule_registry is not None
                    else 0
                )
            )
            self.run_stats["scheduler"] = self._trigger_scheduler.stats
            self.run_stats["triggers_excluded"] = self._excluded_trigger_count
            async_dispatcher_send(self._hass, SIGNAL_SENTINEL_RUN_COMPLETE)

    async def _network_context(self) -> NetworkBuildContext:
        """
        Build the network-section context for this run.

        The auth observation is collected here, once, so the same data feeds
        the snapshot's change detection and the inventory commit afterwards.
        """
        if not self._network_enabled:
            return NetworkBuildContext(enabled=False)
        observation: list[ObservedUser] | None = None
        if self._auth_inventory is not None:
            observation = await async_collect_auth_observation(
                self._hass, self._pseudonymizer
            )
        return NetworkBuildContext(
            enabled=True,
            options=self._options,
            pseudonymizer=self._pseudonymizer,
            auth_inventory=self._auth_inventory,
            auth_observation=observation,
            network_inventory=self._network_inventory,
            previous_posture=dict(self._network_posture_memory) or None,
        )

    async def _commit_posture_memory(
        self, snapshot: FullStateSnapshot, *, held: Iterable[str] = ()
    ) -> None:
        """
        Remember this run's posture values for the next run's change rules.

        ``held`` names the change rules whose finding was produced but not
        delivered or settled; their keys keep the previous values so the
        change is reported again once the alert can go out, mirroring the auth
        and device inventories. A value the snapshot did not carry (sensor
        unavailable this cycle) is kept too, so a change across an outage is
        still seen when the sensor returns. The memory is written to the
        device inventory store when it changed; a failed write keeps the
        in-process copy and is retried on the next run.
        """
        posture = (snapshot.get("network") or {}).get("posture") or {}
        held_keys = {key for rule_id in held for key in _POSTURE_MEMORY_RULES[rule_id]}
        for key in POSTURE_MEMORY_KEYS:
            if key in held_keys or key not in posture:
                continue
            self._network_posture_memory[key] = posture[key]
        inventory = self._network_inventory
        if inventory is None:
            return
        try:
            await inventory.async_set_posture_memory(self._network_posture_memory)
        except (ValueError, TypeError, KeyError, AttributeError):
            self._log_limiter.warning(
                "posture_memory_commit", "Network posture memory commit failed."
            )

    async def _commit_auth_inventory(
        self,
        context: NetworkBuildContext,
        now: datetime,
        *,
        auth_change_delivered: bool | None = None,
    ) -> None:
        """
        Record this run's auth observation; announce the first bootstrap once.

        Runs after dispatch so the rules compared against the previous
        inventory. When the auth-change finding existed but was not delivered
        (``auth_change_delivered is False``) the changed users and tokens are
        held back so the next run reports them again. A failure here must not
        end the run loop.
        """
        inventory = self._auth_inventory
        if inventory is None or context.auth_observation is None:
            return
        fingerprint = (
            self._pseudonymizer.fingerprint if self._pseudonymizer is not None else None
        )
        hold_back = None
        if auth_change_delivered is False:
            hold_back = inventory.diff(
                context.auth_observation, salt_fingerprint=fingerprint
            )
        retention_days = _coerce_int(
            self._options.get(CONF_SENTINEL_AUTH_IP_RETENTION_DAYS),
            default=RECOMMENDED_SENTINEL_AUTH_IP_RETENTION_DAYS,
        )
        try:
            bootstrapped = await inventory.async_commit(
                context.auth_observation,
                now,
                ip_retention_days=retention_days,
                salt_fingerprint=fingerprint,
                hold_back=hold_back,
            )
        except (ValueError, TypeError, KeyError, AttributeError):
            self._log_limiter.warning(
                "auth_inventory_commit", "Auth inventory commit failed."
            )
            return
        self._log_limiter.recovered(
            "auth_inventory_commit",
            "Auth inventory commit recovered after %d failed cycle(s).",
        )
        if not bootstrapped:
            return
        summary = inventory.summary()
        LOGGER.info(
            "Sentinel auth inventory established: %d admin(s), %d long-lived token(s).",
            summary["admin_count"],
            summary["long_lived_token_count"],
        )
        await self._hass.services.async_call(
            "persistent_notification",
            "create",
            {
                "title": "Sentinel auth inventory established",
                "message": (
                    "Sentinel recorded the current Home Assistant users and "
                    f"access tokens as known: {summary['admin_count']} "
                    f"administrator(s) and {summary['long_lived_token_count']} "
                    "long-lived access token(s). From now on a new "
                    "administrator or a new long-lived access token raises an "
                    "alert. Review the list under Settings > People and your "
                    "profile page."
                ),
                "notification_id": f"hga_sentinel_auth_inventory_{self._entry_id}",
            },
            blocking=False,
        )

    async def _commit_network_inventory(
        self,
        snapshot: FullStateSnapshot,
        now: datetime,
        *,
        new_device_alert_settled: bool = False,
        settled_client_keys: Iterable[str] = (),
        settled_inventory_keys: Iterable[str] = (),
    ) -> None:
        """
        Record this run's radio devices and router clients; announce bootstraps.

        Runs after dispatch, like the auth inventory: the new-device rules
        compared against the inventory as it stood before the run. New
        devices are recorded either way; their alert is marked settled only
        when it was delivered or stopped for good, so a cooldown or quiet
        hours only postpone it. Only sources the snapshot actually read are
        committed: an empty list from a failed registry read would delete
        every row of that source, and the inventory reconciles one source
        without touching the others. A failure here must not end the run
        loop.
        """
        inventory = self._network_inventory
        if inventory is None:
            return
        network = snapshot.get("network") or {}
        capabilities = set(network.get("capabilities", []))
        radio = network.get("radio")
        observations: list[Mapping[str, Any]] = []
        present: list[str] = []
        # Rows an owed replay settled, whichever source this run read.
        settled: list[str] = list(settled_inventory_keys)
        if radio and radio_cap("devices") in capabilities:
            observations.extend(radio["devices"])
            present.extend(radio.get("present_sources") or [])
            if new_device_alert_settled:
                settled.extend(radio.get("new_devices") or [])
        if CAP_CLIENTS in capabilities:
            observations.extend(
                client_observation(c) for c in network.get("clients") or []
            )
            present.append(ROUTER_SOURCE)
            settled.extend(client_key(key) for key in settled_client_keys)
        if not observations and not present:
            return
        try:
            announcements = await inventory.async_commit(
                observations, now, present_sources=present, alerted=settled
            )
        except (ValueError, TypeError, KeyError, AttributeError):
            self._log_limiter.warning(
                "network_inventory_commit", "Network device inventory commit failed."
            )
            return
        self._log_limiter.recovered(
            "network_inventory_commit",
            "Network device inventory commit recovered after %d failed cycle(s).",
        )
        if not announcements:
            return
        parts = {
            a.source: (
                f"{a.device_count} {SOURCE_LABELS.get(a.source, a.source)} "
                f"device{'s' if a.device_count != 1 else ''}"
            )
            for a in announcements
        }
        LOGGER.info(
            "Sentinel device inventory established: %s.", ", ".join(parts.values())
        )
        radio_parts = [p for source, p in parts.items() if source != ROUTER_SOURCE]
        sentences: list[str] = []
        if radio_parts:
            sentences.append(
                "Sentinel recorded the devices already paired on your radio "
                f"networks as known: {', '.join(radio_parts)}. From now on a newly "
                "paired Zigbee, Z-Wave, Bluetooth, or Matter device raises an "
                "alert. The inventory holds device registry ids and names only, "
                "no radio addresses."
            )
        if ROUTER_SOURCE in parts:
            sentences.append(
                "Sentinel recorded the devices your router currently knows as "
                f"trusted: {parts[ROUTER_SOURCE]}. From now on a device that "
                "joins your network for the first time raises an alert. The "
                "inventory holds pseudonymized keys and names only, never MAC or "
                "IP addresses."
            )
        await self._hass.services.async_call(
            "persistent_notification",
            "create",
            {
                "title": "Sentinel device inventory established",
                "message": " ".join(sentences),
                "notification_id": (
                    "hga_sentinel_network_inventory_"
                    f"{'_'.join(a.source for a in announcements)}_{self._entry_id}"
                ),
            },
            blocking=False,
        )

    async def _attach_counter_baselines(
        self, snapshot: FullStateSnapshot, *, record: bool
    ) -> None:
        """
        Offer the counters to the baseline updater and inject their statistics.

        The offer is a memory hand-off (the updater writes at its own
        interval; the detection cycle never waits on the database for it).
        The fetch is bounded to the two hour buckets the usage rule reads
        and to a short timeout. The ``network.counter_baselines`` capability
        is granted only when at least one connected client reporting today's
        traffic has a baseline to compare against, and the rest are counted
        in a note, so the audit never reads "no findings" over devices whose
        baselines do not exist yet. Either half failing leaves the section
        as built.
        """
        section = snapshot.get("network")
        if self._baseline_updater is None or not section:
            return
        counters = section.get("counters") or {}
        if record and counters:
            self._baseline_updater.offer_counters(counters)
        if not any(
            c.get("connected") and c.get("data_up_day_bytes") is not None
            for c in section.get("clients") or []
        ):
            return
        # The snapshot's own time, so the buckets fetched here are the ones
        # the rule reads from the same snapshot.
        now = dt_util.parse_datetime(snapshot["generated_at"]) or dt_util.utcnow()
        try:
            baselines = await asyncio.wait_for(
                self._baseline_updater.async_fetch_counter_baselines(hour_metrics(now)),
                timeout=COUNTER_BASELINE_FETCH_TIMEOUT_S,
            )
        except (TimeoutError, Exception) as err:  # broad: the pool, the store
            # A database driver can turn our cancel into an ordinary error;
            # it must still stop the run (#985).
            if cancel_requested():
                raise asyncio.CancelledError from err
            self._log_limiter.warning(
                "counter_baselines_fetch",
                "Sentinel could not read the network counter baselines.",
            )
            return
        if cancel_requested():  # a driver that ate the cancel and returned
            raise asyncio.CancelledError
        covered, reporting = usage_coverage(section, baselines, now)
        if reporting and covered < reporting:
            section.setdefault("notes", []).append(
                COUNTER_BASELINES_PARTIAL_NOTE.format(
                    covered=covered, reporting=reporting
                )
            )
        if not covered:
            return
        section["counter_baselines"] = baselines
        section["capabilities"] = sorted(
            {*section["capabilities"], CAP_COUNTER_BASELINES}
        )
        section["sources"][CAP_COUNTER_BASELINES] = "baseline"

    def _evaluate_gated_rules(
        self, snapshot: FullStateSnapshot, rules: Iterable[StaticRule]
    ) -> GatedEvaluation:
        """
        Capability-gate and evaluate *rules* against *snapshot*.

        Shared by the scheduled cycle and the on-demand audit so both report
        the same three outcomes per rule: evaluated, inactive (a capability
        it reads is missing; the paths are recorded), or failed (``evaluate``
        raised; logged through the repeat limiter). Exclusion filtering is
        the caller's job because the cycle applies it after dynamic rules.
        """
        capabilities = set(snapshot.get("network", {}).get("capabilities", []))
        result = GatedEvaluation(capabilities=capabilities)
        for rule in rules:
            missing = sorted(rule.requires - capabilities)
            if missing:
                # Capability gating: the home cannot provide what this rule
                # reads, so it neither runs nor false-positives; the health
                # sensor shows why (docs/network-security-plan.md).
                result.inactive_rules[rule.rule_id] = missing
                continue
            try:
                findings = rule.evaluate(snapshot)
            except (KeyError, ValueError, TypeError):
                self._log_limiter.warning(
                    f"rule_eval:{rule.rule_id}",
                    "Sentinel rule %s failed to evaluate.",
                    rule.rule_id,
                )
                result.failed_rules.append(rule.rule_id)
                continue
            self._log_limiter.recovered(
                f"rule_eval:{rule.rule_id}",
                "Sentinel rule %s recovered after %d failed evaluation(s).",
                rule.rule_id,
            )
            result.evaluated_rules.append(rule.rule_id)
            result.findings.extend(findings)
        return result

    async def async_audit_network(self) -> NetworkAuditReport:
        """
        Evaluate the network / HA-security rules right now, without side effects.

        Serves the ``audit_home_security`` agent tool and the
        ``run_network_audit`` service. Builds a fresh snapshot (so the answer
        is live, not the last cycle's) and runs only the rules in
        ``NETWORK_RULE_TYPES`` with the same capability gating and entity
        exclusions as a scheduled run. Nothing is dispatched: no notification,
        no audit row, no cooldown charge, no explainer call, and the auth
        inventory is not committed, so a new admin or token seen here is still
        reported by the next scheduled run.

        Runs under the scheduler's single-flight lock: it waits for a cycle in
        progress (whose inventory commit it would otherwise race) and
        concurrent audits serialize rather than each building a snapshot. Any
        failure degrades to an ``unavailable`` report so the service and the
        tool always return the documented shape.
        """
        if not self._network_enabled:
            return empty_report(
                "disabled", dt_util.utcnow(), NETWORK_AUDIT_DISABLED_NOTE
            )
        try:
            return await self._trigger_scheduler.run_exclusive(
                self._audit_network_locked
            )
        except Exception:
            LOGGER.exception("On-demand network audit failed.")
            return empty_report(
                "unavailable",
                dt_util.utcnow(),
                "The audit failed; the Home Assistant log has the details.",
            )

    async def _audit_network_locked(self) -> NetworkAuditReport:
        """Body of ``async_audit_network``; called under the single-flight lock."""
        now = dt_util.utcnow()
        network_context = await self._network_context()
        snapshot = await async_build_full_state_snapshot(
            self._hass, network=network_context
        )
        # Read-only: the audit compares against the baselines but never
        # stores a sample (it can be called any number of times).
        await self._attach_counter_baselines(snapshot, record=False)
        evaluation = self._evaluate_gated_rules(
            snapshot, (r for r in self._rules if r.rule_id in NETWORK_RULE_TYPES)
        )
        findings = evaluation.findings
        if self._rule_entity_exclusions:
            findings = self._filter_excluded_findings(findings)
        section = snapshot.get("network") or {}
        return build_report(
            now=now,
            findings=findings,
            checks_run=evaluation.evaluated_rules,
            inactive_rules=evaluation.inactive_rules,
            failed_rules=evaluation.failed_rules,
            capabilities=evaluation.capabilities,
            notes=section.get("notes", []),
            inventory=(
                self._network_inventory.summary()
                if self._network_inventory is not None
                else None
            ),
        )

    async def _run_once(self, trigger_source: str = "poll") -> None:  # noqa: PLR0912, PLR0915
        if self._triage_service is not None:
            # A fresh triage call budget for this run (#866).
            self._triage_service.begin_run()
        self._explain_calls_this_run = 0
        self._explain_limit = max(
            1,
            _coerce_int(
                self._options.get(CONF_SENTINEL_TRIAGE_MAX_PER_RUN),
                default=RECOMMENDED_SENTINEL_TRIAGE_MAX_PER_RUN,
            ),
        )
        self._explain_deferred_this_run = False
        network_context = await self._network_context()
        try:
            snapshot = await async_build_full_state_snapshot(
                self._hass, network=network_context
            )
        except (ValueError, TypeError, KeyError):
            self._log_limiter.warning(
                "snapshot_build",
                "Failed to build snapshot for sentinel.",
            )
            return
        self._log_limiter.recovered(
            "snapshot_build",
            "Sentinel snapshot build recovered after %d failed cycle(s).",
        )
        try:
            await async_enrich_alarm_last_changed(self._hass, snapshot)
            await async_enrich_lock_last_changed(self._hass, snapshot)
            await async_enrich_power_last_changed(
                self._hass, snapshot, self._power_on_since
            )
        except (ValueError, TypeError, KeyError):
            # Enrichment only corrects last_changed context; a bug here must
            # degrade to un-enriched snapshots, not kill the run loop (an
            # unguarded exception would end Sentinel until reload).
            self._log_limiter.warning(
                "snapshot_enrichment",
                "Snapshot enrichment failed; continuing with raw last_changed.",
            )
        else:
            self._log_limiter.recovered(
                "snapshot_enrichment",
                "Sentinel snapshot enrichment recovered after %d failed cycle(s).",
            )

        # Force Level 0 when suppression state is in read-only mode (version
        # mismatch after a downgrade).
        if self._suppression.is_read_only:
            self._log_limiter.warning(
                "suppression_read_only",
                "Suppression state is read-only (schema version mismatch); "
                "sentinel forced to Level 0 (notify-only).",
            )
            # Continue but will not dispatch (autonomy level effectively 0).
        else:
            self._log_limiter.recovered(
                "suppression_read_only",
                "Suppression state left read-only mode after %d cycle(s).",
            )

        now = dt_util.utcnow()
        cooldown_type = timedelta(
            minutes=_coerce_int(
                self._options.get(CONF_SENTINEL_COOLDOWN_MINUTES), default=30
            )
        )
        cooldown_entity = timedelta(
            minutes=_coerce_int(
                self._options.get(CONF_SENTINEL_ENTITY_COOLDOWN_MINUTES), default=15
            )
        )
        explain_enabled = bool(self._options.get(CONF_EXPLAIN_ENABLED, False))
        pending_prompt_ttl = pending_prompt_ttl_from(self._options)

        purged = purge_expired_prompts(
            self._suppression.state,
            now,
            pending_prompt_ttl=pending_prompt_ttl,
        )
        if purged:
            LOGGER.debug(
                "Purged %d expired pending prompt(s) (TTL=%s).",
                purged,
                pending_prompt_ttl,
            )
            await self._suppression.async_save()

        # Update presence grace windows by comparing current people_home to
        # the last known set.  Register grace for any person whose state changed.
        self._update_presence_grace(snapshot, now)

        await self._attach_counter_baselines(snapshot, record=True)
        evaluation = self._evaluate_gated_rules(snapshot, self._rules)
        self._schedule_plug_wake()
        all_findings: list[AnomalyFinding] = evaluation.findings
        capabilities = evaluation.capabilities
        inactive_rules = evaluation.inactive_rules

        if self._rule_registry is not None:
            dynamic_rules = self._rule_registry.list_rules()
            if not dynamic_rules:
                # No rule is left to be reported as dead; see the call below.
                self._rule_sensor_logs.clear()
            else:
                baselines: dict[str, dict[str, float]] = {}
                dow_data: dict[str, dict[str, tuple[float, int]]] | None = None
                if self._baseline_updater is not None:
                    baselines = await self._baseline_updater.async_fetch_baselines()
                    # Inject baseline_ready_entities into derived so the discovery
                    # reducer passes them through to the LLM prompt context.
                    ready_ids = (
                        await self._baseline_updater.async_fetch_ready_entity_ids()
                    )
                    snapshot["derived"]["baseline_ready_entities"] = ready_ids
                    # Fetch DOW data when weekly_patterns is enabled.
                    weekly_patterns = bool(
                        self._options.get(
                            CONF_SENTINEL_BASELINE_WEEKLY_PATTERNS,
                            RECOMMENDED_SENTINEL_BASELINE_WEEKLY_PATTERNS,
                        )
                    )
                    if weekly_patterns:
                        dow_data = await self._baseline_updater.async_fetch_dow_data()
                dow_min_samples = _coerce_int(
                    self._options.get(CONF_SENTINEL_BASELINE_DOW_MIN_SAMPLES),
                    RECOMMENDED_SENTINEL_BASELINE_DOW_MIN_SAMPLES,
                )
                global_drift_pct = _coerce_float(
                    self._options.get(CONF_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT),
                    RECOMMENDED_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT,
                )
                if snapshot["derived"]["anyone_home"]:
                    self._away_since = None
                elif self._away_since is None:
                    self._away_since = now
                dynamic_findings = evaluate_dynamic_rules(
                    snapshot,
                    dynamic_rules,
                    baselines=baselines,
                    dow_data=dow_data,
                    dow_min_samples=dow_min_samples,
                    global_drift_pct=global_drift_pct,
                    unresolved_log=self._rule_sensor_logs.unresolved,
                    unreadable_log=self._rule_sensor_logs.unreadable,
                    away_since=self._away_since,
                )
                sustained_minutes = _coerce_int(
                    self._options.get(CONF_SENTINEL_BASELINE_SUSTAINED_MINUTES),
                    RECOMMENDED_SENTINEL_BASELINE_SUSTAINED_MINUTES,
                )
                if sustained_minutes > 0:
                    dynamic_findings = self._apply_sustained_gate(
                        dynamic_findings, now, sustained_minutes
                    )
                all_findings.extend(dynamic_findings)

        if self._entry_id is not None and self._options.get(
            CONF_SENTINEL_ENABLED, RECOMMENDED_SENTINEL_ENABLED
        ):
            # After the evaluation: the record then holds this run's result,
            # and is empty when no dynamic rule is left (#960). Not with
            # Sentinel off: approving a proposal still runs once, and no
            # later run would clear what that one raised.
            async_sync_rule_cannot_fire_issue(
                self._hass, self._entry_id, self._rule_sensor_logs.unresolved
            )

        self.run_stats["inactive_rules"] = inactive_rules
        self.run_stats["failed_rules"] = evaluation.failed_rules
        self.run_stats["network_capabilities"] = sorted(capabilities)

        if self._rule_entity_exclusions:
            all_findings = self._filter_excluded_findings(all_findings)
        # After the exclusions: an excluded away finding covers nothing.
        all_findings = drop_covered_by_appliance_away(
            all_findings,
            lambda finding: is_snoozed(self._suppression.state, finding, now),
        )
        all_findings = self._with_hvac_context(all_findings, snapshot)

        # Whether this run's auth-change finding reached the user: None when
        # there was none, False when suppression or triage stopped it.
        auth_change_delivered: bool | None = None
        new_device_alert_settled = False
        settled_client_keys: list[str] = []
        # Change rules over the remembered posture whose alert did not go out.
        posture_alerts_held: set[str] = set()
        # anomaly_id -> whether this run settled it (delivered, or stopped for
        # good), for the change alerts owed; None when triage
        # stopped it: what was owed is not the model's to drop.
        settled: dict[str, bool | None] = {}
        if all_findings:
            # Correlation pass: group related findings from this single cycle.
            # Each call to correlate() is stateless; no cross-run merging occurs.
            correlated = self._correlator.correlate(all_findings)

            for item in correlated:
                delivered = await self._dispatch_item(
                    item,
                    snapshot,
                    now,
                    cooldown_type,
                    cooldown_entity,
                    explain_enabled,
                    trigger_source=trigger_source,
                )
                if isinstance(item, AnomalyFinding):
                    reason = self._last_dispatch_reason
                    settled[item.anomaly_id] = (
                        None
                        if reason == SUPPRESSION_REASON_TRIAGE_SUPPRESSED
                        else delivered or reason in _FINAL_SUPPRESSION_REASONS
                    )
                if (
                    isinstance(item, AnomalyFinding)
                    and item.type == HaNewAdminOrTokenRule.rule_id
                ):
                    auth_change_delivered = delivered
                if (
                    isinstance(item, AnomalyFinding)
                    and item.type == RadioNewDeviceJoinedRule.rule_id
                ):
                    new_device_alert_settled = (
                        delivered
                        or self._last_dispatch_reason in _FINAL_SUPPRESSION_REASONS
                    )
                if (
                    isinstance(item, AnomalyFinding)
                    and item.type == NetworkUnknownDeviceJoinedRule.rule_id
                    and (
                        delivered
                        or self._last_dispatch_reason in _FINAL_SUPPRESSION_REASONS
                    )
                ):
                    # Only the clients this finding named are settled: the
                    # rule withholds clients inside their grace period,
                    # disconnected, or excluded, and those stay owed.
                    settled_client_keys.extend(
                        str(k) for k in item.evidence.get("client_keys") or []
                    )
                if (
                    isinstance(item, AnomalyFinding)
                    and item.type in _POSTURE_MEMORY_RULES
                    and not delivered
                    and self._last_dispatch_reason not in _FINAL_SUPPRESSION_REASONS
                ):
                    posture_alerts_held.add(item.type)

        self._owed_replayed = []
        settled_inventory_keys = await self._send_owed_changes(
            all_findings,
            settled,
            set(evaluation.evaluated_rules),
            snapshot,
            now,
            cooldown_type,
            cooldown_entity,
            explain_enabled=explain_enabled,
            trigger_source=trigger_source,
            failed=frozenset(evaluation.failed_rules),
        )

        # A replay told a held posture change that a live one still reports
        # (more port mappings from the same baseline): the baseline moves on,
        # or the lower count would alert again.
        posture_alerts_held -= {
            live.type
            for live in all_findings
            if live.type in posture_alerts_held and self._told_by_replay(live)
        }
        # Likewise a held new admin or token a replay told: committed, or it
        # would alert again.
        if auth_change_delivered is False and any(
            live.type == HaNewAdminOrTokenRule.rule_id and self._told_by_replay(live)
            for live in all_findings
        ):
            auth_change_delivered = True

        # Commit after dispatch: the auth change rule compared this run's
        # observation against the inventory as it stood before the run, and a
        # change whose alert was not delivered is held back so it re-fires.
        await self._commit_auth_inventory(
            network_context, now, auth_change_delivered=auth_change_delivered
        )
        await self._commit_network_inventory(
            snapshot,
            now,
            new_device_alert_settled=new_device_alert_settled,
            settled_client_keys=settled_client_keys,
            settled_inventory_keys=settled_inventory_keys,
        )
        await self._commit_posture_memory(snapshot, held=posture_alerts_held)

    # ---------------------------------------------------------------------- #
    # Per-rule entity exclusions (Issue #462)
    # ---------------------------------------------------------------------- #

    def _filter_excluded_findings(
        self, findings: list[AnomalyFinding]
    ) -> list[AnomalyFinding]:
        """
        Drop findings whose triggering entities are user-excluded for their type.

        A finding is dropped when *any* of its triggering entities matches an
        entry (exact ID or glob pattern) in the exclusion set for the finding's
        type or in the wildcard ("*") set — excluding one entity of a
        multi-entity finding expresses "stop alerting about this entity".
        Applied to every finding source (static rules, dynamic rules, baseline
        deviations) before correlation, so exclusions are generic across rules
        rather than per-rule logic.  Shares ``_entity_excluded_for_type`` with
        the event-trigger suppression path so both stay in lockstep.

        This pass only inspects ``triggering_entities``, so it cannot see an
        excluded entity that a rule carries in ``evidence`` alone.  Such rules
        must apply ``_entity_excluded_for_type`` themselves — see
        ``CameraEntryUnsecuredRule``, which is injected with it for exactly
        that reason. Aggregate rules that list many entities in one finding
        apply it too, so one exclusion removes one entity rather than the
        whole report (``HaSensitiveEntityExposedWithoutPinRule``, #899).
        """
        kept: list[AnomalyFinding] = []
        for finding in findings:
            if any(
                self._entity_excluded_for_type(entity_id, finding.type)
                for entity_id in finding.triggering_entities
            ):
                LOGGER.debug(
                    "Sentinel dropped %s finding for %s (user entity exclusion).",
                    finding.type,
                    finding.triggering_entities,
                )
                continue
            kept.append(finding)
        return kept

    # ---------------------------------------------------------------------- #
    # Cyclical load sustained deviation gate
    # ---------------------------------------------------------------------- #

    # Template IDs subject to the cyclical load gate.  Any new dynamic rule
    # template that represents a deviation-style alert (not a point-in-time
    # anomaly) should be added here so cyclical entities are gated correctly.
    # Template IDs are defined in sentinel/dynamic_rules.py (TEMPLATE_ID
    # constants) and sentinel/baseline.py (evaluate_baseline_deviation /
    # evaluate_time_of_day_anomaly).
    _GATED_TEMPLATE_IDS: frozenset[str] = frozenset(
        {"baseline_deviation", "time_of_day_anomaly"}
    )

    def _home_temperature_unit(self) -> str:
        """Return the home's temperature unit, °C or °F (°C if not known)."""
        units = getattr(getattr(self._hass, "config", None), "units", None)
        unit = str(getattr(units, "temperature_unit", "") or "")
        return "°F" if unit.endswith("F") else "°C"

    def _with_hvac_context(
        self, findings: list[AnomalyFinding], snapshot: FullStateSnapshot
    ) -> list[AnomalyFinding]:
        """
        Explain power findings by heating or cooling demand (#922).

        Context only adds evidence; a failure here, of any kind, returns the
        findings unchanged rather than lose the run's findings.
        """

        def _device_climates(entity_id: str) -> list[str]:
            # Read only when a power finding meets a climate entity.
            registry = er.async_get(self._hass)
            entry = registry.async_get(entity_id)
            if entry is None or entry.device_id is None:
                return []
            return [
                device_entry.entity_id
                for device_entry in er.async_entries_for_device(
                    registry, entry.device_id
                )
                if device_entry.domain == "climate"
            ]

        try:
            result = apply_hvac_context(
                findings,
                snapshot,
                device_climates=_device_climates,
                outdoor_entity_id=str(
                    self._options.get(CONF_SENTINEL_OUTDOOR_TEMPERATURE_ENTITY)
                    or RECOMMENDED_SENTINEL_OUTDOOR_TEMPERATURE_ENTITY
                ),
                temperature_unit=self._home_temperature_unit(),
            )
        except Exception:  # noqa: BLE001 - enrichment only; never lose findings
            self._log_limiter.warning(
                "hvac_context",
                "Heating and cooling context failed; power findings go out without it.",
                exc_info=True,
            )
            return findings
        self._log_limiter.recovered(
            "hvac_context",
            "Heating and cooling context recovered after %d failed cycle(s).",
        )
        return result

    def _apply_sustained_gate(
        self,
        findings: list[AnomalyFinding],
        now: datetime,
        sustained_minutes: int,
    ) -> list[AnomalyFinding]:
        """
        Apply a sustained-presence gate to cyclical-entity deviation findings.

        For each finding whose ``template_id`` is ``baseline_deviation`` or
        ``time_of_day_anomaly`` and whose entity matches
        ``CYCLICAL_LOAD_HINTS``:

        * First appearance: record ``now`` in ``_cyclical_deviation_since``
          and **suppress** the finding (start the clock).
        * Subsequent appearances while elapsed < ``sustained_minutes``:
          **suppress** (keep suppressing).
        * After ``sustained_minutes`` have elapsed: **fire** the finding,
          reset the clock to ``now`` (so re-fire requires another full
          duration).

        All other findings pass through unchanged.

        One clock per entity **and direction**: the average of a load that
        switches between off and full power lies between the two, so every
        reading deviates.  A single clock would never reset (#1266).

        Clock cleanup: after iterating findings, any clock whose entity did
        **not** deviate that way this run is removed (the entity is back to
        normal, or deviates the other way).
        Cleanup runs after gate processing so an entity that rises and falls
        within a single run is tracked from first rise and cleared at end of
        that same run.

        Note on semantics: "sustained" means the entity deviated the same way
        on consecutive engine runs, not that it did so continuously for N
        wall-clock minutes.  At the default 5-minute
        run cadence the approximation is close enough; document this rather
        than adding wall-clock gap tracking.

        Note on static rules: this gate is applied only to ``dynamic_findings``
        from ``evaluate_dynamic_rules()``.  If static baseline rules are ever
        added, apply the gate to their output as well.

        Note on HA restart: ``_cyclical_deviation_since`` is in-memory
        only and is cleared on restart.  The first compressor-on cycle after
        restart waits the full ``sustained_minutes`` before notifying.
        """
        if sustained_minutes <= 0:
            return findings

        passed: list[AnomalyFinding] = []
        # Track which clocks this run's cyclical findings kept running so we
        # can clear stale entries at the end.
        seen_cyclical: set[tuple[str, str]] = set()

        for finding in findings:
            template_id = finding.evidence.get("template_id", "")
            if template_id not in self._GATED_TEMPLATE_IDS:
                passed.append(finding)
                continue

            # Determine the entity_id for gate tracking.  Use the first entry
            # in triggering_entities (baseline rules always produce a single-
            # entity finding).  If the list is empty, pass the finding through
            # unchanged — tokenising the anomaly_id would be unreliable and
            # could produce false positive or false negative gate matches.
            if not finding.triggering_entities:
                self._log_limiter.warning(
                    "cyclical_gate_missing_entities",
                    "Cyclical gate: finding %s has no triggering_entities; "
                    "skipping gate for this finding.",
                    finding.anomaly_id,
                )
                passed.append(finding)
                continue
            entity_id = finding.triggering_entities[0]
            friendly_name = finding.evidence.get("friendly_name", "")

            if not is_cyclical(entity_id, str(friendly_name)):
                passed.append(finding)
                continue

            clock = (entity_id, str(finding.evidence.get("deviation_direction") or ""))
            seen_cyclical.add(clock)

            first_seen = self._cyclical_deviation_since.get(clock)
            if first_seen is None:
                # First deviation this way — start the clock, suppress.
                self._cyclical_deviation_since[clock] = now
                continue

            elapsed = (now - first_seen).total_seconds() / 60.0
            if elapsed < 0:
                # Clock went backward (NTP correction, VM migration).  Reset
                # the gate clock to avoid permanent suppression.
                LOGGER.warning(
                    "Cyclical gate: clock skew detected for %s "
                    "(elapsed=%.1f min); resetting gate clock.",
                    entity_id,
                    elapsed,
                )
                self._cyclical_deviation_since[clock] = now
                continue
            if elapsed < sustained_minutes:
                # Still within the gate window — suppress.
                continue

            # Gate exceeded — fire and reset clock.
            self._cyclical_deviation_since[clock] = now
            passed.append(finding)

        # Remove clocks that no finding of this run kept running.
        for clock in set(self._cyclical_deviation_since) - seen_cyclical:
            del self._cyclical_deviation_since[clock]

        return passed

    # ---------------------------------------------------------------------- #
    # Presence grace window maintenance
    # ---------------------------------------------------------------------- #

    def _update_presence_grace(
        self,
        snapshot: FullStateSnapshot,
        now: datetime,
    ) -> None:
        """
        Compare current ``people_home`` to the last known set.

        For every person whose state has changed (departed or arrived), open a
        presence-grace window in the suppression state.
        """
        current_people_home: set[str] = set(
            snapshot.get("derived", {}).get("people_home", [])
        )

        grace_minutes = _coerce_int(
            self._options.get(CONF_SENTINEL_PRESENCE_GRACE_MINUTES),
            default=RECOMMENDED_SENTINEL_PRESENCE_GRACE_MINUTES,
        )

        changed_persons = self._last_people_home.symmetric_difference(
            current_people_home
        )
        for person_id in changed_persons:
            register_presence_grace(
                self._suppression.state,
                person_id,
                now,
                grace_minutes=grace_minutes,
            )

        self._last_people_home = current_people_home

    # ---------------------------------------------------------------------- #
    # Dispatch
    # ---------------------------------------------------------------------- #

    def _rule_cooldown_floor(self, anomaly_type: str) -> timedelta:
        """Return the cooldown floor a static rule declares for its type."""
        return self._rule_cooldown_floors.get(anomaly_type, timedelta(0))

    async def _async_explanation(
        self,
        explainer: LLMExplainer,
        finding: AnomalyFinding,
        triage_reason_code: str | None,
    ) -> str | None:
        """
        Return one explanation, within the run's model budget (#866).

        On a model shared with chat (an edge deployment that is not marked
        uncontended), explanation calls are capped per run at the same limit
        as triage calls and spaced by the same gap. A finding that passed
        through triage untriaged (the run's limit, or chat held the model)
        gets no explanation call either, and once an explanation call is
        deferred to chat the run's remaining ones are skipped: a run then
        makes at most the limit in triage calls plus the limit in explanation
        calls, and never a call its next voice turn would cancel. The
        notification falls back to its fixed text. A cloud or uncontended
        model is never limited.
        """
        if not sentinel_calls_gated(explainer.deployment):
            return await explainer.async_explain(finding)
        if (
            self._explain_deferred_this_run
            or self._explain_calls_this_run >= self._explain_limit
            or triage_reason_code in (TRIAGE_REASON_CAP, TRIAGE_REASON_DEFERRED)
        ):
            return None
        await wait_sentinel_call_gap(SENTINEL_TRIAGE_CALL_GAP_S, explainer.deployment)
        self._explain_calls_this_run += 1
        explanation = await explainer.async_explain(finding)
        if explainer.last_call_deferred:
            self._explain_deferred_this_run = True
        return explanation

    def _explainer_for(
        self,
        explain_enabled: bool,  # noqa: FBT001
        finding: AnomalyFinding,
    ) -> LLMExplainer | None:
        """
        Return the explainer to run for *finding*, or None to skip it.

        Never-paraphrased copy (the network / HA-security family, the
        alarm-disarm rules and the pet-at-night rule, see
        ``notifier.is_security_copy``) is rendered from the finding's own
        fixed body in both the mobile push and the persistent notification,
        and nothing reads the stored explanation back, so the model call
        would be pure waste. Everything else follows the ``explain_enabled``
        option.
        """
        if not explain_enabled or is_security_copy(finding):
            return None
        return self._explainer

    def _triage_still_suppressed(
        self, finding: AnomalyFinding, snapshot: FullStateSnapshot, now: datetime
    ) -> bool:
        """Return True while triage's answer on this unchanged finding holds."""
        until = self._triage_suppressed.get(triage_memo_key(finding, snapshot))
        return until is not None and now < until

    def _remember_triage_suppression(
        self,
        finding: AnomalyFinding,
        snapshot: FullStateSnapshot,
        now: datetime,
        window: timedelta,
    ) -> None:
        """
        Keep triage's suppression of a finding for its cooldown window.

        Only this exact finding, unlike a cooldown, so the model cannot silence
        another device it never saw. High severity is asked again every time, so
        one wrong answer on a serious alert is corrected by the next run. A
        change alert is too: a new change can repeat an old one's id, and these
        rules do not re-fire every run once triage has stopped them.
        """
        self._triage_suppressed = {
            key: until for key, until in self._triage_suppressed.items() if until > now
        }
        if (
            finding.severity != "high"
            and finding.type not in _CHANGE_ALERT_RULES
            and window > timedelta(0)
        ):
            self._triage_suppressed[triage_memo_key(finding, snapshot)] = now + window
        if finding.type == PlugOnWhileAwayRule.rule_id:
            # The model judged the plugs as they are: a switch it saw is not a
            # new event at every later run (#789).
            self._plug_rule.note_alerted(
                finding.triggering_entities, finding.evidence.get("away_since")
            )

    async def _triage_finding(  # noqa: PLR0913
        self,
        service: SentinelTriageService,
        finding: AnomalyFinding,
        snapshot: FullStateSnapshot,
        now: datetime,
        window: timedelta,
        *,
        autonomy: int,
        trigger_source: str,
        exec_result: Any = None,
    ) -> TriageDecision | None:
        """
        Return triage's decision on a finding, or None when it stopped it.

        *exec_result* is the action gate's answer for the finding, kept on
        the record of one triage stops: why its action was held back is
        known by then, and would be lost with the alert.
        """
        if not battery_at_floor(finding) and self._triage_still_suppressed(
            finding, snapshot, now
        ):
            # Audited when the model answered; every repeat of a standing
            # condition would crowd out the audit trail.
            self._last_dispatch_reason = SUPPRESSION_REASON_TRIAGE_SUPPRESSED
            return None
        result = await service.triage(finding, snapshot)
        if result.decision != TRIAGE_SUPPRESS:
            return result
        await _append_finding_audit(
            self._audit_store,
            snapshot,
            finding,
            None,
            SUPPRESSION_REASON_TRIAGE_SUPPRESSED,
            triage_decision=result.decision,
            triage_reason_code=result.reason_code,
            triage_confidence=result.triage_confidence,
            autonomy_level_at_decision=autonomy,
            trigger_source=trigger_source,
            action_policy_path=getattr(exec_result, "action_policy_path", None),
            action_block_reason=(
                _block_reason(finding, exec_result) if exec_result else None
            ),
        )
        self._remember_triage_suppression(finding, snapshot, now, window)
        self._last_dispatch_reason = SUPPRESSION_REASON_TRIAGE_SUPPRESSED
        return None

    async def _dispatch_item(  # noqa: PLR0911, PLR0913
        self,
        item: AnomalyFinding | CompoundFinding,
        snapshot: FullStateSnapshot,
        now: datetime,
        cooldown_type: timedelta,
        cooldown_entity: timedelta,
        explain_enabled: bool,  # noqa: FBT001
        *,
        trigger_source: str = "poll",
        replay: bool = False,
    ) -> bool:
        """
        Route a finding or compound finding through suppression and dispatch.

        Returns True when the notifier was handed the finding (delivered), False
        when suppression or triage stopped it; callers that must know
        whether an alert reached the user (the auth inventory commit) rely on it.
        A push the notifier drops as a repeat still returns True: the same
        anomaly reached the user within its cooldown. Only the audit label
        (``notifier_duplicate``) says this finding's own push was not sent.
        """
        if isinstance(item, CompoundFinding):
            return await self._dispatch_compound(
                item,
                snapshot,
                now,
                cooldown_type,
                cooldown_entity,
                explain_enabled,
                trigger_source=trigger_source,
            )

        # Plain AnomalyFinding
        finding: AnomalyFinding = item
        self._last_dispatch_reason = None

        # Posture rules (standing conditions such as a stale token) declare a
        # cooldown floor so they do not re-alert every type-cooldown.
        cooldown_type = max(cooldown_type, self._rule_cooldown_floor(finding.type))
        cooldown_entity = max(
            cooldown_entity,
            self._rule_entity_cooldown_floors.get(finding.type, timedelta(0)),
        )

        # Build suppression kwargs from options.
        suppress_kwargs = _build_suppress_kwargs(self._options, snapshot)

        suppression_decision = should_suppress(
            self._suppression.state,
            finding,
            now,
            cooldown_type,
            cooldown_entity,
            **suppress_kwargs,
        )
        suppressed, reason = self._suppression_for(
            suppression_decision,
            finding,
            now,
            cooldown_type,
            cooldown_entity,
            replay=replay,
        )
        if suppressed or self._is_passive():
            # Suppressed: audited with its reason, nothing held. Level 0: held
            # (see _hold_passive). At any level a change alert a cooldown,
            # quiet hours or a pending prompt stopped is owed too, or it would
            # be lost if undone before they end (#799, #801). A pending prompt
            # is keyed by the alert's id, which a change made again later can
            # repeat; owing it only waits the prompt out.
            waiting = suppressed and reason not in _FINAL_SUPPRESSION_REASONS
            hold = not suppressed or (
                waiting and not replay and finding.type in _CHANGE_ALERT_RULES
            )
            return await self._passive_dispatch(
                [finding] if hold else [],
                finding,
                snapshot,
                now,
                cooldown_type,
                trigger_source,
                reason=reason if suppressed else None,
                # An owed replay waiting out a cooldown is tried again next
                # run; auditing every wait would crowd out the audit trail.
                audit=not (replay and waiting),
            )

        # Suppression state is read-only → downgrade to Level 0.
        effective_autonomy = (
            0
            if self._suppression.is_read_only
            else (
                self.get_autonomy_level(self._entry_id or "") if self._entry_id else 1
            )
        )

        # Execution policy, decided before any model is asked. The evaluator
        # changes no state; an action is counted only once it ran, or where
        # a dry run would have run it.
        canary_mode = bool(
            self._options.get(
                CONF_SENTINEL_AUTO_EXEC_CANARY_MODE,
                RECOMMENDED_SENTINEL_AUTO_EXEC_CANARY_MODE,
            )
        )
        exec_result = self._execution_service.evaluate_canary(
            finding, snapshot, effective_autonomy, now
        )
        will_act = exec_result.action_policy_path == ACTION_POLICY_AUTO_EXECUTE

        # LLM triage pass (Level 1+): may suppress the finding.
        triage_result: TriageDecision | None = None
        # Not a replay: what was owed is not the model's to drop. Nor a
        # finding whose action runs (or, in a dry run, would): a model must
        # not be able to cancel it, and with no model call there is no wait
        # between reading the autonomy level and acting on it (#789). One
        # whose action is refused is an alert like any other.
        if (
            effective_autonomy >= 1
            and self._triage_service is not None
            and not replay
            and not will_act
        ):
            triage_result = await self._triage_finding(
                self._triage_service,
                finding,
                snapshot,
                now,
                # An entity cooldown never applies to a finding with no device.
                max(cooldown_type, cooldown_entity)
                if finding.triggering_entities
                else cooldown_type,
                autonomy=effective_autonomy,
                trigger_source=trigger_source,
                exec_result=exec_result,
            )
            if triage_result is None:
                return False
        triage_decision_value = triage_result.decision if triage_result else None
        triage_reason_code_value = triage_result.reason_code if triage_result else None
        triage_confidence_value = (
            triage_result.triage_confidence if triage_result else None
        )

        # Dry run or live: a finding that is no longer true is dropped.
        if will_act and self._ended(finding):
            return await self._passive_dispatch(
                [],
                finding,
                snapshot,
                now,
                cooldown_type,
                trigger_source,
                reason=SUPPRESSION_REASON_NO_LONGER_DUE,
            )

        # Canary: record would_auto_execute without acting; counted once the
        # alert is out (see _count_dry_run).
        canary_would_execute: bool | None = will_act if canary_mode else None

        # Live auto-execute: call HA services when policy approves and canary is off.
        action_outcome: dict[str, Any] | None = None
        if will_act and not canary_mode:
            action_outcome = await self._run_actions(
                finding,
                exec_result.execution_id,
                now,
                idempotency_key=exec_result.idempotency_key,
            )
            if self._ended_in_the_call(finding, action_outcome):
                return await self._passive_dispatch(
                    [],
                    finding,
                    snapshot,
                    now,
                    cooldown_type,
                    trigger_source,
                    reason=SUPPRESSION_REASON_NO_LONGER_DUE,
                )
        recorded = await self._record_action(
            snapshot,
            finding,
            exec_result,
            action_outcome,
            effective_autonomy,
            trigger_source,
        )

        # Always register the finding for cooldown tracking, regardless of policy.
        # The stamps it replaces are kept, to undo it if level 0 is set before
        # the alert is sent.
        stamps = cooldown_stamps(self._suppression.state, finding)
        register_finding(self._suppression.state, finding, now)

        register_prompt(self._suppression.state, finding, now)
        await self._suppression.async_save()

        explanation = None
        if (explainer := self._explainer_for(explain_enabled, finding)) is not None:
            explanation = await self._async_explanation(
                explainer, finding, triage_reason_code_value
            )

        # Before the last look at the level: it can wait a few seconds.
        await self._confirm(action_outcome)
        if self._is_passive() and not self._announce_at_level_zero(
            finding, action_outcome
        ):
            # Set to 0 while triage or the explanation ran: not sent (#783).
            return await self._abandon_for_silence(
                [(finding, stamps)],
                finding.anomaly_id,
                finding,
                snapshot,
                now,
                cooldown_type,
                trigger_source,
                audit=not await self._abandon_after_action(
                    exec_result.execution_id, recorded=recorded
                ),
            )
        sent = self._last_dispatch_sent = await self._send_notice(
            finding,
            snapshot,
            explanation,
            exec_result,
            now,
            canary_would_execute=canary_would_execute,
            action_outcome=action_outcome,
        )
        if recorded and await self._audit_store.async_complete_action_record(
            exec_result.execution_id or "",
            explanation,
            _delivered_reason(reason, sent=sent),
            action_outcome=action_outcome,
        ):
            return True
        await _append_finding_audit(
            self._audit_store,
            snapshot,
            finding,
            explanation,
            _delivered_reason(reason, sent=sent),
            triage_decision=triage_decision_value,
            triage_reason_code=triage_reason_code_value,
            triage_confidence=triage_confidence_value,
            data_quality=exec_result.data_quality,
            action_policy_path=exec_result.action_policy_path,
            action_block_reason=_block_reason(finding, exec_result),
            execution_id=exec_result.execution_id,
            canary_would_execute=canary_would_execute,
            action_outcome=action_outcome,
            autonomy_level_at_decision=effective_autonomy,
            trigger_source=trigger_source,
        )
        return True

    async def _dispatch_compound(  # noqa: PLR0912, PLR0913, PLR0915
        self,
        compound: CompoundFinding,
        snapshot: FullStateSnapshot,
        now: datetime,
        cooldown_type: timedelta,
        cooldown_entity: timedelta,
        explain_enabled: bool,  # noqa: FBT001
        *,
        trigger_source: str = "poll",
    ) -> bool:
        """
        Apply suppression to a CompoundFinding and dispatch it when appropriate.

        Returns True when the compound reached the notifier.

        A compound finding is suppressed only when **all** of its constituents
        would individually be suppressed.  When at least one constituent passes
        the suppression check, the compound is dispatched and all passing
        constituents are registered for cooldown tracking.  The push shows
        one constituent and names other passing ones by device on an
        "Also: ..." line when the push really tells the user about them
        (issue #727, see ``related_findings_line``).  Only the shown constituent and the
        ones that line named are registered as pending prompts, and the named
        ones only once the push went out.  A constituent the user never saw
        comes due again after its cooldown instead of waiting out the prompt
        TTL behind its partner (issue #723); it is shown or named then.

        A constituent held back only by its own reminder clock (the pending
        prompt from an earlier push, and any cooldown) may be named too when
        it is about the shown door or window and no more severe than the shown
        one, and then its pending prompt restarts with the push (issue #736):
        one window's rules first alerted at different times, and would
        otherwise each come due, and push, on its own.
        """
        if any(constituent.actions for constituent in compound.constituent_findings):
            # The correlator keeps these out of groups (#789): only the shown
            # part's action can run here, and another's would be lost.
            LOGGER.warning(
                "Sentinel grouped alert %s has a part with an action; "
                "only the shown part's action can run.",
                compound.compound_id,
            )
        suppress_kwargs = _build_suppress_kwargs(self._options, snapshot)
        effective_autonomy = (
            0
            if self._suppression.is_read_only
            else (
                self.get_autonomy_level(self._entry_id or "") if self._entry_id else 1
            )
        )

        passing: list[tuple[AnomalyFinding, str]] = []
        # Each constituent's own reason as the dispatch starts, audited with
        # the compound (#732): whether it was due, not whether it was named.
        reasons: dict[str, str] = {}
        for constituent in compound.constituent_findings:
            decision = should_suppress(
                self._suppression.state,
                constituent,
                now,
                cooldown_type,
                cooldown_entity,
                **suppress_kwargs,
            )
            reasons[constituent.anomaly_id] = decision.reason_code
            if not decision.suppress:
                passing.append((constituent, decision.reason_code))

        if not passing or self._is_passive():
            return await self._passive_dispatch(
                [c for c, _reason in passing],
                compound,
                snapshot,
                now,
                cooldown_type,
                trigger_source,
                reason="suppressed" if not passing else None,
                constituent_reasons=reasons,
            )

        # The push shows one finding, so show one that is due: picking from
        # every constituent re-sent a finding still under its own cooldown or
        # pending prompt whenever a partner came due, while the due one went
        # unseen (issue #723).  Severity first, so a confident low-severity
        # finding never hides a high-severity one.
        best = max(
            (constituent for constituent, _reason in passing),
            key=lambda f: (SEVERITY_RANK.get(f.severity, 0), f.confidence),
        )

        canary_mode = bool(
            self._options.get(
                CONF_SENTINEL_AUTO_EXEC_CANARY_MODE,
                RECOMMENDED_SENTINEL_AUTO_EXEC_CANARY_MODE,
            )
        )
        # The evaluator changes no state; an action is counted only once it
        # ran, or where a dry run would have run it.
        exec_result = self._execution_service.evaluate_canary(
            best, snapshot, effective_autonomy, now
        )

        would_act = exec_result.action_policy_path == ACTION_POLICY_AUTO_EXECUTE
        if would_act and self._ended(best):
            return await self._passive_dispatch(
                [],
                compound,
                snapshot,
                now,
                cooldown_type,
                trigger_source,
                reason=SUPPRESSION_REASON_NO_LONGER_DUE,
                constituent_reasons=reasons,
            )

        # Before the cooldown and prompt are registered and saved, as for a
        # single finding: a stop that refused every action ends the run here,
        # so the reloaded engine runs them (#988), and a finding that ended
        # as its call was made is dropped with nothing held.
        action_outcome: dict[str, Any] | None = None
        if would_act and not canary_mode:
            action_outcome = await self._run_actions(
                best,
                exec_result.execution_id,
                now,
                idempotency_key=exec_result.idempotency_key,
            )
            if self._ended_in_the_call(best, action_outcome):
                return await self._passive_dispatch(
                    [],
                    compound,
                    snapshot,
                    now,
                    cooldown_type,
                    trigger_source,
                    reason=SUPPRESSION_REASON_NO_LONGER_DUE,
                    constituent_reasons=reasons,
                )

        # Always register cooldown for passing constituents, keeping the stamps
        # replaced, as for a single finding.
        held = [
            (constituent, cooldown_stamps(self._suppression.state, constituent))
            for constituent, _reason in passing
        ]
        for constituent, _reason in passing:
            register_finding(self._suppression.state, constituent, now)
        recorded = await self._record_action(
            snapshot,
            compound,
            exec_result,
            action_outcome,
            effective_autonomy,
            trigger_source,
            shown_anomaly_id=best.anomaly_id,
            constituent_reasons=reasons,
        )

        register_prompt(self._suppression.state, best, now)
        await self._suppression.async_save()

        canary_would_execute: bool | None = None
        if canary_mode:
            canary_would_execute = (
                exec_result.action_policy_path == ACTION_POLICY_AUTO_EXECUTE
            )

        explanation = None
        if (explainer := self._explainer_for(explain_enabled, best)) is not None:
            explanation = await self._async_explanation(explainer, best, None)
        # With the other waits, before what the push names is worked out.
        await self._confirm(action_outcome)

        # A partner the policy would auto-execute is never named: holding it
        # would delay its action by the prompt TTL.  It is shown on its own.
        def _nameable(constituent: AnomalyFinding) -> bool:
            return (
                self._execution_service.evaluate_canary(
                    constituent, snapshot, effective_autonomy, now
                ).action_policy_path
                != ACTION_POLICY_AUTO_EXECUTE
            )

        # A partner not due yet may be named by its condition when only its
        # own reminder clock holds it (#736). Worked out after the awaits
        # above, so a False Alarm or snooze pressed meanwhile counts.
        def _held_by_clock(constituent: AnomalyFinding) -> bool:
            # Only one whose pending prompt from an earlier push still runs: a
            # new episode, or one held by another device's alert of its type,
            # keeps its own first push.
            if (
                any(constituent is due for due, _reason in passing)
                or should_suppress(
                    self._suppression.state,
                    constituent,
                    now,
                    cooldown_type,
                    cooldown_entity,
                    **suppress_kwargs,
                ).reason_code
                != SUPPRESSION_REASON_PENDING_PROMPT
                # A False Alarm hold is not a reminder clock: the user said
                # they have seen it, so it waits out the hold (#1084).
                or prompt_is_dismissal(self._suppression.state, constituent.anomaly_id)
            ):
                return False
            # The pending prompt is checked first: set it aside to see whether
            # a snooze, presence grace or quiet hours holds the partner too.
            decision = should_suppress(
                replace(self._suppression.state, pending_prompts={}),
                constituent,
                now,
                cooldown_type,
                cooldown_entity,
                **suppress_kwargs,
            )
            return (
                decision.reason_code in _REMINDER_CLOCK_REASONS
                and false_alarm_cooldown(
                    self._suppression.state, constituent, now, cooldown_entity
                )
                is None
                # A more severe one keeps its own, louder reminder.
                and SEVERITY_RANK.get(constituent.severity, 0)
                <= SEVERITY_RANK.get(best.severity, 0)
            )

        also_line, named = related_findings_line(
            best,
            AlsoPartners(
                due=[
                    constituent
                    for constituent, _reason in passing
                    if constituent is not best and _nameable(constituent)
                ],
                held=[
                    constituent
                    for constituent in compound.constituent_findings
                    if _held_by_clock(constituent) and _nameable(constituent)
                ],
            ),
            snapshot,
            self._options,
            self._hass,
        )
        if self._is_passive():
            # Set to 0 while triage or the explanation ran: not sent (#783).
            # Unlike a single finding's, never announced: a finding with an
            # action is kept out of every group (correlator._kept_apart), so
            # no call of a group's was made.
            return await self._abandon_for_silence(
                held,
                best.anomaly_id,
                compound,
                snapshot,
                now,
                cooldown_type,
                trigger_source,
                constituent_reasons=reasons,
                audit=not await self._abandon_after_action(
                    exec_result.execution_id, recorded=recorded
                ),
            )
        try:
            sent = await self._notifier.async_notify(
                best,
                snapshot,
                explanation,
                also_line=also_line,
                **self._notice_kwargs(
                    best,
                    canary_would_execute=canary_would_execute,
                    action_outcome=action_outcome,
                ),
            )
        except Exception:
            # Shown in the full-text record although the push failed, as for
            # a single finding (see _send_notice).
            if self._notifier.last_record_kept:
                self._count_dry_run(
                    exec_result, now, would_execute=canary_would_execute
                )
            raise
        # Counted once shown, as for a single finding (#1194).
        if sent is not False:
            self._count_dry_run(exec_result, now, would_execute=canary_would_execute)
        # A push the notifier dropped as a repeat named nothing, so its named
        # partners stay due.
        named = [] if sent is False else named
        if named:
            for constituent in named:
                # A False Alarm pressed on it while the push went out keeps
                # the hold the press started (#1084).
                if not prompt_is_dismissal(
                    self._suppression.state, constituent.anomaly_id
                ):
                    register_prompt(self._suppression.state, constituent, now)
            await self._suppression.async_save()
        if recorded and await self._audit_store.async_complete_action_record(
            exec_result.execution_id or "",
            explanation,
            _delivered_reason(SUPPRESSION_REASON_NOT_SUPPRESSED, sent=sent),
            named_anomaly_ids=[constituent.anomaly_id for constituent in named],
            action_outcome=action_outcome,
        ):
            return True
        await _append_finding_audit(
            self._audit_store,
            snapshot,
            compound,
            explanation,
            _delivered_reason(SUPPRESSION_REASON_NOT_SUPPRESSED, sent=sent),
            shown_anomaly_id=best.anomaly_id,
            named_anomaly_ids=[constituent.anomaly_id for constituent in named],
            constituent_reasons=reasons,
            triage_decision=None,
            triage_reason_code=None,
            triage_confidence=None,
            data_quality=exec_result.data_quality,
            action_policy_path=exec_result.action_policy_path,
            action_block_reason=_block_reason(best, exec_result),
            execution_id=exec_result.execution_id,
            canary_would_execute=canary_would_execute,
            action_outcome=action_outcome,
            autonomy_level_at_decision=effective_autonomy,
            trigger_source=trigger_source,
        )

        # ---------------------------------------------------------------------------
        # Helpers
        # ---------------------------------------------------------------------------
        return True


# How long one automatic service call may take. Without a limit, a device
# that never answers a blocking call stalls every later Sentinel run (#789).
_ACTION_CALL_TIMEOUT_S = 10.0
# How long a call the engine's stop cancelled is given to end. Shorter than
# the stop's own wait (CANCEL_WAIT_S), whose repeat cancel would cut it off.
_ACTION_CANCEL_GRACE_S = 1.0
# How long a target that does not yet show an action's change is given before
# the alert says so. Waited after the cooldown is saved, never before it.
_ACTION_CONFIRM_WAIT_S = 3.0
# Every automatic call still running, with its service and targets: held
# from the moment it is made, so its result is always collected, a second
# call on a device is refused while the first runs, and a stop ends them.
_CALLS: dict[asyncio.Future[Any], tuple[str, tuple[str, ...]]] = {}
# Those Sentinel stopped waiting for; how each ended is logged.
_GIVEN_UP: set[asyncio.Future[Any]] = set()
# What a call returns when the engine stopped before it reached the service.
_NOT_RUN = object()
_STOPPED_MID_CALL = (
    "Sentinel stopped while the call ran; the device may still have acted"
)


def _text_items(value: object) -> list[str]:
    """Return the text items of a stored list; anything else is no list."""
    if not isinstance(value, (list, tuple)):
        return []
    return [item for item in cast("list[object]", value) if isinstance(item, str)]


def _no_longer_due_code(reason: str) -> str:
    """
    Return which kind of ``_no_longer_due`` reason *reason* is (#789).

    ``someone_home``, ``trip_ended``, ``presence_unknown`` or ``left_on``:
    the answer to a tap says which, since only the first two mean the plugs
    can stay as they are.
    """
    if reason.endswith(" is home"):
        return "someone_home"
    if reason.startswith("the trip"):
        return "trip_ended"
    if reason.endswith("with Undo"):
        return "left_on"
    return "presence_unknown"


def _away_minutes(finding: AnomalyFinding) -> int | None:
    """
    Return how long everyone had been away for *finding*, in minutes, or None.

    Only a rule about an empty home says it (``away_min``): the action
    line then says why now (#789).
    """
    away = finding.evidence.get("away_min")
    if isinstance(away, bool) or not isinstance(away, int) or away < 0:
        return None
    return away


def outcome_may_have_acted(outcome: Mapping[str, Any]) -> bool:
    """
    Return True when an action of *outcome* ran, or may have.

    A call that got no answer in time, or that a stop cut off, may still
    have acted, so it counts against the hourly limit and the duplicate
    check like one that ran.
    """
    return outcome["status"] in {"success", "partial"} or any(
        result["status"] == "timeout" for result in outcome["actions"]
    )


def _running_calls() -> dict[asyncio.Future[Any], tuple[str, tuple[str, ...]]]:
    """
    Return the calls still running, forgetting those whose loop is gone.

    A call left behind by an event loop that has closed can never end, so it
    would hold its devices busy for good and cannot be cancelled.
    """
    for task in [t for t in _CALLS if t.get_loop().is_closed()]:
        del _CALLS[task]
        _GIVEN_UP.discard(task)
    return _CALLS


def cancel_outstanding_calls() -> None:
    """Cancel every automatic call still running: a stopped engine acts no more."""
    for task in list(_running_calls()):
        task.cancel()


def _call_ended(task: asyncio.Future[Any]) -> None:
    """Collect an ended call's result; log it when nobody waited for it."""
    name, targets = _CALLS.pop(task, ("?", ()))
    given_up = task in _GIVEN_UP
    _GIVEN_UP.discard(task)
    if task.cancelled():
        how = "was cancelled"
    elif (exc := task.exception()) is not None:
        how = f"failed: {exc!r}"
    else:
        how = "finished"
    if given_up:
        LOGGER.warning(
            "Automatic action %s on %s %s after Sentinel stopped waiting for it.",
            name,
            ", ".join(targets),
            how,
        )


def _not_callable_now(hass: Any, action: FindingAction) -> str | None:
    """
    Return why *action* must not be called at this moment, or None.

    Checked again here, per action: the gate looked once, and an earlier
    action of the same finding can take ten seconds. Home Assistant skips a
    missing or unavailable entity and returns normally, which would be
    recorded as done. A device whose earlier call has not ended is not
    called again, so calls never overlap or pile up on it.
    """
    states = getattr(hass, "states", None)
    busy = {
        entity_id
        for _name, targets in _running_calls().values()
        for entity_id in targets
    }
    for entity_id in action.entity_ids:
        if entity_id in busy:
            return f"an earlier call on {entity_id} has not ended"
        if states is None:
            continue
        state = states.get(entity_id)
        if state is None or getattr(state, "state", None) == STATE_UNAVAILABLE:
            return f"{entity_id} is missing or unavailable"
    return None


async def _call_action(
    hass: Any,
    action: FindingAction,
    refuses: Callable[[str], bool] | None,
    context: Context | None = None,
) -> tuple[str, str | None]:
    """
    Call *action*; return its status (ok, error, timeout, stopped) and error.

    The call runs as a task of its own and is waited for, not cancelled, at
    the limit: cancelling does not bound a service that holds on to the
    cancel, and it cuts a slow but working device off half-way. A call given
    up on runs on, and how it ended is logged.

    A stop of the engine cancels the call and is not passed on: the caller
    gets ``"timeout"`` (the device may have acted) and keeps the record of
    this action and of those before it, so a reloaded engine does not run
    them again (#988). The engine's stop cancels the run again if it goes on.
    """
    name = action.service
    domain, _, service = name.partition(".")
    targets = list(action.entity_ids)

    async def _run() -> Any:
        # Asked here too: a stop can land after the task is made and before
        # it first runs, and nothing may start acting after that (#988).
        if refuses is not None and refuses("auto-execute action"):
            return _NOT_RUN
        return await hass.services.async_call(
            domain,
            service,
            {"entity_id": targets},
            blocking=True,
            **({"context": context} if context is not None else {}),
        )

    task = asyncio.ensure_future(_run())
    # Owned before any wait that can be cancelled.
    _CALLS[task] = (name, tuple(targets))
    task.add_done_callback(_call_ended)
    stopped = False
    try:
        done, _ = await asyncio.wait({task}, timeout=_ACTION_CALL_TIMEOUT_S)
    except asyncio.CancelledError:
        stopped = True
        task.cancel()
        try:
            done, _ = await asyncio.wait({task}, timeout=_ACTION_CANCEL_GRACE_S)
        except asyncio.CancelledError:
            done = {task} if task.done() else set()
    if not done:
        _GIVEN_UP.add(task)
    return _call_result(task, stopped=stopped)


def _call_result(task: asyncio.Future[Any], *, stopped: bool) -> tuple[str, str | None]:
    """Return the status and error text of a call that ended or was given up on."""
    unknown = (
        _STOPPED_MID_CALL
        if stopped
        else (
            f"no answer within {_ACTION_CALL_TIMEOUT_S:g} s; "
            "the device may still have acted"
        )
    )
    if not task.done():
        return "timeout", unknown
    if task.cancelled():
        return ("timeout", unknown) if stopped else ("error", "the call was cancelled")
    if (exc := task.exception()) is not None:
        failure = str(exc) or type(exc).__name__
        # A service that turned the stop's cancel into an error may have
        # acted before it: as uncertain as one that never answered.
        return ("timeout", f"{unknown} ({failure})") if stopped else ("error", failure)
    return ("stopped", None) if task.result() is _NOT_RUN else ("ok", None)


async def _auto_execute_finding(
    hass: Any,
    finding: AnomalyFinding,
    execution_id: str | None,
    *,
    refuses: Callable[[str], bool] | None = None,
    context: Context | None = None,
) -> dict[str, Any]:
    """
    Run *finding*'s actions by calling HA services.

    Only the finding's ``actions`` are called, each on its own targets (#789);
    its suggested actions are advice. If any of them is not a targeted call,
    none runs, as at the gate. Each call is given ``_ACTION_CALL_TIMEOUT_S``:
    a device that never answers is recorded as ``"timeout"``, which says it
    may still have acted, and the run goes on. So is a call the engine's stop
    cut off; the actions after it are ``"stopped"``.

    *refuses*, when given, is asked before each call; an action it refuses is
    recorded as ``"stopped"`` and not run: the engine is stopping (#988), or
    Sentinel may no longer act because its level was lowered (#789).

    *context*, when given, is the calls' context: an Execute tap passes the
    user who tapped, so the logbook names them.

    Returns an ``action_outcome`` dict with:
    - ``status``: ``"success"`` | ``"partial"`` (some ran, the rest failed,
      timed out or were stopped) | ``"error"`` (none is known to have run) |
      ``"stopped"`` (none was tried) | ``"no_actions"``
    - ``actions``: list of per-action result dicts, each with a ``status`` of
      ``"ok"``, ``"error"``, ``"timeout"`` or ``"stopped"``
    - ``execution_id``: echoed from the caller
    """
    # The same actions the execution gate screened (executable_actions).
    service_actions = executable_actions(finding)

    if not service_actions:
        return {
            "status": "no_actions",
            "actions": [],
            "execution_id": execution_id,
        }

    def _result(
        action: FindingAction, status: str, error: str | None
    ) -> dict[str, Any]:
        return {
            "service": action.service,
            "entity_ids": list(action.entity_ids),
            "status": status,
            "error": error,
        }

    if not all(is_callable_action(action) for action in service_actions):
        # The gate refuses these; never an untargeted call from here, and
        # never part of a finding's actions without the rest.
        return {
            "status": "error",
            "actions": [
                _result(action, "error", "not a targeted service call: none was run")
                for action in service_actions
            ],
            "execution_id": execution_id,
        }

    results: list[dict[str, Any]] = []
    stopping = False
    for action in service_actions:
        # Before each call, not once: the engine can stop while an earlier
        # action's blocking call runs (#988).
        if stopping or (refuses is not None and refuses("auto-execute action")):
            results.append(_result(action, "stopped", None))
            continue
        if (reason := _not_callable_now(hass, action)) is not None:
            results.append(_result(action, "error", f"not called: {reason}"))
            LOGGER.warning(
                "Auto-execute service %s not called for finding %s: %s.",
                action.service,
                finding.anomaly_id,
                reason,
            )
            continue
        status, error = await _call_action(hass, action, refuses, context)
        results.append(_result(action, status, error))
        # After every call, whatever it returned: a stop that landed during
        # it, even one the service turned into a result, ends the rest (#988).
        stopping = cancel_requested()
        targets = ", ".join(action.entity_ids)
        if status == "ok":
            LOGGER.info(
                "Auto-executed service %s on %s for finding %s (execution_id=%s).",
                action.service,
                targets,
                finding.anomaly_id,
                execution_id,
            )
        elif status != "stopped":
            # A failed, unanswered or cut-off call may have acted: it is
            # recorded as attempted.
            LOGGER.warning(
                "Auto-execute service %s on %s failed for finding %s "
                "(execution_id=%s): %s.",
                action.service,
                targets,
                finding.anomaly_id,
                execution_id,
                error,
            )

    ok_count = sum(1 for r in results if r["status"] == "ok")
    tried_count = sum(1 for r in results if r["status"] in {"error", "timeout"})
    if ok_count == len(results):
        status = "success"
    elif ok_count:
        status = "partial"
    elif tried_count:
        status = "error"
    else:
        status = "stopped"  # none ran: a stop, or Sentinel may no longer act

    return {
        "status": status,
        "actions": results,
        "execution_id": execution_id,
    }


_GLOB_CHARS = ("*", "?", "[")


@dataclass(frozen=True)
class _ExclusionSet:
    """Compiled per-type exclusion entries: exact entity IDs plus globs."""

    exact: frozenset[str]
    patterns: tuple[re.Pattern[str], ...]

    def matches(self, entity_id: str) -> bool:
        """Return True when *entity_id* matches an exact entry or a glob."""
        return entity_id in self.exact or any(
            pattern.match(entity_id) for pattern in self.patterns
        )


def _compile_exclusion_entries(entries: frozenset[str]) -> _ExclusionSet | None:
    """
    Compile raw exclusion entries into an ``_ExclusionSet``.

    Entries are exact entity IDs or fnmatch-style glob patterns (e.g.
    ``camera.map_*``); matching is case-sensitive. Entries that fail
    ``valid_exclusion_entry`` are dropped with a warning: a match-everything
    entry (``"*"``, ``"*.*"``) would silently exclude every entity — a
    fail-open path for a security engine — so every entry must contain a dot
    and at least one literal character, and fit the length cap (the ``"*"``
    *type key* is the supported way to exclude an entity from all rules).
    Globs are precompiled here because matching runs in the per-event trigger
    path; Python's atomic-group ``fnmatch.translate`` output and short entity
    IDs keep per-match cost trivial.

    Returns None when no valid entry remains.
    """
    exact: set[str] = set()
    patterns: list[re.Pattern[str]] = []
    for entry in entries:
        if not valid_exclusion_entry(entry):
            LOGGER.warning(
                "Ignoring sentinel exclusion entry %r: entries may use only "
                "lowercase entity-ID characters plus the * and ? wildcards, "
                "must contain a dot (entity IDs are domain.object) and at "
                "least one literal character, and be at most %d characters. "
                'Use the "*" type key to exclude an entity from all rules.',
                entry[:64],
                EXCLUSION_ENTRY_MAX_LEN,
            )
            continue
        if any(char in entry for char in _GLOB_CHARS):
            patterns.append(re.compile(fnmatch.translate(entry)))
        else:
            exact.add(entry)
    if not exact and not patterns:
        return None
    return _ExclusionSet(exact=frozenset(exact), patterns=tuple(patterns))


def _parse_rule_entity_exclusions(value: object | None) -> dict[str, _ExclusionSet]:
    """
    Normalize the configured rule→entity exclusion map.

    Accepts the stored option shape (dict of anomaly type -> list of entity
    IDs or fnmatch-style glob patterns, with "*" as a wildcard type key) and
    drops anything malformed rather than raising — a bad exclusion entry must
    never disable the engine. Type keys are matched exactly (globs are only
    supported in the entry values); entries are compiled once here because
    matching runs on the per-event trigger path.
    """
    if not isinstance(value, dict):
        return {}
    exclusions: dict[str, _ExclusionSet] = {}
    for rule_type, entity_ids in cast("dict[object, object]", value).items():
        if not isinstance(rule_type, str) or not rule_type:
            continue
        if rule_type != "*" and any(char in rule_type for char in _GLOB_CHARS):
            LOGGER.warning(
                "Sentinel exclusion type key %r contains glob characters; "
                "type keys are matched exactly, so this key will never apply. "
                'Use the full anomaly type name or the "*" key.',
                rule_type[:64],
            )
        if not isinstance(entity_ids, (list, tuple, set, frozenset)):
            continue
        cleaned = frozenset(
            item.strip()
            for item in cast("list[object]", list(entity_ids))
            if isinstance(item, str) and item.strip()
        )
        compiled = _compile_exclusion_entries(cleaned) if cleaned else None
        if compiled is not None:
            exclusions[rule_type] = compiled
    return exclusions


def pending_prompt_ttl_from(options: Mapping[str, Any]) -> timedelta:
    """Return the configured pending-prompt TTL (minutes option)."""
    return timedelta(
        minutes=_coerce_int(
            options.get(CONF_SENTINEL_PENDING_PROMPT_TTL_MINUTES),
            default=RECOMMENDED_SENTINEL_PENDING_PROMPT_TTL_MINUTES,
        )
    )


def _coerce_int(value: object | None, default: int) -> int:
    """Coerce option values to int with a deterministic fallback."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _coerce_float(value: object | None, default: float) -> float:
    """Coerce option values to float with a deterministic fallback."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


_QUIET_HOUR_MAX = 23


def _coerce_quiet_hour(value: object | None) -> int | None:
    """Coerce a stored quiet-hours value to a local hour, or None (disabled)."""
    hour: int
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        hour = value
    elif isinstance(value, float):
        hour = int(value)
    elif isinstance(value, str):
        try:
            hour = int(value)
        except ValueError:
            return None
    else:
        return None
    if not 0 <= hour <= _QUIET_HOUR_MAX:
        return None
    return hour


def _coerce_quiet_severities(value: object | None) -> list[str]:
    """Coerce stored quiet-hours severities to known values, with a safe default."""
    if not isinstance(value, (list, tuple, set)):
        return list(RECOMMENDED_SENTINEL_QUIET_HOURS_SEVERITIES)
    return [s for s in value if isinstance(s, str) and s in SENTINEL_SEVERITIES]


def _build_suppress_kwargs(
    options: dict[str, Any],
    snapshot: FullStateSnapshot,
) -> dict[str, Any]:
    """Build keyword args for ``should_suppress()`` from options + snapshot."""
    timezone: str | None = snapshot.get("derived", {}).get("timezone")

    # Stored config is user-editable JSON; a malformed value must degrade to
    # "quiet hours off" rather than raise inside the Sentinel run loop.
    quiet_start = _coerce_quiet_hour(options.get(CONF_SENTINEL_QUIET_HOURS_START))
    quiet_end = _coerce_quiet_hour(options.get(CONF_SENTINEL_QUIET_HOURS_END))
    quiet_severities = _coerce_quiet_severities(
        options.get(
            CONF_SENTINEL_QUIET_HOURS_SEVERITIES,
            RECOMMENDED_SENTINEL_QUIET_HOURS_SEVERITIES,
        )
    )

    return {
        "pending_prompt_ttl": pending_prompt_ttl_from(options),
        "snapshot_timezone": timezone,
        "quiet_hours_start": quiet_start,
        "quiet_hours_end": quiet_end,
        "quiet_hours_severities": quiet_severities,
    }


def _delivered_reason(reason_code: str, *, sent: bool | None) -> str:
    """
    Return the audit reason code for a finding handed to the notifier.

    The notifier drops a repeat of the same anomaly within its own cooldown;
    such a finding never reached the user, so it must not be audited as
    ``not_suppressed`` (that label protects a record from eviction and counts
    it as a notification). ``None`` keeps the passed code for notifiers that
    report nothing.
    """
    return SUPPRESSION_REASON_NOTIFIER_DUPLICATE if sent is False else reason_code


def _block_reason(finding: AnomalyFinding, exec_result: Any) -> str | None:
    """
    Return why the gate held *finding*'s action back, for the audit record.

    None for a finding with no action to hold back: the gate checks the
    level and the on/off setting first, so its reason for such a finding
    would name a setting that has nothing to do with it.
    """
    return exec_result.block_reason if executable_actions(finding) else None


async def _append_finding_audit(  # noqa: PLR0913
    audit_store: AuditStore,
    snapshot: FullStateSnapshot,
    finding: AnomalyFinding | CompoundFinding,
    explanation: str | None,
    suppression_reason_code: str,
    *,
    triage_decision: str | None = None,
    triage_reason_code: str | None = None,
    triage_confidence: float | None = None,
    data_quality: str | None = None,
    action_policy_path: str | None = None,
    action_block_reason: str | None = None,
    execution_id: str | None = None,
    canary_would_execute: bool | None = None,
    action_outcome: dict | None = None,
    autonomy_level_at_decision: int | None = None,
    trigger_source: str | None = None,
    shown_anomaly_id: str | None = None,
    named_anomaly_ids: list[str] | None = None,
    constituent_reasons: dict[str, str] | None = None,
    defer_save: bool = False,
) -> None:
    """Append a finding to audit with suppression reason and execution metadata."""
    await audit_store.async_append_finding(
        snapshot,
        finding,
        explanation,
        suppression_reason_code=suppression_reason_code,
        triage_decision=triage_decision,
        triage_reason_code=triage_reason_code,
        triage_confidence=triage_confidence,
        data_quality={"quality": data_quality} if data_quality else None,
        action_policy_path=action_policy_path,
        action_block_reason=action_block_reason,
        execution_id=execution_id,
        canary_would_execute=canary_would_execute,
        action_outcome=action_outcome,
        autonomy_level_at_decision=(
            str(autonomy_level_at_decision)
            if autonomy_level_at_decision is not None
            else None
        ),
        trigger_source=trigger_source,
        shown_anomaly_id=shown_anomaly_id,
        named_anomaly_ids=named_anomaly_ids,
        constituent_reasons=constituent_reasons,
        defer_save=defer_save,
    )


# Events of an automation or script starting: the context they carry is the
# one their service calls run under (#789).
_AUTOMATED_EVENTS = ("automation_triggered", "script_started")
# How long such a context is kept, and how many at most: a plug reports its
# new state within seconds of the call.
_AUTOMATED_CONTEXT_TTL = timedelta(minutes=10)
_AUTOMATED_CONTEXT_MAX = 500
