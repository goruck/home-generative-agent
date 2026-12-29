"""Optional LLM explanation layer for anomaly findings."""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final

from langchain_core.messages import HumanMessage, SystemMessage

from custom_components.home_generative_agent.const import (
    LOW_BATTERY_SENSORS_TEMPLATE,
    SENTINEL_EXPLAIN_NUM_PREDICT,
)
from custom_components.home_generative_agent.core.utils import (
    SENTINEL_ADMISSION_TIMEOUT_S,
    SentinelLLMDeferredError,
    extract_final,
    reply_cut_at_output_limit,
    run_sentinel_model_call,
)
from custom_components.home_generative_agent.sentinel.models import (
    RULE_NAMED_TEMPLATES,
    SEMANTIC_KEY_SLUG_PREFIX,
    SWITCHED_ON_AGAIN_EVIDENCE_KEY,
    enrolled_people,
    is_appliance_away,
    subject_entity,
)
from custom_components.home_generative_agent.sentinel.redaction import (
    redact_network_identifiers,
)

from .prompts import LANGUAGE_INSTRUCTION_TEMPLATE, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

if TYPE_CHECKING:
    from custom_components.home_generative_agent.sentinel.models import AnomalyFinding

LOGGER = logging.getLogger(__name__)
MAX_EXPLANATION_CHARS = 220
_EXPLAIN_LLM_TIMEOUT_S: Final[float] = 30.0


class LLMExplainer:
    """Generate non-authoritative explanation text for findings."""

    def __init__(
        self,
        model: Any,
        *,
        deployment: str = "edge",
        health_stats: dict[str, Any] | None = None,
        response_language: str = "",
    ) -> None:
        """Initialize the explainer with an optional LLM model."""
        self._model = model
        self._deployment = deployment
        self._health_stats = health_stats
        self._response_language = response_language
        # True when the last call was deferred because chat held the model
        # (#866); the engine then skips the rest of the run's explanations.
        self.last_call_deferred = False

    @property
    def deployment(self) -> str:
        """The deployment the explanation model runs on (edge or cloud)."""
        return self._deployment

    async def async_explain(self, finding: AnomalyFinding) -> str | None:  # noqa: PLR0911
        """Return explanation text or None on failure."""
        self.last_call_deferred = False
        if self._model is None:
            return None

        # No MAC, IP, or hostname reaches the model, whichever rule built the
        # evidence (docs/network-security-plan.md, Privacy of the Audit).
        evidence = redact_network_identifiers(finding.evidence)
        # Bookkeeping for suppression, not something to explain (#789).
        evidence.pop(SWITCHED_ON_AGAIN_EVIDENCE_KEY, None)
        if self._response_language and finding.is_sensitive:
            # Deterministic privacy boundary for translated explanations:
            # notifier._redact_if_sensitive matches recognized_people names
            # with an exact (case-insensitive) string match, but inflected
            # languages decline names ("Petra" -> "Petru"), so a translated
            # explanation could carry a form that redaction never matches.
            # Redacting the evidence structure BEFORE rendering (rather than
            # the rendered prompt string) matters twice over: repr-escaping
            # would hide names containing quotes from a post-render match,
            # and a post-render match on a short name like "Max" would
            # corrupt the template's own instruction text ("Max 2 short
            # sentences."). A name the model never sees cannot be emitted in
            # any inflection; the prompt's nominative instruction remains
            # only as defense in depth.
            evidence = _redact_person_names(evidence)
        # Suggested actions and the type label are rendered from outside the
        # evidence, so the rendered prompt passes the gate as well; the
        # network tokens cannot collide with template text the way a short
        # person name can, which is why this one may run post-render.
        prompt = redact_network_identifiers(
            USER_PROMPT_TEMPLATE.format(
                anomaly_type=_display_type(finding),
                severity=finding.severity,
                evidence=_relativize_timestamps(evidence),
                suggested_actions=finding.suggested_actions,
            )
        )
        system_prompt = SYSTEM_PROMPT
        if self._response_language:
            system_prompt += LANGUAGE_INSTRUCTION_TEMPLATE.format(
                language=self._response_language
            )
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt),
        ]

        try:
            result = await run_sentinel_model_call(
                self._model,
                messages,
                deployment=self._deployment,
                category="explain",
                admission_timeout_s=SENTINEL_ADMISSION_TIMEOUT_S,
                call_timeout_s=_EXPLAIN_LLM_TIMEOUT_S,
                health_stats=self._health_stats,
                output_limit=SENTINEL_EXPLAIN_NUM_PREDICT,
            )
        except SentinelLLMDeferredError as err:
            LOGGER.debug("LLM explanation deferred: %s", err)
            self.last_call_deferred = True
            return None
        except TimeoutError:
            LOGGER.warning(
                "LLM explanation timed out after %.0fs; skipping.",
                _EXPLAIN_LLM_TIMEOUT_S,
            )
            return None
        except Exception as err:  # noqa: BLE001
            # Provider errors (e.g. ollama.ResponseError, httpx transport
            # failures) do not subclass the families above; explanations are
            # best-effort, so any failure degrades to None (issue #465).
            LOGGER.warning("LLM explanation failed: %s", err)
            return None

        content = getattr(result, "content", None)
        if not content:
            return None
        text = extract_final(content).replace("**", "").replace("`", "")
        # A reply that ran out of output stops mid-sentence, or inside
        # reasoning the model should not have written (#1065): treated like
        # an over-long one, never shown cut short.
        if (
            not text
            or len(text) > MAX_EXPLANATION_CHARS
            or reply_cut_at_output_limit(result)
        ):
            # _compact_fallback is English. When a response language is set it
            # is not a translation, and returning it would let vague English
            # outrank the notifier's precise deterministic copy. Report the
            # failure honestly instead and let the notifier choose.
            if self._response_language:
                return None
            return _compact_fallback(finding)
        return text


_KNOWN_TYPE_LABELS = {
    "open_entry_while_away": "Open entry while away",
    "open_entry_at_night_when_home": "Open entry at night",
    "open_entry_at_night_when_home_window": "Open entry at night",
    "open_entry_at_night_while_away": "Open entry at night",
    "open_entry_at_night": "Open entry at night",
    "open_entry_at_night_window": "Open entry at night",
    "open_entry_at_night_door": "Open entry at night",
    "open_entry_at_night_entry": "Open entry at night",
    "open_any_window_at_night_while_away": "Window open at night",
    "motion_detected_at_night_while_away": "Motion at night while away",
    "motion_detected_while_away": "Motion while away",
    "unlocked_lock_at_night": "Door lock left unlocked",
    "camera_entry_unsecured": "Activity near unsecured entry",
    "pet_detected_at_night_no_occupancy": "Pet on camera at night while away",
    "alarm_disarmed_during_external_threat": "Outdoor activity while alarm disarmed",
    "ha_sensitive_entity_exposed_without_pin": "Sensitive entity exposed without PIN",
    "ha_new_admin_or_token": "New administrator or access token",
    "ha_long_lived_token_stale": "Old long-lived access token",
    "ha_failed_logins": "Failed login attempts",
    "ha_cloud_remote_ui_enabled": "Cloud remote access enabled",
    "ha_addon_exposed_port": "Add-on port exposed on host",
    "ha_addon_unprotected": "Add-on protection mode off",
    "ha_webhook_automation_public": "Public webhook automation",
    "ha_trusted_networks_bypass_login": "Trusted network login bypass",
    "ha_http_proxy_misconfigured": "IP banning disabled",
    "security_device_unavailable": "Security device unavailable",
    "network_unconfigured_discovered_device": "Unconfigured device discovered",
    "network_router_update_pending": "Router update available",
    "network_upnp_enabled": "UPnP enabled on router",
    "network_public_ip_changed": "Public IP address changed",
    "network_upnp_port_mapping_added": "New UPnP port mapping",
    "radio_new_device_joined": "New radio device joined",
    "network_unknown_device_joined": "New device on the network",
    "network_guest_client_present": "Untrusted device on the guest Wi-Fi",
    "network_client_usage_anomaly": "A device moved far more data than usual",
    "network_client_present_when": "A device is on the network when it should not be",
    "network_client_absent_when": "A device is missing from the network",
    "network_posture_equals": "A router setting is at a value you watch for",
    "network_guest_network_idle": "Guest Wi-Fi left on unused",
    "network_wpa3_disabled": "WPA3 is off",
    "network_protection_disabled": "Router threat blocking is off",
    "network_ddns_enabled": "Dynamic DNS is on",
    "zwave_insecure_security_class": "Z-Wave device without S2 security",
    "zigbee_permit_join_open": "Zigbee pairing is open",
    "zwave_inclusion_active": "Z-Wave inclusion is active",
    "radio_coordinator_update_pending": "Radio coordinator update available",
    "appliance_power_duration": "Appliance power duration",
    "plug_on_while_away": "Plug left on while away",
    LOW_BATTERY_SENSORS_TEMPLATE: "Low battery",
    "entity_state_duration": "Unchanged too long",
    "motion_detected_at_night_while_alarm_disarmed": "Motion at night, alarm disarmed",
    "alarm_state_mismatch": "Alarm state mismatch",
    "alarm_disarmed_open_entry": "Entry open, alarm disarmed",
    "baseline_deviation": "Unusual value",
    "time_of_day_anomaly": "Unusual for this time of day",
    "entity_staleness": "Data not updating",
    "lambda": "Custom rule alert",
    "motion_while_alarm_disarmed_and_home_present": (
        "Motion, alarm disarmed, someone home"
    ),
    "motion_without_camera_activity": "Motion without camera activity",
    "multiple_entries_open_count": "Several entries open",
    "open_entry_when_home": "Open entry while home",
    "sensor_threshold_condition": "Sensor above threshold",
    "unavailable_sensors": "Sensors unavailable",
    "unavailable_sensors_while_home": "Sensor unavailable while home",
    "unknown_person_camera_no_home": "Unknown person on camera while away",
    "unknown_person_camera_when_home": "Unknown person on camera while home",
    "unknown_person_camera_night_home": (
        "Unknown person on camera at night while home"
    ),
    "camera_missing_snapshot_night_home": (
        "Camera without a snapshot at night while home"
    ),
    "phone_battery_low_at_night_home": "Phone battery low at night while home",
    "vehicle_detected_near_camera_home": "Vehicle on camera while home",
    "unlocked_lock_when_home": "Door lock unlocked while home",
    "unlocked_lock_while_away": "Door lock unlocked while away",
}


_UNLABELED_RULE = "Sentinel alert"


def _display_type(finding: AnomalyFinding) -> str:
    """
    Friendly label for a finding.

    Dynamic rules carry slugified candidate IDs as ``finding.type``; when the
    type has no curated label but the rule's template does, prefer the
    template label so explanations never show raw candidate slugs
    (issue #516 review).
    """
    template_id = str(finding.evidence.get("template_id") or "")
    if (
        template_id == "sensor_threshold_condition"
        and finding.evidence.get("below") is True
    ):
        # A low-side rule (#958): "above threshold" would say the opposite.
        # Before the type lookup, which a rule named after the template hits.
        return "Sensor below threshold"
    if is_appliance_away(finding):
        return "Appliance running while away"
    if finding.type in _KNOWN_TYPE_LABELS:
        return _KNOWN_TYPE_LABELS[finding.type]
    if template_id in _KNOWN_TYPE_LABELS:
        # A custom rule's own name is its only description (see notifier).
        if template_id in RULE_NAMED_TEMPLATES and not finding.type.startswith(
            SEMANTIC_KEY_SLUG_PREFIX
        ):
            name = _friendly_type(finding.type)
            if name != _UNLABELED_RULE:
                return name
        return _KNOWN_TYPE_LABELS[template_id]
    return _friendly_type(finding.type)


def _friendly_type(anomaly_type: str) -> str:
    if anomaly_type in _KNOWN_TYPE_LABELS:
        return _KNOWN_TYPE_LABELS[anomaly_type]
    display = anomaly_type.removeprefix("candidate_")
    # Strip "rule_<digits>_" prefix (e.g. "rule_02_high_energy_consumption_away")
    parts = display.split("_")
    if len(parts) >= 3 and parts[0] == "rule" and parts[1].isdigit():  # noqa: PLR2004
        display = "_".join(parts[2:])
    display = display.replace("_", " ").strip().capitalize()
    # An approved rule id like "candidate_1" leaves no words at all.
    if not any(char.isalpha() for char in display):
        return _UNLABELED_RULE
    return display


def _friendly_entity(entity_id: str) -> str:
    if "." in entity_id:
        _, _, name = entity_id.partition(".")
    else:
        name = entity_id
    return name.replace("_", " ").strip().title()


def _compact_fallback(finding: AnomalyFinding) -> str:
    """
    Return the fixed text used when the model's answer is empty or too long.

    Names the device the finding is about (`subject_entity`), as the
    notifier's own fallback does: a motion-while-disarmed finding lists the
    alarm panel first, and this text once named it instead of the motion
    sensor, on the push and in the panel alike (#731).
    """
    summary = _display_type(finding)
    entity = "an entry"
    subject = subject_entity(finding) or (
        finding.triggering_entities[0] if finding.triggering_entities else None
    )
    if subject:
        entity = _friendly_entity(subject)
    message = f"{summary}: {entity}. {_severity_action_hint(finding.severity)}"
    return message[:MAX_EXPLANATION_CHARS].rstrip()


def _severity_action_hint(severity: str) -> str:
    if severity == "high":
        return "Urgent: check and secure it now."
    if severity == "medium":
        return "Check soon and secure it if unexpected."
    return "Review when convenient."


_SECONDS_PER_MINUTE = 60
_MINUTES_PER_HOUR = 60


def _iso_to_relative(value: str) -> str:
    """Convert an ISO-8601 timestamp to a relative duration string."""
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = datetime.now(tz=UTC) - dt
        total_seconds = int(delta.total_seconds())
        if total_seconds < _SECONDS_PER_MINUTE:
            return "just now"
        minutes = total_seconds // _SECONDS_PER_MINUTE
        if minutes < _MINUTES_PER_HOUR:
            return f"about {minutes} minute{'s' if minutes != 1 else ''} ago"
        hours = minutes // _MINUTES_PER_HOUR
    except (ValueError, TypeError):
        return value
    else:
        return f"about {hours} hour{'s' if hours != 1 else ''} ago"


_REDACTED_NAME = "a recognised person"


def _redact_person_names(evidence: dict[str, Any]) -> dict[str, Any]:
    """
    Return a deep copy of evidence with recognized person names replaced.

    Walks every string in the structure -- values, dict keys, and members of
    lists, tuples, sets, and frozensets -- so a name is caught no matter
    where the evidence carried it (e.g. embedded in a camera caption).
    Redacting before rendering matters: Python's repr escapes quotes, so a
    name like ``D'Angelo`` could fail to match its rendered form after the
    prompt is built. Uses the same generic phrase and case-insensitive
    matching as notifier._redact_if_sensitive. Names are matched
    longest-first so an overlapping pair like "Alex"/"Alexander" cannot
    leave a partial name behind. Builds new containers throughout -- the
    original evidence dict is never mutated (its key order feeds anomaly-id
    derivation elsewhere).
    """
    # Only enrolled names are private. Reserved pipeline labels ("Unknown
    # Person", "Indeterminate") must survive redaction — substituting
    # "Unknown Person" would rewrite the evidence a stranger finding is
    # built on into "a recognised person", inverting its meaning.
    names = enrolled_people(
        person
        for person in evidence.get("recognized_people", []) or []
        if isinstance(person, str) and person
    )
    if not names:
        return evidence
    pattern = re.compile(
        "|".join(re.escape(name) for name in sorted(set(names), key=len, reverse=True)),
        flags=re.IGNORECASE,
    )

    def _walk(value: Any) -> Any:
        if isinstance(value, str):
            return pattern.sub(_REDACTED_NAME, value)
        if isinstance(value, dict):
            return {_walk(key): _walk(item) for key, item in value.items()}
        if isinstance(value, list | tuple | set | frozenset):
            return type(value)(_walk(item) for item in value)
        return value

    return _walk(evidence)


# Regex matching full ISO-8601 timestamps (e.g. 2025-01-15T20:09:00+00:00)
_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[^\s,}]*")


def _relativize_timestamps(evidence: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of evidence with ISO timestamps as relative durations."""
    out: dict[str, Any] = {}
    for key, value in evidence.items():
        if isinstance(value, str) and _ISO_RE.fullmatch(value):
            out[key] = _iso_to_relative(value)
        else:
            out[key] = value
    return out
