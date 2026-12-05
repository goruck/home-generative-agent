"""
Shared helpers for the network / Home Assistant security rules.

These rules read ``snapshot["network"]`` (see ``snapshot/network.py``) and
declare the capability paths they need in ``requires``; the engine skips a
rule whose capabilities are missing and reports it as inactive. Every finding
carries an English ``summary`` in its evidence that states the exact facts,
because the generic notification fallback ("<type>: Unknown entity") has no
entity to name for most of these findings.
"""

from __future__ import annotations

import unicodedata
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.const import (
    SENTINEL_POSTURE_RULE_COOLDOWN_MINUTES,
)
from custom_components.home_generative_agent.sentinel.models import (
    AnomalyFinding,
    Severity,
    build_anomaly_id,
    hashable_evidence,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from datetime import datetime, timedelta

    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
        NetworkSnapshot,
    )

# Rules that alert once on a change (a new admin or token, a new device or
# client, a public IP or port-mapping change) and stay owed until the alert
# reaches the user. The engine holds them at autonomy level 0 without a
# cooldown, and the notifier never holds them for its burst batch, where a
# level 0 set before the flush would drop an alert already counted as sent
# (#783).
CHANGE_ALERT_RULE_TYPES: frozenset[str] = frozenset(
    {
        "ha_new_admin_or_token",
        "radio_new_device_joined",
        "network_unknown_device_joined",
        "network_public_ip_changed",
        "network_upnp_port_mapping_added",
    }
)

# Type keys of every rule in this family; the notifier renders their
# ``summary`` evidence verbatim instead of the generic fallback copy.
NETWORK_RULE_TYPES: frozenset[str] = frozenset(
    {
        "ha_sensitive_entity_exposed_without_pin",
        "ha_new_admin_or_token",
        "ha_long_lived_token_stale",
        "ha_failed_logins",
        "ha_cloud_remote_ui_enabled",
        "ha_addon_exposed_port",
        "ha_addon_unprotected",
        "ha_webhook_automation_public",
        "ha_trusted_networks_bypass_login",
        "ha_http_proxy_misconfigured",
        "security_device_unavailable",
        "network_unconfigured_discovered_device",
        "network_router_update_pending",
        "network_upnp_enabled",
        "network_public_ip_changed",
        "network_upnp_port_mapping_added",
        "radio_new_device_joined",
        "network_unknown_device_joined",
        "network_guest_client_present",
        "network_client_usage_anomaly",
        "network_guest_network_idle",
        "network_wpa3_disabled",
        "network_protection_disabled",
        "network_ddns_enabled",
        "zwave_insecure_security_class",
        "zigbee_permit_join_open",
        "zwave_inclusion_active",
        "radio_coordinator_update_pending",
    }
)

POSTURE_COOLDOWN_MINUTES = SENTINEL_POSTURE_RULE_COOLDOWN_MINUTES


def network_section(snapshot: FullStateSnapshot) -> NetworkSnapshot | None:
    """Return the network section, or None for a pre-v2 snapshot."""
    return snapshot.get("network")


def ha_security(snapshot: FullStateSnapshot) -> dict[str, Any]:
    """Return the ``ha_security`` mapping (empty when absent)."""
    section = network_section(snapshot)
    return dict(section.get("ha_security", {})) if section else {}


def posture(snapshot: FullStateSnapshot) -> dict[str, Any]:
    """Return the ``posture`` mapping (empty when absent)."""
    section = network_section(snapshot)
    return dict(section.get("posture", {})) if section else {}


def clients(snapshot: FullStateSnapshot) -> list[dict[str, Any]]:
    """Return the router client list (empty when absent)."""
    section = network_section(snapshot)
    return [dict(c) for c in (section.get("clients") or [])] if section else []


def new_clients(snapshot: FullStateSnapshot) -> set[str]:
    """Return the client keys the device inventory did not know before this run."""
    section = network_section(snapshot)
    return set(section.get("new_clients") or []) if section else set()


def radio(snapshot: FullStateSnapshot) -> dict[str, Any]:
    """Return the ``radio`` mapping (empty when absent)."""
    section = network_section(snapshot)
    return dict(section.get("radio") or {}) if section else {}


def radio_posture(snapshot: FullStateSnapshot) -> dict[str, Any]:
    """Return the radio ``posture`` mapping (empty when absent)."""
    return dict(radio(snapshot).get("posture") or {})


def is_night(snapshot: FullStateSnapshot) -> bool:
    """Return the derived night flag."""
    return bool(snapshot["derived"].get("is_night", False))


PROTOCOL_LABELS: dict[str, str] = {
    "zigbee": "Zigbee",
    "zwave": "Z-Wave",
    "bluetooth": "Bluetooth",
    "matter": "Matter",
}

# Longest list of names spelled out in one summary before "and N more".
MAX_LISTED_ITEMS = 10

# Display evidence an item rule (new devices, new clients) adds so that an
# owed alert told later names, cools down and excludes each item on its own
# (#802, see sentinel/owed.py): how each item is described, the entity each is
# tracked by, and the circumstance that raised the severity, if any.
ITEM_LABELS_KEY = "item_labels"
ITEM_ENTITIES_KEY = "item_entities"
SEEN_WHEN_KEY = "seen_when"


def listed(names: Sequence[str], limit: int = MAX_LISTED_ITEMS) -> str:
    """Join *names*, capping the list with an "and N more" tail."""
    shown = list(names[:limit])
    if len(names) > limit:
        shown.append(f"and {len(names) - limit} more")
    return ", ".join(shown)


def anyone_home(snapshot: FullStateSnapshot) -> bool:
    """Return the derived occupancy flag."""
    return bool(snapshot["derived"].get("anyone_home", False))


_INDETERMINATE_STATES = frozenset({"unknown", "unavailable"})


def nobody_home_for_sure(snapshot: FullStateSnapshot) -> bool:
    """
    Return True only when tracked people exist and every one of them is away.

    For a rule whose whole trigger is "nobody is home". The derived
    ``anyone_home`` cannot carry that: it is False on an install with no
    ``person`` entities, and it counts a person whose state is ``unknown`` or
    ``unavailable`` as away, so a presence outage with everyone at home reads
    as an empty house. Here a person with device trackers and no readable
    state makes the answer "not sure"; a person with no trackers at all (the
    default onboarding user) can never be located and is ignored; and at
    least one person must be positively away.
    """
    # Includes a person in a zone inside the home zone (#1140).
    people_home = set(snapshot["derived"].get("people_home") or ())
    away = 0
    for entity in snapshot["entities"]:
        if entity["domain"] != "person":
            continue
        state = entity["state"]
        if state == "home" or entity["entity_id"] in people_home:
            return False
        if state in _INDETERMINATE_STATES:
            if (entity.get("attributes") or {}).get("device_trackers"):
                return False
            continue
        away += 1
    return away > 0


def client_excluded(
    client: Mapping[str, Any],
    rule_id: str,
    is_entity_excluded: Callable[[str, str], bool] | None,
) -> bool:
    """Return True when the client's tracker entity is excluded for *rule_id*."""
    entity_id = client.get("tracker_entity_id")
    if not entity_id or is_entity_excluded is None:
        return False
    return is_entity_excluded(str(entity_id), rule_id)


def client_known_for(client: Mapping[str, Any], now: datetime, age: timedelta) -> bool:
    """
    Return True when the client's inventory row is at least *age* old.

    A client without a readable ``first_seen`` is not recorded yet: the
    commit after this run records it, and its age runs from there.
    """
    first_seen = dt_util.parse_datetime(str(client.get("first_seen") or ""))
    if first_seen is None:
        return False
    return dt_util.as_utc(now) - dt_util.as_utc(first_seen) >= age


# The push offers Trust device only when the finding names one device: one
# tap trusts every id the finding carries and a push shows 220 characters.
TRUST_ONE_ACTION = "Tap Trust device if you recognize it"
TRUST_SEVERAL_ACTION = (
    "Trust the ones you recognize with the Sentinel trust device service"
)


def trust_action(count: int, single: str = TRUST_ONE_ACTION) -> str:
    """Return the suggested trust action for a finding naming *count* devices."""
    return single if count == 1 else TRUST_SEVERAL_ACTION


def noun(count: int, singular: str, plural_form: str | None = None) -> str:
    """Return the singular or plural noun for *count* without the number."""
    return singular if count == 1 else (plural_form or f"{singular}s")


def plural(count: int, singular: str, plural_form: str | None = None) -> str:
    """Return ``"1 token"`` / ``"3 tokens"`` style phrases."""
    return f"{count} {noun(count, singular, plural_form)}"


def printable(text: str) -> str:
    """Drop control and format characters (bidi overrides, zero-width joiners)."""
    return "".join(ch for ch in text if unicodedata.category(ch)[0] != "C")


def make_finding(  # noqa: PLR0913
    rule_id: str,
    *,
    severity: Severity,
    evidence: dict[str, Any],
    summary: str,
    suggested_actions: Sequence[str],
    triggering_entities: Sequence[str] = (),
    confidence: float = 0.9,
    display: Mapping[str, Any] | None = None,
) -> AnomalyFinding:
    """
    Build a sensitive finding for a network / HA-security rule.

    ``evidence`` is the finding's identity: only keys that name *what* is
    wrong belong there. ``display`` carries figures that change from cycle to
    cycle (days idle, minutes offline, versions) and ``summary`` the rendered
    sentence; both are attached for the notifier and the audit trail but
    excluded from the anomaly-id hash, so pending-prompt and snooze identity
    survive a changing count. ``suggested_actions`` must not contain a dot:
    advice that reads as ``domain.service`` looks like a call, though no
    suggested action is ever called (#789).
    """
    entities = list(triggering_entities)
    actions = list(suggested_actions)
    if any("." in action for action in actions):
        msg = f"{rule_id}: suggested actions must not contain '.'"
        raise ValueError(msg)
    full_evidence = {**evidence, **(display or {}), "summary": printable(summary)}
    return AnomalyFinding(
        anomaly_id=build_anomaly_id(rule_id, entities, hashable_evidence(evidence)),
        type=rule_id,
        severity=severity,
        confidence=confidence,
        triggering_entities=entities,
        evidence=full_evidence,
        suggested_actions=actions,
        is_sensitive=True,
    )
