"""
Sentences of the network / HA-security rules that carry figures or lists (#956).

Each function renders one rule's summary from the evidence the rule stores
(its ``evidence`` merged with its ``display``). The rule calls it with
``hass=None`` to get the English sentence it stores; the notifier calls the
same function with ``hass`` to show it in the Home Assistant language. One
function for both means the English re-render is the stored sentence by
construction.

The listed items are data and stay as the rule recorded them (add-on and
automation names, entity ids, versions, ports); only the words around them
are translated. A function returns None when the evidence lacks what it
needs (a finding stored by an older version), and the notifier then falls
back to the stored sentence.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .notifier_messages import notif_msg, notif_plural_category

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from homeassistant.core import HomeAssistant

# Longest list of names spelled out in one summary before "and N more"
# (kept equal to network_common.MAX_LISTED_ITEMS).
MAX_LISTED_ITEMS = 10


def _counted(hass: HomeAssistant | None, key: str, count: int, **kwargs: Any) -> str:
    """Return the ``key`` sentence in the plural form *count* takes."""
    category = notif_plural_category(count)
    kwargs.setdefault("count", count)
    return notif_msg(hass, f"{key}_{category}", **kwargs)


def _join(items: Sequence[str]) -> str:
    return ", ".join(items)


def _capped(
    hass: HomeAssistant | None, names: Sequence[str], limit: int = MAX_LISTED_ITEMS
) -> str:
    """Join *names*, capping the list with an "and N more" tail."""
    shown = list(names[:limit])
    if len(names) > limit:
        shown.append(_counted(hass, "summary_and_more", len(names) - limit))
    return _join(shown)


def _str_list(value: object) -> list[str] | None:
    if not isinstance(value, list):
        return None
    return [str(item) for item in value]


def _int(value: object) -> int | None:
    """Return *value* when it is a real int (not a bool), else None."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def human_bytes(count: float) -> str:
    """Return ``count`` bytes as "3.2 GB" / "800 MB" / "12 kB"."""
    value = float(count)
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if value < 1000 or unit == "TB":  # noqa: PLR2004
            break
        value /= 1000
    if unit == "B":
        return f"{int(value)} B"
    return f"{value:.1f} {unit}" if value < 10 else f"{value:.0f} {unit}"  # noqa: PLR2004


def _str_map(value: object) -> dict[str, str] | None:
    if not isinstance(value, dict):
        return None
    return {str(k): str(v) for k, v in value.items()}


def addons_exposed(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``ha_addon_exposed_port``: add-ons listening on host ports."""
    addons = ev.get("addons")
    names = _str_map(ev.get("addon_names")) or {}
    if not isinstance(addons, dict) or not addons:
        return None
    listed = _join(
        [
            f"{names.get(slug, slug)} ({', '.join(str(p) for p in ports)})"
            for slug, ports in sorted(addons.items())
        ]
    )
    return _counted(hass, "summary_addons_exposed", len(addons), listed=listed)


def addons_unprotected(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``ha_addon_unprotected``: add-ons with protection mode off."""
    slugs = ev.get("addons")
    names = _str_map(ev.get("addon_names")) or {}
    if not isinstance(slugs, list) or not slugs:
        return None
    listed = _join([names.get(str(slug), str(slug)) for slug in slugs])
    return _counted(hass, "summary_addons_unprotected", len(slugs), listed=listed)


def tokens_stale(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``ha_long_lived_token_stale``: long-lived tokens past the age limit."""
    ages = ev.get("token_age_days")
    threshold = ev.get("threshold_days")
    if not isinstance(ages, dict) or not ages or not isinstance(threshold, int):
        return None
    listed = _join(
        [
            notif_msg(hass, "summary_item_days", name=label, days=int(days))
            for label, days in sorted(ages.items())
        ]
    )
    age = _counted(hass, "summary_age_days", threshold, days=threshold)
    return _counted(hass, "summary_tokens_stale", len(ages), age=age, listed=listed)


def webhooks_public(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``ha_webhook_automation_public``: automations taking outside webhooks."""
    public = ev.get("automations")
    critical = ev.get("critical")
    if not isinstance(public, list) or not public or not isinstance(critical, list):
        return None
    marked = set(critical)
    listed = _join(
        [
            notif_msg(hass, "summary_webhook_critical_item", name=entity_id)
            if entity_id in marked
            else str(entity_id)
            for entity_id in public
        ]
    )
    return _counted(hass, "summary_webhooks_public", len(public), listed=listed)


def _updates_listed(ev: Mapping[str, Any]) -> str | None:
    ids = ev.get("entity_ids")
    versions = ev.get("versions")
    names = _str_map(ev.get("names"))
    if (
        not isinstance(ids, list)
        or not ids
        or not isinstance(versions, dict)
        or names is None
    ):
        return None
    parts = []
    for entity_id in ids:
        name = names.get(entity_id) or str(entity_id)
        pair = versions.get(entity_id) or {}
        installed = pair.get("installed") if isinstance(pair, dict) else None
        latest = pair.get("latest") if isinstance(pair, dict) else None
        parts.append(
            f"{name} ({installed} -> {latest})" if installed and latest else name
        )
    return _join(parts)


def router_updates(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``network_router_update_pending``: router firmware updates."""
    listed = _updates_listed(ev)
    if listed is None:
        return None
    count = len(ev["entity_ids"])
    return _counted(hass, "summary_router_updates", count, listed=listed)


def radio_updates(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``radio_coordinator_update_pending``: coordinator firmware updates."""
    listed = _updates_listed(ev)
    if listed is None:
        return None
    count = len(ev["entity_ids"])
    return _counted(hass, "summary_radio_updates", count, listed=listed)


def discovered_devices(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``network_unconfigured_discovered_device``: discovered, not set up."""
    devices = ev.get("devices")
    if not isinstance(devices, list) or not devices:
        return None
    parts = []
    for device in devices:
        if not isinstance(device, dict):
            return None
        handler = str(device.get("handler") or "")
        parts.append(
            notif_msg(
                hass,
                "summary_discovered_item",
                name=str(device.get("title") or "") or handler,
                handler=handler,
                source=str(device.get("source") or ""),
            )
        )
    return _counted(
        hass, "summary_discovered_devices", len(devices), listed=_join(parts)
    )


def guest_clients(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``network_guest_client_present``: untrusted guest devices while away."""
    names = ev.get("names")
    if not isinstance(names, list) or not names:
        return None
    return _counted(
        hass,
        "summary_guest_clients",
        len(names),
        listed=_capped(hass, [str(name) for name in names]),
    )


# --- Change and posture sentences (#956, batch 3) ---------------------------

# Display key the item rules store for what raised the severity, so the
# sentence can say it in any language: "away", "night" or "".
CONTEXT_KEY = "context"

# Gateway names are LAN-advertised text; a push headline names at most this
# many (kept equal to network_upnp_enabled.MAX_NAMED_GATEWAYS).
MAX_NAMED_GATEWAYS = 2
# Targets named per group or relay (kept equal to
# ha_sensitive_entity_exposed_without_pin._MAX_HELD_SHOWN).
MAX_HELD_SHOWN = 3

# A Z-Wave security device is stored as [name, security class].
_NAME_CLASS_PAIR = 2

UPNP_EVIDENCE_SOURCES = ("ssdp", "integration", "discovery_flow", "eero")

# Assistants the Critical Action PIN can gate, and their display names.
PIN_GATED_ASSISTANTS = frozenset({"conversation"})
ASSISTANT_LABELS = {
    "conversation": "Assist",
    "cloud.alexa": "Alexa",
    "cloud.google_assistant": "Google Assistant",
}


def _sentence(hass: HomeAssistant | None, parts: Sequence[str]) -> str:
    """Join clause *parts* with the language's separator and end the sentence."""
    separator = notif_msg(hass, "summary_part_separator")
    return notif_msg(hass, "summary_sentence", text=separator.join(parts))


def new_admin_or_token(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``ha_new_admin_or_token``: new administrators and long-lived tokens."""
    admins = _str_list(ev.get("new_admin_users"))
    tokens = _str_list(ev.get("new_long_lived_tokens"))
    if admins is None or tokens is None or not (admins or tokens):
        return None
    parts = [
        _counted(hass, key, len(items), listed=_join(items))
        for key, items in (
            ("summary_new_admins", admins),
            ("summary_new_tokens", tokens),
        )
        if items
    ]
    text = _sentence(hass, parts)
    return text[0].upper() + text[1:]


def _context(ev: Mapping[str, Any], allowed: tuple[str, ...]) -> str | None:
    context = ev.get(CONTEXT_KEY)
    if context == "":
        return "plain"
    return context if context in allowed else None


def unknown_devices(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``network_unknown_device_joined``: router clients not seen before."""
    names = _str_list(ev.get("names"))
    context = _context(ev, ("away", "night"))
    if not names or context is None:
        return None
    return _counted(
        hass,
        f"summary_unknown_devices_{context}",
        len(names),
        listed=_capped(hass, names),
    )


def radio_new_devices(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``radio_new_device_joined``: newly paired Zigbee / Z-Wave / BLE devices."""
    names = _str_list(ev.get("names"))
    context = _context(ev, ("away",))
    if not names or context is None:
        return None
    return _counted(
        hass,
        f"summary_radio_new_devices_{context}",
        len(names),
        listed=_capped(hass, names),
    )


def zwave_insecure(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``zwave_insecure_security_class``: devices without S2."""
    security = ev.get("security_devices")
    s0 = _str_list(ev.get("s0_devices"))
    if not isinstance(security, list) or s0 is None or not (security or s0):
        return None
    labelled = []
    for item in security:
        if not isinstance(item, list) or len(item) != _NAME_CLASS_PAIR:
            return None
        name, security_class = item
        if security_class not in {"none", "s0"}:
            return None
        labelled.append(
            notif_msg(
                hass,
                "summary_zwave_class_item",
                name=str(name),
                label=notif_msg(hass, f"summary_zwave_class_{security_class}"),
            )
        )
    parts = []
    if labelled:
        parts.append(
            _counted(
                hass,
                "summary_zwave_security_devices",
                len(labelled),
                listed=_capped(hass, labelled),
            )
        )
    if s0:
        parts.append(
            _counted(
                hass, "summary_zwave_s0_devices", len(s0), listed=_capped(hass, s0)
            )
        )
    text = _sentence(hass, parts)
    return text[0].upper() + text[1:]


def upnp_enabled(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``network_upnp_enabled``: the router accepts UPnP port mappings."""
    names = _str_list(ev.get("gateways"))
    source = ev.get("evidence")
    if names is None or not isinstance(source, str):
        return None
    if source not in UPNP_EVIDENCE_SOURCES:
        source = "ssdp"
    subject = (
        notif_msg(
            hass,
            "summary_upnp_router_named",
            names=_capped(hass, names, MAX_NAMED_GATEWAYS),
        )
        if names
        else notif_msg(hass, "summary_upnp_router")
    )
    sentence = notif_msg(
        hass,
        "summary_upnp_enabled",
        subject=subject,
        how=notif_msg(hass, f"summary_upnp_how_{source}"),
    )
    count = _int(ev.get("port_mapping_count"))
    if count is None:
        return sentence
    return notif_msg(
        hass,
        "summary_upnp_enabled_with_mappings",
        sentence=sentence,
        mappings=_counted(hass, "summary_upnp_open_mappings", count),
    )


def upnp_mappings_added(
    ev: Mapping[str, Any], hass: HomeAssistant | None
) -> str | None:
    """``network_upnp_port_mapping_added``: new mappings since the last check."""
    added = _int(ev.get("added"))
    if added is None or added <= 0 or "count" not in ev:
        return None
    total = _int(ev.get("count"))
    if total is None:
        return _counted(hass, "summary_upnp_added", added)
    return _counted(
        hass,
        "summary_upnp_added_total",
        added,
        total=_counted(hass, "summary_upnp_mappings", total),
    )


def usage_anomaly(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``network_client_usage_anomaly``: a device moving far more than usual."""
    name = ev.get("name")
    direction = ev.get("direction")
    current = _int(ev.get("today_bytes"))
    usual = _int(ev.get("usual_bytes"))
    if (
        not isinstance(name, str)
        or direction not in {"upload", "download"}
        or current is None
        or usual is None
    ):
        return None
    if usual <= 0:
        return notif_msg(
            hass,
            f"summary_usage_{direction}_zero",
            name=name,
            current=human_bytes(current),
        )
    ratio = current / usual
    times = f"{ratio:.1f}" if ratio < 10 else f"{ratio:.0f}"  # noqa: PLR2004
    return notif_msg(
        hass,
        f"summary_usage_{direction}_ratio",
        name=name,
        current=human_bytes(current),
        usual=human_bytes(usual),
        times=times,
    )


def _exposure_part(
    hass: HomeAssistant | None,
    assistant: str,
    ids: Sequence[str],
    *,
    pin: bool,
    outside: list[str] | None,
) -> str:
    kwargs = {
        "ids": _join(ids),
        "assistant": ASSISTANT_LABELS.get(assistant, assistant),
    }
    if assistant not in PIN_GATED_ASSISTANTS:
        return notif_msg(hass, "summary_sensitive_part_plain", **kwargs)
    if not pin:
        return notif_msg(hass, "summary_sensitive_part_no_pin", **kwargs)
    if outside:
        return _counted(
            hass,
            "summary_sensitive_part_outside",
            len(outside),
            agents=_join(outside),
            **kwargs,
        )
    return notif_msg(hass, "summary_sensitive_part_unverified", **kwargs)


def sensitive_exposed(ev: Mapping[str, Any], hass: HomeAssistant | None) -> str | None:
    """``ha_sensitive_entity_exposed_without_pin``: entities reachable by voice."""
    exposures = ev.get("exposures")
    pin = ev.get("critical_action_pin_enabled")
    outside_raw = ev.get("assist_agents_outside_pin")
    if not isinstance(exposures, dict) or not exposures or not isinstance(pin, bool):
        return None
    outside = None if outside_raw is None else _str_list(outside_raw)
    if outside_raw is not None and outside is None:
        return None
    parts = []
    all_ids: set[str] = set()
    for assistant, ids_raw in exposures.items():
        ids = _str_list(ids_raw)
        if not ids:
            return None
        all_ids.update(ids)
        parts.append(
            _exposure_part(hass, str(assistant), ids, pin=pin, outside=outside)
        )
    holds = ""
    for key, template, placeholder in (
        ("groups", "summary_sensitive_group_holds", "group"),
        ("relays", "summary_sensitive_relay_moves", "relay"),
    ):
        targets = ev.get(key) or {}
        if not isinstance(targets, dict):
            return None
        for holder, members in targets.items():
            listed = _str_list(members)
            if listed is None:
                return None
            holds += notif_msg(
                hass,
                template,
                members=_capped(hass, listed, MAX_HELD_SHOWN),
                **{placeholder: str(holder)},
            )
    separator = notif_msg(hass, "summary_part_separator")
    return _counted(
        hass,
        "summary_sensitive_exposed",
        len(all_ids),
        parts=separator.join(parts),
        holds=holds,
    )


def render(
    rule_id: str, evidence: Mapping[str, Any], hass: HomeAssistant | None
) -> str | None:
    """
    Return *rule_id*'s sentence from stored *evidence*, or None.

    None when the rule has no renderer here, or when the stored evidence is
    missing or malformed (a finding persisted by an older version, or
    damaged): the caller then shows the stored sentence instead.
    """
    renderer = RENDERERS.get(rule_id)
    if renderer is None:
        return None
    try:
        return renderer(evidence, hass)
    except (TypeError, ValueError, AttributeError, KeyError, OverflowError):
        return None


RENDERERS: dict[
    str, Callable[[Mapping[str, Any], HomeAssistant | None], str | None]
] = {
    "ha_addon_exposed_port": addons_exposed,
    "ha_addon_unprotected": addons_unprotected,
    "ha_long_lived_token_stale": tokens_stale,
    "ha_webhook_automation_public": webhooks_public,
    "network_router_update_pending": router_updates,
    "radio_coordinator_update_pending": radio_updates,
    "network_unconfigured_discovered_device": discovered_devices,
    "network_guest_client_present": guest_clients,
    "ha_new_admin_or_token": new_admin_or_token,
    "network_unknown_device_joined": unknown_devices,
    "radio_new_device_joined": radio_new_devices,
    "zwave_insecure_security_class": zwave_insecure,
    "network_upnp_enabled": upnp_enabled,
    "network_upnp_port_mapping_added": upnp_mappings_added,
    "network_client_usage_anomaly": usage_anomaly,
    "ha_sensitive_entity_exposed_without_pin": sensitive_exposed,
}


def stored_summary(
    rule_id: str, evidence: Mapping[str, Any], display: Mapping[str, Any]
) -> str:
    """
    Return the English sentence a rule stores, from its evidence and display.

    Raises when the rule's own evidence cannot render: that is a bug in the
    rule, not stored data from an older version.
    """
    text = RENDERERS[rule_id]({**evidence, **display}, None)
    if text is None:
        msg = f"{rule_id}: evidence does not render a summary"
        raise ValueError(msg)
    return text
