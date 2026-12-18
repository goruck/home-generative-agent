"""
Sentences of the list-bearing network / HA-security rules (#956).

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


def _capped(hass: HomeAssistant | None, names: Sequence[str]) -> str:
    """Join *names*, capping the list with an "and N more" tail."""
    shown = list(names[:MAX_LISTED_ITEMS])
    if len(names) > MAX_LISTED_ITEMS:
        shown.append(_counted(hass, "summary_and_more", len(names) - MAX_LISTED_ITEMS))
    return _join(shown)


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
    except (TypeError, ValueError, AttributeError, KeyError):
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
