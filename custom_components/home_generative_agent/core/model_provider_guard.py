"""
Repairs issue for an entry that has no Model Provider left (#1118).

Deleting the last Model Provider leaves every feature with nothing to run
on: the conversation agent answers with a placeholder, cameras are not
analysed and Sentinel's model steps do nothing. Setup used to hide that by
inventing an Ollama provider at the default URL. It now runs nothing and says
so here.

A new entry has no provider either, until the user adds one (README steps
5-6), and gets the issue too: an entry that ran on that default server has
nothing saved that tells it from a new one, and adding a provider is the
next step for both.

A second issue names the features that run nothing because their local
provider was deleted and only a cloud one could take over (#1216).
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

from homeassistant.core import callback
from homeassistant.helpers import issue_registry as ir

from ..const import DOMAIN  # noqa: TID252

if TYPE_CHECKING:
    from collections.abc import Mapping

    from homeassistant.core import HomeAssistant

ISSUE_MODEL_PROVIDER_NOT_CONFIGURED = "model_provider_not_configured"
ISSUE_FEATURE_HELD_LOCAL = "feature_held_local"

# Home Assistant 2026.9+ ties an issue to its entry, and hides it while the
# entry is disabled, also when it was disabled from a failed setup, which
# never runs the unload that clears it. 2026.8 (the minimum) lacks it.
_ISSUE_TAKES_ENTRY = (
    "config_entry_id" in inspect.signature(ir.async_create_issue).parameters
)


def _issue_id(entry_id: str) -> str:
    """Per-entry issue id so two config entries cannot clobber each other."""
    return f"{ISSUE_MODEL_PROVIDER_NOT_CONFIGURED}_{entry_id}"


@callback
def async_sync_model_provider_issue(
    hass: HomeAssistant, entry_id: str, *, provider_missing: bool
) -> None:
    """Raise or clear the issue; safe to call on every setup and reload."""
    issue_id = _issue_id(entry_id)
    if not provider_missing:
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=False,
        severity=ir.IssueSeverity.ERROR,
        translation_key=ISSUE_MODEL_PROVIDER_NOT_CONFIGURED,
    )


@callback
def async_clear_model_provider_issue(hass: HomeAssistant, entry_id: str) -> None:
    """Drop the issue on unload and on entry removal, as the database one is."""
    ir.async_delete_issue(hass, DOMAIN, _issue_id(entry_id))


def _held_local_prefix(entry_id: str) -> str:
    """Prefix of every held-local issue id of one entry."""
    return f"{ISSUE_FEATURE_HELD_LOCAL}_{entry_id}_"


@callback
def _delete_held_local_issues(
    hass: HomeAssistant, entry_id: str, *, keep: str | None = None
) -> None:
    prefix = _held_local_prefix(entry_id)
    for domain, issue_id in list(ir.async_get(hass).issues):
        if domain == DOMAIN and issue_id.startswith(prefix) and issue_id != keep:
            ir.async_delete_issue(hass, DOMAIN, issue_id)


@callback
def async_sync_feature_held_local_issue(
    hass: HomeAssistant, entry_id: str, *, features: Mapping[str, str]
) -> None:
    """
    Raise the issue for *features* ({feature type: name}), or clear it.

    The id names the set of stopped features: Home Assistant keeps an Ignore
    when an issue is raised again under its id, so one id for the entry would
    let an Ignore of one stopped feature hide the next one to stop. Raising
    the same set again on a reload keeps the Ignore.
    """
    if not features:
        _delete_held_local_issues(hass, entry_id)
        return
    issue_id = _held_local_prefix(entry_id) + "-".join(sorted(features))
    # The entry must exist for the link, or Home Assistant raises.
    link: dict[str, Any] = (
        {"config_entry_id": entry_id}
        if _ISSUE_TAKES_ENTRY and hass.config_entries.async_get_entry(entry_id)
        else {}
    )
    _delete_held_local_issues(hass, entry_id, keep=issue_id)
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=False,
        severity=ir.IssueSeverity.ERROR,
        translation_key=ISSUE_FEATURE_HELD_LOCAL,
        translation_placeholders={"features": ", ".join(features.values())},
        **link,
    )


@callback
def async_clear_feature_held_local_issue(hass: HomeAssistant, entry_id: str) -> None:
    """Drop the issue when the entry is disabled or removed."""
    _delete_held_local_issues(hass, entry_id)
