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
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.core import callback
from homeassistant.helpers import issue_registry as ir

from ..const import DOMAIN  # noqa: TID252

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

ISSUE_MODEL_PROVIDER_NOT_CONFIGURED = "model_provider_not_configured"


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
