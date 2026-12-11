"""
Raise a repair issue when Sentinel discovery keeps failing (#1173).

A discovery cycle that times out, gets no usable answer or never gets its turn
on the model is skipped, and the next one is tried an interval later. The log
says so once and then every tenth time, so an install whose discovery had
failed every hour for days looked like one that simply had nothing to propose.

One issue per cause: Home Assistant keeps an issue's dismissal while the id
stays, so an Ignore on "timed out" must not hide a later "no model". The issue
standing is replaced only once another cause has itself repeated as often:
causes that alternate (a busy model is deferred one hour and times out the
next) would otherwise delete and re-raise it, dismissal included, every cycle.

A reload keeps the issue, as it does for the unknown-person rules: every
Sentinel save reloads the entry, and clearing it would bring an ignored notice
back each time. The first good cycle, which a reload starts at once, clears it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.core import callback
from homeassistant.helpers import issue_registry as ir

from ..const import DOMAIN  # noqa: TID252

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

# The outcomes of a discovery cycle, as the health sensor shows them.
OUTCOME_OK = "ok"
OUTCOME_TIMEOUT = "timeout"
OUTCOME_LLM_ERROR = "llm_error"
OUTCOME_EMPTY_OUTPUT = "empty_output"
OUTCOME_INVALID_OUTPUT = "invalid_output"
OUTCOME_DEFERRED = "deferred"
OUTCOME_NO_MODEL = "no_model"
OUTCOME_SNAPSHOT_ERROR = "snapshot_error"
OUTCOME_ERROR = "error"

# Failed cycles in a row before the issue: about 6 hours at the default
# interval, long enough to sit out a restart or an evening of heavy chat.
DISCOVERY_FAILURES_BEFORE_ISSUE = 6

ISSUE_DISCOVERY_FAILING = "sentinel_discovery_failing"

# Each outcome's issue, which is also its translation key. Outcomes the user
# fixes the same way share one.
_CAUSES: dict[str, str] = {
    OUTCOME_TIMEOUT: f"{ISSUE_DISCOVERY_FAILING}_timeout",
    OUTCOME_LLM_ERROR: f"{ISSUE_DISCOVERY_FAILING}_llm_error",
    OUTCOME_EMPTY_OUTPUT: f"{ISSUE_DISCOVERY_FAILING}_invalid_output",
    OUTCOME_INVALID_OUTPUT: f"{ISSUE_DISCOVERY_FAILING}_invalid_output",
    OUTCOME_DEFERRED: f"{ISSUE_DISCOVERY_FAILING}_deferred",
    OUTCOME_NO_MODEL: f"{ISSUE_DISCOVERY_FAILING}_no_model",
    OUTCOME_SNAPSHOT_ERROR: f"{ISSUE_DISCOVERY_FAILING}_error",
    OUTCOME_ERROR: f"{ISSUE_DISCOVERY_FAILING}_error",
}


def discovery_failure_cause(outcome: str) -> str:
    """Return the issue (and translation) key a failed outcome belongs to."""
    return _CAUSES.get(outcome, _CAUSES[OUTCOME_ERROR])


def _issue_id(cause: str, entry_id: str) -> str:
    """Per-entry issue id so two config entries cannot clobber each other."""
    return f"{cause}_{entry_id}"


def _standing_causes(hass: HomeAssistant, entry_id: str) -> set[str]:
    """Return the causes whose issue is up now, ignored or not."""
    registry = ir.async_get(hass)
    standing: set[str] = set()
    for cause in set(_CAUSES.values()):
        issue = registry.async_get_issue(DOMAIN, _issue_id(cause, entry_id))
        # One kept from before a restart holds only its dismissal.
        if issue is not None and issue.active:
            standing.add(cause)
    return standing


@callback
def async_note_discovery_failure(  # noqa: PLR0913
    hass: HomeAssistant,
    entry_id: str,
    *,
    cause: str,
    model: str,
    failures: int,
    cause_failures: int,
) -> None:
    """
    Raise, refresh or replace the issue after a failed cycle.

    *failures* counts the failed cycles in a row, *cause_failures* the latest
    of them that had this same *cause*.
    """
    standing = _standing_causes(hass, entry_id)
    if cause not in standing:
        needed = cause_failures if standing else failures
        if needed < DISCOVERY_FAILURES_BEFORE_ISSUE:
            return
        for other in standing:
            ir.async_delete_issue(hass, DOMAIN, _issue_id(other, entry_id))
    # With the cause already up this only refreshes the model it names.
    ir.async_create_issue(
        hass,
        DOMAIN,
        _issue_id(cause, entry_id),
        is_fixable=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key=cause,
        translation_placeholders={"model": model},
    )


@callback
def async_clear_discovery_issue(hass: HomeAssistant, entry_id: str) -> None:
    """Drop the issue: discovery works again, is off, or the entry is gone."""
    for cause in set(_CAUSES.values()):
        ir.async_delete_issue(hass, DOMAIN, _issue_id(cause, entry_id))
