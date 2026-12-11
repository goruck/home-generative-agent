"""
Raise a repair issue when Sentinel discovery keeps failing (#1173).

A discovery cycle that times out, gets no usable answer or never gets its turn
on the model is skipped, and the next one is tried an interval later. The log
says so once and then every tenth time, so an install whose discovery had
failed every hour for days looked like one that simply had nothing to propose.

One issue per cause: Home Assistant keeps an issue's dismissal while the id
stays, so an Ignore on "timed out" must not hide a later "no model". The first
issue of a run of failures names the cause it had most often. It is replaced
only once another cause has repeated as often in a row: causes that alternate
(a busy model is deferred one hour and times out the next) would otherwise
delete and re-raise it, dismissal included, every cycle.

The count is kept per entry in ``hass.data``, since each reload builds a new
engine: a provider that keeps failing setup's check reloads the entry about
once an hour, and a count in the engine would never get past one or two. A
Home Assistant restart starts it over.

A reload keeps the issue, as it does for the unknown-person rules: every
Sentinel save reloads the entry, and clearing it would bring an ignored notice
back each time. The first good cycle, which a reload starts at once, clears it.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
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

# Failed cycles in a row before the issue, about 6 hours at the default
# interval, and the least time they must span: with a short interval, or
# someone retrying by hand, six fit into a brief outage.
DISCOVERY_FAILURES_BEFORE_ISSUE = 6
DISCOVERY_FAILING_BEFORE_ISSUE_S = 3 * 3600.0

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


_HEALTH_KEY = "discovery_health"


@dataclass
class DiscoveryHealth:
    """How one entry's discovery cycles have been ending, across its reloads."""

    last_outcome: str | None = None
    last_success: str | None = None
    # The current run of failed cycles: its length, when it began, its causes,
    # and how many of the latest ones shared one cause.
    failures: int = 0
    failing_since: float = 0.0
    causes: Counter[str] = field(default_factory=Counter)
    latest_cause: str | None = None
    latest_cause_failures: int = 0

    def note_success(self, at: str) -> None:
        """Record a finished cycle, which ends any run of failures."""
        self.last_outcome = OUTCOME_OK
        self.last_success = at
        self.failures = 0
        self.causes.clear()
        self.latest_cause = None
        self.latest_cause_failures = 0

    def note_failure(self, outcome: str) -> None:
        """Record a failed cycle."""
        cause = _CAUSES.get(outcome, _CAUSES[OUTCOME_ERROR])
        self.last_outcome = outcome
        if self.failures == 0:
            self.failing_since = _now()
        self.failures += 1
        self.causes[cause] += 1
        if cause != self.latest_cause:
            self.latest_cause = cause
            self.latest_cause_failures = 0
        self.latest_cause_failures += 1


def _now() -> float:
    return time.monotonic()


def discovery_health(hass: HomeAssistant, entry_id: str) -> DiscoveryHealth:
    """Return the entry's record, the same one after a reload."""
    records: dict[str, DiscoveryHealth] = hass.data.setdefault(DOMAIN, {}).setdefault(
        _HEALTH_KEY, {}
    )
    return records.setdefault(entry_id, DiscoveryHealth())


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


def _cause_to_show(health: DiscoveryHealth, standing: set[str]) -> str | None:
    """Return the cause to raise or refresh the issue for, None to leave it be."""
    latest = health.latest_cause
    if latest is None:
        return None
    if latest in standing:
        # Refreshes the model it names, which a reload may have changed.
        return latest
    if standing:
        enough = health.latest_cause_failures >= DISCOVERY_FAILURES_BEFORE_ISSUE
        return latest if enough else None
    if (
        health.failures < DISCOVERY_FAILURES_BEFORE_ISSUE
        or _now() - health.failing_since < DISCOVERY_FAILING_BEFORE_ISSUE_S
    ):
        return None
    return max(health.causes, key=lambda cause: (health.causes[cause], cause == latest))


@callback
def async_sync_discovery_issue(
    hass: HomeAssistant, entry_id: str, health: DiscoveryHealth, model: str
) -> None:
    """Raise, refresh, replace or clear the issue after a cycle."""
    if health.failures == 0:
        _delete_issues(hass, entry_id, set(_CAUSES.values()))
        return
    standing = _standing_causes(hass, entry_id)
    cause = _cause_to_show(health, standing)
    if cause is None:
        return
    _delete_issues(hass, entry_id, standing - {cause})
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
def _delete_issues(hass: HomeAssistant, entry_id: str, causes: set[str]) -> None:
    for cause in causes:
        ir.async_delete_issue(hass, DOMAIN, _issue_id(cause, entry_id))


@callback
def async_clear_discovery_issue(hass: HomeAssistant, entry_id: str) -> None:
    """Drop the issue and the count: discovery is off, or the entry is."""
    hass.data.get(DOMAIN, {}).get(_HEALTH_KEY, {}).pop(entry_id, None)
    _delete_issues(hass, entry_id, set(_CAUSES.values()))
