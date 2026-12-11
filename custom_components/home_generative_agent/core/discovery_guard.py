"""
Raise a repair issue when Sentinel discovery keeps failing (#1173).

A discovery cycle that times out, gets no usable answer or never gets its turn
on the model is skipped, and the next one is tried an interval later. The log
says so once and then every tenth time, so an install whose discovery had
failed every hour for days looked like one that simply had nothing to propose.

One issue per cause: Home Assistant keeps an issue's dismissal while the id
stays, so an Ignore on "timed out" must not hide a later "no model". The first
issue names the cause the latest failures had most often. It is replaced only
once its own cause has stopped showing up among them for as long as it takes to
raise one: causes that alternate (a busy model is deferred one hour and times
out the next) would otherwise delete and re-raise it, dismissal included, every
cycle.

The count is kept per entry in ``hass.data``, since each reload builds a new
engine: a provider that keeps failing setup's check reloads the entry about
once an hour, and a count in the engine would never get past one or two. A
Home Assistant restart starts it over, and so does choosing another model or
provider, with the issue dropped: the new one has not failed yet.

A reload keeps the issue, as it does for the unknown-person rules: every
Sentinel save reloads the entry, and clearing it would bring an ignored notice
back each time. The first good cycle, which a reload starts at once, clears it.
"""

from __future__ import annotations

import time
from collections import Counter, deque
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
    # The model as configured, not the one that answers: a provider down at
    # setup changes the latter between reloads.
    model_key: str = ""
    # The current run of failed cycles: its length, when it began, when each
    # cause was last seen and on which model (a fallback's replies are not the
    # primary's), and the causes of the latest ones.
    failures: int = 0
    failing_since: float = 0.0
    last_seen: dict[str, float] = field(default_factory=dict)
    last_model: dict[str, str] = field(default_factory=dict)
    recent: deque[str] = field(
        default_factory=lambda: deque(maxlen=DISCOVERY_FAILURES_BEFORE_ISSUE)
    )

    def note_success(self, at: str) -> None:
        """Record a finished cycle, which ends any run of failures."""
        self.last_outcome = OUTCOME_OK
        self.last_success = at
        self.failures = 0
        self.last_seen.clear()
        self.last_model.clear()
        self.recent.clear()

    def note_failure(self, outcome: str, model: str) -> None:
        """Record a cycle that failed on *model*."""
        cause = _CAUSES.get(outcome, _CAUSES[OUTCOME_ERROR])
        self.last_outcome = outcome
        if self.failures == 0:
            self.failing_since = _now()
        self.failures += 1
        self.last_seen[cause] = _now()
        self.last_model[cause] = model
        self.recent.append(cause)


def _now() -> float:
    return time.monotonic()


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
def discovery_health(
    hass: HomeAssistant, entry_id: str, model_key: str
) -> DiscoveryHealth:
    """Return the entry's record: the same after a reload, new for a new model."""
    records: dict[str, DiscoveryHealth] = hass.data.setdefault(DOMAIN, {}).setdefault(
        _HEALTH_KEY, {}
    )
    health = records.get(entry_id)
    if health is None:
        health = records[entry_id] = DiscoveryHealth(model_key=model_key)
    elif health.model_key != model_key:
        async_clear_discovery_issue(hass, entry_id)
        health = records[entry_id] = DiscoveryHealth(model_key=model_key)
    return health


def _cause_to_show(health: DiscoveryHealth, standing: set[str]) -> str | None:
    """Return the cause to raise or refresh the issue for, None to leave it be."""
    latest = health.recent[-1]
    if latest in standing:
        # Refreshes the model it names.
        return latest
    if standing.intersection(health.recent):
        return None
    since = max(
        (health.last_seen.get(cause, health.failing_since) for cause in standing),
        default=health.failing_since,
    )
    if (
        health.failures < DISCOVERY_FAILURES_BEFORE_ISSUE
        or _now() - since < DISCOVERY_FAILING_BEFORE_ISSUE_S
    ):
        return None
    counts = Counter(health.recent)
    return max(counts, key=lambda cause: (counts[cause], cause == latest))


@callback
def async_sync_discovery_issue(
    hass: HomeAssistant, entry_id: str, health: DiscoveryHealth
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
        translation_placeholders={"model": health.last_model[cause]},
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
