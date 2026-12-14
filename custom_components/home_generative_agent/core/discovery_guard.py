"""
Raise a repair issue when Sentinel discovery or triage keeps failing.

Discovery (#1173) and triage (#1188) run on the same model. Each keeps its own
record of how its model calls have been ending, and raises its own issue, but
two notices about the same cause are not up at once: an outage of the shared
model would otherwise raise both with the same fix. The one raised first holds;
the other waits until it clears. Notices about different causes name different
fixes, so both show.

Triage fails open, so no alert is lost while it fails: the user only sees
alerts it would have held back. Its record is kept per Sentinel run, not per
call, as a run can make several calls a few seconds apart: a run counts as
failed when none of its calls got a decision, and as fine when one did.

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

The rest of this note says "cycle" for a discovery cycle or a Sentinel run
with triage calls.

A reload keeps the issue, as it does for the unknown-person rules: every
Sentinel save reloads the entry, and clearing it would bring an ignored notice
back each time. The first good cycle, which a reload starts at once, clears it.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from homeassistant.core import callback
from homeassistant.helpers import issue_registry as ir

from ..const import DOMAIN  # noqa: TID252
from .fallback import (
    ProviderStalledError,
    is_empty_content_error,
    is_timeout_error,
    never_connected,
)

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

# Failed runs in a row before triage's issue, and the least time they must
# span. Fewer runs than discovery's cycles: a quiet home has few findings, so
# runs that make a triage call can be a day apart.
TRIAGE_FAILURES_BEFORE_ISSUE = 3
TRIAGE_FAILING_BEFORE_ISSUE_S = 3 * 3600.0

ISSUE_TRIAGE_FAILING = "sentinel_triage_failing"


def _causes(issue: str) -> dict[str, str]:
    """
    Return each outcome's issue, which is also its translation key.

    Outcomes the user fixes the same way share one.
    """
    return {
        OUTCOME_TIMEOUT: f"{issue}_timeout",
        OUTCOME_LLM_ERROR: f"{issue}_llm_error",
        OUTCOME_EMPTY_OUTPUT: f"{issue}_invalid_output",
        OUTCOME_INVALID_OUTPUT: f"{issue}_invalid_output",
        OUTCOME_DEFERRED: f"{issue}_deferred",
        OUTCOME_NO_MODEL: f"{issue}_no_model",
        OUTCOME_SNAPSHOT_ERROR: f"{issue}_error",
        OUTCOME_ERROR: f"{issue}_error",
    }


@dataclass(frozen=True)
class _Guard:
    """What sets one feature's issue apart from the other's."""

    issue: str
    data_key: str
    causes: dict[str, str]
    failures_before_issue: int
    failing_before_issue_s: float


_DISCOVERY = _Guard(
    issue=ISSUE_DISCOVERY_FAILING,
    data_key="discovery_health",
    causes=_causes(ISSUE_DISCOVERY_FAILING),
    failures_before_issue=DISCOVERY_FAILURES_BEFORE_ISSUE,
    failing_before_issue_s=DISCOVERY_FAILING_BEFORE_ISSUE_S,
)
_TRIAGE = _Guard(
    issue=ISSUE_TRIAGE_FAILING,
    data_key="triage_health",
    # Triage never builds a snapshot, and fails open on anything else.
    causes={
        outcome: cause
        for outcome, cause in _causes(ISSUE_TRIAGE_FAILING).items()
        if outcome not in (OUTCOME_SNAPSHOT_ERROR, OUTCOME_ERROR)
    }
    | {OUTCOME_ERROR: f"{ISSUE_TRIAGE_FAILING}_llm_error"},
    failures_before_issue=TRIAGE_FAILURES_BEFORE_ISSUE,
    failing_before_issue_s=TRIAGE_FAILING_BEFORE_ISSUE_S,
)
_GUARDS = (_DISCOVERY, _TRIAGE)

# Discovery's, for the tests that read them.
_CAUSES = _DISCOVERY.causes


@dataclass
class ModelHealth:
    """How one entry's discovery cycles or triage runs have been ending."""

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
    recent: deque[str] = field(init=False)
    # Discovery's unless the record is triage's: which issue a failure names.
    causes: dict[str, str] = field(default_factory=lambda: _DISCOVERY.causes)
    window: int = DISCOVERY_FAILURES_BEFORE_ISSUE

    def __post_init__(self) -> None:
        """Keep as many causes as the issue waits for failures."""
        self.recent = deque(maxlen=self.window)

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
        cause = self.causes.get(outcome, self.causes[OUTCOME_ERROR])
        self.last_outcome = outcome
        if self.failures == 0:
            self.failing_since = _now()
        self.failures += 1
        self.last_seen[cause] = _now()
        self.last_model[cause] = model
        self.recent.append(cause)


# The name #1173 gave it; discovery's engine and tests use it.
DiscoveryHealth = ModelHealth


def _now() -> float:
    return time.monotonic()


def _issue_id(cause: str, entry_id: str) -> str:
    """Per-entry issue id so two config entries cannot clobber each other."""
    return f"{cause}_{entry_id}"


def _standing_causes(hass: HomeAssistant, entry_id: str, guard: _Guard) -> set[str]:
    """Return the causes whose issue is up now, ignored or not."""
    registry = ir.async_get(hass)
    standing: set[str] = set()
    for cause in set(guard.causes.values()):
        issue = registry.async_get_issue(DOMAIN, _issue_id(cause, entry_id))
        # One kept from before a restart holds only its dismissal.
        if issue is not None and issue.active:
            standing.add(cause)
    return standing


@callback
def _health(
    hass: HomeAssistant, entry_id: str, model_key: str, guard: _Guard
) -> ModelHealth:
    """Return the entry's record: the same after a reload, new for a new model."""
    records: dict[str, ModelHealth] = hass.data.setdefault(DOMAIN, {}).setdefault(
        guard.data_key, {}
    )
    health = records.get(entry_id)
    if health is None or health.model_key != model_key:
        if health is not None:
            _delete_issues(hass, entry_id, set(guard.causes.values()))
        health = records[entry_id] = ModelHealth(
            model_key=model_key,
            causes=guard.causes,
            window=guard.failures_before_issue,
        )
    return health


@callback
def discovery_health(hass: HomeAssistant, entry_id: str, model_key: str) -> ModelHealth:
    """Return the entry's discovery record."""
    return _health(hass, entry_id, model_key, _DISCOVERY)


@callback
def triage_health(hass: HomeAssistant, entry_id: str, model_key: str) -> ModelHealth:
    """Return the entry's triage record."""
    return _health(hass, entry_id, model_key, _TRIAGE)


def _cause_to_show(
    health: ModelHealth, standing: set[str], guard: _Guard
) -> str | None:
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
        health.failures < guard.failures_before_issue
        or _now() - since < guard.failing_before_issue_s
    ):
        return None
    counts = Counter(health.recent)
    return max(counts, key=lambda cause: (counts[cause], cause == latest))


@callback
def _sync_issue(
    hass: HomeAssistant, entry_id: str, health: ModelHealth, guard: _Guard
) -> None:
    """Raise, refresh, replace or clear one feature's issue after a cycle."""
    if health.failures == 0:
        _delete_issues(hass, entry_id, set(guard.causes.values()))
        return
    standing = _standing_causes(hass, entry_id, guard)
    cause = _cause_to_show(health, standing, guard)
    if cause is None:
        return
    if cause not in standing and _said_by_another(hass, entry_id, guard, cause):
        # Said already, and this feature's own notice, if up, names a cause
        # its latest failures no longer have.
        _delete_issues(hass, entry_id, standing)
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


def _kind(cause: str, guard: _Guard) -> str:
    """Return what a cause's notice is about, without whose it is."""
    return cause.removeprefix(f"{guard.issue}_")


# Not about the model: a notice of this kind says nothing of the other feature.
_KIND_NOT_MODEL = "error"


@callback
def _said_by_another(
    hass: HomeAssistant, entry_id: str, guard: _Guard, cause: str
) -> bool:
    """
    Return True when the other feature's notice says what this one would.

    Discovery and triage run on the same model (#1188): its outage would raise
    both notices with the same fix. Up counts, ignored or not. A notice about
    another cause names another fix, so it holds nothing back.
    """
    kind = _kind(cause, guard)
    if kind == _KIND_NOT_MODEL:
        return False
    return any(
        _kind(other_cause, other) == kind
        for other in _GUARDS
        if other != guard
        for other_cause in _standing_causes(hass, entry_id, other)
    )


@callback
def async_sync_discovery_issue(
    hass: HomeAssistant, entry_id: str, health: ModelHealth
) -> None:
    """Raise, refresh, replace or clear discovery's issue after a cycle."""
    _sync_issue(hass, entry_id, health, _DISCOVERY)


@callback
def async_sync_triage_issue(
    hass: HomeAssistant, entry_id: str, health: ModelHealth
) -> None:
    """Raise, refresh, replace or clear triage's issue after a run."""
    _sync_issue(hass, entry_id, health, _TRIAGE)


@callback
def _delete_issues(hass: HomeAssistant, entry_id: str, causes: set[str]) -> None:
    for cause in causes:
        ir.async_delete_issue(hass, DOMAIN, _issue_id(cause, entry_id))


@callback
def _clear(hass: HomeAssistant, entry_id: str, guard: _Guard) -> None:
    hass.data.get(DOMAIN, {}).get(guard.data_key, {}).pop(entry_id, None)
    _delete_issues(hass, entry_id, set(guard.causes.values()))


@callback
def async_clear_discovery_issue(hass: HomeAssistant, entry_id: str) -> None:
    """Drop discovery's issue and count: discovery is off, or the entry is."""
    _clear(hass, entry_id, _DISCOVERY)


@callback
def async_clear_triage_issue(hass: HomeAssistant, entry_id: str) -> None:
    """Drop triage's issue and count: triage is off, or the entry is."""
    _clear(hass, entry_id, _TRIAGE)


@callback
def async_hide_triage_issue(hass: HomeAssistant, entry_id: str) -> None:
    """
    Take triage's notice down while triage does not run, keeping its count.

    Triage runs only at autonomy level 1 or higher, and the level can drop at
    runtime without a reload (#1195): a notice left up would say triage keeps
    failing while it is not running. The record stays, so a raised level that
    fails again shows the notice again at once. A dismissed notice is left
    be: it shows nothing, and deleting it would forget the dismissal.
    """
    registry = ir.async_get(hass)
    for cause in set(_TRIAGE.causes.values()):
        issue = registry.async_get_issue(DOMAIN, _issue_id(cause, entry_id))
        if issue is not None and issue.active and issue.dismissed_version is None:
            ir.async_delete_issue(hass, DOMAIN, _issue_id(cause, entry_id))


def resolved_model_name(model: Any) -> str:
    """
    Best-effort name of the model a runnable will actually invoke.

    Models arrive here as bound runnables (``.with_config(...)``) whose
    effective model lives in the binding's configurable section; fallback
    wrappers (``FallbackChatModel``) carry an empty wrapper config and expose
    the bound per-provider models via ``chain``, whose first member is the
    primary selected at setup; raw chat models expose a ``model`` attribute.
    Recording the resolved name in discovery payloads makes model
    misconfiguration diagnosable from the audit trail (issue #465).
    """
    config = getattr(model, "config", None)
    if isinstance(config, Mapping):
        configurable = config.get("configurable")
        if isinstance(configurable, Mapping):
            for key in ("model", "model_name"):
                name = configurable.get(key)
                if name:
                    return str(name)
    chain = getattr(model, "chain", None)
    if isinstance(chain, list) and chain:
        first = chain[0]
        if isinstance(first, tuple) and first:
            return resolved_model_name(first[0])
    name = getattr(model, "model", None)
    return str(name) if name else "unknown"


def failed_call_outcome(err: BaseException) -> str:
    """Return the outcome of a model call that raised *err*."""
    if is_empty_content_error(err):
        return OUTCOME_EMPTY_OUTPUT
    # A stalled provider is one that timed out several times: refused at once
    # now, but for the user it is still the server that does not answer.
    if isinstance(err, ProviderStalledError):
        return OUTCOME_TIMEOUT
    # A server that is off can also show as a (connect) timeout.
    if is_timeout_error(err) and not never_connected(err):
        return OUTCOME_TIMEOUT
    return OUTCOME_LLM_ERROR
