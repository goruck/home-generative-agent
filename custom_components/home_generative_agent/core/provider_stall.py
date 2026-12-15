"""
Detect a model provider that stopped answering, and fail fast past it (#828).

A provider can stop answering at runtime without refusing connections: an
Ollama server wedged under memory pressure accepts the request and never
replies (#813). Every caller bounds its model call with its own deadline, so
without this module a hung provider used up the caller's whole budget, the
fallback chain never reached its next provider, and nothing said why.

Two pieces work together:

* ``model_call_budget`` records the caller's deadline in a context variable,
  so the fallback wrappers in ``fallback.py`` can give each provider a share
  of it (``member_timeout``) and still leave time for the next one.
* ``ProviderStallTracker`` counts consecutive timeouts per provider. After
  ``STALL_TIMEOUT_THRESHOLD`` in a row the provider is marked stalled: the
  wrappers skip it, a warning is logged, ``sensor.sentinel_health`` shows it,
  and a background probe sends it a tiny request every
  ``STALL_PROBE_INTERVAL_S`` until it answers again.

The probe is a real model request, not the setup-time health check: in #813
the server still answered health checks while generation hung. Only a
timeout after waiting at least ``STALL_EVIDENCE_MIN_S`` counts, and short
budgets are not split (``SPLIT_MIN_BUDGET_S``), so a slow model that misses
Sentinel triage's 10 s deadline is not taken for a hung one.

The probe competes with chat when two providers share one GPU, so setup
passes a ``run_probe`` callable that applies the chat-priority gate: a
round is skipped (``StallProbeDeferredError``) while chat or video holds
the GPU, and tried again after ``STALL_PROBE_RETRY_S`` rather than a full
interval. A probe that has been sent is not cancelled for chat or video,
and a recovery recorded by another call lets it finish under its own
timeout: cancelling a request on a runner that just recovered can wedge
it again (#866).
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator
    from datetime import datetime

    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

LOGGER = logging.getLogger(__name__)

# Timeouts in a row before a provider counts as stalled. One slow answer is
# not an outage; three in a row is.
STALL_TIMEOUT_THRESHOLD = 3
# How often a stalled provider is probed, and how long a probe may take.
STALL_PROBE_INTERVAL_S = 60.0
STALL_PROBE_TIMEOUT_S = 60.0


# How soon a skipped probe round is tried again (#866).
STALL_PROBE_RETRY_S = 10.0

# Failed connection attempts in a row, with no answer between, before a
# provider counts as unreachable (#1027), and how long it is then tried last
# before one call tries it in its place again.
UNREACHABLE_THRESHOLD = 3
UNREACHABLE_RETRY_S = 60.0


class StallProbeDeferredError(Exception):
    """A probe round was skipped because chat or video holds the GPU."""

    def __init__(self, reason: str) -> None:
        """Record why the round was skipped."""
        super().__init__(f"stall probe skipped: {reason}")


# Why a probe round is skipped before it is sent (#866).
PROBE_GATE_CLOSED = "chat or video holds the GPU"


# Budgets shorter than this are not split: the first provider gets all of it,
# as before #828. Sentinel triage (10 s), explain (30 s), discovery and video
# summaries (60 s) keep their whole budget for the primary; conversation turns
# (180 s) and camera frames (90 s) are split.
SPLIT_MIN_BUDGET_S = 90.0
# A timeout counts toward a stall only after the call waited at least this
# long: a slow model missing a short deadline is not a hung server. Below a
# camera frame's 45 s share, so a hung VLM is still caught.
STALL_EVIDENCE_MIN_S = 40.0
# Time the last provider in a chain leaves unused, so its own timeout fires
# (and is recorded) before the caller's deadline cancels the call: a tenth of
# what is left, at most a second.
_LAST_MEMBER_MARGIN_S = 1.0
_LAST_MEMBER_MARGIN_FRACTION = 0.1


@dataclass(frozen=True)
class _CallBudget:
    """A caller's deadline, and whether its budget is shared out."""

    deadline: float
    split: bool


_call_budget: ContextVar[_CallBudget | None] = ContextVar(
    "hga_model_call_budget", default=None
)


@contextmanager
def model_call_budget(seconds: float) -> Generator[None]:
    """
    Tell fallback chains how long the caller will wait for this model call.

    Use it around (or before creating the task for) a call that the caller
    bounds with its own timeout. Whether the budget is split is decided here,
    from the budget the caller set, so time spent before the chain runs never
    changes it. A nested budget never extends an outer one.
    """
    budget = _CallBudget(
        deadline=monotonic() + seconds, split=seconds >= SPLIT_MIN_BUDGET_S
    )
    outer = _call_budget.get()
    if outer is not None and outer.deadline <= budget.deadline:
        budget = outer
    token = _call_budget.set(budget)
    try:
        yield
    finally:
        _call_budget.reset(token)


def budget_is_split() -> bool:
    """
    Return True if the current budget is shared out between providers.

    With no budget, or one of at least ``SPLIT_MIN_BUDGET_S``. When it is not
    split, the first provider has all of it, so a timeout there ends the call
    instead of handing the next provider the leftover margin.
    """
    budget = _call_budget.get()
    return budget is None or budget.split


def counts_as_stall_evidence(waited_s: float) -> bool:
    """Return True if a timeout after waiting *waited_s* seconds suggests a hang."""
    return waited_s >= STALL_EVIDENCE_MIN_S


def member_timeout(*, last: bool) -> float | None:
    """
    Return how long one provider in a chain may take, or None for no limit.

    Every provider but the last gets half of what is left of the caller's
    budget, so the next one still has time; the last gets the rest, less a
    small margin. A budget under ``SPLIT_MIN_BUDGET_S`` is not split. None
    when the caller set no budget.
    """
    budget = _call_budget.get()
    if budget is None:
        return None
    remaining = budget.deadline - monotonic()
    if last or not budget.split:
        # The margin only lets this timeout fire (and be counted) before the
        # caller's; a share too short to count as stall evidence keeps it all.
        margin = (
            min(_LAST_MEMBER_MARGIN_S, remaining * _LAST_MEMBER_MARGIN_FRACTION)
            if remaining >= STALL_EVIDENCE_MIN_S
            else 0.0
        )
        return max(remaining - margin, 0.0)
    return max(remaining / 2, 0.0)


@dataclass
class _ProviderState:
    """What the tracker knows about one provider."""

    name: str
    consecutive_timeouts: int = 0
    stalled_since: datetime | None = None
    last_probe: datetime | None = None
    # Rounds skipped because chat or video held the GPU, this stall (#866).
    probe_rounds_skipped: int = 0
    # Skips since the last probe that was sent; the sensor is refreshed on
    # the first of a streak only.
    probe_skips_in_a_row: int = 0
    # True while a probe request is with the provider.
    probe_in_flight: bool = False
    probe: Callable[[], Awaitable[Any]] | None = None
    probe_task: asyncio.Task[None] | None = None
    # Connection attempts that failed in a row, and until when (on the
    # monotonic clock) the provider is tried last for it (#1027). Kept apart
    # from the stall: an unreachable provider is never skipped.
    connect_failures: int = 0
    unreachable_until: float | None = None
    # When it last answered, on the event loop's clock: a connection attempt
    # that began before that and fails after it says nothing new.
    reached_at: float = 0.0


class ProviderStallTracker:
    """Per-provider stall state shared by every fallback chain of one entry."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        entry: ConfigEntry,
        *,
        provider_name: Callable[[str], str],
        on_change: Callable[[], None] | None = None,
        on_recovered: Callable[[str], None] | None = None,
        run_probe: Callable[[str, Callable[[], Awaitable[Any]]], Awaitable[Any]]
        | None = None,
    ) -> None:
        """
        Initialize the tracker for one config entry.

        *on_change* runs whenever the stalled set or a probe changes (to
        refresh the health sensor); *on_recovered* runs with the provider id
        when a stalled provider answers again (to reset circuit breakers that
        its timeouts may have opened). *run_probe* runs a probe for a
        provider id; it raises ``StallProbeDeferredError`` to skip the round
        while chat or video holds the GPU, and the round is tried again after
        ``STALL_PROBE_RETRY_S`` (#866). Without it the probe is sent directly.
        """
        self._hass = hass
        self._entry = entry
        self._provider_name = provider_name
        self._on_change = on_change
        self._on_recovered = on_recovered
        self._run_probe = run_probe
        self._states: dict[str, _ProviderState] = {}

    def _state(self, provider_id: str) -> _ProviderState:
        state = self._states.get(provider_id)
        if state is None:
            state = _ProviderState(name=self._provider_name(provider_id))
            self._states[provider_id] = state
        return state

    def name(self, provider_id: str) -> str:
        """Return the readable name of a provider."""
        return self._state(provider_id).name

    def is_stalled(self, provider_id: str) -> bool:
        """Return True while the provider is marked stalled."""
        state = self._states.get(provider_id)
        return state is not None and state.stalled_since is not None

    def stalled_since(self, provider_id: str) -> datetime | None:
        """Return when the provider was marked stalled, or None."""
        state = self._states.get(provider_id)
        return state.stalled_since if state else None

    def is_unreachable(self, provider_id: str) -> bool:
        """
        Return True while the provider should be tried last in a chain (#1027).

        After ``UNREACHABLE_THRESHOLD`` failed connection attempts in a row,
        for ``UNREACHABLE_RETRY_S`` after the last of them. Once that has
        passed a call tries it in its place again, and one more failed
        attempt starts the wait anew.
        """
        state = self._states.get(provider_id)
        return (
            state is not None
            and state.unreachable_until is not None
            and monotonic() < state.unreachable_until
        )

    def take_place_in_chain(self, provider_id: str) -> bool:
        """
        Return True if this call should try the provider in its place.

        False while it is held unreachable. When the wait has passed, the
        one call that asks first tries it in its place and the wait starts
        anew for the others, so calls arriving together do not all wait on
        a server that is still asleep. An answer ends the wait at once.
        """
        state = self._states.get(provider_id)
        if state is None or state.unreachable_until is None:
            return True
        now = monotonic()
        if now < state.unreachable_until:
            return False
        state.unreachable_until = now + UNREACHABLE_RETRY_S
        return True

    def record_unreachable(self, provider_id: str, *, started: float) -> None:
        """
        Count a connection that could not be made (#1027).

        *started* is when the attempt began, on the event loop's clock: one
        that began before the provider last answered is not counted.

        Unlike a stall, this never makes a chain skip the provider: a chain
        with another provider to call tries that one first, and a chain with
        none still tries this one on every call. A short network drop
        therefore refuses no call in any feature.
        """
        state = self._state(provider_id)
        if started < state.reached_at:
            return
        state.connect_failures += 1
        if state.connect_failures < UNREACHABLE_THRESHOLD:
            return
        first = state.unreachable_until is None
        state.unreachable_until = monotonic() + UNREACHABLE_RETRY_S
        if first:
            LOGGER.warning(
                "Model provider %s could not be connected to %d times in a "
                "row. Where another provider can answer it is tried first, "
                "and this one is tried in its place again every %.0f s until "
                "it answers.",
                state.name,
                state.connect_failures,
                UNREACHABLE_RETRY_S,
            )

    def _record_reached(self, state: _ProviderState) -> None:
        state.connect_failures = 0
        state.reached_at = asyncio.get_running_loop().time()
        if state.unreachable_until is None:
            return
        state.unreachable_until = None
        LOGGER.info(
            "Model provider %s can be connected to again; it is back in its place.",
            state.name,
        )

    def record_timeout(
        self, provider_id: str, probe: Callable[[], Awaitable[Any]]
    ) -> None:
        """
        Count a timeout; mark the provider stalled at the threshold.

        *probe* sends the provider a tiny request; the latest one is kept, so
        the probe uses the model the provider was last called with.
        """
        state = self._state(provider_id)
        state.consecutive_timeouts += 1
        state.probe = probe
        if (
            state.stalled_since is not None
            or state.consecutive_timeouts < STALL_TIMEOUT_THRESHOLD
        ):
            return
        state.stalled_since = dt_util.utcnow()
        state.probe_rounds_skipped = 0
        state.probe_skips_in_a_row = 0
        if state.probe_task is not None and not state.probe_task.done():
            # A probe of the previous stall is still with the provider: its
            # loop carries on for this stall; a second loop would let the
            # two cancel each other's request (#866).
            LOGGER.warning(
                "Model provider %s stopped answering again (%d timeouts in a "
                "row) while its last probe is still out; waiting for it.",
                state.name,
                state.consecutive_timeouts,
            )
            self._changed()
            return
        LOGGER.warning(
            "Model provider %s stopped answering (%d timeouts in a row). "
            "Skipping it, and checking it every %.0f s until it answers again. "
            "If it is an Ollama server, restarting it usually clears this.",
            state.name,
            state.consecutive_timeouts,
            STALL_PROBE_INTERVAL_S,
        )
        state.probe_task = self._entry.async_create_background_task(
            self._hass,
            self._async_probe_until_answered(provider_id),
            f"home_generative_agent provider stall probe {provider_id}",
        )
        self._changed()

    def record_success(self, provider_id: str) -> None:
        """Clear the timeout count and any stall for a provider that answered."""
        state = self._states.get(provider_id)
        if state is None:
            return
        state.consecutive_timeouts = 0
        self._record_reached(state)
        if state.stalled_since is None:
            return
        LOGGER.info(
            "Model provider %s is answering again (stalled since %s).",
            state.name,
            state.stalled_since.isoformat(),
        )
        state.stalled_since = None
        task = state.probe_task
        # A probe request already with the provider finishes under its own
        # timeout (the loop then sees the stall cleared and exits, and keeps
        # the task reference until then); only a sleeping loop is cancelled
        # (#866).
        if task is not None and not state.probe_in_flight:
            state.probe_task = None
            if task is not asyncio.current_task():
                task.cancel()
        if self._on_recovered is not None:
            self._on_recovered(provider_id)
        self._changed()

    def status(self) -> list[dict[str, Any]]:
        """Return the stalled providers, for sensor.sentinel_health."""
        return [
            {
                "provider": state.name,
                "stalled_since": state.stalled_since.isoformat(),
                "consecutive_timeouts": state.consecutive_timeouts,
                "last_probe": state.last_probe.isoformat()
                if state.last_probe
                else None,
                "probe_rounds_skipped": state.probe_rounds_skipped,
            }
            for state in self._states.values()
            if state.stalled_since is not None
        ]

    def _changed(self) -> None:
        if self._on_change is not None:
            self._on_change()

    async def _async_probe_until_answered(self, provider_id: str) -> None:
        """Send the stalled provider a tiny request until it answers."""
        state = self._state(provider_id)
        delay = STALL_PROBE_INTERVAL_S
        while state.stalled_since is not None:
            await asyncio.sleep(delay)
            delay = STALL_PROBE_INTERVAL_S
            if state.stalled_since is None:
                return
            probe_at = dt_util.utcnow()
            try:
                if state.probe is None:
                    return
                async with asyncio.timeout(STALL_PROBE_TIMEOUT_S):
                    state.probe_in_flight = True
                    if self._run_probe is not None:
                        await self._run_probe(provider_id, state.probe)
                    else:
                        await state.probe()
            except StallProbeDeferredError as err:
                state.probe_in_flight = False
                # Not a probe: chat or video holds the GPU. Try again soon,
                # not a whole interval later, and show the first skip of a
                # streak (each refresh re-reads the audit store) (#866).
                state.probe_rounds_skipped += 1
                state.probe_skips_in_a_row += 1
                delay = min(STALL_PROBE_RETRY_S, STALL_PROBE_INTERVAL_S)
                LOGGER.debug(
                    "Stall probe for model provider %s skipped (%d so far): %s",
                    state.name,
                    state.probe_rounds_skipped,
                    err,
                )
                if state.probe_skips_in_a_row == 1:
                    self._changed()
                continue
            except Exception as err:  # noqa: BLE001
                state.probe_skips_in_a_row = 0
                state.probe_in_flight = False
                if state.stalled_since is None:
                    state.probe_task = None
                    return  # recovered meanwhile, by another call
                state.last_probe = probe_at
                # Any failure (timeout, refused connection, error reply)
                # means it is not answering yet; the next probe tries again.
                LOGGER.debug(
                    "Stall probe for model provider %s failed: %s",
                    state.name,
                    type(err).__name__,
                )
                self._changed()
                continue
            state.probe_skips_in_a_row = 0
            state.probe_in_flight = False
            self.record_success(provider_id)
            return
