"""
Trigger scheduler for the sentinel engine.

Provides ``SentinelTriggerScheduler``, which sits between external event
sources and the sentinel evaluation loop.  Key properties:

* **Bounded queue** - at most 10 pending trigger records.
* **Coalescing window** - a new trigger that arrives within 5 s of an
  already-pending trigger of the same *type* is merged (not enqueued again).
* **TTL** - triggers older than 30 s are silently discarded when the
  scheduler tries to hand one off to the engine.
* **Drop policy** - when the queue is full the *lowest-priority* item is
  dropped to make room; security-critical triggers are considered
  higher-priority and are therefore preferred, and triggers a timer or the
  next poll makes up for are dropped first.
* **Single-flight lock** - an ``asyncio.Lock`` prevents a second concurrent
  ``_run_once()`` call from being issued while a previous one is still
  running.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

LOGGER = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Tuneable constants
# --------------------------------------------------------------------------- #

QUEUE_MAX_SIZE: int = 10
COALESCE_WINDOW_SECONDS: float = 5.0
TRIGGER_TTL_SECONDS: float = 30.0

# --------------------------------------------------------------------------- #
# Priority helpers
# --------------------------------------------------------------------------- #

# Anomaly types that are considered security-critical (high-priority).
_SECURITY_CRITICAL_TYPES: frozenset[str] = frozenset(
    {
        "unknown_person_camera_no_home",
        "camera_entry_unsecured",
        "open_entry_while_away",
        "unlocked_lock_at_night",
        # A Zigbee2MQTT join window closes within 254 s; a dropped trigger
        # would leave it to a poll that usually lands after it closed.
        "zigbee_permit_join_open",
    }
)


# Types the next poll reports anyway, and whose loss costs at most that
# delay: the plug rule's trip ends on the person's own state event, not on
# this trigger, and a full queue nearly always means a run is about to
# happen. They are the first to go when the queue is full, and never push
# out another trigger (#789).
_LOW_PRIORITY_TYPES: frozenset[str] = frozenset({"plug_on_while_away"})

PRIORITY_LOW = 0
PRIORITY_NORMAL = 1
PRIORITY_SECURITY = 2


def _priority(anomaly_type: str) -> int:
    """Return the queue priority of *anomaly_type*: higher is kept longer."""
    if anomaly_type in _SECURITY_CRITICAL_TYPES:
        return PRIORITY_SECURITY
    if anomaly_type in _LOW_PRIORITY_TYPES:
        return PRIORITY_LOW
    return PRIORITY_NORMAL


def _is_security_critical(anomaly_type: str) -> bool:
    """Return True when *anomaly_type* is classified as security-critical."""
    return anomaly_type in _SECURITY_CRITICAL_TYPES


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #


@dataclass
class TriggerRecord:
    """
    A single scheduler entry.

    Attributes:
        anomaly_type: The anomaly type string from the trigger source.
            Used for coalescing and priority decisions.
        enqueued_at: Monotonic clock timestamp (``time.monotonic()``) of
            when the record was created.  Used for TTL checks.
        is_security_critical: Cached flag so priority checks do not
            re-compute the set membership every time.

    """

    anomaly_type: str
    enqueued_at: float = field(default_factory=time.monotonic)
    is_security_critical: bool = field(init=False, default=False)
    priority: int = field(init=False, default=PRIORITY_NORMAL)

    def __post_init__(self) -> None:
        """Populate computed fields after dataclass initialization."""
        self.is_security_critical = _is_security_critical(self.anomaly_type)
        self.priority = _priority(self.anomaly_type)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def is_expired(self, now: float | None = None) -> bool:
        """Return True when this record has exceeded its TTL."""
        if now is None:
            now = time.monotonic()
        return (now - self.enqueued_at) > TRIGGER_TTL_SECONDS

    def age(self, now: float | None = None) -> float:
        """Return the age of this record in seconds."""
        if now is None:
            now = time.monotonic()
        return now - self.enqueued_at


# --------------------------------------------------------------------------- #
# Scheduler
# --------------------------------------------------------------------------- #


class SentinelTriggerScheduler:
    """
    Scheduler that feeds triggers into the sentinel evaluation loop.

    Usage pattern inside the engine::

        scheduler = SentinelTriggerScheduler()

        # From an event listener / state-change callback:
        scheduler.enqueue(TriggerRecord(anomaly_type="open_entry_while_away"))

        # Inside the run-loop, the engine calls:
        await scheduler.run_once_if_triggered(engine._run_once)

    The ``run_once_if_triggered`` method drains expired items, pops the next
    valid trigger, and executes the provided coroutine under a single-flight
    lock so that at most one evaluation runs at a time.  If no scheduler-
    driven trigger is ready the method returns ``False`` and the caller
    should fall back to its normal polling schedule.
    """

    def __init__(self) -> None:
        """Initialize the scheduler with an empty queue and a new lock."""
        # The pending queue is a plain Python list used as an ordered deque.
        # Using a list (rather than asyncio.Queue) gives us random-access for
        # the coalescing look-ahead and the priority-drop policy.
        self._queue: list[TriggerRecord] = []
        self._lock = asyncio.Lock()
        # Signalled whenever a trigger is successfully enqueued so the run
        # loop can wake up immediately rather than waiting for the next poll.
        self._trigger_available = asyncio.Event()
        # Cumulative trigger statistics; read by SentinelEngine via .stats.
        self._stats: dict[str, int] = {
            "triggers_coalesced": 0,
            "triggers_dropped_incoming": 0,
            "triggers_dropped_queued": 0,
            "triggers_ttl_expired": 0,
        }

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def enqueue(self, record: TriggerRecord) -> None:
        """
        Add *record* to the pending queue.

        The method applies three policies before inserting:

        1. **Coalescing** - if a pending record with the same
           ``anomaly_type`` was enqueued less than
           ``COALESCE_WINDOW_SECONDS`` ago the new record is silently
           dropped (the existing one already represents this event).

        2. **Drop policy** - if the queue is already at
           ``QUEUE_MAX_SIZE`` the *lowest-priority* item is removed to
           make room.  Security-critical records are higher-priority than
           non-security ones.  Within the same priority tier the *oldest*
           record is dropped (FIFO eviction).

        3. The record is appended.
        """
        now = time.monotonic()

        # --- 1. Coalescing window check ---
        for pending in self._queue:
            if (
                pending.anomaly_type == record.anomaly_type
                and pending.age(now) < COALESCE_WINDOW_SECONDS
            ):
                self._stats["triggers_coalesced"] += 1
                return

        # --- 2. Drop policy when full ---
        if len(self._queue) >= QUEUE_MAX_SIZE:
            # Records past their TTL will never cause a run: they must not
            # cost a live trigger its place.
            live = [item for item in self._queue if not item.is_expired(now)]
            self._stats["triggers_ttl_expired"] += len(self._queue) - len(live)
            self._queue = live
        if len(self._queue) >= QUEUE_MAX_SIZE:
            drop_idx = self._select_drop_index()
            if drop_idx is None or self._queue[drop_idx].priority > record.priority:
                # Everything queued matters more (all security-critical, or
                # the incoming one is low priority): the incoming record loses.
                LOGGER.log(
                    logging.DEBUG
                    if record.priority == PRIORITY_LOW
                    else logging.WARNING,
                    "Trigger queue full of higher-priority triggers; dropping "
                    "incoming trigger type=%s.",
                    record.anomaly_type,
                )
                self._stats["triggers_dropped_incoming"] += 1
                # The event still happened: the loop is woken as for a
                # queued trigger, so a run follows even when the records
                # holding the queue full were left there by a run that
                # could not take them (another one held the lock).
                self._trigger_available.set()
                return
            dropped = self._queue.pop(drop_idx)
            LOGGER.log(
                logging.DEBUG if dropped.priority == PRIORITY_LOW else logging.WARNING,
                "Trigger queue full; dropped lowest-priority item type=%s "
                "(security_critical=%s) to make room for type=%s.",
                dropped.anomaly_type,
                dropped.is_security_critical,
                record.anomaly_type,
            )
            self._stats["triggers_dropped_queued"] += 1

        # --- 3. Enqueue ---
        self._queue.append(record)
        self._trigger_available.set()

    async def run_once_if_triggered(
        self,
        run_once: Callable[[], Coroutine[Any, Any, None]],
    ) -> bool:
        """
        Execute *run_once* for the next valid trigger, if any.

        Expired triggers are discarded.  The provided coroutine is
        protected by a single-flight ``asyncio.Lock`` - if the lock is
        already held by a concurrent call this method returns immediately
        with ``False`` rather than waiting.

        Returns:
            ``True``  - a trigger was consumed and *run_once* was called.
            ``False`` - no valid trigger was available (queue empty or all
                        expired) *or* a concurrent run was already in progress.



        """
        record = self._pop_next_valid()
        if record is None:
            return False

        if self._lock.locked():
            # Re-queue so the trigger is not lost permanently.
            self._queue.insert(0, record)
            return False

        async with self._lock:
            await run_once()

        return True

    async def run_now(
        self,
        run_once: Callable[[], Coroutine[Any, Any, None]],
    ) -> bool:
        """Execute *run_once* immediately under the single-flight lock."""
        if self._lock.locked():
            return False
        async with self._lock:
            await run_once()
        return True

    async def run_exclusive[T](
        self,
        fn: Callable[[], Coroutine[Any, Any, T]],
    ) -> T:
        """
        Run *fn* under the single-flight lock, waiting for it if held.

        Unlike ``run_now`` this never skips: an on-demand audit must not
        interleave with a scheduled cycle (it reads the auth inventory the
        cycle commits) and concurrent audits serialize instead of multiplying
        snapshot builds. The result is returned to the caller.
        """
        async with self._lock:
            return await fn()

    async def wait_for_trigger(self) -> None:
        """
        Wait until a trigger is enqueued, then clear the signal.

        Intended to be used with ``asyncio.wait_for`` so the run loop wakes
        up immediately when a new trigger arrives rather than sleeping for the
        full polling interval.
        """
        await self._trigger_available.wait()
        self._trigger_available.clear()

    async def run_polling(
        self,
        run_once: Callable[[], Coroutine[Any, Any, None]],
    ) -> None:
        """
        Execute *run_once* under the single-flight lock (polling path).

        Used by the engine's polling timer when no scheduler-driven trigger
        has fired.  Acquiring the same lock as ``run_once_if_triggered``
        ensures that a trigger-driven run and a polling run can never
        execute concurrently.
        """
        async with self._lock:
            await run_once()

    @property
    def queue_depth(self) -> int:
        """Return the number of items currently waiting in the queue."""
        return len(self._queue)

    @property
    def stats(self) -> dict[str, int]:
        """Return a snapshot of cumulative trigger scheduler statistics."""
        return dict(self._stats)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _pop_next_valid(self) -> TriggerRecord | None:
        """
        Remove and return the first non-expired record.

        Expired items encountered before a valid one are discarded with a
        debug log entry.
        """
        now = time.monotonic()
        while self._queue:
            candidate = self._queue.pop(0)
            if candidate.is_expired(now):
                self._stats["triggers_ttl_expired"] += 1
                continue
            return candidate
        return None

    def _select_drop_index(self) -> int | None:
        """
        Return the index of the lowest-priority item to evict.

        Priority rules (lowest first = evicted first):

        1. Low-priority items (see ``_LOW_PRIORITY_TYPES``) go first, then
           the other non-security-critical ones; security-critical items
           are never evicted.
        2. Within the same tier, the *oldest* (smallest ``enqueued_at``)
           item is evicted.

        Returns ``None`` when *every* item is security-critical (caller
        should then decide whether to drop the incoming record instead).
        """
        # Prefer the lowest tier, and in it the oldest item.
        best_idx: int | None = None
        best_key: tuple[int, float] | None = None
        now = time.monotonic()

        for idx, item in enumerate(self._queue):
            if item.is_security_critical:
                continue
            key = (-item.priority, item.age(now))
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx

        return best_idx
