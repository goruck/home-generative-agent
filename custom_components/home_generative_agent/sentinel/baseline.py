"""
Sentinel baseline storage and temporal detectors — Issue #265.

Provides ``SentinelBaselineUpdater``, an independent background task that
writes rolling statistical summaries (per entity, per metric) to the
``sentinel_baselines`` PostgreSQL table on a configurable cadence
(default 15 min).

Temporal detection helpers
--------------------------
``evaluate_baseline_deviation`` — fires when a numeric entity state
    deviates from its rolling average by more than ``threshold_pct`` percent.
``evaluate_time_of_day_anomaly`` — fires when a numeric entity state differs
    from the expected hour-of-day rolling average by more than
    ``threshold_pct`` percent.

Both helpers return lists of ``AnomalyFinding`` and can be registered as
dynamic-rule evaluators inside ``sentinel/dynamic_rules.py``.

Baseline freshness
------------------
``check_baseline_freshness`` returns ``"fresh"``, ``"stale"``, or
``"unavailable"`` for a given entity_id/metric, based on the age of the
most-recent update row in PostgreSQL.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.components import persistent_notification
from homeassistant.const import UnitOfPressure, UnitOfTemperature
from homeassistant.core import callback
from homeassistant.util import dt as dt_util
from homeassistant.util.unit_conversion import PressureConverter

from custom_components.home_generative_agent.const import (
    CONF_SENTINEL_BASELINE_DOW_MIN_SAMPLES,
    CONF_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT,
    CONF_SENTINEL_BASELINE_FRESHNESS_THRESHOLD_SECONDS,
    CONF_SENTINEL_BASELINE_MAX_SAMPLES,
    CONF_SENTINEL_BASELINE_MIN_SAMPLES,
    CONF_SENTINEL_BASELINE_UPDATE_INTERVAL_MINUTES,
    CONF_SENTINEL_BASELINE_WEEKLY_PATTERNS,
    RECOMMENDED_SENTINEL_BASELINE_DOW_MIN_SAMPLES,
    RECOMMENDED_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT,
    RECOMMENDED_SENTINEL_BASELINE_FRESHNESS_THRESHOLD_SECONDS,
    RECOMMENDED_SENTINEL_BASELINE_MAX_SAMPLES,
    RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES,
    RECOMMENDED_SENTINEL_BASELINE_UPDATE_INTERVAL_MINUTES,
    RECOMMENDED_SENTINEL_BASELINE_WEEKLY_PATTERNS,
)
from custom_components.home_generative_agent.core.stop_latch import StopLatch
from custom_components.home_generative_agent.core.utils import (
    cancel_and_wait,
    cancel_requested,
)
from custom_components.home_generative_agent.snapshot.network import (
    ROUTER_PLATFORMS,
)

from .models import AnomalyFinding, Severity, build_anomaly_id, hashable_evidence
from .power_units import is_power_unit, watts_per_unit

_PRESSURE_UNITS = frozenset(str(unit) for unit in PressureConverter.VALID_UNITS)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from homeassistant.components.persistent_notification import (
        Notification,
        UpdateType,
    )
    from homeassistant.core import HomeAssistant
    from psycopg import AsyncConnection
    from psycopg.rows import DictRow
    from psycopg_pool import AsyncConnectionPool

    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
        SnapshotEntity,
    )

LOGGER = logging.getLogger(__name__)

# Appliance cycle-completion threshold: <10% of baseline → treat as cycle end.
COMPLETION_THRESHOLD_PCT = 0.10  # <10% of baseline → treat as cycle completion
# Minimum baseline power to consider a completion event meaningful.  A baseline
# below this value means the appliance was in standby (not an active cycle), so
# a drop to near-zero is just "turned off", not "cycle finished".
# Typical active draw: dishwasher ~1200 W, washer ~500 W, dryer ~3000 W.
# 100 W is safely above any standby level while below any active cycle.
COMPLETION_MIN_ACTIVE_WATTS = 100.0
# Recency window: only flag completion if last_changed is within this window.
# Prevents stale-baseline false positives when an appliance has been idle for
# hours but the rolling average hasn't converged to the new resting state yet.
# Set to 3x the default evaluation interval (3 x 300 s = 900 s / 15 min).
COMPLETION_RECENCY_SECS = 900
# Minimum absolute power deviation (watts) required to fire a baseline anomaly
# on a power-class entity.  A 2.9 W → 0 W swing is 100% relative deviation but
# is purely standby-level noise.  Any swing below this threshold is suppressed
# regardless of the configured threshold_pct.
MINIMUM_POWER_DEVIATION_WATTS = 50.0

# Entities that exhibit normal high-power cycling and should be gated by the
# sustained deviation gate before firing baseline_deviation or time_of_day_anomaly
# notifications.  Distinct from _APPLIANCE_HINTS (cycle-completion detection).
#
# v1 scope: unambiguous cyclers only.  HVAC/heat/AC/water-heater hints are
# deferred because they can also indicate genuine away-energy anomalies.
#
# Matching is by whole word; see is_cyclical().
CYCLICAL_LOAD_HINTS: frozenset[str] = frozenset(
    {
        "fridge",
        "refrigerator",
        "freezer",
        "compressor",
    }
)
# An appliance that is off most of the day (kettle, microwave, washer) averages
# close to 0 W, so every ordinary use is far from its average (#1264). A power
# sensor at or above ACTIVE_POWER_WATTS in less than MOSTLY_IDLE_MAX_SHARE of
# the samples is one. The share is measured, not guessed from the name or the
# average: a dryer that runs an hour a day averages over 100 W.
# 10 W is the "off" level power_enrichment uses too.
ACTIVE_POWER_WATTS = 10.0
MOSTLY_IDLE_MAX_SHARE = 0.2
# Entity-name keywords that identify dedicated appliance circuits.  Only these
# entities qualify for completion detection; generic power sensors (UPS, fridge,
# whole-home, server rack) are intentionally excluded.
_APPLIANCE_HINTS: frozenset[str] = frozenset(
    {
        "washer",
        "dryer",
        "dishwasher",
        "washing",
        "laundry",
        "oven",
        "microwave",
        "coffee",
        "kettle",
        "toaster",
        "iron",
        "vacuum",
        "robot",
    }
)

# Baseline freshness states.
BASELINE_FRESH = "fresh"
BASELINE_STALE = "stale"
BASELINE_UNAVAILABLE = "unavailable"

# Rolling metric name written for the global time-window average.
METRIC_ROLLING_AVG = "rolling_avg"
# Share (0-1) of the samples in which a power sensor was active (#1264).
METRIC_ACTIVE_SHARE = "active_share"

# The rule templates that compare a sensor with a stored average.
AVERAGE_TEMPLATE_IDS = frozenset({"baseline_deviation", "time_of_day_anomaly"})
# Ids of the network section's counters (``snapshot["network"]["counters"]``),
# stored next to entity ids; they never collide with an entity id, which
# always carries a Home Assistant domain before its dot.
NETWORK_COUNTER_PREFIX = "network."
# Global hourly metric keyed by hour-of-day (e.g. "hourly_avg_14").
METRIC_HOURLY_PREFIX = "hourly_avg_"
# DOW (day-of-week) metric prefixes — per (DOW, hour) slot.
# Examples: "hourly_avg_5_14" = Friday 14:00 mean, "hourly_stddev_5_14" = stddev.
# DOW follows Python weekday(): 0=Monday, 6=Sunday.
# DST note: buckets use local time via dt_util.now(). The ambiguous fall-back
# hour during DST transitions double-counts one slot once per year — acceptable;
# do not "fix" by converting to UTC (would break weekly pattern separation).
METRIC_DOW_AVG_PREFIX = "hourly_avg_"  # same prefix, but with two numeric suffixes
METRIC_DOW_STD_PREFIX = "hourly_stddev_"
# Number of numeric parts in a DOW metric name (e.g. "5_14" = DOW 5, hour 14).
# Global hourly metrics have one part ("14"); DOW metrics have two ("5_14").
_DOW_METRIC_PARTS = 2

# One persistent notice instead of one per entity (#791). Each cycle adds to
# the notice until it is dismissed; it names at most this many.
_ESTABLISHED_NOTIFICATION_ID = "hga_baseline_established"
_NOTICE_MAX_LISTED = 10
_NOTICES_KEY = "home_generative_agent_baseline_notices"


@dataclass
class _BaselineNotices:
    """
    What the open established notice tells, by entity id: (name, value).

    Each cycle adds to these and re-posts the notice; dismissing the notice
    clears its entries, so an unread notice is never overwritten (#791).
    """

    established: dict[str, tuple[str, float]] = field(default_factory=dict)


@callback
def _baseline_notices(hass: HomeAssistant) -> _BaselineNotices:
    """
    Return the notice entries, kept in hass.data with their dismissal listener.

    They live exactly as long as Home Assistant's notifications: through an
    entry reload (a new updater must not overwrite an unread notice with only
    its own entries) and not past a restart. The listener is registered once,
    so a dismissal while no updater runs still clears its entries.
    """
    notices: _BaselineNotices | None = hass.data.get(_NOTICES_KEY)
    if notices is not None:
        return notices
    notices = _BaselineNotices()

    @callback
    def _on_updated(
        update_type: UpdateType, notifications: dict[str, Notification]
    ) -> None:
        if update_type != persistent_notification.UpdateType.REMOVED:
            return
        if _ESTABLISHED_NOTIFICATION_ID in notifications:
            notices.established.clear()

    # Listen before publishing the store, so no store exists without it.
    persistent_notification.async_register_callback(hass, _on_updated)
    hass.data[_NOTICES_KEY] = notices
    return notices


# DDL for the baseline table.
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS sentinel_baselines (
    entity_id       TEXT NOT NULL,
    metric          TEXT NOT NULL,
    period          TEXT NOT NULL,
    value           DOUBLE PRECISION NOT NULL,
    sample_count    INTEGER NOT NULL DEFAULT 0,
    updated_at      TIMESTAMPTZ NOT NULL,
    reference_value DOUBLE PRECISION,
    reference_at    TIMESTAMPTZ,
    PRIMARY KEY (entity_id, metric, period)
)
"""

# ALTER TABLE migrations for columns added after initial release. The
# reference columns were for a baseline drift notice that never fired and was
# removed (#807); they are kept so the table stays as every install has it.
_MIGRATE_REFERENCE_VALUE_SQL = """
ALTER TABLE sentinel_baselines
ADD COLUMN IF NOT EXISTS reference_value DOUBLE PRECISION
"""

_MIGRATE_REFERENCE_AT_SQL = """
ALTER TABLE sentinel_baselines
ADD COLUMN IF NOT EXISTS reference_at TIMESTAMPTZ
"""

# Upsert that maintains a capped EMA.
# MAX_SAMPLES (%s) caps old-count so new-sample weight stays >= 1/MAX_SAMPLES.
# Params: (entity_id, metric, period, value, updated_at, max_samples x3).
# The last three params are all MAX_SAMPLES (same value, used in LEAST expressions).
# RETURNING sample_count eliminates a post-commit SELECT per entity.
# A NaN/inf stored value (poison written before ingestion guarded non-finite
# states) would otherwise propagate through the EMA forever; the CASE arms
# restart the aggregate from the incoming finite sample instead.  In Postgres
# NaN compares equal to NaN, so the equality test is a valid NaN detector.
_UPSERT_SQL = """
INSERT INTO sentinel_baselines
    (entity_id, metric, period, value, sample_count, updated_at)
VALUES
    (%s, %s, %s, %s, 1, %s)
ON CONFLICT (entity_id, metric, period) DO UPDATE SET
    value = CASE
        WHEN sentinel_baselines.value = 'NaN'::float8
             OR abs(sentinel_baselines.value) = 'Infinity'::float8
        THEN EXCLUDED.value
        ELSE (
            sentinel_baselines.value
            * LEAST(sentinel_baselines.sample_count, %s - 1)
            + EXCLUDED.value
        ) / (LEAST(sentinel_baselines.sample_count, %s - 1) + 1)
    END,
    sample_count = CASE
        WHEN sentinel_baselines.value = 'NaN'::float8
             OR abs(sentinel_baselines.value) = 'Infinity'::float8
        THEN 1
        ELSE LEAST(sentinel_baselines.sample_count + 1, %s)
    END,
    updated_at   = EXCLUDED.updated_at
RETURNING sample_count
"""

_FRESHNESS_SQL = """
SELECT updated_at
FROM sentinel_baselines
WHERE entity_id = %s AND metric = %s AND period = %s
LIMIT 1
"""

# Fast fetch for rule evaluation — only returns entities above min_samples threshold.
_FETCH_ALL_SQL = """
SELECT entity_id, metric, value
FROM sentinel_baselines
WHERE sample_count >= %s
"""

# The network counters only (ids under NETWORK_COUNTER_PREFIX), and only
# the metrics the caller reads: the rule compares two hour buckets, not the
# 25 rows a counter carries.
_FETCH_COUNTERS_SQL = """
SELECT entity_id, metric, value
FROM sentinel_baselines
WHERE entity_id LIKE %s AND metric = ANY(%s) AND sample_count >= %s
"""

# Counter rows of clients that left: a row not refreshed for this long
# belongs to a key the router no longer reports (a visitor, a rotated
# address), and nothing else would ever delete it.
_PRUNE_COUNTERS_SQL = """
DELETE FROM sentinel_baselines
WHERE entity_id LIKE %s AND updated_at < NOW() - make_interval(days => %s)
"""
COUNTER_ROW_RETENTION_DAYS = 30

# Rich fetch for the sentinel_get_baselines service — returns all columns.
_FETCH_FULL_SQL = """
SELECT entity_id, metric, value, sample_count, updated_at
FROM sentinel_baselines
ORDER BY entity_id, metric
"""

# Seed the established set at startup: entities already above min_samples.
_FETCH_ESTABLISHED_SQL = """
SELECT DISTINCT entity_id
FROM sentinel_baselines
WHERE metric = %s AND sample_count >= %s
"""

# Power sensors that are off most of the time (#1264).
_FETCH_MOSTLY_IDLE_SQL = """
SELECT entity_id
FROM sentinel_baselines
WHERE metric = %s AND sample_count >= %s AND value < %s
"""

# Delete all baselines for a specific entity (or all entities if no filter).
_DELETE_ENTITY_SQL = """
DELETE FROM sentinel_baselines WHERE entity_id = %s
"""

_DELETE_ALL_SQL = """
DELETE FROM sentinel_baselines
"""

_DELETE_ENTITIES_SQL = """
DELETE FROM sentinel_baselines WHERE entity_id = ANY(%s)
"""

# DOW index for fast per-(entity, metric) lookups added in async_initialize().
_CREATE_DOW_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_sentinel_baselines_entity_metric
ON sentinel_baselines (entity_id, metric)
"""

# Direct upsert for DOW slots — bypasses EMA because DOW slots are sparse
# (each updated at most once per week per entity).  EMA on sparse slots
# produces interpolation artefacts; Welford's algorithm gives exact running
# mean + variance without requiring continuous data.
_DOW_UPSERT_SQL = """
INSERT INTO sentinel_baselines
    (entity_id, metric, period, value, sample_count, updated_at)
VALUES
    (%s, %s, 'dow', %s, %s, %s)
ON CONFLICT (entity_id, metric, period) DO UPDATE SET
    value        = EXCLUDED.value,
    sample_count = EXCLUDED.sample_count,
    updated_at   = EXCLUDED.updated_at
"""

# Fetch all DOW rows (both mean and stddev) — no min-samples filter because
# the blend weight formula handles sparse slots gracefully (w → 0 as count → 0).
# Also used for warm-restart reconstruction of Welford state on HA restart.
_FETCH_DOW_SQL = """
SELECT entity_id, metric, value, sample_count
FROM sentinel_baselines
WHERE period = 'dow'
"""

# Aggregate stats query for health sensor — avoids full table scan.
# Params: (metric, freshness_threshold_seconds, min_samples).
_FETCH_STATS_SQL = """
SELECT
    COUNT(DISTINCT entity_id)                                           AS entity_count,
    COUNT(*) FILTER (WHERE metric = %s
        AND EXTRACT(EPOCH FROM (NOW() - updated_at)) <= %s)             AS fresh_count,
    COUNT(*) FILTER (WHERE metric = %s
        AND EXTRACT(EPOCH FROM (NOW() - updated_at)) > %s)              AS stale_count,
    COUNT(*) FILTER (WHERE metric = %s AND sample_count < %s)  AS rules_waiting,
    MAX(updated_at)                                                     AS latest_update
FROM sentinel_baselines
WHERE entity_id NOT LIKE 'network.%%'
"""


class _UpdaterStoppedError(Exception):
    """The updater stopped during a write; its transaction rolls back (#988)."""


class SentinelBaselineUpdater:
    """
    Independent background task that maintains rolling baselines in PostgreSQL.

    Lifecycle: call ``start()`` after the pool is ready; call ``stop()`` on
    integration unload.  The updater runs independently of the main sentinel
    detection loop so that slow DB writes never delay rule evaluation.
    """

    def __init__(
        self,
        hass: HomeAssistant,
        pool: AsyncConnectionPool[AsyncConnection[DictRow]],
        options: dict[str, Any],
    ) -> None:
        """Initialise with an open psycopg connection pool."""
        self._hass = hass
        self._pool = pool
        self._options = options
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        # One-way latch set by stop(). An updater belongs to exactly one
        # config-entry setup, so once it has been stopped it must never run
        # again — see the note in start().
        self._stopped = False
        # Closed once stop() has stopped waiting (#988); see _check_open.
        self._latch = StopLatch("Sentinel baseline updater")
        # Bumped by every reset: a write that a reset overtook during its
        # commit establishes nothing (see _write_samples).
        self._reset_generation = 0
        # entity_ids that crossed MIN_SAMPLES (no re-notification on restart).
        self._established: set[str] = set()
        # In-memory Welford state for DOW slots: key = "entity_id:dow:hour",
        # value = (mean, m2, count).  m2 is the sum of squared deviations
        # (Welford's accumulator for variance).  Populated on async_initialize()
        # from DB values and updated on every _update_baselines() call.
        self._dow_state: dict[str, tuple[float, float, int]] = {}
        # The network counters the engine offered most recently (see
        # ``offer_counters``); written by the run loop at its own interval.
        self._offered_counters: dict[str, float] = {}
        self._last_counter_prune: datetime | None = None
        # Rows of router-integration sensors (skipped since the network
        # counters took their place) have been deleted this process.
        self._router_rows_pruned = False

    # ---------------------------------------------------------------------- #
    # Lifecycle
    # ---------------------------------------------------------------------- #

    async def async_initialize(self) -> None:  # noqa: PLR0912
        """Create/migrate the ``sentinel_baselines`` table and seed state."""
        try:
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(_CREATE_TABLE_SQL)
                # Idempotent migrations for columns added after initial release.
                await cur.execute(_MIGRATE_REFERENCE_VALUE_SQL)
                await cur.execute(_MIGRATE_REFERENCE_AT_SQL)
                # DOW index — fast per-(entity, metric) lookups.
                await cur.execute(_CREATE_DOW_INDEX_SQL)
                await conn.commit()
                # Seed the established set so restarts don't re-fire notifications.
                min_samples = _coerce_int(
                    self._options.get(CONF_SENTINEL_BASELINE_MIN_SAMPLES),
                    default=RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES,
                )
                await cur.execute(
                    _FETCH_ESTABLISHED_SQL, (METRIC_ROLLING_AVG, min_samples)
                )
                rows = await cur.fetchall()
                for row in rows:
                    eid = row.get("entity_id") if isinstance(row, dict) else row[0]
                    if eid:
                        self._established.add(str(eid))
                # Warm-restart Welford _dow_state from existing DB rows so that
                # historical variance is preserved across HA restarts.
                await cur.execute(_FETCH_DOW_SQL)
                dow_rows = await cur.fetchall()
                mean_rows: dict[str, dict[str, tuple[float, int]]] = {}
                std_rows: dict[str, dict[str, float]] = {}
                for row in dow_rows:
                    if isinstance(row, dict):
                        eid = str(row.get("entity_id", "") or "")
                        metric = str(row.get("metric", "") or "")
                        val = row.get("value")
                        cnt = row.get("sample_count", 0)
                    else:
                        eid, metric, val, cnt = (
                            str(row[0] or ""),
                            str(row[1] or ""),
                            row[2],
                            row[3],
                        )
                    if not eid or not metric or val is None:
                        continue
                    if not math.isfinite(float(val)):
                        # Poisoned rows written before ingestion guarded
                        # non-finite states must not re-enter Welford state.
                        continue
                    if metric.startswith(METRIC_DOW_STD_PREFIX):
                        std_rows.setdefault(eid, {})[metric] = float(val)
                    elif metric.startswith(METRIC_DOW_AVG_PREFIX):
                        # hourly_avg_{dow}_{hour} rows have two numeric suffixes
                        parts = metric[len(METRIC_DOW_AVG_PREFIX) :].split("_")
                        if (
                            len(parts) == _DOW_METRIC_PARTS
                        ):  # DOW (not global hourly_avg_{H})
                            mean_rows.setdefault(eid, {})[metric] = (
                                float(val),
                                int(cnt or 0),
                            )
                # Reconstruct _dow_state: key = "entity_id:dow:hour"
                for eid, metrics in mean_rows.items():
                    for metric, (mean_val, count) in metrics.items():
                        parts = metric[len(METRIC_DOW_AVG_PREFIX) :].split("_")
                        if len(parts) != _DOW_METRIC_PARTS:
                            continue
                        dow_str, hour_str = parts
                        std_metric = f"{METRIC_DOW_STD_PREFIX}{dow_str}_{hour_str}"
                        stddev = (std_rows.get(eid) or {}).get(std_metric, 0.0)
                        m2 = stddev**2 * max(count - 1, 0)
                        key = f"{eid}:{dow_str}:{hour_str}"
                        self._dow_state[key] = (mean_val, m2, count)
            LOGGER.debug(
                "sentinel_baselines table ready; %d baselines established; "
                "%d DOW slots warmed.",
                len(self._established),
                len(self._dow_state),
            )
        except Exception:
            LOGGER.exception(
                "Failed to initialise sentinel_baselines table; "
                "baseline updates will be skipped."
            )

    def start(self) -> None:
        """Start the background update loop."""
        # A deferred start can still be in flight when the entry unloads.
        # async_unload_entry() calls stop() and then awaits several more times,
        # and Home Assistant runs the entry's on-unload callbacks only after it
        # returns — so EVENT_HOMEASSISTANT_STARTED landing in one of those
        # windows would resurrect this instance moments before HA deletes its
        # runtime_data, leaving an orphaned updater writing baselines through a
        # pool the unload has already closed, alongside the replacement entry's
        # own updater. The listener cancel cannot close that window; the latch
        # can, because it is checked here rather than at dispatch.
        if self._stopped:
            LOGGER.debug("SentinelBaselineUpdater stopped; refusing to start.")
            return

        if self._task is not None:
            return
        self._stop_event.clear()
        self._task = self._hass.async_create_task(self._run_loop())

    async def stop(self) -> None:
        """Stop the background update loop."""
        # Latch before the not-started early return, not after: the entry that
        # never started is exactly the one whose deferred start is still armed.
        self._stopped = True

        try:
            if self._task is None:
                return
            self._stop_event.set()
            # Bounded, and a cancel of this caller gets through (#985).
            await cancel_and_wait(self._task, "Sentinel baseline updater")
            self._task = None
        finally:
            # A write left behind by the bounded wait (a stalled database
            # call released later) commits nothing beside the reloaded
            # entry's updater (#988).
            self._latch.close()

    def _check_open(self) -> None:
        """
        Raise inside a write's transaction once the updater has stopped (#988).

        The pool's connections autocommit, so each write runs in an explicit
        transaction: raising here, at its end, rolls the whole write back.
        """
        if self._latch.refuses("baseline write"):
            raise _UpdaterStoppedError

    # ---------------------------------------------------------------------- #
    # Run loop
    # ---------------------------------------------------------------------- #

    async def _run_loop(self) -> None:
        interval_minutes = _coerce_int(
            self._options.get(CONF_SENTINEL_BASELINE_UPDATE_INTERVAL_MINUTES),
            default=RECOMMENDED_SENTINEL_BASELINE_UPDATE_INTERVAL_MINUTES,
        )
        interval_seconds = interval_minutes * 60
        while not self._stop_event.is_set():
            try:
                from custom_components.home_generative_agent.snapshot.builder import (  # noqa: PLC0415
                    async_build_full_state_snapshot,
                )

                snapshot = await async_build_full_state_snapshot(self._hass)
                await self._update_baselines(snapshot)
                await self._write_offered_counters()
            except (ValueError, TypeError, KeyError, asyncio.CancelledError):
                raise
            except Exception as err:
                # A cancel the database driver turned into an error is a
                # stop, not a failed update (#985).
                if cancel_requested():
                    raise asyncio.CancelledError from err
                LOGGER.exception("Baseline update failed; will retry next cycle.")
            try:
                # No shield: a shielded wait left one waiter task behind at
                # every interval timeout until the stop.
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=interval_seconds
                )
                break  # stop_event was set
            except TimeoutError:
                continue

    # ---------------------------------------------------------------------- #
    # Baseline writes
    # ---------------------------------------------------------------------- #

    def offer_counters(self, counters: Mapping[str, Any]) -> int:
        """
        Take the network section's counters for the next baseline write.

        The engine offers them every detection cycle; nothing is written
        here (the detection cycle must not wait on the database), the run
        loop stores the latest offer at its own interval next to the
        entities. Only ``network.`` ids are kept (the per-client ones carry a
        pseudonymized key, never an address). Returns how many were kept.
        """
        values: dict[str, float] = {}
        for counter_id, raw in counters.items():
            if not str(counter_id).startswith(NETWORK_COUNTER_PREFIX):
                continue
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                continue
            value = float(raw)
            if math.isfinite(value):
                values[str(counter_id)] = value
        self._offered_counters = values
        return len(values)

    async def _write_offered_counters(self) -> None:
        """
        Store the counters offered since the last write, then prune the old.

        No establishment notice (counters are not entities, and dozens of
        clients would crowd out the entities the notice names)
        and no day-of-week rows: the usage rule reads
        the hourly profile, and the weekly rows would be 336 more per
        counter for nothing. Rows of clients that left expire after
        ``COUNTER_ROW_RETENTION_DAYS`` (once a day).
        """
        values = self._offered_counters
        if values:
            await self._write_samples(values, None, weekly=False)
        now = dt_util.utcnow()
        if self._last_counter_prune is not None and (
            now - self._last_counter_prune < timedelta(days=1)
        ):
            return
        self._last_counter_prune = now
        try:
            async with (
                self._pool.connection() as conn,
                conn.transaction(),
                conn.cursor() as cur,
            ):
                await cur.execute(
                    _PRUNE_COUNTERS_SQL,
                    (f"{NETWORK_COUNTER_PREFIX}%", COUNTER_ROW_RETENTION_DAYS),
                )
                self._check_open()
        except _UpdaterStoppedError:
            return
        except Exception:  # noqa: BLE001
            LOGGER.debug("Counter baseline prune failed; will retry tomorrow.")

    async def _update_baselines(self, snapshot: FullStateSnapshot) -> None:
        """Upsert rolling stats for all numeric entities in *snapshot*."""
        # Collect numeric entities and their current values.
        entity_values: dict[str, float] = {}
        router_entities: list[str] = []
        for entity in snapshot.get("entities", []):
            entity_id = entity.get("entity_id", "")
            if not entity_id:
                continue
            if entity.get("platform") in ROUTER_PLATFORMS:
                # A router integration's sensors are per-client figures
                # (eero creates a rate, signal, and traffic sensor for every
                # client it tracks): dozens of entities that would crowd the
                # establishment notice and drift on every poll, and whose
                # ids can carry a MAC. Their figures reach the baselines as
                # the network section's counters instead.
                router_entities.append(str(entity_id))
                continue
            try:
                value = float(str(entity.get("state", "")))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value):
                # A single 'nan'/'inf' state string would poison the rolling
                # averages permanently (NaN never compares, so downstream
                # threshold checks stop suppressing and rendering crashes).
                continue
            entity_values[entity_id] = value

        if router_entities and not self._router_rows_pruned:
            await self._prune_entity_rows(router_entities)
        if not entity_values:
            return
        await self._write_samples(entity_values, snapshot)

    async def _prune_entity_rows(self, entity_ids: list[str]) -> None:
        """
        Delete the rows of entities the updater no longer samples, once.

        Rows written before the router sensors were skipped would otherwise
        sit stale forever and count as such on the health sensor.
        """
        try:
            async with (
                self._pool.connection() as conn,
                conn.transaction(),
                conn.cursor() as cur,
            ):
                await cur.execute(_DELETE_ENTITIES_SQL, (entity_ids,))
                self._check_open()
        except _UpdaterStoppedError:
            return
        except Exception:  # noqa: BLE001
            LOGGER.debug("Could not prune router sensor baseline rows; retrying later.")
            return
        self._router_rows_pruned = True

    async def _write_samples(  # noqa: PLR0912, PLR0915
        self,
        entity_values: dict[str, float],
        snapshot: FullStateSnapshot | None,
        *,
        weekly: bool = True,
    ) -> None:
        """
        Upsert rolling, hourly, and day-of-week stats for *entity_values*.

        *snapshot* supplies the names for the establishment notice; None
        (the network counters) means no notice is raised.
        *weekly* False skips the day-of-week rows.
        """
        now = dt_util.utcnow()
        # Use local time for DOW bucket assignment so that weekday patterns align with
        # the user's actual schedule.  UTC-based bucketing would produce cross-timezone
        # artefacts (e.g. Saturday night classified as Sunday morning).
        local_now = dt_util.now()
        hour_str = str(now.hour)

        min_samples = _coerce_int(
            self._options.get(CONF_SENTINEL_BASELINE_MIN_SAMPLES),
            default=RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES,
        )
        max_samples = max(
            1,
            _coerce_int(
                self._options.get(CONF_SENTINEL_BASELINE_MAX_SAMPLES),
                default=RECOMMENDED_SENTINEL_BASELINE_MAX_SAMPLES,
            ),
        )
        weekly_patterns = weekly and bool(
            self._options.get(
                CONF_SENTINEL_BASELINE_WEEKLY_PATTERNS,
                RECOMMENDED_SENTINEL_BASELINE_WEEKLY_PATTERNS,
            )
        )

        active = _active_samples(entity_values, snapshot)

        # The write is one transaction: if it rolls back, the day-of-week
        # sums it advanced in memory go back too, or the next write would
        # store a sample the database never kept (#988 review).
        dow_before = dict(self._dow_state)
        generation = self._reset_generation
        try:
            async with (
                self._pool.connection() as conn,
                conn.transaction(),
                conn.cursor() as cur,
            ):
                # Collect sample_count from RETURNING clause — eliminates N+1 SELECTs.
                rolling_sample_counts: dict[str, int] = {}

                for entity_id, value in entity_values.items():
                    # --- rolling_avg upsert ---
                    await cur.execute(
                        _UPSERT_SQL,
                        (
                            entity_id,
                            METRIC_ROLLING_AVG,
                            "rolling",
                            value,
                            now,
                            max_samples,
                            max_samples,
                            max_samples,
                        ),
                    )
                    row = await cur.fetchone()
                    if row is not None:
                        sc = (
                            row.get("sample_count") if isinstance(row, dict) else row[0]
                        )
                        if sc is not None:
                            rolling_sample_counts[entity_id] = int(sc)

                    # --- hourly_avg upsert ---
                    hourly_metric = f"{METRIC_HOURLY_PREFIX}{hour_str}"
                    await cur.execute(
                        _UPSERT_SQL,
                        (
                            entity_id,
                            hourly_metric,
                            "hourly",
                            value,
                            now,
                            max_samples,
                            max_samples,
                            max_samples,
                        ),
                    )
                    # Discard hourly RETURNING row (not used for establishment).
                    await cur.fetchone()

                    # --- active_share upsert (power sensors only) ---
                    if entity_id in active:
                        await cur.execute(
                            _UPSERT_SQL,
                            (
                                entity_id,
                                METRIC_ACTIVE_SHARE,
                                "rolling",
                                active[entity_id],
                                now,
                                max_samples,
                                max_samples,
                                max_samples,
                            ),
                        )
                        await cur.fetchone()

                    # --- DOW (day-of-week) Welford upsert (when enabled) ---
                    if weekly_patterns:
                        dow = local_now.weekday()  # 0=Monday, 6=Sunday
                        local_hour = local_now.hour
                        dow_mean, dow_stddev = self._update_dow_welford(
                            entity_id, dow, local_hour, value
                        )
                        dow_mean_metric = f"{METRIC_DOW_AVG_PREFIX}{dow}_{local_hour}"
                        dow_std_metric = f"{METRIC_DOW_STD_PREFIX}{dow}_{local_hour}"
                        _, _, dow_count = self._dow_state[
                            f"{entity_id}:{dow}:{local_hour}"
                        ]
                        await cur.execute(
                            _DOW_UPSERT_SQL,
                            (entity_id, dow_mean_metric, dow_mean, dow_count, now),
                        )
                        await cur.execute(
                            _DOW_UPSERT_SQL,
                            (entity_id, dow_std_metric, dow_stddev, dow_count, now),
                        )

                self._check_open()

                # Check establishment crossings using RETURNING sample_count values.
                established: list[str] = []
                for entity_id, count in rolling_sample_counts.items():
                    if entity_id in self._established:
                        continue
                    if count >= min_samples:
                        established.append(entity_id)
        except _UpdaterStoppedError:
            self._dow_state = dow_before
            return
        except asyncio.CancelledError:
            self._dow_state = dow_before
            raise
        except Exception:
            self._dow_state = dow_before
            LOGGER.exception("Baseline DB write failed.")
            return
        # Only once committed: a write that rolled back establishes nothing,
        # and nor does one a reset overtook while it committed (the reset
        # deleted what it wrote).
        if self._reset_generation != generation:
            established = []
        self._established.update(established)

        # Notices go out after the commit, outside the connection. The network
        # counters (snapshot None) are established like entities but raise no
        # notice, see _write_offered_counters.
        if snapshot is None:
            return
        try:
            self._tell_notices(snapshot, entity_values, established)
        except Exception:
            LOGGER.exception("Baseline notice failed; the baselines were saved.")

    def _tell_notices(
        self,
        snapshot: FullStateSnapshot,
        entity_values: dict[str, float],
        established: list[str],
    ) -> None:
        """Add this cycle's establishments to the established notice."""
        notices = _baseline_notices(self._hass)
        names = _friendly_names(snapshot)
        # A reset can land while the write gives its connection back; an
        # entity it reset is no longer established and must not be told.
        established = [e for e in established if e in self._established]
        for entity_id in established:
            LOGGER.debug(
                "Baseline established for %s (value=%.2f).",
                entity_id,
                entity_values[entity_id],
            )
            notices.established[entity_id] = (
                names.get(entity_id, entity_id),
                entity_values[entity_id],
            )
        if established:
            self._post_established(notices)

    def _notify(self, title: str, message: str, notification_id: str) -> None:
        """
        Create or replace one persistent HA notification.

        Called directly, not through the service, so the notice and its
        entries change in the same loop step: a dismissal cannot land between
        them and have a queued create bring the dismissed notice back.
        """
        try:
            persistent_notification.async_create(
                self._hass, message, title, notification_id
            )
        except Exception:  # noqa: BLE001
            LOGGER.warning("Could not post notification %s.", notification_id)

    def _post_established(self, notices: _BaselineNotices) -> None:
        """
        Post the notice of every baseline established since it was dismissed.

        Entities that start sampling together cross the threshold together, so
        one notice per entity flooded the panel (#791). They share one notice,
        and a later cycle adds to it rather than overwriting it. The newest
        are named first, so a later one is not hidden in the count.
        """
        entries = notices.established
        if len(entries) == 1:
            name, value = next(iter(entries.values()))
            message = f"Baseline established for {name}: normal \u2248 {value:.2f}."
        else:
            lines = [
                f"- {name}: normal \u2248 {value:.2f}"
                for name, value in list(reversed(entries.values()))[:_NOTICE_MAX_LISTED]
            ]
            header = f"Baselines established for {len(entries)} entities:"
            message = "\n".join([header, *lines, *_more_line(len(entries))])
        self._notify(
            "Sentinel Baseline Established", message, _ESTABLISHED_NOTIFICATION_ID
        )

    def _forget_notices(self, entity_id: str | None) -> None:
        """
        Drop a reset baseline from the notice (every baseline when None).

        A notice left with nothing to tell is dismissed; one that still names
        other entities is posted again without the reset one.
        """
        notices = _baseline_notices(self._hass)
        entries = notices.established
        if entity_id is None:
            removed = bool(entries)
            entries.clear()
        else:
            removed = entries.pop(entity_id, None) is not None
        if not removed:
            return
        if entries:
            self._post_established(notices)
        else:
            persistent_notification.async_dismiss(
                self._hass, _ESTABLISHED_NOTIFICATION_ID
            )

    # ---------------------------------------------------------------------- #
    # DOW Welford helpers
    # ---------------------------------------------------------------------- #

    def _update_dow_welford(
        self,
        entity_id: str,
        dow: int,
        hour: int,
        new_value: float,
    ) -> tuple[float, float]:
        """
        Update Welford's online mean/variance for the given (entity, DOW, hour) slot.

        Returns ``(mean, stddev)`` after incorporating *new_value*.

        Welford's algorithm accumulates mean and M2 (sum of squared deviations)
        without storing all past values.  This is correct for sparse slots that
        update at most once per week; EMA would produce interpolation artefacts.

        The in-memory state ``_dow_state`` is the only source of M2; DB stores
        only mean, stddev, and count.  On restart, M2 is reconstructed from
        ``stddev**2 * (count - 1)`` in ``async_initialize()``.
        """
        key = f"{entity_id}:{dow}:{hour}"
        mean, m2, count = self._dow_state.get(key, (0.0, 0.0, 0))
        count += 1
        delta = new_value - mean
        mean = mean + delta / count
        delta2 = new_value - mean
        m2 = m2 + delta * delta2
        stddev = (m2 / (count - 1)) ** 0.5 if count > 1 else 0.0
        self._dow_state[key] = (mean, m2, count)
        return mean, stddev

    async def async_fetch_dow_data(
        self,
    ) -> dict[str, dict[str, tuple[float, int]]]:
        """
        Return DOW mean/stddev values and sample counts for all entities.

        Returns ``{entity_id: {metric_key: (value, count)}}``.
        No min-samples filter — the blend-weight formula handles sparse slots
        (``w = min(count / dow_min_samples, 1.0)``; w=0 ⟹ pure global mean).
        Returns an empty dict on any DB error.
        """
        try:
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(_FETCH_DOW_SQL)
                rows = await cur.fetchall()
        except Exception:  # noqa: BLE001
            LOGGER.debug("DOW baseline fetch failed; returning empty dict.")
            return {}

        result: dict[str, dict[str, tuple[float, int]]] = {}
        for row in rows:
            if isinstance(row, dict):
                entity_id = str(row.get("entity_id", "") or "")
                metric = str(row.get("metric", "") or "")
                value = row.get("value")
                count = row.get("sample_count", 0)
            else:
                entity_id, metric, value, count = (
                    str(row[0] or ""),
                    str(row[1] or ""),
                    row[2],
                    row[3],
                )
            if not entity_id or not metric or value is None:
                continue
            result.setdefault(entity_id, {})[metric] = (float(value), int(count or 0))

        LOGGER.debug("Fetched DOW baseline data for %d entities.", len(result))
        return result

    # ---------------------------------------------------------------------- #
    # Freshness query
    # ---------------------------------------------------------------------- #

    async def check_freshness(
        self,
        entity_id: str,
        metric: str = METRIC_ROLLING_AVG,
        period: str = "rolling",
    ) -> str:
        """
        Return ``"fresh"``, ``"stale"``, or ``"unavailable"``.

        ``"unavailable"`` means no baseline row exists yet.
        ``"stale"`` means the most-recent update is older than the configured
        freshness threshold.
        ``"fresh"`` means the baseline was updated within the threshold.
        """
        freshness_threshold_seconds = _coerce_int(
            self._options.get(CONF_SENTINEL_BASELINE_FRESHNESS_THRESHOLD_SECONDS),
            default=RECOMMENDED_SENTINEL_BASELINE_FRESHNESS_THRESHOLD_SECONDS,
        )

        try:
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(_FRESHNESS_SQL, (entity_id, metric, period))
                row = await cur.fetchone()
        except Exception:  # noqa: BLE001
            LOGGER.debug(
                "Baseline freshness query failed for %s/%s/%s.",
                entity_id,
                metric,
                period,
            )
            return BASELINE_UNAVAILABLE

        if row is None:
            return BASELINE_UNAVAILABLE

        updated_at = row.get("updated_at") if isinstance(row, dict) else row[0]
        if updated_at is None:
            return BASELINE_UNAVAILABLE

        now = dt_util.utcnow()
        try:
            age_seconds = (now - updated_at).total_seconds()
        except (TypeError, AttributeError):
            return BASELINE_STALE

        if age_seconds <= freshness_threshold_seconds:
            return BASELINE_FRESH
        return BASELINE_STALE

    async def async_fetch_baselines(
        self, min_samples: int | None = None
    ) -> dict[str, dict[str, float]]:
        """
        Return baseline values for entities above the min-sample threshold.

        ``{entity_id: {metric: value}}`` — used by the sentinel engine every
        detection cycle.  Entities with fewer than *min_samples* rows are
        excluded so rules don't fire on statistically insufficient data.
        Returns an empty dict on any DB error.
        """
        if min_samples is None:
            min_samples = _coerce_int(
                self._options.get(CONF_SENTINEL_BASELINE_MIN_SAMPLES),
                default=RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES,
            )
        try:
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(_FETCH_ALL_SQL, (min_samples,))
                rows = await cur.fetchall()
        except Exception:  # noqa: BLE001
            LOGGER.debug("Baseline fetch failed; returning empty baselines.")
            return {}

        result: dict[str, dict[str, float]] = {}
        for row in rows:
            if isinstance(row, dict):
                entity_id = row.get("entity_id", "")
                metric = row.get("metric", "")
                value = row.get("value")
            else:
                entity_id, metric, value = row[0], row[1], row[2]
            if not entity_id or not metric or value is None:
                continue
            result.setdefault(entity_id, {})[metric] = float(value)

        return result

    async def async_fetch_full_baselines(self) -> dict[str, dict[str, Any]] | None:
        """
        Return rich baseline data for all entities.

        ``{entity_id: {metric: {value, sample_count, updated_at, freshness}}}``
        Used by the ``sentinel_get_baselines`` service.
        Returns ``None`` on any DB error so callers can distinguish "no baselines
        yet" from "backend broken".
        """
        freshness_threshold = _coerce_int(
            self._options.get(CONF_SENTINEL_BASELINE_FRESHNESS_THRESHOLD_SECONDS),
            default=RECOMMENDED_SENTINEL_BASELINE_FRESHNESS_THRESHOLD_SECONDS,
        )
        now = dt_util.utcnow()
        try:
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(_FETCH_FULL_SQL)
                rows = await cur.fetchall()
        except Exception:
            LOGGER.warning("Full baseline fetch failed.", exc_info=True)
            return None

        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            if isinstance(row, dict):
                entity_id = row.get("entity_id", "")
                metric = row.get("metric", "")
                value = row.get("value")
                sample_count = row.get("sample_count", 0)
                updated_at = row.get("updated_at")
            else:
                entity_id, metric, value, sample_count, updated_at = (
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    row[4],
                )
            if not entity_id or not metric or value is None:
                continue
            freshness = BASELINE_UNAVAILABLE
            if updated_at is not None:
                try:
                    age = (now - updated_at).total_seconds()
                    freshness = (
                        BASELINE_FRESH if age <= freshness_threshold else BASELINE_STALE
                    )
                except (TypeError, AttributeError):
                    freshness = BASELINE_STALE
            result.setdefault(entity_id, {})[metric] = {
                "value": float(value),
                "sample_count": int(sample_count or 0),
                "updated_at": updated_at.isoformat()
                if updated_at is not None
                else None,
                "freshness": freshness,
            }

        return result

    async def async_fetch_baseline_stats(self) -> dict[str, Any] | None:
        """
        Return aggregate baseline statistics for health monitoring.

        Runs a single SQL aggregate query instead of a full table scan.
        Returns a dict with keys: entity_count, fresh_count, stale_count,
        rules_waiting, latest_update.  Returns ``None`` on any DB error so
        callers can avoid caching zeros that misrepresent the system state.
        """
        freshness_threshold = _coerce_int(
            self._options.get(CONF_SENTINEL_BASELINE_FRESHNESS_THRESHOLD_SECONDS),
            default=RECOMMENDED_SENTINEL_BASELINE_FRESHNESS_THRESHOLD_SECONDS,
        )
        min_samples = _coerce_int(
            self._options.get(CONF_SENTINEL_BASELINE_MIN_SAMPLES),
            default=RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES,
        )
        try:
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    _FETCH_STATS_SQL,
                    (
                        METRIC_ROLLING_AVG,
                        freshness_threshold,
                        METRIC_ROLLING_AVG,
                        freshness_threshold,
                        METRIC_ROLLING_AVG,
                        min_samples,
                    ),
                )
                row = await cur.fetchone()
        except Exception:
            LOGGER.warning("Baseline stats fetch failed.", exc_info=True)
            return None
        if row is None:
            return {}
        if isinstance(row, dict):
            return {
                "entity_count": int(row.get("entity_count") or 0),
                "fresh_count": int(row.get("fresh_count") or 0),
                "stale_count": int(row.get("stale_count") or 0),
                "rules_waiting": int(row.get("rules_waiting") or 0),
                "latest_update": row.get("latest_update"),
            }
        return {
            "entity_count": int(row[0] or 0),
            "fresh_count": int(row[1] or 0),
            "stale_count": int(row[2] or 0),
            "rules_waiting": int(row[3] or 0),
            "latest_update": row[4],
        }

    async def async_reset_baseline(self, entity_id: str | None) -> int:
        """
        Delete baseline rows for *entity_id* (or all rows if ``None``).

        Returns the number of rows deleted.  The entity_id must already be
        validated by the caller (``domain.object_id`` format or ``None``).
        """
        try:
            async with self._pool.connection() as conn, conn.cursor() as cur:
                if entity_id is not None:
                    await cur.execute(_DELETE_ENTITY_SQL, (entity_id,))
                else:
                    await cur.execute(_DELETE_ALL_SQL)
                deleted = cur.rowcount if cur.rowcount is not None else 0
                await conn.commit()
                self._reset_generation += 1
                # Update in-memory state only after the DB commit succeeds.
                if entity_id is not None:
                    self._established.discard(entity_id)
                else:
                    self._established.clear()
                self._forget_notices(entity_id)
        except Exception:
            LOGGER.exception("Baseline reset failed.")
            return -1
        LOGGER.info(
            "Baseline reset: deleted %d rows (entity_id=%s).", deleted, entity_id
        )
        return int(deleted)

    async def async_fetch_ready_entity_ids(self) -> list[str]:
        """
        Return entity_ids whose rolling_avg has crossed min_samples.

        Used by the sentinel engine to inject ``baseline_ready_entities`` into
        the discovery snapshot so the LLM can propose baseline rules.
        """
        min_samples = _coerce_int(
            self._options.get(CONF_SENTINEL_BASELINE_MIN_SAMPLES),
            default=RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES,
        )
        try:
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    _FETCH_ESTABLISHED_SQL, (METRIC_ROLLING_AVG, min_samples)
                )
                rows = await cur.fetchall()
        except Exception:  # noqa: BLE001
            LOGGER.debug("Could not fetch baseline-ready entity ids.")
            return []
        result = []
        for row in rows:
            eid = row.get("entity_id") if isinstance(row, dict) else row[0]
            # The network counters are not entities: discovery could propose
            # nothing over them, and their ids would only clutter its prompt.
            if eid and not str(eid).startswith(NETWORK_COUNTER_PREFIX):
                result.append(str(eid))
        return result

    async def async_fetch_mostly_idle_entity_ids(self) -> set[str]:
        """
        Return the power sensors that are off most of the time (#1264).

        Discovery proposes no statistical rule for their use while someone is
        home, since evaluation reports none. Empty on any DB error.
        """
        min_samples = _coerce_int(
            self._options.get(CONF_SENTINEL_BASELINE_MIN_SAMPLES),
            default=RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES,
        )
        try:
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    _FETCH_MOSTLY_IDLE_SQL,
                    (METRIC_ACTIVE_SHARE, min_samples, MOSTLY_IDLE_MAX_SHARE),
                )
                rows = await cur.fetchall()
        except Exception:  # noqa: BLE001
            LOGGER.debug("Could not fetch mostly idle power sensors.")
            return set()
        ids = {
            str(row.get("entity_id") if isinstance(row, dict) else row[0])
            for row in rows
        }
        # By name too, as evaluation does: a freezer may sit on "plug_7".
        idle: set[str] = set()
        for entity_id in ids:
            state = self._hass.states.get(entity_id)
            if not is_cyclical(entity_id, state.name if state else ""):
                idle.add(entity_id)
        return idle

    async def async_fetch_counter_baselines(
        self, metrics: Sequence[str], min_samples: int | None = None
    ) -> dict[str, dict[str, float]]:
        """
        Return ``{counter id: {metric: value}}`` for the network counters.

        Bounded to the ids under ``NETWORK_COUNTER_PREFIX`` and to *metrics*:
        the engine calls it every cycle for the two hour buckets the usage
        rule reads, and the all-entities fetch is only paid when dynamic
        rules need it.
        """
        if not metrics:
            return {}
        if min_samples is None:
            min_samples = _coerce_int(
                self._options.get(CONF_SENTINEL_BASELINE_MIN_SAMPLES),
                default=RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES,
            )
        try:
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    _FETCH_COUNTERS_SQL,
                    (f"{NETWORK_COUNTER_PREFIX}%", list(metrics), min_samples),
                )
                rows = await cur.fetchall()
        except Exception:  # noqa: BLE001
            LOGGER.debug("Counter baseline fetch failed; returning none.")
            return {}
        result: dict[str, dict[str, float]] = {}
        for row in rows:
            if isinstance(row, dict):
                entity_id, metric, value = (
                    row.get("entity_id", ""),
                    row.get("metric", ""),
                    row.get("value"),
                )
            else:
                entity_id, metric, value = row[0], row[1], row[2]
            if not entity_id or not metric or value is None:
                continue
            number = float(value)
            if math.isfinite(number):
                result.setdefault(str(entity_id), {})[str(metric)] = number
        return result


# ---------------------------------------------------------------------------
# Temporal deviation detector
# ---------------------------------------------------------------------------


# How far a temperature or an air pressure must be from its average to be
# unusual (#959). A percentage is wrong for both: near 0 degrees a small
# swing is a huge percentage (and a 0.0 average made every other reading
# "100%"), while air pressure near 1000 hPa never moves 50%.
INTERVAL_TEMPERATURE_DISTANCE = 10.0  # in degrees C or K; 18 in degrees F
INTERVAL_PRESSURE_DISTANCE_HPA = 15.0
# A sensor that only says "pressure" is air pressure when it reports in a
# barometer's unit and its average is in the range of the weather: a boiler
# or a tyre reports in bar, psi or kPa and a percentage suits it. A sensor
# that says "atmospheric_pressure" needs neither check, so a station at
# altitude (700 hPa unadjusted) is covered too.
_BAROMETER_UNITS = frozenset(
    {
        UnitOfPressure.HPA,
        UnitOfPressure.MBAR,
        UnitOfPressure.INHG,
        UnitOfPressure.MMHG,
    }
)
_ATMOSPHERIC_HPA = (800.0, 1100.0)


def interval_scale_distance(
    unit: str, device_class: str, baseline_value: float
) -> float | None:
    """
    Return the fixed distance that makes a reading unusual, in *unit*.

    None for every quantity a percentage suits (power, humidity, CO2, light,
    a water or tyre pressure), for a unit with another device class (``K``
    is also a light's colour temperature), and for an unknown unit.
    """
    if device_class in ("", "temperature"):
        if unit == UnitOfTemperature.CELSIUS:
            return INTERVAL_TEMPERATURE_DISTANCE
        if unit == UnitOfTemperature.FAHRENHEIT:
            return INTERVAL_TEMPERATURE_DISTANCE * 9.0 / 5.0
        if unit == UnitOfTemperature.KELVIN and device_class == "temperature":
            return INTERVAL_TEMPERATURE_DISTANCE
    if unit not in _PRESSURE_UNITS:
        return None
    is_air = device_class == "atmospheric_pressure"
    if not is_air and device_class in ("", "pressure") and unit in _BAROMETER_UNITS:
        low, high = _ATMOSPHERIC_HPA
        baseline_hpa = PressureConverter.convert(
            baseline_value, unit, UnitOfPressure.HPA
        )
        is_air = low <= baseline_hpa <= high
    if not is_air:
        return None
    return PressureConverter.convert(
        INTERVAL_PRESSURE_DISTANCE_HPA, UnitOfPressure.HPA, unit
    )


def _deviation_distance(
    params: dict[str, Any], unit: str, device_class: str, baseline_value: float
) -> float | None:
    """
    Return the fixed distance a rule is judged by, or None for a percentage.

    The rule's own ``threshold_abs`` first, for any sensor. A rule that
    carries a ``threshold_pct`` was tuned by hand (discovery never writes
    one) and keeps its percentage. Otherwise the sensor's kind decides.
    """
    raw = params.get("threshold_abs")
    own = float("nan") if isinstance(raw, bool) else _coerce_float(raw, float("nan"))
    if math.isfinite(own) and own > 0:
        return own
    if params.get("threshold_pct") is not None:
        return None
    return interval_scale_distance(unit, device_class, baseline_value)


@dataclass(frozen=True)
class RuleBaselines:
    """The stored averages and settings that dynamic rules are evaluated with."""

    baselines: dict[str, dict[str, float]]
    # None when weekday patterns are off.
    dow_data: dict[str, dict[str, tuple[float, int]]] | None
    dow_min_samples: int
    global_drift_pct: float


async def async_fetch_rule_baselines(
    updater: SentinelBaselineUpdater | None, options: Mapping[str, Any]
) -> RuleBaselines:
    """
    Return what a dynamic rule is compared with.

    The engine and the proposal preview both read it here, so a preview
    cannot leave out something the live rule uses (#1273).
    """
    baselines: dict[str, dict[str, float]] = {}
    dow_data: dict[str, dict[str, tuple[float, int]]] | None = None
    if updater is not None:
        baselines = await updater.async_fetch_baselines()
        if options.get(
            CONF_SENTINEL_BASELINE_WEEKLY_PATTERNS,
            RECOMMENDED_SENTINEL_BASELINE_WEEKLY_PATTERNS,
        ):
            dow_data = await updater.async_fetch_dow_data()
    return RuleBaselines(
        baselines=baselines,
        dow_data=dow_data,
        dow_min_samples=_coerce_int(
            options.get(CONF_SENTINEL_BASELINE_DOW_MIN_SAMPLES),
            RECOMMENDED_SENTINEL_BASELINE_DOW_MIN_SAMPLES,
        ),
        global_drift_pct=_coerce_float(
            options.get(CONF_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT),
            RECOMMENDED_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT,
        ),
    )


def has_average_to_compare(
    snapshot: FullStateSnapshot, rule: Mapping[str, Any], stored: RuleBaselines
) -> bool:
    """
    Return True when an average-based rule has an average to compare with now.

    Without one its evaluator returns no finding, which is not the same as
    the reading being ordinary.
    """
    params: Mapping[str, Any] = rule.get("params") or {}
    entity_id = str(params.get("entity_id") or "")
    metric = str(params.get("metric") or METRIC_ROLLING_AVG)
    weekday_row: tuple[float, int] | None = None
    if rule.get("template_id") == "time_of_day_anomaly":
        slot = _time_of_day_slot(snapshot)
        if slot is None:
            return False
        hour_str, dow, local_hour = slot
        metric = f"{METRIC_HOURLY_PREFIX}{hour_str}"
        weekday_row = ((stored.dow_data or {}).get(entity_id) or {}).get(
            f"{METRIC_DOW_AVG_PREFIX}{dow}_{local_hour}"
        )
    average = (stored.baselines.get(entity_id) or {}).get(metric)
    # The weekday comparison blends the two, so a poisoned (NaN/inf) value in
    # either leaves nothing to compare with.
    values = [
        value
        for value in (average, weekday_row[0] if weekday_row else None)
        if value is not None
    ]
    return bool(values) and all(math.isfinite(value) for value in values)


def _time_of_day_slot(snapshot: FullStateSnapshot) -> tuple[str, int, int] | None:
    """
    Return the snapshot's (UTC hour, local weekday, local hour), or None.

    snapshot["derived"]["now"] is always UTC (see snapshot/derived.py). Global
    hourly baselines are written by UTC hour; day-of-week baselines are
    written in local time (dt_util.now() in _write_samples), 0 = Monday.
    """
    try:
        now_dt = datetime.fromisoformat(snapshot.get("derived", {}).get("now", ""))
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=UTC)
        local_dt = dt_util.as_local(now_dt)
    except (TypeError, ValueError):
        return None
    return str(now_dt.hour), local_dt.weekday(), local_dt.hour


def evaluate_baseline_deviation(  # noqa: PLR0911, PLR0912, PLR0915
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    baselines: dict[str, dict[str, float]],
) -> list[AnomalyFinding]:
    """
    Detect when an entity's state deviates from its rolling average.

    *baselines* is a nested dict: ``{entity_id: {metric: value}}``.
    Rule params:
      ``entity_id`` — required.
      ``threshold_abs`` — a fixed distance from the average, in the
          sensor's unit, that triggers a finding in place of a percentage.
          A temperature or an air pressure with neither param is judged by
          the distance of ``interval_scale_distance``.
      ``threshold_pct`` — percentage deviation that triggers a finding
          (default 50.0).
      ``metric`` — which baseline metric to compare against
          (default ``"rolling_avg"``).

    Returns an empty list when the baseline is unavailable or no deviation.
    """
    params: dict[str, Any] = rule.get("params") or {}
    entity_id = params.get("entity_id")
    if not entity_id:
        return []

    threshold_pct = _coerce_float(params.get("threshold_pct"), default=50.0)
    metric = str(params.get("metric") or METRIC_ROLLING_AVG)

    entity_map = {e["entity_id"]: e for e in snapshot.get("entities", [])}
    entity = entity_map.get(entity_id)
    if entity is None:
        return []

    try:
        current_value = float(str(entity.get("state", "")))
    except (TypeError, ValueError):
        return []
    if not math.isfinite(current_value):
        # nan/inf poison every downstream comparison and evidence field
        # (round(inf) raises in the notifier during dispatch).
        return []

    baseline_value = (baselines.get(entity_id) or {}).get(metric)
    if baseline_value is None or not math.isfinite(baseline_value):
        # A poisoned (NaN/inf) stored baseline would defeat the threshold
        # comparison below and crash rendering during dispatch.
        return []

    _attrs: dict[str, Any] = (entity.get("attributes") or {}) if entity else {}
    _unit = str(_attrs.get("unit_of_measurement") or "")
    _device_class = str(_attrs.get("device_class") or "")

    # A temperature or an air pressure is judged by distance, not by a
    # percentage of its average (#959); so is any rule with threshold_abs.
    distance = _deviation_distance(params, _unit, _device_class, baseline_value)
    deviation_abs = abs(current_value - baseline_value)
    deviation_pct = 0.0
    if distance is not None:
        if deviation_abs < distance:
            return []
    else:
        if baseline_value == 0.0:
            # Avoid division by zero; treat any non-zero current as deviation.
            if current_value == 0.0:
                return []
            deviation_pct = 100.0
        else:
            deviation_pct = deviation_abs / abs(baseline_value) * 100.0
        if deviation_pct < threshold_pct:
            return []

    # Determine power-class and appliance-class early; both are used for the
    # standby guard and for completion detection below.
    is_power_entity = _device_class == "power" or is_power_unit(_unit)
    friendly_name = str(entity.get("friendly_name") or "").lower()
    is_appliance = is_power_entity and any(
        hint in entity_id.lower() or hint in friendly_name for hint in _APPLIANCE_HINTS
    )

    # Suppress standby-noise false positives for *appliance* circuits only.
    # A 2.9 W → 0 W swing on a washer sensor is pure noise; a 40 W UPS or
    # 30 W switch going dark is a real event worth notifying on.
    # Normalize to watts first: kW entities report values like 30.0 (kW).
    # A power sensor in a non-power unit (e.g. VA) cannot be normalized — the
    # guard is skipped (fails open) while completion detection below fails
    # closed: both directions deliberately prefer visibility (notify, keep
    # severity) over suppression when the unit is unintelligible.
    _unit_factor = watts_per_unit(_unit) if is_appliance else None
    if is_appliance and _unit_factor is not None:
        _deviation_w = abs(current_value - baseline_value) * _unit_factor
        if _deviation_w < MINIMUM_POWER_DEVIATION_WATTS:
            return []

    rule_id = str(rule.get("rule_id") or "baseline_deviation")
    evidence = {
        "rule_id": rule_id,
        "template_id": rule.get("template_id", "baseline_deviation"),
        "entity_id": entity_id,
        "friendly_name": entity.get("friendly_name") or "",
        "unit_of_measurement": _unit,
        "device_class": _device_class,
        "current_value": current_value,
        "baseline_value": baseline_value,
        # A finding by distance carries the distance and no percentage: "900%
        # above" for 1 degree against 0.1 is the misreading this replaces.
        # The percentage keys stay where they were: the alert id is a hash
        # of the evidence in this order.
        **(
            {"deviation_pct": round(deviation_pct, 2)}
            if distance is None
            else {"deviation_abs": round(deviation_abs, 4)}
        ),
        "deviation_direction": "above" if current_value > baseline_value else "below",
        **(
            {"threshold_pct": threshold_pct}
            if distance is None
            else {"threshold_abs": round(distance, 4)}
        ),
        "metric": metric,
        "last_changed": entity.get("last_changed"),
    }

    # Appliance completion detection: power-class entity whose name identifies
    # a dedicated appliance circuit (washer, dryer, dishwasher, etc.).
    # Generic power sensors (UPS, fridge, whole-home, server rack) are
    # intentionally excluded to avoid silencing real faults.
    # (is_appliance and _unit_factor already computed above for the standby
    # guard; the active-wattage floor compares in watts, so the native
    # baseline is normalized first — 1.2 kW is 1200 W, not 1.2 W.)
    if (
        is_appliance
        and _unit_factor is not None
        and baseline_value * _unit_factor >= COMPLETION_MIN_ACTIVE_WATTS
        and current_value < COMPLETION_THRESHOLD_PCT * baseline_value
    ):
        # Only treat as completion if the state changed recently.  If the
        # appliance has been idle for longer than COMPLETION_RECENCY_SECS the
        # low reading is just its resting state — not a fresh cycle end — and
        # the rolling average baseline hasn't converged yet.
        last_changed_raw = entity.get("last_changed")
        recently_changed = False
        # A lower bound ("on at least since", power enrichment could not find
        # the run's start) does not show a recent change.
        if last_changed_raw and not entity.get("last_changed_is_lower_bound"):
            try:
                last_changed_dt = dt_util.parse_datetime(str(last_changed_raw))
                if last_changed_dt is not None:
                    now_utc = dt_util.utcnow()
                    recently_changed = (now_utc - last_changed_dt) <= timedelta(
                        seconds=COMPLETION_RECENCY_SECS
                    )
            except (ValueError, TypeError):
                pass
        if recently_changed:
            evidence["is_completion"] = True

    if not evidence.get("is_completion") and _ordinary_use(
        snapshot, entity, params, baselines
    ):
        return []

    severity_raw = str(rule.get("severity") or "low")
    severity: Severity = (  # type: ignore[assignment]
        severity_raw if severity_raw in {"low", "medium", "high"} else "low"
    )
    # Override severity to low for appliance cycle completions.
    if evidence.get("is_completion"):
        severity = "low"
    confidence = _coerce_float(rule.get("confidence"), default=0.7)
    suggested_actions = rule.get("suggested_actions") or []
    # Appliance finished its cycle normally — no user action required.
    if evidence.get("is_completion"):
        suggested_actions = []
    # Exclude display-only fields from the hash so anomaly_id is stable even
    # when friendly_name is temporarily unavailable (returns "").
    anomaly_id = build_anomaly_id(rule_id, [entity_id], hashable_evidence(evidence))

    return [
        AnomalyFinding(
            anomaly_id=anomaly_id,
            type=rule_id,
            severity=severity,
            confidence=confidence,
            triggering_entities=[entity_id],
            evidence=evidence,
            suggested_actions=(
                list(suggested_actions) if isinstance(suggested_actions, list) else []
            ),
            is_sensitive=bool(rule.get("is_sensitive", False)),
        )
    ]


def evaluate_time_of_day_anomaly(  # noqa: PLR0913
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    baselines: dict[str, dict[str, float]],
    dow_data: dict[str, dict[str, tuple[float, int]]] | None = None,
    dow_min_samples: int = RECOMMENDED_SENTINEL_BASELINE_DOW_MIN_SAMPLES,
    global_drift_pct: float = RECOMMENDED_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT,
) -> list[AnomalyFinding]:
    """
    Detect when an entity's state differs from the expected hour-of-day average.

    When *dow_data* is provided and the entity has DOW baseline data, the
    expected value is a weighted blend of the DOW-hour mean and the global
    hourly mean:

        w = min(count / dow_min_samples, 1.0)
        expected = w * dow_mean + (1 - w) * global_mean

    At ``count = 0``: pure global.  At ``count >= dow_min_samples``: pure DOW.

    The anomaly threshold is entity-specific when a DOW stddev is available:

        threshold = max(dow_std * 2.0, abs(expected) * drift_pct / 100)

    Without DOW data the function falls back to the existing global-hourly
    behaviour (delegates to ``evaluate_baseline_deviation``).
    """
    params: dict[str, Any] = rule.get("params") or {}
    entity_id = params.get("entity_id")
    if not entity_id:
        return []

    slot = _time_of_day_slot(snapshot)
    if slot is None:
        return []
    hour_str, dow, local_hour = slot

    # --- DOW-blended path ---
    if dow_data is not None:
        entity_dow = dow_data.get(entity_id, {})
        dow_mean_key = f"{METRIC_DOW_AVG_PREFIX}{dow}_{local_hour}"
        dow_std_key = f"{METRIC_DOW_STD_PREFIX}{dow}_{local_hour}"

        dow_mean_entry = entity_dow.get(dow_mean_key)
        dow_std_entry = entity_dow.get(dow_std_key)

        if dow_mean_entry is not None:
            return _evaluate_dow_anomaly(
                snapshot=snapshot,
                rule=rule,
                baselines=baselines,
                entity_id=entity_id,
                hour_str=hour_str,
                dow=dow,
                local_hour=local_hour,
                dow_mean=dow_mean_entry[0],
                dow_count=dow_mean_entry[1],
                dow_std=dow_std_entry[0] if dow_std_entry is not None else None,
                dow_min_samples=dow_min_samples,
                global_drift_pct=global_drift_pct,
            )

    # --- Global-hourly fallback (no DOW data) ---
    hourly_rule = dict(rule)
    hourly_params = dict(params)
    hourly_params["metric"] = f"{METRIC_HOURLY_PREFIX}{hour_str}"
    hourly_rule["params"] = hourly_params
    if not hourly_rule.get("rule_id"):
        hourly_rule["rule_id"] = "time_of_day_anomaly"
    if not hourly_rule.get("template_id"):
        hourly_rule["template_id"] = "time_of_day_anomaly"

    return evaluate_baseline_deviation(snapshot, hourly_rule, baselines)


def _evaluate_dow_anomaly(  # noqa: PLR0913
    snapshot: FullStateSnapshot,
    rule: dict[str, Any],
    baselines: dict[str, dict[str, float]],
    entity_id: str,
    hour_str: str,
    dow: int,
    local_hour: int,
    dow_mean: float,
    dow_count: int,
    dow_std: float | None,
    dow_min_samples: int,
    global_drift_pct: float,
) -> list[AnomalyFinding]:
    """
    Compute a DOW-blended time-of-day anomaly finding.

    Called only when a DOW mean row exists for the given entity/DOW/hour.
    The blend weight is proportional to DOW observation count, so the model
    transitions smoothly from global-hourly to DOW-specific baselines as data
    accumulates.  No hard cliff at dow_min_samples.
    """
    entity_map = {e["entity_id"]: e for e in snapshot.get("entities", [])}
    entity = entity_map.get(entity_id)
    if entity is None:
        return []

    try:
        current_value = float(str(entity.get("state", "")))
    except (TypeError, ValueError):
        return []
    if not math.isfinite(current_value):
        # Same guard as evaluate_baseline_deviation: non-finite readings must
        # not reach evidence fields the notifier rounds during dispatch.
        return []

    # Global hourly mean for this hour (the fallback anchor).
    global_mean = (baselines.get(entity_id) or {}).get(
        f"{METRIC_HOURLY_PREFIX}{hour_str}"
    )
    if global_mean is None:
        global_mean = dow_mean  # no global baseline yet — use DOW mean as anchor

    # Weighted blend: w=0 ⟹ pure global; w=1 ⟹ pure DOW.
    w = min(dow_count / dow_min_samples, 1.0) if dow_min_samples > 0 else 1.0
    expected = w * dow_mean + (1.0 - w) * global_mean

    attrs: dict[str, Any] = entity.get("attributes") or {}
    unit = str(attrs.get("unit_of_measurement") or "")
    device_class = str(attrs.get("device_class") or "")
    # The floor under the spread: a share of the expected value, or for a
    # temperature or an air pressure a fixed distance (#959).
    distance = (
        _deviation_distance(rule.get("params") or {}, unit, device_class, expected)
        if math.isfinite(expected)
        else None
    )
    floor = (
        distance if distance is not None else abs(expected) * (global_drift_pct / 100.0)
    )
    # Entity-specific threshold: use DOW stddev when the slot is warm enough.
    if dow_std is not None and dow_count >= dow_min_samples and dow_std > 0.0:
        threshold = max(dow_std * 2.0, floor)
    else:
        threshold = floor

    if not math.isfinite(expected) or not math.isfinite(threshold):
        # Poisoned (NaN/inf) DOW or hourly baselines: NaN comparisons are
        # always False, so the threshold gate below would never suppress and
        # the non-finite deviation would crash rendering during dispatch.
        return []

    deviation = abs(current_value - expected)
    if deviation <= threshold or _ordinary_use(
        snapshot, entity, rule.get("params") or {}, baselines
    ):
        return []

    rule_id = str(rule.get("rule_id") or "time_of_day_anomaly")
    deviation_pct = deviation / abs(expected) * 100.0 if expected != 0.0 else 100.0
    evidence = {
        "rule_id": rule_id,
        "template_id": rule.get("template_id", "time_of_day_anomaly"),
        "entity_id": entity_id,
        "friendly_name": entity.get("friendly_name") or "",
        "unit_of_measurement": unit,
        "device_class": device_class,
        "current_value": current_value,
        "expected_value": round(expected, 4),
        "dow_mean": dow_mean,
        "global_mean": global_mean,
        "blend_weight": round(w, 4),
        "dow_count": dow_count,
        "dow_stddev": round(dow_std, 4) if dow_std is not None else None,
        "deviation": round(deviation, 4),
        # No percentage on a finding judged by distance (see above).
        **({"deviation_pct": round(deviation_pct, 2)} if distance is None else {}),
        "deviation_direction": "above" if current_value > expected else "below",
        "threshold": round(threshold, 4),
        "dow": dow,
        "hour": local_hour,
        "last_changed": entity.get("last_changed"),
    }

    severity_raw = str(rule.get("severity") or "low")
    severity: Severity = (  # type: ignore[assignment]
        severity_raw if severity_raw in {"low", "medium", "high"} else "low"
    )
    confidence = _coerce_float(rule.get("confidence"), default=0.7)
    anomaly_id = build_anomaly_id(rule_id, [entity_id], hashable_evidence(evidence))
    suggested_actions = rule.get("suggested_actions") or []

    return [
        AnomalyFinding(
            anomaly_id=anomaly_id,
            type=rule_id,
            severity=severity,
            confidence=confidence,
            triggering_entities=[entity_id],
            evidence=evidence,
            suggested_actions=(
                list(suggested_actions) if isinstance(suggested_actions, list) else []
            ),
            is_sensitive=bool(rule.get("is_sensitive", False)),
        )
    ]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def is_cyclical(entity_id: str, friendly_name: str) -> bool:
    """
    Return True if this entity is a known normal high-power cycler.

    Splits on anything but letters and digits, so ``sensor.refrigerator_power``
    gives ``{"sensor", "refrigerator", "power"}`` and "Mini-Fridge" gives
    ``{"mini", "fridge"}``.  Matching is token-exact (no substring),
    which prevents short hints from matching unrelated tokens.

    Entities matching CYCLICAL_LOAD_HINTS undergo the engine's sustained
    deviation gate before firing baseline_deviation or time_of_day_anomaly
    findings.
    """
    tokens = set(re.split(r"[\W_]+", f"{entity_id} {friendly_name}".lower()))
    return bool(tokens & CYCLICAL_LOAD_HINTS)


# Appliances a person runs and can leave on. Whole words, unlike
# _APPLIANCE_HINTS, which would find "iron" in "environment". A fridge runs
# whoever is home, and a meter or a solar inverter is no appliance.
_ATTENDED_APPLIANCE_WORDS: frozenset[str] = _APPLIANCE_HINTS | {
    "cooker",
    "cooktop",
    "drier",
    "fryer",
    "heater",
    "hob",
    "stove",
    "washingmachine",
}


def is_attended_appliance(entity_id: str, friendly_name: str) -> bool:
    """Return True if this entity is an appliance a person switches on."""
    if is_cyclical(entity_id, friendly_name):
        return False
    tokens = set(re.split(r"[\W_]+", f"{entity_id} {friendly_name}".lower()))
    return bool(tokens & _ATTENDED_APPLIANCE_WORDS)


def _active_samples(
    entity_values: Mapping[str, float], snapshot: FullStateSnapshot | None
) -> dict[str, float]:
    """Return 1.0 (active) or 0.0 (idle) for each sampled power sensor."""
    if snapshot is None:
        return {}
    active: dict[str, float] = {}
    for entity in snapshot.get("entities", []):
        entity_id = entity["entity_id"]
        if entity_id not in entity_values:
            continue
        attributes = entity.get("attributes") or {}
        unit = attributes.get("unit_of_measurement")
        if attributes.get("device_class") != "power" and not is_power_unit(unit):
            continue
        factor = watts_per_unit(unit)
        if factor is not None:
            watts = abs(entity_values[entity_id]) * factor
            active[entity_id] = 1.0 if watts >= ACTIVE_POWER_WATTS else 0.0
    return active


def _ordinary_use(
    snapshot: FullStateSnapshot,
    entity: SnapshotEntity,
    params: Mapping[str, Any],
    baselines: Mapping[str, Mapping[str, float]],
) -> bool:
    """
    Return True when a deviation is just someone using an idle appliance.

    A kettle, microwave or washer averages close to 0 W, so every use is far
    from its average (#1264). With someone home that is what the appliance is
    for. With everyone away it is still reported, and so it is by a rule tuned
    by hand (discovery writes neither threshold). A home with no person
    entity counts as occupied: nothing there can say it is empty. A fridge
    keeps its own gate, the sustained one.
    """
    share = (baselines.get(entity["entity_id"]) or {}).get(METRIC_ACTIVE_SHARE)
    if share is None or not share < MOSTLY_IDLE_MAX_SHARE:
        return False
    if any(params.get(key) is not None for key in ("threshold_pct", "threshold_abs")):
        return False
    if is_cyclical(entity["entity_id"], str(entity.get("friendly_name") or "")):
        return False
    derived = snapshot["derived"]
    return derived["anyone_home"] or not derived["people_away"]


def _friendly_names(snapshot: FullStateSnapshot) -> dict[str, str]:
    """
    Map each snapshot entity id to its friendly name, on one line.

    Whitespace runs collapse to one space, so a name with a line break cannot
    start a line of its own in a notice's list.
    """
    names: dict[str, str] = {}
    for entity in snapshot.get("entities", []):
        entity_id = entity.get("entity_id")
        if not entity_id:
            continue
        name = " ".join(str(entity.get("friendly_name") or entity_id).split())
        names[str(entity_id)] = name or str(entity_id)
    return names


def _more_line(total: int) -> list[str]:
    """Return the "and N more" line for a notice listing at most the cap."""
    if total <= _NOTICE_MAX_LISTED:
        return []
    return [f"\u2026and {total - _NOTICE_MAX_LISTED} more."]


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
