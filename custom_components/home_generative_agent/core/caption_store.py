"""Where camera captions live in the store, and how one camera's are read."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any, Final

import psycopg

from ..const import CAPTION_RETENTION_DAYS  # noqa: TID252

if TYPE_CHECKING:
    from datetime import datetime

    from psycopg import AsyncConnection
    from psycopg.rows import DictRow
    from psycopg_pool import AsyncConnectionPool

LOGGER = logging.getLogger(__name__)

CAPTION_NAMESPACE: Final = "video_analysis"
# The store matches a namespace as a text prefix (prefix LIKE 'video_analysis.
# side%'), so a read for "side" alone also returns "side_gate", and "_" in a
# camera name is itself a LIKE wildcard. Each caption therefore names its
# camera in this value field, and the recent-caption scan filters on it in
# the database, before its page limit (#706). The similarity search does not:
# see VideoAnalyzer._search_own_captions.
CAPTION_CAMERA_FIELD: Final = "camera"

# Backfill of the field into captions stored before it existed. One run per
# database (an advisory lock; any fixed number unique to it), walking the
# primary key a batch at a time and pausing as long as each batch took, so
# the database keeps about half its time for conversations and cameras.
_BACKFILL_BATCH: Final = 2000
_BACKFILL_LOCK_KEY: Final = 706_706
_BACKFILL_RETRIES: Final = 3
_BACKFILL_RETRY_BACKOFF_SEC: Final = 10.0
# A run that finds the lock held waits and looks again, so the rest is not
# stranded when the run holding it stops (its entry unloaded, retries spent).
_LOCK_WAIT_SEC: Final = 60.0
_LOCK_SQL: Final = "SELECT pg_try_advisory_lock(%(key)s) AS locked"
_UNLOCK_SQL: Final = "SELECT pg_advisory_unlock(%(key)s) AS unlocked"
# A row lock held elsewhere or a stalled statement ends the batch (retried),
# not the run's hold on its connection. One statement each: the pool prepares
# every statement, and a prepared one holds a single command.
_RUN_TIMEOUTS_SQL: Final = (
    "SET statement_timeout = '60s'",
    "SET lock_timeout = '10s'",
)
_RESET_TIMEOUTS_SQL: Final = ("RESET statement_timeout", "RESET lock_timeout")
# Every caption row; the namespace's "_" escaped so it is not a wildcard.
_CAPTION_PREFIX_PATTERN: Final = CAPTION_NAMESPACE.replace("_", r"\_") + ".%"
# substr() is 1-based: the camera starts right after "video_analysis.".
_CAMERA_START: Final = len(CAPTION_NAMESPACE) + 2

_PENDING_SQL: Final = """
    SELECT 1 AS pending FROM store
    WHERE prefix LIKE %(pattern)s AND NOT (value ? %(field)s)
      AND updated_at >= NOW() - make_interval(days => %(days)s)
    LIMIT 1
"""
_BATCH_SQL: Final = """
    WITH batch AS (
        SELECT prefix, key FROM store
        WHERE prefix LIKE %(pattern)s
          AND (prefix, key) > (%(after_prefix)s, %(after_key)s)
        ORDER BY prefix, key
        LIMIT %(batch)s
    ), updated AS (
        UPDATE store AS s
        SET value = s.value || jsonb_build_object(
            %(field)s::text, substr(s.prefix, %(start)s)
        )
        FROM batch
        WHERE s.prefix = batch.prefix AND s.key = batch.key
          AND NOT (s.value ? %(field)s)
          AND s.updated_at >= NOW() - make_interval(days => %(days)s)
        RETURNING 1
    ), last AS (
        SELECT prefix, key FROM batch ORDER BY prefix DESC, key DESC LIMIT 1
    )
    SELECT
        (SELECT count(*) FROM batch) AS seen,
        (SELECT count(*) FROM updated) AS updated,
        (SELECT prefix FROM last) AS last_prefix,
        (SELECT key FROM last) AS last_key
"""


def caption_namespace(camera: str) -> tuple[str, str]:
    """Return the store namespace a camera's captions are written under."""
    return (CAPTION_NAMESPACE, camera)


def caption_filter(camera: str, **fields: Any) -> dict[str, Any]:
    """Return the store filter that keeps one camera's captions."""
    return {CAPTION_CAMERA_FIELD: camera, **fields}


async def async_backfill_caption_cameras(
    pool: AsyncConnectionPool[AsyncConnection[DictRow]],
) -> None:
    """
    Add the camera field to captions stored without it (#706).

    The camera is the namespace's second segment (camera object ids have no
    dot), and updated_at is left as it is: it orders the newest caption
    reads. Each start first looks for a caption without the field (one scan
    of the caption rows), so captions written meanwhile by an older version
    (a downgrade then an upgrade, or another install on the same database
    still running one) are picked up by the next start. Until a caption has
    the field, its camera's recent-caption scan does not find it, so a
    repeated scene may notify once more. While another entry on the same
    database runs it, this one looks again every minute until nothing is
    left; a failure leaves the rest to the next start.
    """
    # Captions past the retention are left alone: the prune deletes them
    # (#709), so updating them first would be wasted work.
    params: dict[str, Any] = {
        "pattern": _CAPTION_PREFIX_PATTERN,
        "field": CAPTION_CAMERA_FIELD,
        "days": CAPTION_RETENTION_DAYS,
    }
    try:
        while True:
            async with pool.connection() as conn:
                total = await _async_attempt(conn, params)
            if total is not None:
                break
            LOGGER.debug("Another run is adding the camera to stored captions.")
            await asyncio.sleep(_LOCK_WAIT_SEC)
    except asyncio.CancelledError:
        raise
    except Exception:
        LOGGER.warning(
            "Could not add the camera to the stored camera captions; the next "
            "start resumes. Until then, older captions are not found by the "
            "recent-caption scan.",
            exc_info=True,
        )
        return
    if total:
        LOGGER.info("Added the camera to %s stored camera captions.", total)


async def _async_attempt(
    conn: AsyncConnection[DictRow], params: dict[str, Any]
) -> int | None:
    """
    Make one attempt on one pooled connection.

    Returns how many captions were updated (0 when none lacked the field),
    or None when another run holds the lock. The timeouts are set before
    the first statement, so a table lock held elsewhere ends the attempt
    instead of pinning the connection. The connection goes back to the pool
    only after a clean finish; any interruption (a cancel, even one landing
    while the lock is granted, or a failed statement) closes it instead, so
    no later user inherits the lock or the timeouts. The server then ends
    that session, and releases its lock, once its statement stops, which
    the timeouts bound.
    """
    finished = False
    try:
        for statement in _RUN_TIMEOUTS_SQL:
            await conn.execute(statement)
        result: int | None = 0
        if await (await conn.execute(_PENDING_SQL, params)).fetchone():
            row = await (
                await conn.execute(_LOCK_SQL, {"key": _BACKFILL_LOCK_KEY})
            ).fetchone()
            if not row or not row["locked"]:
                result = None
            else:
                try:
                    result = await _async_run_batches(conn, params)
                finally:
                    await conn.execute(_UNLOCK_SQL, {"key": _BACKFILL_LOCK_KEY})
        for statement in _RESET_TIMEOUTS_SQL:
            await conn.execute(statement)
        finished = True
        return result
    finally:
        if not finished:
            await conn.close()


async def _async_run_batches(
    conn: AsyncConnection[DictRow], params: dict[str, Any]
) -> int:
    """Walk every caption row in key order; return how many were updated."""
    after = ("", "")
    total = 0
    retries = 0
    while True:
        started = time.monotonic()
        try:
            row = await (
                await conn.execute(
                    _BATCH_SQL,
                    {
                        **params,
                        "after_prefix": after[0],
                        "after_key": after[1],
                        "batch": _BACKFILL_BATCH,
                        "start": _CAMERA_START,
                    },
                )
            ).fetchone()
        except (
            psycopg.errors.LockNotAvailable,
            psycopg.errors.QueryCanceled,
            psycopg.errors.DeadlockDetected,
            psycopg.errors.SerializationFailure,
        ):
            # A caption locked by (or deadlocked with) a live write, or a slow
            # batch: retried from the same place after a pause.
            retries += 1
            if retries > _BACKFILL_RETRIES:
                raise
            await asyncio.sleep(_BACKFILL_RETRY_BACKOFF_SEC * retries)
            continue
        retries = 0
        if not row:
            return total
        total += row["updated"]
        if row["seen"] < _BACKFILL_BATCH or row["last_prefix"] is None:
            return total
        after = (row["last_prefix"], row["last_key"])
        # As long as the batch took, so the database keeps half its time.
        await asyncio.sleep(time.monotonic() - started)


# Captions not written for CAPTION_RETENTION_DAYS are deleted (#709), with
# their vectors (store_vectors cascades). Not LangGraph's TTL sweeper: it
# deletes every expired row in one statement, which on an install that kept
# years of captions is one long delete holding the table. This walks the
# captions by primary key a batch at a time instead, one run per database.
_PRUNE_BATCH: Final = 2000
_PRUNE_MIN_BATCH: Final = 100
_PRUNE_RETRIES: Final = 3
_PRUNE_LOCK_KEY: Final = 709_709
# Above this many deleted in one run (the first run after an upgrade), the
# run is logged at INFO; the hourly runs after it at DEBUG.
_PRUNE_LOG_INFO_ABOVE: Final = 2000
_PRUNE_TIMEOUT_SQL: Final = "SET LOCAL statement_timeout = '60s'"
_PRUNE_LOCK_TIMEOUT_SQL: Final = "SET LOCAL lock_timeout = '10s'"
# One batch: the next keys in the caption namespace after the cursor, and of
# those, the ones not written for the retention. The age is checked on the
# row deleted, not only where the keys are picked, so a caption rewritten
# meanwhile (a later batch with the same key) is kept: Postgres checks the
# condition again on the row version it waited for.
_PRUNE_SQL: Final = """
    WITH batch AS (
        SELECT prefix, key FROM store
        WHERE prefix LIKE %(pattern)s
          AND (prefix, key) > (%(after_prefix)s, %(after_key)s)
        ORDER BY prefix, key
        LIMIT %(batch)s
    ), deleted AS (
        DELETE FROM store AS s USING batch
        WHERE s.prefix = batch.prefix AND s.key = batch.key
          AND s.updated_at < NOW() - make_interval(days => %(days)s)
        RETURNING 1
    ), last AS (
        SELECT prefix, key FROM batch ORDER BY prefix DESC, key DESC LIMIT 1
    )
    SELECT
        (SELECT count(*) FROM batch) AS seen,
        (SELECT count(*) FROM deleted) AS deleted,
        (SELECT prefix FROM last) AS last_prefix,
        (SELECT key FROM last) AS last_key
"""


async def async_prune_captions(
    pool: AsyncConnectionPool[AsyncConnection[DictRow]],
    days: int = CAPTION_RETENTION_DAYS,
) -> int | None:
    """
    Delete captions not written for ``days`` days; return how many (#709).

    None when another entry on the same database is pruning (an advisory
    lock): one run per database, so two entries never double the load. The
    run walks every caption by primary key, a batch at a time, each batch
    in its own transaction with its timeouts set locally, pausing as long as
    each batch took. The connection goes back to the pool only after a clean
    finish; any interruption closes it, so no later user inherits the lock.
    """
    async with pool.connection() as conn:
        clean = False
        try:
            row = await (
                await conn.execute(_LOCK_SQL, {"key": _PRUNE_LOCK_KEY})
            ).fetchone()
            if not row or not row["locked"]:
                clean = True
                return None
            try:
                total = await _async_prune_batches(conn, days)
            finally:
                await conn.execute(_UNLOCK_SQL, {"key": _PRUNE_LOCK_KEY})
            clean = True
            return total
        finally:
            if not clean:
                await conn.close()


async def _async_prune_batches(conn: AsyncConnection[DictRow], days: int) -> int:
    """
    Walk every caption in key order, deleting the old ones; return how many.

    A batch held up by a lock or a slow statement is retried from the same
    place after a pause, at half the size after a timeout (down to
    ``_PRUNE_MIN_BATCH``), so a slow store still makes progress.
    """
    after = ("", "")
    batch = _PRUNE_BATCH
    total = 0
    retries = 0
    while True:
        started = time.monotonic()
        try:
            async with conn.transaction():
                await conn.execute(_PRUNE_TIMEOUT_SQL)
                await conn.execute(_PRUNE_LOCK_TIMEOUT_SQL)
                row = await (
                    await conn.execute(
                        _PRUNE_SQL,
                        {
                            "pattern": _CAPTION_PREFIX_PATTERN,
                            "days": days,
                            "batch": batch,
                            "after_prefix": after[0],
                            "after_key": after[1],
                        },
                    )
                ).fetchone()
        except (
            psycopg.errors.LockNotAvailable,
            psycopg.errors.QueryCanceled,
            psycopg.errors.DeadlockDetected,
            psycopg.errors.SerializationFailure,
        ) as err:
            retries += 1
            if retries > _PRUNE_RETRIES:
                raise
            if isinstance(err, psycopg.errors.QueryCanceled):
                batch = max(batch // 2, _PRUNE_MIN_BATCH)
            await asyncio.sleep(
                max(time.monotonic() - started, _BACKFILL_RETRY_BACKOFF_SEC * retries)
            )
            continue
        retries = 0
        if not row:
            return total
        total += row["deleted"]
        if row["seen"] < batch or row["last_prefix"] is None:
            return total
        after = (row["last_prefix"], row["last_key"])
        await asyncio.sleep(time.monotonic() - started)


class CaptionPruner:
    """
    One prune run at a time, logging a streak of failures once (#709).

    A failed run (a database that is down) is warned about once, not every
    hour, and its recovery is logged.
    """

    def __init__(self, pool: AsyncConnectionPool[AsyncConnection[DictRow]]) -> None:
        """Prune on ``pool``."""
        self._pool = pool
        self._failing = False

    async def async_run(self) -> None:
        """Delete the captions older than the retention, logging the outcome."""
        try:
            deleted = await async_prune_captions(self._pool)
        except asyncio.CancelledError:
            raise
        except Exception:
            if not self._failing:
                LOGGER.warning(
                    "Could not delete old camera captions; retrying every hour.",
                    exc_info=True,
                )
            self._failing = True
            return
        if self._failing:
            LOGGER.info("Deleting old camera captions works again.")
        self._failing = False
        if deleted is None:
            LOGGER.debug("Another entry is deleting old camera captions.")
        elif deleted:
            LOGGER.log(
                logging.INFO if deleted > _PRUNE_LOG_INFO_ABOVE else logging.DEBUG,
                "Deleted %s camera captions older than %s days.",
                deleted,
                CAPTION_RETENTION_DAYS,
            )


# The captions a camera history question reads (#1253). Each camera's captions
# in the period, newest first, thinned to at most `cap` evenly spread across
# the period: a busy week is still covered end to end, not only its last day.
# Rank rn (1 = newest) falls in slot (rn - 1) * (cap - 1) / (total - 1),
# rounded down; the first rank in each slot is kept, so exactly `cap` rows are,
# the newest and the oldest among them.
# The camera is read from the namespace, which the analyzer writes exactly
# (video_analysis.<camera>), so captions stored before the camera field was
# backfilled are read too. One camera is matched on the whole prefix, so
# "side" never reads "side_gate" (#706). created_at, not updated_at: a caption
# rewritten under the same key keeps the time it was seen.
_HISTORY_SQL: Final = """
    WITH period AS (
        SELECT substr(prefix, %(start)s) AS camera,
               key,
               value->>'content' AS content,
               value->'notified' AS notified,
               value->'unknown_person' AS unknown_person,
               created_at,
               row_number() OVER (
                   PARTITION BY prefix ORDER BY created_at DESC, key DESC
               ) AS rn,
               count(*) OVER (PARTITION BY prefix) AS total
        FROM store
        WHERE prefix LIKE %(pattern)s
          AND (%(prefix)s::text IS NULL OR prefix = %(prefix)s::text)
          AND created_at >= %(since)s AND created_at < %(until)s
    )
    SELECT camera, key, content, notified, unknown_person, created_at, total
    FROM period
    WHERE total <= %(cap)s::int OR rn = 1
       OR ((rn - 1) * (%(cap)s::int - 1)) / NULLIF(total - 1, 0)
          > ((rn - 2) * (%(cap)s::int - 1)) / NULLIF(total - 1, 0)
    ORDER BY camera, created_at DESC
"""
_HISTORY_TIMEOUT_SQL: Final = "SET LOCAL statement_timeout = '20s'"


async def async_caption_history(
    pool: AsyncConnectionPool[AsyncConnection[DictRow]],
    *,
    since: datetime,
    until: datetime,
    cap: int,
    camera: str | None = None,
) -> list[DictRow]:
    """
    Return the captions stored between ``since`` and ``until`` (#1253).

    One row per caption kept: camera (object id), key, content, notified,
    unknown_person, created_at, and total, the number of that camera's
    captions in the period before thinning to at most ``cap``. Rows come
    grouped by camera, newest first within each. ``camera`` limits the read
    to one camera's captions.
    """
    async with pool.connection() as conn, conn.transaction():
        await conn.execute(_HISTORY_TIMEOUT_SQL)
        cur = await conn.execute(
            _HISTORY_SQL,
            {
                "start": _CAMERA_START,
                "pattern": _CAPTION_PREFIX_PATTERN,
                "prefix": (
                    None if camera is None else ".".join(caption_namespace(camera))
                ),
                "since": since,
                "until": until,
                "cap": cap,
            },
        )
        return await cur.fetchall()
