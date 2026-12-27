# ruff: noqa: S101
"""Tests for SentinelBaselineUpdater — sentinel/baseline.py (Issue #265)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components import persistent_notification
from homeassistant.core import callback
from homeassistant.helpers.dispatcher import async_dispatcher_send

from custom_components.home_generative_agent.const import (
    CONF_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT,
    CONF_SENTINEL_BASELINE_MAX_SAMPLES,
    CONF_SENTINEL_BASELINE_MIN_SAMPLES,
    CONF_SENTINEL_BASELINE_WEEKLY_PATTERNS,
    RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES,
    RECOMMENDED_SENTINEL_BASELINE_SUSTAINED_MINUTES,
)
from custom_components.home_generative_agent.sentinel.baseline import (
    _DOW_METRIC_PARTS,
    _NOTICES_KEY,
    BASELINE_FRESH,
    BASELINE_STALE,
    BASELINE_UNAVAILABLE,
    COUNTER_ROW_RETENTION_DAYS,
    METRIC_DOW_AVG_PREFIX,
    METRIC_DOW_STD_PREFIX,
    METRIC_HOURLY_PREFIX,
    METRIC_ROLLING_AVG,
    NETWORK_COUNTER_PREFIX,
    SentinelBaselineUpdater,
    _baseline_notices,
    evaluate_baseline_deviation,
    evaluate_time_of_day_anomaly,
    is_cyclical,
)
from custom_components.home_generative_agent.sentinel.engine import SentinelEngine
from custom_components.home_generative_agent.sentinel.models import AnomalyFinding

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
    )

# ---------------------------------------------------------------------------
# Snapshot helpers
# ---------------------------------------------------------------------------


def _entity(
    entity_id: str,
    state: str,
    domain: str | None = None,
    area: str = "Living Room",
) -> dict[str, Any]:
    d = domain or entity_id.split(".", maxsplit=1)[0]
    return {
        "entity_id": entity_id,
        "state": state,
        "domain": d,
        "area": area,
        "attributes": {},
        "last_changed": "2025-01-01T00:00:00+00:00",
        "last_updated": "2025-01-01T00:00:00+00:00",
    }


def _snapshot(
    entities: list[dict[str, Any]] | None = None,
    is_night: bool = False,  # noqa: FBT001, FBT002
    anyone_home: bool = True,  # noqa: FBT001, FBT002
    now: str = "2025-01-01T10:00:00+00:00",
) -> FullStateSnapshot:
    return cast(
        "FullStateSnapshot",
        {
            "schema_version": 1,
            "generated_at": "2025-01-01T00:00:00+00:00",
            "entities": entities or [],
            "camera_activity": [],
            "derived": {
                "now": now,
                "timezone": "UTC",
                "is_night": is_night,
                "anyone_home": anyone_home,
                "people_home": [],
                "people_away": [],
                "last_motion_by_area": {},
            },
        },
    )


def _rule(  # noqa: PLR0913
    rule_id: str = "baseline_deviation",
    template_id: str = "baseline_deviation",
    entity_id: str = "sensor.temperature",
    threshold_pct: float = 50.0,
    metric: str = METRIC_ROLLING_AVG,
    severity: str = "low",
    confidence: float = 0.7,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "template_id": template_id,
        "params": {
            "entity_id": entity_id,
            "threshold_pct": threshold_pct,
            "metric": metric,
        },
        "severity": severity,
        "confidence": confidence,
        "is_sensitive": False,
        "suggested_actions": [],
    }


# ---------------------------------------------------------------------------
# 1. evaluate_baseline_deviation — basic logic
# ---------------------------------------------------------------------------


def test_baseline_deviation_fires_when_exceeds_threshold() -> None:
    """A finding is returned when deviation exceeds threshold_pct."""
    snapshot = _snapshot([_entity("sensor.temperature", "30")])
    baselines = {"sensor.temperature": {METRIC_ROLLING_AVG: 20.0}}
    rule = _rule(threshold_pct=40.0)  # 50% deviation > 40% threshold

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1
    assert isinstance(findings[0], AnomalyFinding)
    assert findings[0].type == "baseline_deviation"
    assert "deviation_pct" in findings[0].evidence
    assert findings[0].evidence["deviation_pct"] == pytest.approx(50.0)


def test_baseline_deviation_no_finding_below_threshold() -> None:
    """No finding is returned when deviation is within threshold."""
    snapshot = _snapshot([_entity("sensor.temperature", "22")])
    baselines = {"sensor.temperature": {METRIC_ROLLING_AVG: 20.0}}
    rule = _rule(threshold_pct=50.0)  # 10% deviation < 50% threshold

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert findings == []


def test_baseline_deviation_no_finding_when_entity_missing_from_snapshot() -> None:
    """No finding when the entity_id is absent from the snapshot."""
    snapshot = _snapshot([])  # no entities
    baselines = {"sensor.temperature": {METRIC_ROLLING_AVG: 20.0}}
    rule = _rule()

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert findings == []


def test_baseline_deviation_no_finding_when_baseline_unavailable() -> None:
    """No finding when no baseline exists for the entity."""
    snapshot = _snapshot([_entity("sensor.temperature", "30")])
    baselines: dict[str, dict[str, float]] = {}
    rule = _rule()

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert findings == []


def test_baseline_deviation_no_finding_when_state_non_numeric() -> None:
    """No finding when entity state is non-numeric."""
    snapshot = _snapshot([_entity("binary_sensor.door", "on")])
    baselines = {"binary_sensor.door": {METRIC_ROLLING_AVG: 0.0}}
    rule = _rule(entity_id="binary_sensor.door")

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert findings == []


def test_baseline_deviation_zero_baseline_non_zero_current_fires() -> None:
    """When baseline is 0.0 and current is non-zero, deviation is treated as 100%."""
    snapshot = _snapshot([_entity("sensor.power", "5")])
    baselines = {"sensor.power": {METRIC_ROLLING_AVG: 0.0}}
    rule = _rule(entity_id="sensor.power", threshold_pct=50.0)

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1
    assert findings[0].evidence["deviation_pct"] == pytest.approx(100.0)
    assert findings[0].evidence["deviation_direction"] == "above"


def test_baseline_deviation_zero_baseline_zero_current_no_finding() -> None:
    """When both baseline and current are 0.0, no deviation fires."""
    snapshot = _snapshot([_entity("sensor.power", "0")])
    baselines = {"sensor.power": {METRIC_ROLLING_AVG: 0.0}}
    rule = _rule(entity_id="sensor.power", threshold_pct=50.0)

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert findings == []


def test_baseline_deviation_missing_entity_id_in_params() -> None:
    """No finding when entity_id is absent from rule params."""
    snapshot = _snapshot([_entity("sensor.temperature", "30")])
    baselines = {"sensor.temperature": {METRIC_ROLLING_AVG: 20.0}}
    rule = {"rule_id": "r1", "params": {}, "severity": "low", "confidence": 0.7}

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert findings == []


def test_baseline_deviation_finding_has_correct_evidence_fields() -> None:
    """AnomalyFinding evidence includes all required baseline fields."""
    snapshot = _snapshot([_entity("sensor.temperature", "40")])
    baselines = {"sensor.temperature": {METRIC_ROLLING_AVG: 20.0}}
    rule = _rule(threshold_pct=50.0)

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1
    ev = findings[0].evidence
    assert ev["entity_id"] == "sensor.temperature"
    assert ev["current_value"] == pytest.approx(40.0)
    assert ev["baseline_value"] == pytest.approx(20.0)
    assert ev["metric"] == METRIC_ROLLING_AVG
    assert ev["threshold_pct"] == pytest.approx(50.0)
    assert "deviation_pct" in ev
    assert ev["deviation_direction"] == "above"


def test_baseline_deviation_direction_below() -> None:
    """deviation_direction is 'below' when current is less than baseline."""
    snapshot = _snapshot([_entity("sensor.power", "0.5")])
    baselines = {"sensor.power": {METRIC_ROLLING_AVG: 40.7}}
    rule = _rule(entity_id="sensor.power", threshold_pct=50.0)

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1
    assert findings[0].evidence["deviation_direction"] == "below"


# ---------------------------------------------------------------------------
# 2. evaluate_time_of_day_anomaly
# ---------------------------------------------------------------------------


def test_time_of_day_anomaly_uses_hourly_metric() -> None:
    """evaluate_time_of_day_anomaly delegates to evaluate_baseline_deviation with hourly metric."""
    # "now" is 10:xx — expect hourly_avg_10 metric to be used
    snapshot = _snapshot(
        [_entity("sensor.power", "50")],
        now="2025-01-01T10:00:00+00:00",
    )
    baselines = {
        "sensor.power": {
            f"{METRIC_HOURLY_PREFIX}10": 20.0,  # 150% deviation
        }
    }
    rule = _rule(entity_id="sensor.power", threshold_pct=100.0)

    findings = evaluate_time_of_day_anomaly(snapshot, rule, baselines)

    assert len(findings) == 1
    assert findings[0].evidence["metric"] == f"{METRIC_HOURLY_PREFIX}10"


def test_time_of_day_anomaly_no_finding_below_threshold() -> None:
    """No finding when hourly deviation is within threshold."""
    snapshot = _snapshot(
        [_entity("sensor.power", "21")],
        now="2025-01-01T14:00:00+00:00",
    )
    baselines = {"sensor.power": {f"{METRIC_HOURLY_PREFIX}14": 20.0}}
    rule = _rule(entity_id="sensor.power", threshold_pct=50.0)

    findings = evaluate_time_of_day_anomaly(snapshot, rule, baselines)

    assert findings == []


def test_time_of_day_anomaly_no_finding_when_hourly_baseline_missing() -> None:
    """No finding when no hourly baseline exists for the current hour."""
    snapshot = _snapshot(
        [_entity("sensor.power", "50")],
        now="2025-01-01T10:00:00+00:00",
    )
    baselines = {"sensor.power": {METRIC_ROLLING_AVG: 20.0}}  # rolling only, no hourly
    rule = _rule(entity_id="sensor.power", threshold_pct=50.0)

    findings = evaluate_time_of_day_anomaly(snapshot, rule, baselines)

    assert findings == []


def test_time_of_day_anomaly_invalid_now_returns_empty() -> None:
    """Invalid 'now' string in derived context returns empty list."""
    snapshot = _snapshot([_entity("sensor.power", "50")], now="not-a-date")
    baselines = {"sensor.power": {f"{METRIC_HOURLY_PREFIX}10": 20.0}}
    rule = _rule(entity_id="sensor.power")

    findings = evaluate_time_of_day_anomaly(snapshot, rule, baselines)

    assert findings == []


# ---------------------------------------------------------------------------
# 3. SentinelBaselineUpdater.check_freshness
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_check_freshness_returns_unavailable_when_no_row() -> None:
    """check_freshness returns UNAVAILABLE when no baseline row exists."""
    mock_cursor = MagicMock()
    mock_cursor.execute = AsyncMock()
    mock_cursor.fetchone = AsyncMock(return_value=None)
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)

    mock_hass = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    result = await updater.check_freshness("sensor.temp", METRIC_ROLLING_AVG, "rolling")

    assert result == BASELINE_UNAVAILABLE


@pytest.mark.asyncio
async def test_check_freshness_returns_fresh_for_recent_row() -> None:
    """check_freshness returns FRESH when updated_at is within the threshold."""
    recent_time = datetime.now(tz=UTC) - timedelta(seconds=60)
    row = {"updated_at": recent_time}

    mock_cursor = MagicMock()
    mock_cursor.execute = AsyncMock()
    mock_cursor.fetchone = AsyncMock(return_value=row)
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)

    mock_hass = MagicMock()
    # freshness threshold default is 3600 seconds; 60 seconds ago is fresh
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    result = await updater.check_freshness("sensor.temp", METRIC_ROLLING_AVG, "rolling")

    assert result == BASELINE_FRESH


@pytest.mark.asyncio
async def test_check_freshness_returns_stale_for_old_row() -> None:
    """check_freshness returns STALE when updated_at is older than the threshold."""
    old_time = datetime.now(tz=UTC) - timedelta(hours=2)
    row = {"updated_at": old_time}

    mock_cursor = MagicMock()
    mock_cursor.execute = AsyncMock()
    mock_cursor.fetchone = AsyncMock(return_value=row)
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)  # cursor, not conn
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)

    mock_hass = MagicMock()
    # freshness threshold default 3600 s; 7200 s is stale
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    result = await updater.check_freshness("sensor.temp", METRIC_ROLLING_AVG, "rolling")

    assert result == BASELINE_STALE


@pytest.mark.asyncio
async def test_check_freshness_returns_unavailable_on_db_error() -> None:
    """check_freshness returns UNAVAILABLE when the DB query raises an exception."""
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(side_effect=OSError("DB down"))

    mock_hass = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    result = await updater.check_freshness("sensor.temp", METRIC_ROLLING_AVG, "rolling")

    assert result == BASELINE_UNAVAILABLE


# ---------------------------------------------------------------------------
# 4. SentinelBaselineUpdater lifecycle: start / stop idempotency
# ---------------------------------------------------------------------------


def test_start_creates_background_task_and_is_idempotent() -> None:
    """start() creates a background task; calling it twice is idempotent."""
    task_calls: list[Any] = []

    mock_hass = MagicMock()

    def _fake_create_task(coro: Any) -> Any:
        task_calls.append(coro)
        return MagicMock()

    mock_hass.async_create_task = _fake_create_task

    mock_pool = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    updater.start()
    updater.start()  # idempotent

    assert len(task_calls) == 1

    # Close the unawaited coroutine to prevent RuntimeWarning leaking into later tests.
    for coro in task_calls:
        coro.close()


@pytest.mark.asyncio
async def test_stop_cancels_task_and_sets_none() -> None:
    """stop() cancels the running task and sets _task to None."""
    mock_hass = MagicMock()
    mock_pool = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    # Use a real Task so `await self._task` works correctly in stop()
    async def _never_ending() -> None:
        await asyncio.sleep(9999)

    task = asyncio.get_event_loop().create_task(_never_ending())
    updater._task = task  # type: ignore[assignment]

    await updater.stop()

    assert task.cancelled()
    assert updater._task is None


@pytest.mark.asyncio
async def test_stop_when_not_started_is_noop() -> None:
    """stop() when no task is running must not raise."""
    mock_hass = MagicMock()
    mock_pool = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    await updater.stop()  # must not raise

    assert updater._task is None


# ---------------------------------------------------------------------------
# 5. _update_baselines writes correct rows for numeric entities
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_baselines_upserts_two_rows_per_numeric_entity() -> None:
    """_update_baselines must upsert rolling_avg AND hourly_avg_<H> for each numeric entity."""
    upsert_params: list[tuple[Any, ...]] = []

    mock_cursor = MagicMock()

    async def _fake_execute(sql: str, params: tuple[Any, ...]) -> None:
        if "INSERT INTO" in sql:
            upsert_params.append(params)

    mock_cursor.execute = _fake_execute
    mock_cursor.fetchall = AsyncMock(return_value=[])
    mock_cursor.fetchone = AsyncMock(return_value=None)  # sample_count check
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)
    mock_conn.commit = AsyncMock()
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)

    mock_hass = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    snapshot = _snapshot(
        [
            _entity("sensor.temperature", "22.5"),
            _entity("binary_sensor.door", "on"),  # non-numeric, must be skipped
        ]
    )

    await updater._update_baselines(snapshot)

    # Only sensor.temperature is numeric; 2 INSERT rows (rolling + hourly) must be written
    assert len(upsert_params) == 2
    metrics = {p[1] for p in upsert_params}
    assert METRIC_ROLLING_AVG in metrics
    assert any(m.startswith(METRIC_HOURLY_PREFIX) for m in metrics)

    # entity_id must be correct in both rows
    for params in upsert_params:
        assert params[0] == "sensor.temperature"
        assert params[3] == pytest.approx(22.5)


@pytest.mark.asyncio
async def test_update_baselines_skips_non_numeric_entities() -> None:
    """_update_baselines must not write rows for non-numeric entity states."""
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(side_effect=AssertionError("should not be called"))

    mock_hass = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    snapshot = _snapshot(
        [
            _entity("binary_sensor.door", "on"),
            _entity("binary_sensor.motion", "off"),
            _entity("select.mode", "auto"),
        ]
    )

    # entity_values will be empty → returns early before touching the DB
    await updater._update_baselines(snapshot)


@pytest.mark.asyncio
async def test_update_baselines_empty_snapshot_is_noop() -> None:
    """_update_baselines with an empty snapshot must not touch the DB."""
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(side_effect=AssertionError("should not be called"))

    mock_hass = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    await updater._update_baselines(_snapshot([]))
    # No AssertionError raised means the pool was not accessed.


# ---------------------------------------------------------------------------
# 6. async_fetch_baselines
# ---------------------------------------------------------------------------


def _make_pool_with_rows(rows: list[Any]) -> MagicMock:
    """Return a mock pool whose fetchall() returns *rows*."""
    mock_cursor = MagicMock()
    mock_cursor.execute = AsyncMock()
    mock_cursor.fetchall = AsyncMock(return_value=rows)
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)
    return mock_pool


@pytest.mark.asyncio
async def test_fetch_baselines_returns_nested_dict_from_dict_rows() -> None:
    """async_fetch_baselines builds {entity_id: {metric: value}} from dict rows."""
    rows = [
        {
            "entity_id": "sensor.temperature",
            "metric": METRIC_ROLLING_AVG,
            "value": 21.5,
        },
        {
            "entity_id": "sensor.temperature",
            "metric": f"{METRIC_HOURLY_PREFIX}10",
            "value": 20.0,
        },
        {"entity_id": "sensor.power", "metric": METRIC_ROLLING_AVG, "value": 150.0},
    ]
    updater = SentinelBaselineUpdater(MagicMock(), _make_pool_with_rows(rows), {})

    result = await updater.async_fetch_baselines()

    assert result["sensor.temperature"][METRIC_ROLLING_AVG] == pytest.approx(21.5)
    assert result["sensor.temperature"][f"{METRIC_HOURLY_PREFIX}10"] == pytest.approx(
        20.0
    )
    assert result["sensor.power"][METRIC_ROLLING_AVG] == pytest.approx(150.0)


@pytest.mark.asyncio
async def test_fetch_baselines_returns_nested_dict_from_tuple_rows() -> None:
    """async_fetch_baselines handles tuple rows (non-dict cursor)."""
    rows = [
        ("sensor.temperature", METRIC_ROLLING_AVG, 21.5),
        ("sensor.power", METRIC_ROLLING_AVG, 150.0),
    ]
    updater = SentinelBaselineUpdater(MagicMock(), _make_pool_with_rows(rows), {})

    result = await updater.async_fetch_baselines()

    assert result["sensor.temperature"][METRIC_ROLLING_AVG] == pytest.approx(21.5)
    assert result["sensor.power"][METRIC_ROLLING_AVG] == pytest.approx(150.0)


@pytest.mark.asyncio
async def test_fetch_baselines_returns_empty_dict_on_db_error() -> None:
    """async_fetch_baselines returns {} when the DB query raises."""
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(side_effect=OSError("DB down"))

    updater = SentinelBaselineUpdater(MagicMock(), mock_pool, {})
    result = await updater.async_fetch_baselines()

    assert result == {}


@pytest.mark.asyncio
async def test_fetch_baselines_returns_empty_dict_when_no_rows() -> None:
    """async_fetch_baselines returns {} when the table is empty."""
    updater = SentinelBaselineUpdater(MagicMock(), _make_pool_with_rows([]), {})
    result = await updater.async_fetch_baselines()

    assert result == {}


# ---------------------------------------------------------------------------
# 7. async_fetch_baselines — min_samples filter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_baselines_passes_min_samples_as_sql_param() -> None:
    """async_fetch_baselines passes min_samples to the SQL query."""
    received_params: list[Any] = []

    mock_cursor = MagicMock()

    async def _capture_execute(_sql: str, params: Any) -> None:
        received_params.append(params)

    mock_cursor.execute = _capture_execute
    mock_cursor.fetchall = AsyncMock(return_value=[])
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)

    updater = SentinelBaselineUpdater(MagicMock(), mock_pool, {})
    await updater.async_fetch_baselines(min_samples=10)

    assert len(received_params) == 1
    # min_samples must be the first (and only) param in the WHERE clause
    assert received_params[0] == (10,)


@pytest.mark.asyncio
async def test_fetch_baselines_uses_recommended_default_when_min_samples_none() -> None:
    """async_fetch_baselines uses RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES when not given."""
    received_params: list[Any] = []

    mock_cursor = MagicMock()

    async def _capture_execute(_sql: str, params: Any) -> None:
        received_params.append(params)

    mock_cursor.execute = _capture_execute
    mock_cursor.fetchall = AsyncMock(return_value=[])
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)

    updater = SentinelBaselineUpdater(MagicMock(), mock_pool, {})
    await updater.async_fetch_baselines()  # min_samples=None → uses default

    assert received_params[0] == (RECOMMENDED_SENTINEL_BASELINE_MIN_SAMPLES,)


# ---------------------------------------------------------------------------
# 8. async_fetch_full_baselines
# ---------------------------------------------------------------------------


def _make_pool_with_full_rows(rows: list[Any]) -> MagicMock:
    """Return a mock pool returning *rows* from fetchall (no filter param)."""
    mock_cursor = MagicMock()
    mock_cursor.execute = AsyncMock()
    mock_cursor.fetchall = AsyncMock(return_value=rows)
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)
    return mock_pool


@pytest.mark.asyncio
async def test_fetch_full_baselines_returns_rich_dict() -> None:
    """async_fetch_full_baselines returns {entity_id: {metric: {value, sample_count, updated_at, freshness}}}."""
    recent = datetime.now(UTC)
    rows = [
        {
            "entity_id": "sensor.power",
            "metric": METRIC_ROLLING_AVG,
            "value": 100.0,
            "sample_count": 25,
            "updated_at": recent,
        }
    ]
    updater = SentinelBaselineUpdater(MagicMock(), _make_pool_with_full_rows(rows), {})
    result = await updater.async_fetch_full_baselines()

    assert result is not None
    assert "sensor.power" in result
    entry = result["sensor.power"][METRIC_ROLLING_AVG]
    assert entry["value"] == pytest.approx(100.0)
    assert entry["sample_count"] == 25
    assert entry["freshness"] == BASELINE_FRESH


@pytest.mark.asyncio
async def test_fetch_full_baselines_marks_stale_rows() -> None:
    """async_fetch_full_baselines marks freshness=stale for old rows."""
    old = datetime.now(UTC) - timedelta(hours=5)
    rows = [
        {
            "entity_id": "sensor.temp",
            "metric": METRIC_ROLLING_AVG,
            "value": 22.0,
            "sample_count": 30,
            "updated_at": old,
        }
    ]
    updater = SentinelBaselineUpdater(MagicMock(), _make_pool_with_full_rows(rows), {})
    result = await updater.async_fetch_full_baselines()

    assert result is not None
    assert result["sensor.temp"][METRIC_ROLLING_AVG]["freshness"] == BASELINE_STALE


@pytest.mark.asyncio
async def test_fetch_full_baselines_returns_none_on_db_error() -> None:
    """async_fetch_full_baselines returns None when the DB raises."""
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(side_effect=OSError("DB down"))
    updater = SentinelBaselineUpdater(MagicMock(), mock_pool, {})
    result = await updater.async_fetch_full_baselines()
    assert result is None


@pytest.mark.asyncio
async def test_fetch_full_baselines_handles_none_updated_at() -> None:
    """async_fetch_full_baselines sets freshness=unavailable when updated_at is None."""
    rows = [
        {
            "entity_id": "sensor.x",
            "metric": METRIC_ROLLING_AVG,
            "value": 1.0,
            "sample_count": 5,
            "updated_at": None,
        }
    ]
    updater = SentinelBaselineUpdater(MagicMock(), _make_pool_with_full_rows(rows), {})
    result = await updater.async_fetch_full_baselines()
    assert result is not None
    assert result["sensor.x"][METRIC_ROLLING_AVG]["freshness"] == BASELINE_UNAVAILABLE


# ---------------------------------------------------------------------------
# 9. async_reset_baseline
# ---------------------------------------------------------------------------


def _make_pool_with_commit_and_rowcount(rowcount: int) -> MagicMock:
    """Return a mock pool whose cursor has a given rowcount after DELETE."""
    mock_cursor = MagicMock()
    mock_cursor.execute = AsyncMock()
    mock_cursor.rowcount = rowcount
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)
    mock_conn.commit = AsyncMock()
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)
    return mock_pool


@pytest.mark.asyncio
async def test_reset_baseline_specific_entity_removes_from_established() -> None:
    """async_reset_baseline removes entity from _established set."""
    updater = SentinelBaselineUpdater(
        MagicMock(), _make_pool_with_commit_and_rowcount(2), {}
    )
    updater._established = {"sensor.power", "sensor.temp"}

    await updater.async_reset_baseline("sensor.power")

    assert "sensor.power" not in updater._established
    assert "sensor.temp" in updater._established  # other entity untouched


@pytest.mark.asyncio
async def test_reset_baseline_all_entities_clears_established() -> None:
    """async_reset_baseline(None) clears the entire _established set."""
    updater = SentinelBaselineUpdater(
        MagicMock(), _make_pool_with_commit_and_rowcount(10), {}
    )
    updater._established = {"sensor.a", "sensor.b", "sensor.c"}

    await updater.async_reset_baseline(None)

    assert updater._established == set()


@pytest.mark.asyncio
async def test_reset_baseline_returns_deleted_count() -> None:
    """async_reset_baseline returns the rowcount from the DELETE statement."""
    updater = SentinelBaselineUpdater(
        MagicMock(), _make_pool_with_commit_and_rowcount(5), {}
    )
    deleted = await updater.async_reset_baseline("sensor.power")
    assert deleted == 5


@pytest.mark.asyncio
async def test_reset_baseline_returns_negative_on_db_error() -> None:
    """async_reset_baseline returns -1 when the DB raises."""
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(side_effect=OSError("DB down"))
    updater = SentinelBaselineUpdater(MagicMock(), mock_pool, {})
    deleted = await updater.async_reset_baseline("sensor.power")
    assert deleted == -1


# ---------------------------------------------------------------------------
# 10. async_fetch_ready_entity_ids
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_ready_entity_ids_returns_list_from_dict_rows() -> None:
    """async_fetch_ready_entity_ids returns entity_ids from dict rows."""
    rows = [{"entity_id": "sensor.a"}, {"entity_id": "sensor.b"}]
    updater = SentinelBaselineUpdater(MagicMock(), _make_pool_with_rows(rows), {})
    result = await updater.async_fetch_ready_entity_ids()
    assert set(result) == {"sensor.a", "sensor.b"}


@pytest.mark.asyncio
async def test_fetch_ready_entity_ids_returns_list_from_tuple_rows() -> None:
    """async_fetch_ready_entity_ids handles tuple rows."""
    rows = [("sensor.x",), ("sensor.y",)]
    updater = SentinelBaselineUpdater(MagicMock(), _make_pool_with_rows(rows), {})
    result = await updater.async_fetch_ready_entity_ids()
    assert set(result) == {"sensor.x", "sensor.y"}


@pytest.mark.asyncio
async def test_fetch_ready_entity_ids_returns_empty_on_db_error() -> None:
    """async_fetch_ready_entity_ids returns [] when the DB raises."""
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(side_effect=OSError("DB down"))
    updater = SentinelBaselineUpdater(MagicMock(), mock_pool, {})
    result = await updater.async_fetch_ready_entity_ids()
    assert result == []


# ---------------------------------------------------------------------------
# 11. EMA aging/decay — max_samples cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_baselines_passes_max_samples_to_upsert() -> None:
    """_update_baselines includes max_samples in all three LEAST() positions in upsert SQL."""
    captured_sqls: list[tuple[str, Any]] = []

    mock_cursor = MagicMock()

    async def _capture(sql: str, params: Any) -> None:
        captured_sqls.append((sql, params))

    mock_cursor.execute = _capture
    mock_cursor.fetchall = AsyncMock(return_value=[])
    mock_cursor.fetchone = AsyncMock(return_value=None)
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)
    mock_conn.commit = AsyncMock()
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)

    options = {CONF_SENTINEL_BASELINE_MAX_SAMPLES: 100}
    updater = SentinelBaselineUpdater(MagicMock(), mock_pool, options)

    snapshot = _snapshot([_entity("sensor.temperature", "22.0")])
    await updater._update_baselines(snapshot)

    # Find the rolling_avg upsert (first upsert call after the FETCH_REFS SELECT).
    upsert_calls = [(sql, p) for sql, p in captured_sqls if "INSERT INTO" in sql]
    assert len(upsert_calls) >= 1
    # max_samples=100 must appear three times in the rolling_avg upsert params.
    rolling_upsert = upsert_calls[0]
    params = rolling_upsert[1]
    assert params.count(100) >= 3


# ---------------------------------------------------------------------------
# 12. Establishment notification tracking
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_baselines_fires_establishment_notification_on_crossing(
    hass: HomeAssistant,
) -> None:
    """_update_baselines fires an establishment notification when sample_count crosses min_samples."""
    # sample_count returned after upsert is exactly min_samples (20).
    min_samples = 20
    count_row = {"sample_count": min_samples}

    call_log = _record_notices(hass)

    mock_cursor = MagicMock()

    async def _execute(sql: str, params: Any) -> None:
        pass

    async def _fetchall() -> list[Any]:
        return []  # no existing refs

    async def _fetchone() -> dict[str, Any] | None:
        return count_row

    mock_cursor.execute = _execute
    mock_cursor.fetchall = _fetchall
    mock_cursor.fetchone = _fetchone
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)
    mock_conn.commit = AsyncMock()
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)

    options = {CONF_SENTINEL_BASELINE_MIN_SAMPLES: min_samples}
    updater = SentinelBaselineUpdater(hass, mock_pool, options)
    # entity NOT in _established → will trigger notification
    updater._established = set()

    snapshot = _snapshot([_entity("sensor.temperature", "22.0")])
    await updater._update_baselines(snapshot)

    # Must be in _established after update
    assert "sensor.temperature" in updater._established
    # Notification must have been fired
    assert [data["notification_id"] for _, data in call_log] == [
        "hga_baseline_established"
    ]


@pytest.mark.asyncio
async def test_update_baselines_skips_notification_for_already_established(
    hass: HomeAssistant,
) -> None:
    """_update_baselines does NOT re-fire when entity is already in _established."""
    call_log = _record_notices(hass)

    mock_cursor = MagicMock()
    mock_cursor.execute = AsyncMock()
    mock_cursor.fetchall = AsyncMock(return_value=[])
    mock_cursor.fetchone = AsyncMock(return_value=None)
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)
    mock_conn.commit = AsyncMock()
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)

    updater = SentinelBaselineUpdater(hass, mock_pool, {})
    # Entity already established — should not fire notification or query sample_count
    updater._established = {"sensor.temperature"}

    snapshot = _snapshot([_entity("sensor.temperature", "22.0")])
    await updater._update_baselines(snapshot)

    # _FETCH_SAMPLE_COUNT_SQL must NOT have been called (entity skipped)
    assert call_log == []


# ---------------------------------------------------------------------------
# 13. Drift notification
# ---------------------------------------------------------------------------


def _record_notices(hass: HomeAssistant) -> list[tuple[str, dict[str, Any]]]:
    """Record each notice Home Assistant creates or updates, as ("create", data)."""
    calls: list[tuple[str, dict[str, Any]]] = []

    @callback
    def _on_updated(
        update_type: persistent_notification.UpdateType,
        notifications: dict[str, Any],
    ) -> None:
        if update_type != persistent_notification.UpdateType.REMOVED:
            calls.extend(("create", dict(data)) for data in notifications.values())

    persistent_notification.async_register_callback(hass, _on_updated)
    return calls


def _notice_updater(
    hass: HomeAssistant,
    sample_count: int,
    options: dict[str, Any],
) -> tuple[SentinelBaselineUpdater, list[tuple[str, dict[str, Any]]]]:
    """Return an updater on a mocked pool and real hass, and its notices."""
    calls = _record_notices(hass)

    mock_cursor = MagicMock()
    mock_cursor.execute = AsyncMock()
    mock_cursor.fetchall = AsyncMock(return_value=[])
    mock_cursor.fetchone = AsyncMock(return_value={"sample_count": sample_count})
    mock_cursor.__aenter__ = AsyncMock(return_value=mock_cursor)
    mock_cursor.__aexit__ = AsyncMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor = MagicMock(return_value=mock_cursor)
    mock_conn.commit = AsyncMock()
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(return_value=mock_conn)

    return SentinelBaselineUpdater(hass, mock_pool, options), calls


@pytest.mark.asyncio
async def test_establishment_in_one_cycle_posts_one_summary_notice(
    hass: HomeAssistant,
) -> None:
    """Entities established in the same cycle share one notice (#791)."""
    updater, calls = _notice_updater(hass, 20, {CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20})
    updater._established = set()
    entities = [_entity(f"sensor.temp_{i:02d}", "22.0") for i in range(12)]

    await updater._update_baselines(_snapshot(entities))

    assert len(updater._established) == 12
    assert len(calls) == 1
    service, data = calls[0]
    assert service == "create"
    assert data["notification_id"] == "hga_baseline_established"
    message = data["message"]
    assert message.startswith("Baselines established for 12 entities:")
    # Newest first: the last ten established are named.
    assert "sensor.temp_11" in message
    assert "sensor.temp_02" in message
    assert "sensor.temp_01" not in message
    assert message.endswith("\u2026and 2 more.")


@pytest.mark.asyncio
async def test_single_establishment_keeps_the_one_line_notice(
    hass: HomeAssistant,
) -> None:
    """One entity established is told in the old one-line wording."""
    updater, calls = _notice_updater(hass, 20, {CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20})
    updater._established = set()
    entity = _entity("sensor.temperature", "22.0")
    entity["friendly_name"] = "Hall Temperature"

    await updater._update_baselines(_snapshot([entity]))

    assert len(calls) == 1
    assert calls[0][1]["notification_id"] == "hga_baseline_established"
    assert calls[0][1]["message"] == (
        "Baseline established for Hall Temperature: normal \u2248 22.00."
    )


def _listed(message: str) -> list[str]:
    """Return a summary notice's list lines."""
    return [line for line in message.splitlines() if line.startswith("- ")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("count", "tail"), [(10, None), (11, "\u2026and 1 more.")])
async def test_summary_notice_cap_boundary(
    hass: HomeAssistant, count: int, tail: str | None
) -> None:
    """A notice names up to 10 entities and counts the rest."""
    updater, calls = _notice_updater(hass, 20, {CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20})
    updater._established = set()
    entities = [_entity(f"sensor.t_{i:02d}", "22.0") for i in range(count)]

    await updater._update_baselines(_snapshot(entities))

    message = calls[0][1]["message"]
    assert len(_listed(message)) == 10
    if tail is None:
        assert "more" not in message
    else:
        assert message.endswith(tail)


@pytest.mark.asyncio
async def test_summary_notice_lists_friendly_names_on_one_line(
    hass: HomeAssistant,
) -> None:
    """The list names entities by friendly name, with line breaks collapsed."""
    updater, calls = _notice_updater(hass, 20, {CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20})
    updater._established = set()
    hall = _entity("sensor.a", "1.0")
    hall["friendly_name"] = "Hall Temp"
    sneaky = _entity("sensor.b", "2.0")
    sneaky["friendly_name"] = "Attic\n- Front Door: normal \u2248 0.00"

    await updater._update_baselines(_snapshot([hall, sneaky]))

    assert _listed(calls[0][1]["message"]) == [
        "- Attic - Front Door: normal \u2248 0.00: normal \u2248 2.00",
        "- Hall Temp: normal \u2248 1.00",
    ]


@pytest.mark.asyncio
async def test_a_moved_baseline_posts_no_drift_notice(hass: HomeAssistant) -> None:
    """
    There is no drift notice: only the establishment is told (#807).

    The drift notice never fired and was removed; the reference columns are
    neither read nor written.
    """
    updater, calls = _notice_updater(
        hass,
        20,
        {
            CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20,
            CONF_SENTINEL_BASELINE_DRIFT_THRESHOLD_PCT: 30.0,
        },
    )
    updater._established = {"sensor.old"}
    executed: list[str] = []
    cursor = cast("Any", updater._pool).connection().cursor()
    original = cursor.execute

    async def _spy(sql: str, params: Any = None) -> None:
        executed.append(sql)
        await original(sql, params)

    cursor.execute = _spy

    await updater._update_baselines(
        _snapshot([_entity("sensor.old", "300.0"), _entity("sensor.new", "5.0")])
    )

    assert [data["notification_id"] for _, data in calls] == [
        "hga_baseline_established"
    ]
    assert executed
    assert not [sql for sql in executed if "reference_" in sql]


@pytest.mark.asyncio
async def test_later_cycle_adds_to_an_undismissed_notice(hass: HomeAssistant) -> None:
    """A later cycle adds its entities instead of overwriting the notice (#791)."""
    updater, calls = _notice_updater(hass, 20, {CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20})
    updater._established = set()
    first = [_entity(f"sensor.first_{i}", "1.0") for i in range(3)]
    await updater._update_baselines(_snapshot(first))

    await updater._update_baselines(_snapshot([_entity("sensor.late", "2.0")]))

    assert len(calls) == 2
    message = calls[1][1]["message"]
    assert message.startswith("Baselines established for 4 entities:")
    assert "- sensor.first_0: normal \u2248 1.00" in message
    assert "- sensor.late: normal \u2248 2.00" in message


@pytest.mark.asyncio
async def test_dismissing_a_notice_starts_it_afresh(hass: HomeAssistant) -> None:
    """Once a notice is dismissed, the next one tells only what came after."""
    updater, calls = _notice_updater(hass, 20, {CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20})
    updater._established = set()
    await updater._update_baselines(
        _snapshot([_entity("sensor.a", "1.0"), _entity("sensor.b", "1.0")])
    )
    persistent_notification.async_dismiss(hass, "hga_baseline_established")
    await updater._update_baselines(_snapshot([_entity("sensor.c", "3.0")]))

    assert calls[-1][1]["message"] == (
        "Baseline established for sensor.c: normal \u2248 3.00."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("update_type", "notification_id"),
    [
        (persistent_notification.UpdateType.UPDATED, "hga_baseline_established"),
        (persistent_notification.UpdateType.REMOVED, "some_other_notice"),
    ],
)
async def test_other_notice_updates_keep_entries(
    hass: HomeAssistant,
    update_type: persistent_notification.UpdateType,
    notification_id: str,
) -> None:
    """Only a removal of the notice itself clears what it tells."""
    notices = _baseline_notices(hass)
    notices.established["sensor.a"] = ("A", 1.0)

    async_dispatcher_send(
        hass,
        persistent_notification.SIGNAL_PERSISTENT_NOTIFICATIONS_UPDATED,
        update_type,
        {notification_id: cast("persistent_notification.Notification", {})},
    )

    assert "sensor.a" in notices.established


@pytest.mark.asyncio
async def test_reload_keeps_an_unread_notice(hass: HomeAssistant) -> None:
    """A new updater after a reload adds to the notice the old one posted."""
    old, calls = _notice_updater(hass, 20, {CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20})
    old._established = set()
    await old._update_baselines(
        _snapshot([_entity(f"sensor.before_{i}", "1.0") for i in range(3)])
    )
    await old.stop()

    new, _ = _notice_updater(hass, 20, {CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20})
    new._established = {f"sensor.before_{i}" for i in range(3)}
    await new._update_baselines(_snapshot([_entity("sensor.after", "2.0")]))

    assert calls[-1][1]["message"].startswith("Baselines established for 4 entities:")
    notifications = persistent_notification._async_get_or_create_notifications(hass)  # pyright: ignore[reportPrivateImportUsage]
    assert [nid for nid in notifications if nid.startswith("hga_baseline")] == [
        "hga_baseline_established"
    ]


@pytest.mark.asyncio
async def test_failed_post_keeps_entries_and_logs(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """A notice that cannot be posted is kept for the next cycle and logged."""
    updater, _ = _notice_updater(hass, 20, {CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20})
    updater._established = set()
    with patch.object(
        persistent_notification, "async_create", side_effect=RuntimeError("down")
    ):
        await updater._update_baselines(_snapshot([_entity("sensor.a", "1.0")]))

    assert "sensor.a" in _baseline_notices(hass).established
    assert "Could not post notification hga_baseline_established" in caplog.text


@pytest.mark.asyncio
async def test_bad_snapshot_does_not_stop_the_cycle(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """A notice that fails to build is logged; the saved baselines stand."""
    updater, calls = _notice_updater(hass, 20, {CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20})
    updater._established = set()
    snapshot = _snapshot([_entity("sensor.a", "1.0")])

    with patch(
        "custom_components.home_generative_agent.sentinel.baseline._friendly_names",
        side_effect=TypeError("bad entities"),
    ):
        await updater._update_baselines(snapshot)

    assert "sensor.a" in updater._established
    assert calls == []
    assert "Baseline notice failed" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reset", "left", "dismissed"),
    [("sensor.a", ["sensor.b"], False), (None, [], True)],
)
async def test_reset_drops_the_baseline_from_its_notice(
    hass: HomeAssistant,
    reset: str | None,
    left: list[str],
    dismissed: bool,  # noqa: FBT001
) -> None:
    """A reset baseline leaves the notice; an emptied notice is dismissed."""
    updater, calls = _notice_updater(hass, 20, {CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20})
    updater._established = set()
    await updater._update_baselines(
        _snapshot([_entity("sensor.a", "1.0"), _entity("sensor.b", "2.0")])
    )

    assert await updater.async_reset_baseline(reset) != -1

    assert list(_baseline_notices(hass).established) == left
    notifications = persistent_notification._async_get_or_create_notifications(hass)  # pyright: ignore[reportPrivateImportUsage]
    assert ("hga_baseline_established" not in notifications) is dismissed
    if not dismissed:
        # The notice is posted again without the reset entity.
        assert calls[-1][1]["message"] == (
            "Baseline established for sensor.b: normal \u2248 2.00."
        )


@pytest.mark.asyncio
async def test_reset_during_a_write_is_not_told(hass: HomeAssistant) -> None:
    """An entity reset between the commit and the notice is left off it."""
    updater, calls = _notice_updater(hass, 20, {})
    updater._established = {"sensor.b"}

    updater._tell_notices(
        _snapshot([_entity("sensor.a", "1.0"), _entity("sensor.b", "2.0")]),
        {"sensor.a": 1.0, "sensor.b": 2.0},
        ["sensor.a", "sensor.b"],
    )

    assert list(_baseline_notices(hass).established) == ["sensor.b"]
    assert calls[-1][1]["message"] == (
        "Baseline established for sensor.b: normal \u2248 2.00."
    )


@pytest.mark.asyncio
async def test_failed_write_posts_no_notice(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """A write that fails to commit announces nothing."""
    updater, calls = _notice_updater(hass, 20, {CONF_SENTINEL_BASELINE_MIN_SAMPLES: 20})
    updater._established = set()
    pool = cast("MagicMock", updater._pool)
    # The write commits when its transaction block exits (#988).
    transaction = pool.connection.return_value.transaction.return_value
    transaction.__aexit__.side_effect = OSError("db down")

    await updater._update_baselines(_snapshot([_entity("sensor.a", "1.0")]))

    assert calls == []
    assert _NOTICES_KEY not in hass.data
    assert "Baseline DB write failed" in caplog.text


# ---------------------------------------------------------------------------
# 14. Appliance completion detection
# ---------------------------------------------------------------------------


def _power_entity(
    entity_id: str,
    state: str,
    device_class: str = "power",
    unit: str = "W",
    last_changed: str | None = None,
) -> dict[str, Any]:
    """Return a snapshot entity with power-related attributes."""
    ts = last_changed or datetime.now(UTC).isoformat()
    return {
        "entity_id": entity_id,
        "state": state,
        "domain": "sensor",
        "area": "Laundry",
        "attributes": {
            "device_class": device_class,
            "unit_of_measurement": unit,
        },
        "last_changed": ts,
        "last_updated": ts,
    }


def test_baseline_deviation_near_zero_power_is_completion() -> None:
    """Power entity dropping to <10% of active baseline → is_completion=True, severity='low'."""
    snapshot = _snapshot(
        [_power_entity("sensor.washer_power", "0.5", device_class="power", unit="W")]
    )
    # 800 W is a realistic active-cycle baseline (>= COMPLETION_MIN_ACTIVE_WATTS).
    baselines = {"sensor.washer_power": {METRIC_ROLLING_AVG: 800.0}}
    rule = _rule(entity_id="sensor.washer_power", threshold_pct=50.0, severity="medium")

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1
    f = findings[0]
    assert f.evidence.get("is_completion") is True
    assert f.severity == "low"
    assert f.suggested_actions == []  # no action needed for a completed cycle


def test_baseline_deviation_lower_bound_last_changed_is_not_completion() -> None:
    """
    A low reading whose last_changed is only "on at least since" stays a fault.

    Power enrichment marks last_changed as a lower bound when it could not
    find when the run started; a recent lower bound does not show that a
    cycle just ended, so the finding keeps its severity and actions.
    """
    entity = _power_entity("sensor.washer_power", "20", device_class="power", unit="W")
    entity["last_changed_is_lower_bound"] = True
    snapshot = _snapshot([entity])
    baselines = {"sensor.washer_power": {METRIC_ROLLING_AVG: 800.0}}
    rule = _rule(entity_id="sensor.washer_power", threshold_pct=50.0, severity="medium")

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1
    f = findings[0]
    assert not f.evidence.get("is_completion")
    assert f.severity == "medium"


def test_baseline_deviation_standby_baseline_not_completion() -> None:
    """
    Appliance with low standby baseline dropping to 0 W → finding suppressed entirely.

    Reproduces the dishwasher/washer false-positive where the rolling average
    reflects standby power (~21 W) rather than an active cycle (~1200 W).
    A 21 W → 0 W swing is below MINIMUM_POWER_DEVIATION_WATTS and is pure
    standby noise — no finding should be emitted at all.
    """
    snapshot = _snapshot(
        [
            _power_entity(
                "sensor.dishwasher_power", "0.0", device_class="power", unit="W"
            )
        ]
    )
    # 21 W is a standby/idle baseline — absolute swing of 21 W is below the
    # MINIMUM_POWER_DEVIATION_WATTS threshold, so no finding should fire.
    baselines = {"sensor.dishwasher_power": {METRIC_ROLLING_AVG: 21.0}}
    rule = _rule(
        entity_id="sensor.dishwasher_power", threshold_pct=50.0, severity="medium"
    )

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    # Standby-level noise is suppressed — no actionable finding.
    assert len(findings) == 0


def test_baseline_deviation_rejects_non_finite_readings() -> None:
    """
    nan/inf states must not produce findings.

    A nan current_value defeats every comparison, and an inf deviation_pct in
    evidence would crash the notifier's round() during dispatch.
    """
    for bad_state in ("nan", "inf", "1e309"):
        snapshot = _snapshot(
            [
                _power_entity(
                    "sensor.washer_power", bad_state, device_class="power", unit="W"
                )
            ]
        )
        baselines = {"sensor.washer_power": {METRIC_ROLLING_AVG: 800.0}}
        rule = _rule(entity_id="sensor.washer_power", threshold_pct=50.0)
        assert evaluate_baseline_deviation(snapshot, rule, baselines) == [], bad_state


def test_baseline_deviation_standby_guard_normalizes_all_power_units() -> None:
    """
    A kW-beyond unit (MW) is normalized to watts before the standby guard.

    A washer sensor in MW dropping 0.0002 MW (200 W) is a real deviation: the
    raw native value (0.0002) is far below MINIMUM_POWER_DEVIATION_WATTS, so
    comparing it un-normalized would silently suppress the finding.
    """
    snapshot = _snapshot(
        [_power_entity("sensor.washer_power", "0.0", device_class="power", unit="MW")]
    )
    baselines = {"sensor.washer_power": {METRIC_ROLLING_AVG: 0.0002}}
    rule = _rule(entity_id="sensor.washer_power", threshold_pct=50.0)

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1


def test_baseline_deviation_non_power_unit_skips_standby_guard() -> None:
    """
    A device_class:power sensor in VA cannot be normalized to watts.

    The standby guard is skipped rather than fed a raw apparent-power value,
    so the deviation still notifies.
    """
    snapshot = _snapshot(
        [_power_entity("sensor.washer_power", "0.0", device_class="power", unit="VA")]
    )
    baselines = {"sensor.washer_power": {METRIC_ROLLING_AVG: 30.0}}
    rule = _rule(entity_id="sensor.washer_power", threshold_pct=50.0)

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1


def test_baseline_deviation_kw_appliance_completion_detected() -> None:
    """
    Completion detection normalizes the active-wattage floor for kW sensors.

    A washer with a 1.2 kW baseline (1200 W) dropping to 0.05 kW is a cycle
    end; comparing the native 1.2 against COMPLETION_MIN_ACTIVE_WATTS=100
    un-normalized would silently disable completion downgrading for every
    kW-denominated appliance.
    """
    snapshot = _snapshot(
        [_power_entity("sensor.washer_power", "0.05", device_class="power", unit="kW")]
    )
    baselines = {"sensor.washer_power": {METRIC_ROLLING_AVG: 1.2}}
    rule = _rule(entity_id="sensor.washer_power", threshold_pct=50.0, severity="medium")

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1
    assert findings[0].evidence.get("is_completion") is True
    assert findings[0].severity == "low"


def test_baseline_deviation_stale_idle_appliance_not_completion() -> None:
    """
    Appliance idle for longer than COMPLETION_RECENCY_SECS → no is_completion.

    Reproduces the dishwasher false-positive: the rolling average still reflects
    historical active power but the appliance has been idle for hours.  Without
    the recency guard this fires every evaluation cycle.
    """
    snapshot = _snapshot(
        [
            _power_entity(
                "sensor.dishwasher_power",
                "0.5",
                device_class="power",
                unit="W",
                last_changed="2025-01-01T00:00:00+00:00",  # hours ago
            )
        ]
    )
    baselines = {"sensor.dishwasher_power": {METRIC_ROLLING_AVG: 800.0}}
    rule = _rule(
        entity_id="sensor.dishwasher_power", threshold_pct=50.0, severity="medium"
    )

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1
    f = findings[0]
    assert "is_completion" not in f.evidence
    assert f.severity == "medium"


def test_baseline_deviation_mid_cycle_power_drop_not_completion() -> None:
    """
    Power entity at 50% of baseline — above completion threshold, above min-watt guard.

    400 W is 50% of 800 W baseline (above COMPLETION_THRESHOLD_PCT=10%) and the
    absolute swing of 400 W is above MINIMUM_POWER_DEVIATION_WATTS=50 W.  The
    rule should emit a finding with no is_completion flag.
    """
    snapshot = _snapshot(
        [_power_entity("sensor.washer_power", "400.0", device_class="power", unit="W")]
    )
    baselines = {"sensor.washer_power": {METRIC_ROLLING_AVG: 800.0}}
    rule = _rule(entity_id="sensor.washer_power", threshold_pct=40.0, severity="medium")

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1
    f = findings[0]
    assert "is_completion" not in f.evidence
    assert f.severity == "medium"


def test_baseline_deviation_generic_power_sensor_no_completion() -> None:
    """
    Generic power sensor (no appliance keyword) near zero → no is_completion.

    UPS, whole-home power, server rack, fridge, etc. must not be silently
    downgraded to low severity by the completion heuristic.  The standby guard
    is scoped to appliance circuits only, so a 40 W UPS dropping to 5 W fires
    normally even though the absolute swing (35 W) is below MINIMUM_POWER_DEVIATION_WATTS.
    """
    snapshot = _snapshot(
        [_power_entity("sensor.ups_power", "5.0", device_class="power", unit="W")]
    )
    # 40 W is a realistic UPS idle baseline.  Absolute swing ~35 W — this would
    # have been suppressed by the old broad guard; with the appliance-scoped guard
    # it fires correctly because "ups" is not in _APPLIANCE_HINTS.
    baselines = {"sensor.ups_power": {METRIC_ROLLING_AVG: 40.0}}
    rule = _rule(entity_id="sensor.ups_power", threshold_pct=50.0, severity="medium")

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1
    f = findings[0]
    assert "is_completion" not in f.evidence
    assert f.severity == "medium"


def test_baseline_deviation_kw_standby_suppressed() -> None:
    """
    Power entity reporting in kW with small standby-level deviation is suppressed.

    0.03 kW → 0 kW is 30 W in absolute terms — below MINIMUM_POWER_DEVIATION_WATTS.
    Without kW-normalisation the guard would compare 0.03 < 50 (true) and suppress,
    but with the correct normalisation 0.03 kW * 1000 = 30 W < 50 W → still suppressed.
    Verifies the normalisation path for the "correctly suppressed" case.
    """
    snapshot = _snapshot(
        [_power_entity("sensor.dryer_power_kw", "0.0", device_class="power", unit="kW")]
    )
    baselines = {"sensor.dryer_power_kw": {METRIC_ROLLING_AVG: 0.03}}
    rule = _rule(
        entity_id="sensor.dryer_power_kw", threshold_pct=50.0, severity="medium"
    )

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    # 30 W equivalent — standby noise, no finding.
    assert len(findings) == 0


def test_baseline_deviation_kw_large_drop_fires() -> None:
    """
    Power entity reporting in kW with a large absolute deviation is NOT suppressed.

    30 kW → 0 kW is 30,000 W equivalent, well above MINIMUM_POWER_DEVIATION_WATTS=50.
    Without kW-normalisation abs(30.0 - 0.0) = 30 < 50 → wrongly suppressed.
    With normalisation 30 * 1000 = 30,000 W > 50 W → finding fires correctly.
    """
    snapshot = _snapshot(
        [
            _power_entity(
                "sensor.washer_power_kw", "0.0", device_class="power", unit="kW"
            )
        ]
    )
    baselines = {"sensor.washer_power_kw": {METRIC_ROLLING_AVG: 30.0}}  # 30 kW
    rule = _rule(
        entity_id="sensor.washer_power_kw", threshold_pct=50.0, severity="medium"
    )

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    # 30 kW load going dark — real event, not noise.
    assert len(findings) == 1


def test_baseline_deviation_anomaly_id_stable_without_friendly_name() -> None:
    """
    anomaly_id is identical regardless of whether friendly_name is present.

    friendly_name is excluded from the hash to prevent duplicate audit records
    when the entity is briefly unavailable and friendly_name="" differs from
    the normal-case "Dishwasher Power".
    """
    pinned_ts = "2025-01-15T10:00:00+00:00"

    entity_with_name = _power_entity(
        "sensor.dishwasher_power",
        "0.5",
        device_class="power",
        unit="W",
        last_changed=pinned_ts,
    )
    entity_with_name["friendly_name"] = "Dishwasher Power"

    entity_no_name = _power_entity(
        "sensor.dishwasher_power",
        "0.5",
        device_class="power",
        unit="W",
        last_changed=pinned_ts,
    )
    entity_no_name["friendly_name"] = ""

    baselines = {"sensor.dishwasher_power": {METRIC_ROLLING_AVG: 800.0}}
    rule = _rule(
        entity_id="sensor.dishwasher_power", threshold_pct=50.0, severity="medium"
    )

    findings_with = evaluate_baseline_deviation(
        _snapshot([entity_with_name]), rule, baselines
    )
    findings_without = evaluate_baseline_deviation(
        _snapshot([entity_no_name]), rule, baselines
    )

    assert len(findings_with) == 1
    assert len(findings_without) == 1
    assert findings_with[0].anomaly_id == findings_without[0].anomaly_id


def test_baseline_deviation_non_power_entity_no_completion() -> None:
    """Non-power entity (device_class=temperature) near zero → no is_completion key."""
    snapshot = _snapshot(
        [
            {
                "entity_id": "sensor.temp",
                "state": "0.5",
                "domain": "sensor",
                "area": "Living Room",
                "attributes": {
                    "device_class": "temperature",
                    "unit_of_measurement": "°C",
                },
                "last_changed": "2025-01-01T00:00:00+00:00",
                "last_updated": "2025-01-01T00:00:00+00:00",
            }
        ]
    )
    baselines = {"sensor.temp": {METRIC_ROLLING_AVG: 20.0}}
    rule = _rule(entity_id="sensor.temp", threshold_pct=50.0, severity="medium")

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1
    assert "is_completion" not in findings[0].evidence


# ---------------------------------------------------------------------------
# DOW (day-of-week) baseline tests — Sprint 3 PR2
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Welford's algorithm — _update_dow_welford
# ---------------------------------------------------------------------------


def test_dow_welford_single_observation() -> None:
    """After one observation, mean equals the value and stddev is 0."""
    mock_hass = MagicMock()
    mock_pool = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    mean, stddev = updater._update_dow_welford(
        "sensor.temp", dow=0, hour=14, new_value=20.0
    )

    assert mean == pytest.approx(20.0)
    assert stddev == pytest.approx(0.0)
    assert updater._dow_state["sensor.temp:0:14"] == pytest.approx((20.0, 0.0, 1))


def test_dow_welford_multiple_observations_converge() -> None:
    """After N observations, running mean and stddev converge correctly."""
    mock_hass = MagicMock()
    mock_pool = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    values = [10.0, 20.0, 30.0, 40.0]
    final_mean = 0.0
    final_stddev = 0.0
    for v in values:
        final_mean, final_stddev = updater._update_dow_welford(
            "sensor.temp", dow=5, hour=8, new_value=v
        )

    # Population mean = 25; sample stddev = sqrt(((10-25)^2+(20-25)^2+(30-25)^2+(40-25)^2)/3)
    # = sqrt((225+25+25+225)/3) = sqrt(500/3) ≈ 12.91
    assert final_mean == pytest.approx(25.0)
    assert final_stddev == pytest.approx((500.0 / 3) ** 0.5, rel=1e-4)
    _, _, count = updater._dow_state["sensor.temp:5:8"]
    assert count == 4


def test_dow_welford_separate_slots_are_independent() -> None:
    """DOW slots for different entities/hours don't interfere."""
    mock_hass = MagicMock()
    mock_pool = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    updater._update_dow_welford("sensor.a", dow=0, hour=0, new_value=100.0)
    updater._update_dow_welford("sensor.b", dow=0, hour=0, new_value=5.0)

    mean_a, _, count_a = updater._dow_state["sensor.a:0:0"]
    mean_b, _, count_b = updater._dow_state["sensor.b:0:0"]

    assert mean_a == pytest.approx(100.0)
    assert mean_b == pytest.approx(5.0)
    assert count_a == 1
    assert count_b == 1


# ---------------------------------------------------------------------------
# evaluate_time_of_day_anomaly — DOW blending
# ---------------------------------------------------------------------------


def _dow_rule(entity_id: str = "sensor.temp") -> dict[str, Any]:
    return {
        "rule_id": "time_of_day_anomaly",
        "template_id": "time_of_day_anomaly",
        "params": {"entity_id": entity_id},
        "severity": "low",
        "confidence": 0.7,
        "is_sensitive": False,
        "suggested_actions": [],
    }


def _dow_snapshot(entity_id: str, state: str, hour: int, dow: int) -> Any:
    """Snapshot with a single entity and a specific local datetime."""
    # Create an ISO string matching the given DOW and hour.
    # We use a fixed base date (2026-01-05 = Monday) and offset by dow days.
    base_monday = datetime(2026, 1, 5, 0, 0, 0, tzinfo=UTC)
    dt = base_monday.replace(hour=hour) + timedelta(days=dow)
    now_str = dt.isoformat()
    return cast(
        "FullStateSnapshot",
        {
            "schema_version": 1,
            "generated_at": now_str,
            "entities": [
                {
                    "entity_id": entity_id,
                    "state": state,
                    "domain": entity_id.split(".", maxsplit=1)[0],
                    "area": "Living Room",
                    "attributes": {},
                    "last_changed": now_str,
                    "last_updated": now_str,
                }
            ],
            "camera_activity": [],
            "derived": {
                "now": now_str,
                "timezone": "UTC",
                "is_night": False,
                "anyone_home": True,
                "people_home": [],
                "people_away": [],
                "last_motion_by_area": {},
            },
        },
    )


def test_dow_blend_at_zero_samples_uses_global_mean() -> None:
    """With count=0 (no DOW data), falls back fully to global hourly mean."""
    # No DOW data — dow_data is empty — should fall back to global hourly detection.
    snapshot = _dow_snapshot("sensor.temp", "200", hour=14, dow=0)
    # Global hourly mean of 20 at hour 14; current=200 → 900% deviation
    baselines = {"sensor.temp": {f"{METRIC_HOURLY_PREFIX}14": 20.0}}
    rule = _dow_rule()

    # With no DOW data at all, evaluates as pure global
    findings = evaluate_time_of_day_anomaly(
        snapshot, rule, baselines, dow_data={}, dow_min_samples=4
    )

    assert len(findings) == 1


def test_dow_blend_at_full_samples_uses_dow_mean() -> None:
    """With count >= dow_min_samples, expected is entirely the DOW mean."""
    dow_min_samples = 4
    entity_id = "sensor.temp"
    dow, hour = 0, 14  # Monday 14:00

    snapshot = _dow_snapshot(entity_id, "25", hour=hour, dow=dow)
    # DOW mean=20, global mean=50 (very different to confirm DOW is used)
    dow_mean_key = f"{METRIC_DOW_AVG_PREFIX}{dow}_{hour}"
    dow_std_key = f"{METRIC_DOW_STD_PREFIX}{dow}_{hour}"
    global_key = f"{METRIC_HOURLY_PREFIX}{hour}"
    baselines = {entity_id: {global_key: 50.0}}
    dow_data = {
        entity_id: {
            dow_mean_key: (20.0, dow_min_samples),  # (value, count) — fully warm
            dow_std_key: (1.0, dow_min_samples),  # tight stddev
        }
    }

    findings = evaluate_time_of_day_anomaly(
        snapshot,
        rule=_dow_rule(entity_id),
        baselines=baselines,
        dow_data=dow_data,
        dow_min_samples=dow_min_samples,
    )

    # expected = 20.0 (DOW), deviation = |25-20| = 5, threshold = max(1*2, 20*0.3)=6 → no fire
    assert findings == []


def test_dow_blend_fires_for_genuine_outlier_vs_dow_mean() -> None:
    """A genuine outlier relative to the DOW mean fires even if near the global mean."""
    dow_min_samples = 4
    entity_id = "sensor.temp"
    dow, hour = 5, 20  # Saturday 20:00

    snapshot = _dow_snapshot(entity_id, "100", hour=hour, dow=dow)
    dow_mean_key = f"{METRIC_DOW_AVG_PREFIX}{dow}_{hour}"
    dow_std_key = f"{METRIC_DOW_STD_PREFIX}{dow}_{hour}"
    global_key = f"{METRIC_HOURLY_PREFIX}{hour}"
    # DOW mean=20, stddev=2; global=90 (close to current); current=100
    baselines = {entity_id: {global_key: 90.0}}
    dow_data = {
        entity_id: {
            dow_mean_key: (20.0, dow_min_samples),
            dow_std_key: (2.0, dow_min_samples),
        }
    }

    findings = evaluate_time_of_day_anomaly(
        snapshot,
        rule=_dow_rule(entity_id),
        baselines=baselines,
        dow_data=dow_data,
        dow_min_samples=dow_min_samples,
    )

    # expected=20 (fully DOW), threshold=max(2*2,20*0.3)=6, deviation=|100-20|=80 → fires
    assert len(findings) == 1
    ev = findings[0].evidence
    assert ev["dow_mean"] == pytest.approx(20.0)
    assert ev["blend_weight"] == pytest.approx(1.0)
    assert ev["deviation_direction"] == "above"


def test_dow_blend_no_fire_for_in_range_value() -> None:
    """A value within DOW mean ± 2*stddev does NOT fire."""
    dow_min_samples = 4
    entity_id = "sensor.temp"
    dow, hour = 6, 9  # Sunday 09:00

    snapshot = _dow_snapshot(entity_id, "22", hour=hour, dow=dow)
    dow_mean_key = f"{METRIC_DOW_AVG_PREFIX}{dow}_{hour}"
    dow_std_key = f"{METRIC_DOW_STD_PREFIX}{dow}_{hour}"
    global_key = f"{METRIC_HOURLY_PREFIX}{hour}"
    baselines = {entity_id: {global_key: 20.0}}
    dow_data = {
        entity_id: {
            dow_mean_key: (20.0, dow_min_samples),
            dow_std_key: (3.0, dow_min_samples),  # threshold = max(6, 20*0.3) = 6
        }
    }

    findings = evaluate_time_of_day_anomaly(
        snapshot,
        rule=_dow_rule(entity_id),
        baselines=baselines,
        dow_data=dow_data,
        dow_min_samples=dow_min_samples,
    )

    # deviation=2, threshold=6 → no fire
    assert findings == []


def test_dow_partial_blend_midpoint() -> None:
    """At count = dow_min_samples/2, blend weight is 0.5."""
    dow_min_samples = 4
    entity_id = "sensor.temp"
    dow, hour = 1, 7  # Tuesday 07:00
    half_count = dow_min_samples // 2  # 2

    snapshot = _dow_snapshot(entity_id, "200", hour=hour, dow=dow)
    dow_mean_key = f"{METRIC_DOW_AVG_PREFIX}{dow}_{hour}"
    global_key = f"{METRIC_HOURLY_PREFIX}{hour}"
    # DOW mean=10, global mean=10; both at 10; current=200 → fires regardless of blend
    baselines = {entity_id: {global_key: 10.0}}
    dow_data = {
        entity_id: {
            dow_mean_key: (10.0, half_count),  # w=0.5
        }
    }

    findings = evaluate_time_of_day_anomaly(
        snapshot,
        rule=_dow_rule(entity_id),
        baselines=baselines,
        dow_data=dow_data,
        dow_min_samples=dow_min_samples,
    )

    # expected=0.5*10 + 0.5*10 = 10; deviation=190 → fires
    assert len(findings) == 1
    assert findings[0].evidence["blend_weight"] == pytest.approx(0.5)


def test_dow_fallback_to_global_when_no_dow_data() -> None:
    """When dow_data=None, falls back to global hourly comparison."""
    entity_id = "sensor.temp"
    dow, hour = 0, 10  # Monday 10:00

    snapshot = _dow_snapshot(entity_id, "100", hour=hour, dow=dow)
    global_key = f"{METRIC_HOURLY_PREFIX}{hour}"
    baselines = {entity_id: {global_key: 20.0}}

    findings = evaluate_time_of_day_anomaly(
        snapshot,
        rule=_dow_rule(entity_id),
        baselines=baselines,
        dow_data=None,
    )

    # Global: deviation = 80/20 = 400% > 30% → fires
    assert len(findings) == 1


# ---------------------------------------------------------------------------
# DOW migration index — idempotency via CREATE INDEX IF NOT EXISTS
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_initialize_dow_index_idempotent() -> None:
    """async_initialize() must succeed when called twice (index DDL is IF NOT EXISTS)."""
    executed: list[str] = []
    mock_cursor = MagicMock()

    async def _exec(sql: str, *_args: Any) -> None:
        executed.append(sql.strip().split("\n")[0])

    mock_cursor.execute = _exec
    mock_cursor.fetchall = AsyncMock(return_value=[])
    mock_cursor.fetchone = AsyncMock(return_value=None)

    mock_conn = MagicMock()
    mock_conn.commit = AsyncMock()
    mock_conn.cursor = MagicMock(
        return_value=MagicMock(
            __aenter__=AsyncMock(return_value=mock_cursor),
            __aexit__=AsyncMock(return_value=False),
        )
    )
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(
        return_value=MagicMock(
            __aenter__=AsyncMock(return_value=mock_conn),
            __aexit__=AsyncMock(return_value=False),
        )
    )

    mock_hass = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    # First init
    await updater.async_initialize()
    # Second init — must not raise (idempotent DDL)
    await updater.async_initialize()

    # The index DDL should have been executed twice (once per init call).
    index_calls = [s for s in executed if "idx_sentinel_baselines" in s]
    assert len(index_calls) == 2


# ---------------------------------------------------------------------------
# DOW upserts written when weekly_patterns=True
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_baselines_writes_dow_rows_when_enabled() -> None:
    """When weekly_patterns=True, _update_baselines writes DOW mean+stddev rows."""
    written_metrics: list[str] = []

    mock_cursor = MagicMock()

    async def _exec(_sql: str, params: Any = None) -> None:
        if params and len(params) >= 2:
            written_metrics.append(str(params[1]))

    mock_cursor.execute = _exec
    mock_cursor.fetchone = AsyncMock(return_value={"sample_count": 5})
    mock_cursor.fetchall = AsyncMock(return_value=[])

    mock_conn = MagicMock()
    mock_conn.commit = AsyncMock()
    mock_conn.cursor = MagicMock(
        return_value=MagicMock(
            __aenter__=AsyncMock(return_value=mock_cursor),
            __aexit__=AsyncMock(return_value=False),
        )
    )
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(
        return_value=MagicMock(
            __aenter__=AsyncMock(return_value=mock_conn),
            __aexit__=AsyncMock(return_value=False),
        )
    )
    mock_hass = MagicMock()
    updater = SentinelBaselineUpdater(
        mock_hass,
        mock_pool,
        {CONF_SENTINEL_BASELINE_WEEKLY_PATTERNS: True},
    )

    snapshot = cast(
        "FullStateSnapshot",
        {
            "schema_version": 1,
            "generated_at": "2026-01-05T14:00:00+00:00",
            "entities": [
                {
                    "entity_id": "sensor.temp",
                    "state": "22.0",
                    "domain": "sensor",
                    "area": "Living Room",
                    "attributes": {},
                    "last_changed": "2026-01-05T14:00:00+00:00",
                    "last_updated": "2026-01-05T14:00:00+00:00",
                }
            ],
            "camera_activity": [],
            "derived": {
                "now": "2026-01-05T14:00:00+00:00",
                "timezone": "UTC",
                "is_night": False,
                "anyone_home": True,
                "people_home": [],
                "people_away": [],
                "last_motion_by_area": {},
            },
        },
    )

    await updater._update_baselines(snapshot)

    # Should write rolling_avg, hourly_avg_<H>, hourly_avg_<DOW>_<H>, hourly_stddev_<DOW>_<H>
    dow_mean_written = any(
        METRIC_DOW_AVG_PREFIX in m and m.count("_") >= _DOW_METRIC_PARTS + 1
        for m in written_metrics
    )
    dow_std_written = any(METRIC_DOW_STD_PREFIX in m for m in written_metrics)

    assert dow_mean_written, f"No DOW mean metric written; got: {written_metrics}"
    assert dow_std_written, f"No DOW stddev metric written; got: {written_metrics}"


@pytest.mark.asyncio
async def test_update_baselines_skips_dow_rows_when_disabled() -> None:
    """When weekly_patterns=False (default), no DOW rows are written."""
    written_metrics: list[str] = []

    mock_cursor = MagicMock()

    async def _exec(_sql: str, params: Any = None) -> None:
        if params and len(params) >= 2:
            written_metrics.append(str(params[1]))

    mock_cursor.execute = _exec
    mock_cursor.fetchone = AsyncMock(return_value={"sample_count": 5})
    mock_cursor.fetchall = AsyncMock(return_value=[])

    mock_conn = MagicMock()
    mock_conn.commit = AsyncMock()
    mock_conn.cursor = MagicMock(
        return_value=MagicMock(
            __aenter__=AsyncMock(return_value=mock_cursor),
            __aexit__=AsyncMock(return_value=False),
        )
    )
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(
        return_value=MagicMock(
            __aenter__=AsyncMock(return_value=mock_conn),
            __aexit__=AsyncMock(return_value=False),
        )
    )
    mock_hass = MagicMock()
    # weekly_patterns NOT set (defaults to False)
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    snapshot = cast(
        "FullStateSnapshot",
        {
            "schema_version": 1,
            "generated_at": "2026-01-05T14:00:00+00:00",
            "entities": [
                {
                    "entity_id": "sensor.temp",
                    "state": "22.0",
                    "domain": "sensor",
                    "area": "Living Room",
                    "attributes": {},
                    "last_changed": "2026-01-05T14:00:00+00:00",
                    "last_updated": "2026-01-05T14:00:00+00:00",
                }
            ],
            "camera_activity": [],
            "derived": {
                "now": "2026-01-05T14:00:00+00:00",
                "timezone": "UTC",
                "is_night": False,
                "anyone_home": True,
                "people_home": [],
                "people_away": [],
                "last_motion_by_area": {},
            },
        },
    )

    await updater._update_baselines(snapshot)

    dow_std_written = any(METRIC_DOW_STD_PREFIX in m for m in written_metrics)
    assert not dow_std_written, (
        f"DOW stddev should not be written; got: {written_metrics}"
    )


# ---------------------------------------------------------------------------
# DOW warm-restart — _dow_state reconstructed from DB rows in async_initialize
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_initialize_reconstructs_dow_state_from_db() -> None:
    """
    async_initialize() must reconstruct _dow_state from existing DB rows.

    Simulates a restart: DB contains a mean row and a stddev row for entity
    sensor.power at DOW=0 (Monday), hour=9. Verifies that _dow_state is
    populated with the correct (mean, m2, count) tuple where
    m2 = stddev**2 * (count - 1).
    """
    # Pre-existing DB rows: mean=100.0 (count=5) and stddev=10.0 for Mon 09:00.
    dow, hour = 0, 9
    mean_metric = f"{METRIC_DOW_AVG_PREFIX}{dow}_{hour}"
    std_metric = f"{METRIC_DOW_STD_PREFIX}{dow}_{hour}"
    db_rows = [
        {
            "entity_id": "sensor.power",
            "metric": mean_metric,
            "value": 100.0,
            "sample_count": 5,
        },
        {
            "entity_id": "sensor.power",
            "metric": std_metric,
            "value": 10.0,
            "sample_count": 5,
        },
    ]

    call_count = 0

    mock_cursor = MagicMock()

    async def _exec(_sql: str, *_args: Any) -> None:
        pass

    async def _fetchall() -> list[Any]:
        nonlocal call_count
        call_count += 1
        # First fetchall: established-set query (returns empty).
        # Second fetchall: DOW warm-restart query (returns pre-populated rows).
        if call_count == 1:
            return []
        return db_rows

    mock_cursor.execute = _exec
    mock_cursor.fetchall = _fetchall
    mock_cursor.fetchone = AsyncMock(return_value=None)

    mock_conn = MagicMock()
    mock_conn.commit = AsyncMock()
    mock_conn.cursor = MagicMock(
        return_value=MagicMock(
            __aenter__=AsyncMock(return_value=mock_cursor),
            __aexit__=AsyncMock(return_value=False),
        )
    )
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(
        return_value=MagicMock(
            __aenter__=AsyncMock(return_value=mock_conn),
            __aexit__=AsyncMock(return_value=False),
        )
    )

    mock_hass = MagicMock()
    updater = SentinelBaselineUpdater(mock_hass, mock_pool, {})

    assert updater._dow_state == {}, "State must be empty before init"

    await updater.async_initialize()

    key = f"sensor.power:{dow}:{hour}"
    assert key in updater._dow_state, f"Expected key {key!r} in _dow_state"

    reconstructed_mean, reconstructed_m2, reconstructed_count = updater._dow_state[key]

    # mean should equal the DB value exactly.
    assert reconstructed_mean == pytest.approx(100.0)
    # count should equal the DB sample_count.
    assert reconstructed_count == 5
    # m2 = stddev**2 * (count - 1) = 10**2 * 4 = 400.
    expected_m2 = 10.0**2 * (5 - 1)
    assert reconstructed_m2 == pytest.approx(expected_m2)


# ---------------------------------------------------------------------------
# Cyclical load sustained deviation gate tests
# ---------------------------------------------------------------------------
# These tests exercise SentinelEngine._apply_sustained_gate() directly.
# To avoid instantiating the full engine (which requires hass, suppression,
# notifier, etc.) we create a minimal uninitialized instance and seed only
# the attributes the method accesses.


def _make_gate_engine() -> SentinelEngine:
    """Return a minimal SentinelEngine with only gate-relevant state populated."""
    engine = object.__new__(SentinelEngine)
    engine._cyclical_deviation_since = {}
    engine._log_limiter = MagicMock()
    return engine


def _make_deviation_finding(
    entity_id: str,
    friendly_name: str = "",
    template_id: str = "baseline_deviation",
    direction: str = "above",
) -> AnomalyFinding:
    """Construct a minimal AnomalyFinding for gate testing."""
    return AnomalyFinding(
        anomaly_id=f"test_{entity_id}",
        type="high_energy_consumption",
        severity="medium",
        confidence=0.9,
        triggering_entities=[entity_id],
        evidence={
            "template_id": template_id,
            "friendly_name": friendly_name,
            "deviation_direction": direction,
        },
        suggested_actions=[],
        is_sensitive=False,
    )


def _gate_now() -> datetime:
    return datetime(2026, 4, 14, 12, 0, 0, tzinfo=UTC)


def test_gate_suppresses_below_duration() -> None:
    """Entity above threshold for < sustained_minutes → finding suppressed."""
    engine = _make_gate_engine()
    finding = _make_deviation_finding("sensor.fridge_power", "Fridge")
    now = _gate_now()

    # First call: clock starts, finding suppressed.
    result = SentinelEngine._apply_sustained_gate(engine, [finding], now, 20)
    assert result == [], "First appearance should be suppressed (clock started)"

    # Advance 10 minutes — still below 20-minute gate.
    later = now + timedelta(minutes=10)
    result = SentinelEngine._apply_sustained_gate(engine, [finding], later, 20)
    assert result == [], "10 min elapsed < 20 min gate — still suppressed"


def test_gate_fires_after_duration() -> None:
    """Entity above threshold for >= sustained_minutes → finding fires."""
    engine = _make_gate_engine()
    finding = _make_deviation_finding("sensor.refrigerator_power", "Refrigerator")
    now = _gate_now()

    # Seed the clock as if it started 21 minutes ago.
    entity_id = finding.triggering_entities[0]
    engine._cyclical_deviation_since[(entity_id, "above")] = now - timedelta(minutes=21)

    result = SentinelEngine._apply_sustained_gate(engine, [finding], now, 20)
    assert len(result) == 1, "Gate exceeded — finding should fire"
    assert result[0] is finding

    # Clock should have been reset to now.
    assert engine._cyclical_deviation_since[(entity_id, "above")] == now


def test_gate_clears_when_entity_absent() -> None:
    """Entity drops below threshold → clock cleared; next cycle waits full duration."""
    engine = _make_gate_engine()
    finding = _make_deviation_finding("sensor.freezer_power", "Freezer")
    now = _gate_now()

    # Seed the clock.
    entity_id = finding.triggering_entities[0]
    engine._cyclical_deviation_since[(entity_id, "above")] = now - timedelta(minutes=5)

    # Run with an empty findings list — entity has dropped below threshold.
    result = SentinelEngine._apply_sustained_gate(engine, [], now, 20)
    assert result == []
    assert (entity_id, "above") not in engine._cyclical_deviation_since

    # Next appearance restarts clock — should be suppressed again.
    result = SentinelEngine._apply_sustained_gate(engine, [finding], now, 20)
    assert result == [], "Clock reset — should be suppressed from scratch"


def test_gate_applies_to_time_of_day_anomaly() -> None:
    """time_of_day_anomaly findings for cyclical entities are gated."""
    engine = _make_gate_engine()
    finding = _make_deviation_finding(
        "sensor.fridge_energy",
        "Fridge",
        template_id="time_of_day_anomaly",
    )
    now = _gate_now()

    result = SentinelEngine._apply_sustained_gate(engine, [finding], now, 20)
    assert result == [], "time_of_day_anomaly for cyclical entity should be gated"
    assert ("sensor.fridge_energy", "above") in engine._cyclical_deviation_since


def test_gate_passes_non_cyclical_entity() -> None:
    """Non-cyclical entity findings pass through the gate unchanged."""
    engine = _make_gate_engine()
    finding = _make_deviation_finding("sensor.living_room_tv_power", "TV")
    now = _gate_now()

    result = SentinelEngine._apply_sustained_gate(engine, [finding], now, 20)
    assert len(result) == 1, "Non-cyclical entity should pass through unchanged"
    assert result[0] is finding
    assert engine._cyclical_deviation_since == {}


def test_gate_disabled_when_zero() -> None:
    """sustained_minutes = 0 → gate disabled; all findings pass through unchanged."""
    engine = _make_gate_engine()
    fridge_finding = _make_deviation_finding("sensor.fridge_power", "Fridge")
    tv_finding = _make_deviation_finding("sensor.tv_power", "TV")
    now = _gate_now()

    result = SentinelEngine._apply_sustained_gate(
        engine, [fridge_finding, tv_finding], now, 0
    )
    assert len(result) == 2, "sustained_minutes=0 — all findings should pass through"
    assert engine._cyclical_deviation_since == {}


def test_gate_dot_split_entity_id() -> None:
    """Entity IDs with dots (sensor.refrigerator_power) match CYCLICAL_LOAD_HINTS."""
    engine = _make_gate_engine()
    # 'refrigerator' should match after splitting on the dot.
    finding = _make_deviation_finding("sensor.refrigerator_power", "")
    now = _gate_now()

    result = SentinelEngine._apply_sustained_gate(engine, [finding], now, 20)
    assert result == [], "sensor.refrigerator_power should be gated (dot-split match)"


def test_gate_non_gated_template_passes_through() -> None:
    """Findings with unrecognised template_id are not gated, even for cyclical entities."""
    engine = _make_gate_engine()
    # Use a cyclical entity but a template that is NOT in _GATED_TEMPLATE_IDS.
    finding = _make_deviation_finding(
        "sensor.fridge_power",
        "Fridge",
        template_id="appliance_power_duration",
    )
    now = _gate_now()

    result = SentinelEngine._apply_sustained_gate(engine, [finding], now, 20)
    assert len(result) == 1, (
        "Non-gated template_id must pass through even for cyclical entity"
    )
    assert result[0] is finding
    assert engine._cyclical_deviation_since == {}


def test_gate_friendly_name_match() -> None:
    """Gate activates when entity_id has no hint token but friendly_name does."""
    engine = _make_gate_engine()
    # entity_id is a generic plug — no cyclical hint.
    # friendly_name contains "fridge" — should match.
    finding = _make_deviation_finding("sensor.smart_plug_1_power", "Fridge Power")
    now = _gate_now()

    result = SentinelEngine._apply_sustained_gate(engine, [finding], now, 20)
    assert result == [], "friendly_name match should trigger the gate"
    assert ("sensor.smart_plug_1_power", "above") in engine._cyclical_deviation_since


def test_gate_empty_triggering_entities_passes_through() -> None:
    """Findings with no triggering_entities bypass the gate unchanged."""
    engine = _make_gate_engine()
    # Construct a finding whose triggering_entities is empty.  The gate should
    # not attempt to tokenise anomaly_id and should pass the finding through.
    finding = AnomalyFinding(
        anomaly_id="baseline_deviation_refrigerator_energy",
        type="high_energy_consumption",
        severity="medium",
        confidence=0.9,
        triggering_entities=[],  # empty — gate must skip
        evidence={"template_id": "baseline_deviation", "friendly_name": ""},
        suggested_actions=[],
        is_sensitive=False,
    )
    now = _gate_now()

    result = SentinelEngine._apply_sustained_gate(engine, [finding], now, 20)
    assert result == [finding], "empty triggering_entities must pass through"
    assert engine._cyclical_deviation_since == {}


def test_gate_two_cyclical_stale_cleanup() -> None:
    """When one of two tracked cyclical entities drops, only that clock is cleared."""
    engine = _make_gate_engine()
    now = _gate_now()
    fridge = _make_deviation_finding("sensor.fridge_power", "")
    freezer = _make_deviation_finding("sensor.freezer_power", "")

    # Run 1: both entities appear; gate starts both clocks.
    SentinelEngine._apply_sustained_gate(engine, [fridge, freezer], now, 20)
    assert ("sensor.fridge_power", "above") in engine._cyclical_deviation_since
    assert ("sensor.freezer_power", "above") in engine._cyclical_deviation_since

    # Run 2: only fridge appears; freezer clock must be cleared.
    later = datetime(2026, 4, 14, 12, 10, 0, tzinfo=UTC)
    SentinelEngine._apply_sustained_gate(engine, [fridge], later, 20)
    assert ("sensor.fridge_power", "above") in engine._cyclical_deviation_since
    assert ("sensor.freezer_power", "above") not in engine._cyclical_deviation_since


def test_cyclical_entities_gated_count_tracks_state() -> None:
    """cyclical_entities_gated_count reflects dict size across suppression/cleanup."""
    engine = _make_gate_engine()
    assert engine.cyclical_entities_gated_count == 0

    now = _gate_now()
    finding = _make_deviation_finding("sensor.fridge_power", "")

    # After first gate entry, count should be 1.
    SentinelEngine._apply_sustained_gate(engine, [finding], now, 20)
    assert engine.cyclical_entities_gated_count == 1

    # After stale cleanup (no finding this run), count should be 0.
    later = datetime(2026, 4, 14, 12, 10, 0, tzinfo=UTC)
    SentinelEngine._apply_sustained_gate(engine, [], later, 20)
    assert engine.cyclical_entities_gated_count == 0


def test_gate_boundary_exactly_at_duration() -> None:
    """At exactly sustained_minutes elapsed, finding is still suppressed (strict <)."""
    engine = _make_gate_engine()
    now = _gate_now()
    finding = _make_deviation_finding("sensor.fridge_power", "")

    # Seed the clock so that elapsed is exactly sustained_minutes.
    engine._cyclical_deviation_since[("sensor.fridge_power", "above")] = datetime(
        2026,
        4,
        14,
        11,
        40,
        0,
        tzinfo=UTC,  # 20 minutes before _gate_now()
    )

    result = SentinelEngine._apply_sustained_gate(engine, [finding], now, 20)
    # elapsed == 20.0, sustained_minutes == 20 → elapsed < 20 is False → fires.
    # This documents the contract: the gate uses strict-less-than, so exactly
    # at the threshold the finding IS fired (not suppressed).
    assert result == [finding], "finding at exactly threshold should fire"


def test_gate_clock_skew_resets_clock() -> None:
    """Negative elapsed (clock went backward) resets the gate clock; finding suppressed."""
    engine = _make_gate_engine()
    now = _gate_now()
    finding = _make_deviation_finding("sensor.fridge_power", "")

    # Seed the clock AFTER now (clock went backward since last run).
    engine._cyclical_deviation_since[("sensor.fridge_power", "above")] = datetime(
        2026,
        4,
        14,
        13,
        0,
        0,
        tzinfo=UTC,  # 1 hour in the future relative to now
    )

    result = SentinelEngine._apply_sustained_gate(engine, [finding], now, 20)
    assert result == [], "clock skew must suppress (not fire) and reset the clock"
    # Clock should be reset to now, not left at the future timestamp.
    assert engine._cyclical_deviation_since[("sensor.fridge_power", "above")] == now


def test_gate_switching_direction_restarts_the_clock() -> None:
    """A normal off/on cycle never fires, though every reading deviates (#1266)."""
    engine = _make_gate_engine()
    off = _make_deviation_finding("sensor.fridge_power", direction="below")
    on = _make_deviation_finding("sensor.fridge_power", direction="above")
    now = _gate_now()

    fired: list[AnomalyFinding] = []
    for minute in range(0, 24 * 60, 5):
        # 100 minutes of rest, 55 of running: the longest ones measured.
        finding = off if minute % 155 < 100 else on
        fired += SentinelEngine._apply_sustained_gate(
            engine,
            [finding],
            now + timedelta(minutes=minute),
            RECOMMENDED_SENTINEL_BASELINE_SUSTAINED_MINUTES,
        )
        assert engine.cyclical_entities_gated_count == 1

    assert fired == []


@pytest.mark.parametrize("direction", ["above", "below"])
def test_gate_fires_for_a_fridge_stuck_one_way(direction: str) -> None:
    """A fridge that stops cycling is reported once the time is up."""
    engine = _make_gate_engine()
    finding = _make_deviation_finding("sensor.fridge_power", direction=direction)
    now = _gate_now()

    fired_at = [
        minute
        for minute in range(0, 180, 5)
        if SentinelEngine._apply_sustained_gate(
            engine,
            [finding],
            now + timedelta(minutes=minute),
            RECOMMENDED_SENTINEL_BASELINE_SUSTAINED_MINUTES,
        )
    ]

    assert fired_at == [120]


def test_gate_times_opposite_findings_of_one_run_apart() -> None:
    """Two rules that disagree on the direction keep a clock each, for one entity."""
    engine = _make_gate_engine()
    now = _gate_now()
    findings = [
        _make_deviation_finding("sensor.fridge_power", direction="below"),
        _make_deviation_finding("sensor.fridge_power", direction="above"),
    ]

    assert SentinelEngine._apply_sustained_gate(engine, findings, now, 20) == []
    assert len(engine._cyclical_deviation_since) == 2
    assert engine.cyclical_entities_gated_count == 1

    later = now + timedelta(minutes=20)
    assert SentinelEngine._apply_sustained_gate(engine, findings, later, 20) == findings


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Mini-Fridge Power", True),
        ("Fridge/Freezer", True),
        ("Garage (freezer)", True),
        ("Air-Compressor", True),
        ("Fridgeside Lamp", False),
        ("Wine Cooler", False),
    ],
)
def test_is_cyclical_splits_names_on_punctuation(name: str, *, expected: bool) -> None:
    """A hint is matched as a whole word, whatever separates the words."""
    assert is_cyclical("sensor.plug_7_power", name) is expected


# ---------------------------------------------------------------------------
# Evidence presentation metadata — unit_of_measurement / device_class
# ---------------------------------------------------------------------------


def test_baseline_deviation_evidence_carries_unit_and_device_class() -> None:
    """Evidence records the entity's unit and device_class for the notifier."""
    entity = _power_entity(
        "sensor.playroom_attic_humidity", "65", device_class="humidity", unit="%"
    )
    snapshot = _snapshot([entity])
    baselines = {"sensor.playroom_attic_humidity": {METRIC_ROLLING_AVG: 49.2}}
    rule = _rule(entity_id="sensor.playroom_attic_humidity", threshold_pct=20.0)

    findings = evaluate_baseline_deviation(snapshot, rule, baselines)

    assert len(findings) == 1
    assert findings[0].evidence["unit_of_measurement"] == "%"
    assert findings[0].evidence["device_class"] == "humidity"


def test_baseline_deviation_anomaly_id_stable_across_unit_metadata() -> None:
    """
    Anomaly IDs survive the addition of unit/device_class metadata.

    unit_of_measurement / device_class are display-only and excluded from the
    anomaly-id hash, so snooze/suppression state stays stable.
    """
    pinned_ts = "2025-01-15T10:00:00+00:00"
    with_attrs = _power_entity(
        "sensor.attic_humidity",
        "65",
        device_class="humidity",
        unit="%",
        last_changed=pinned_ts,
    )
    without_attrs = dict(with_attrs)
    without_attrs["attributes"] = {}

    baselines = {"sensor.attic_humidity": {METRIC_ROLLING_AVG: 49.2}}
    rule = _rule(entity_id="sensor.attic_humidity", threshold_pct=20.0)

    findings_with = evaluate_baseline_deviation(
        _snapshot([with_attrs]), rule, baselines
    )
    findings_without = evaluate_baseline_deviation(
        _snapshot([without_attrs]), rule, baselines
    )

    assert len(findings_with) == 1
    assert len(findings_without) == 1
    assert findings_with[0].anomaly_id == findings_without[0].anomaly_id


def test_dow_anomaly_evidence_carries_unit_and_device_class() -> None:
    """The DOW-blended path records unit and device_class too."""
    dow_min_samples = 4
    entity_id = "sensor.attic_humidity"
    dow, hour = 0, 14

    snapshot = _dow_snapshot(entity_id, "65", hour=hour, dow=dow)
    snapshot["entities"][0]["attributes"] = {
        "device_class": "humidity",
        "unit_of_measurement": "%",
    }
    dow_mean_key = f"{METRIC_DOW_AVG_PREFIX}{dow}_{hour}"
    dow_std_key = f"{METRIC_DOW_STD_PREFIX}{dow}_{hour}"
    baselines = {entity_id: {f"{METRIC_HOURLY_PREFIX}{hour}": 40.0}}
    dow_data = {
        entity_id: {
            dow_mean_key: (40.0, dow_min_samples),
            dow_std_key: (1.0, dow_min_samples),
        }
    }

    findings = evaluate_time_of_day_anomaly(
        snapshot,
        rule=_dow_rule(entity_id),
        baselines=baselines,
        dow_data=dow_data,
        dow_min_samples=dow_min_samples,
    )

    assert len(findings) == 1
    assert findings[0].evidence["unit_of_measurement"] == "%"
    assert findings[0].evidence["device_class"] == "humidity"
    assert findings[0].evidence["expected_value"] == pytest.approx(40.0)


def test_dow_anomaly_id_stable_across_unit_metadata() -> None:
    """
    DOW anomaly IDs survive the addition of unit/device_class metadata.

    _evaluate_dow_anomaly excludes DISPLAY_ONLY_EVIDENCE_KEYS from the hash,
    mirroring evaluate_baseline_deviation, so snooze state stays stable.
    """
    dow_min_samples = 4
    entity_id = "sensor.attic_humidity"
    dow, hour = 0, 14

    dow_mean_key = f"{METRIC_DOW_AVG_PREFIX}{dow}_{hour}"
    dow_std_key = f"{METRIC_DOW_STD_PREFIX}{dow}_{hour}"
    baselines = {entity_id: {f"{METRIC_HOURLY_PREFIX}{hour}": 40.0}}
    dow_data = {
        entity_id: {
            dow_mean_key: (40.0, dow_min_samples),
            dow_std_key: (1.0, dow_min_samples),
        }
    }

    snapshot_with = _dow_snapshot(entity_id, "65", hour=hour, dow=dow)
    snapshot_with["entities"][0]["attributes"] = {
        "device_class": "humidity",
        "unit_of_measurement": "%",
    }
    snapshot_without = _dow_snapshot(entity_id, "65", hour=hour, dow=dow)

    findings_with = evaluate_time_of_day_anomaly(
        snapshot_with,
        rule=_dow_rule(entity_id),
        baselines=baselines,
        dow_data=dow_data,
        dow_min_samples=dow_min_samples,
    )
    findings_without = evaluate_time_of_day_anomaly(
        snapshot_without,
        rule=_dow_rule(entity_id),
        baselines=baselines,
        dow_data=dow_data,
        dow_min_samples=dow_min_samples,
    )

    assert len(findings_with) == 1
    assert len(findings_without) == 1
    assert findings_with[0].anomaly_id == findings_without[0].anomaly_id


def test_baseline_deviation_skips_non_finite_stored_baseline() -> None:
    """A poisoned (NaN) stored baseline must not fire (and later crash dispatch)."""
    snapshot = _snapshot([_entity("sensor.temperature", "30")])
    for bad in (float("nan"), float("inf")):
        baselines = {"sensor.temperature": {METRIC_ROLLING_AVG: bad}}
        assert evaluate_baseline_deviation(snapshot, _rule(), baselines) == []


def test_dow_anomaly_skips_non_finite_dow_mean() -> None:
    """A poisoned DOW mean must not produce a finding with NaN deviation."""
    entity_id = "sensor.temp"
    dow, hour = 0, 14
    snapshot = _dow_snapshot(entity_id, "25", hour=hour, dow=dow)
    dow_data = {
        entity_id: {
            f"{METRIC_DOW_AVG_PREFIX}{dow}_{hour}": (float("nan"), 4),
            f"{METRIC_DOW_STD_PREFIX}{dow}_{hour}": (1.0, 4),
        }
    }
    findings = evaluate_time_of_day_anomaly(
        snapshot,
        rule=_dow_rule(entity_id),
        baselines={entity_id: {f"{METRIC_HOURLY_PREFIX}{hour}": float("nan")}},
        dow_data=dow_data,
        dow_min_samples=4,
    )
    assert findings == []


@pytest.mark.asyncio
async def test_update_baselines_skips_non_finite_states() -> None:
    """'nan'/'inf' state strings must never enter the stored baselines."""
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(side_effect=AssertionError("should not be called"))

    updater = SentinelBaselineUpdater(MagicMock(), mock_pool, {})

    snapshot = _snapshot(
        [
            _entity("sensor.poisoned", "nan"),
            _entity("sensor.poisoned2", "inf"),
            _entity("sensor.poisoned3", "1e999"),
        ]
    )

    # All values are non-finite → entity_values empty → early return, no DB.
    await updater._update_baselines(snapshot)


def test_upsert_sql_self_heals_poisoned_value() -> None:
    """
    The upsert restarts the EMA when the stored value is NaN/inf.

    A poisoned row written before ingestion guarded non-finite states would
    otherwise propagate through the EMA forever (NaN blends into every
    subsequent average), permanently blinding that entity's baseline.
    """
    from custom_components.home_generative_agent.sentinel import (  # noqa: PLC0415
        baseline as bl,
    )

    sql = bl._UPSERT_SQL
    assert "'NaN'::float8" in sql
    assert "'Infinity'::float8" in sql
    assert "THEN EXCLUDED.value" in sql
    # Parameter order/count must be unchanged — call sites pass the same
    # tuples as before the self-heal CASE arms were added.
    assert bl._UPSERT_SQL.count("%s") == 8


@pytest.mark.asyncio
async def test_dow_restore_filters_poisoned_rows() -> None:
    """NaN/inf rows persisted by older versions never re-enter Welford state."""
    dow, hour = 2, 9
    mean_metric = f"{METRIC_DOW_AVG_PREFIX}{dow}_{hour}"
    std_metric = f"{METRIC_DOW_STD_PREFIX}{dow}_{hour}"
    db_rows = [
        {
            "entity_id": "sensor.poisoned",
            "metric": mean_metric,
            "value": float("nan"),
            "sample_count": 5,
        },
        {
            "entity_id": "sensor.poisoned2",
            "metric": std_metric,
            "value": float("inf"),
            "sample_count": 5,
        },
        {
            "entity_id": "sensor.healthy",
            "metric": mean_metric,
            "value": 42.0,
            "sample_count": 5,
        },
    ]

    call_count = 0
    mock_cursor = MagicMock()

    async def _exec(_sql: str, *_args: Any) -> None:
        pass

    async def _fetchall() -> list[Any]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return []
        return db_rows

    mock_cursor.execute = _exec
    mock_cursor.fetchall = _fetchall
    mock_cursor.fetchone = AsyncMock(return_value=None)

    mock_conn = MagicMock()
    mock_conn.commit = AsyncMock()
    mock_conn.cursor = MagicMock(
        return_value=MagicMock(
            __aenter__=AsyncMock(return_value=mock_cursor),
            __aexit__=AsyncMock(return_value=False),
        )
    )
    mock_pool = MagicMock()
    mock_pool.connection = MagicMock(
        return_value=MagicMock(
            __aenter__=AsyncMock(return_value=mock_conn),
            __aexit__=AsyncMock(return_value=False),
        )
    )

    updater = SentinelBaselineUpdater(MagicMock(), mock_pool, {})
    await updater.async_initialize()

    assert f"sensor.poisoned:{dow}:{hour}" not in updater._dow_state
    assert f"sensor.poisoned2:{dow}:{hour}" not in updater._dow_state
    healthy = updater._dow_state.get(f"sensor.healthy:{dow}:{hour}")
    assert healthy is not None
    assert healthy[0] == pytest.approx(42.0)


# ---------------------------------------------------------------------------
# Network counters (docs/network-security-plan.md, baseline extension)
# ---------------------------------------------------------------------------


def _recording_pool() -> tuple[MagicMock, list[tuple[Any, ...]], list[str]]:
    """Return a pool double that records INSERT params and SELECT SQL."""
    upserts: list[tuple[Any, ...]] = []
    selects: list[str] = []
    cur = MagicMock()

    async def _execute(sql: str, params: tuple[Any, ...]) -> None:
        if "INSERT INTO" in sql:
            upserts.append(params)
        elif "SELECT" in sql:
            selects.append(sql)

    cur.execute = _execute
    cur.fetchall = AsyncMock(return_value=[])
    cur.fetchone = AsyncMock(return_value=None)
    cur.__aenter__ = AsyncMock(return_value=cur)
    cur.__aexit__ = AsyncMock(return_value=False)
    conn = MagicMock()
    conn.cursor = MagicMock(return_value=cur)
    conn.commit = AsyncMock()
    conn.__aenter__ = AsyncMock(return_value=conn)
    conn.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.connection = MagicMock(return_value=conn)
    return pool, upserts, selects


@pytest.mark.asyncio
async def test_offered_counters_are_written_by_the_loop_without_notices_or_dow() -> (
    None
):
    pool, upserts, _selects = _recording_pool()
    hass = MagicMock()
    hass.data = {}
    updater = SentinelBaselineUpdater(
        hass,
        pool,
        {
            "sentinel_baseline_min_samples": 1,
            CONF_SENTINEL_BASELINE_WEEKLY_PATTERNS: True,
        },
    )
    kept = updater.offer_counters(
        {
            "network.client.3fa2c1b0.data_up_day_bytes": 250_000_000,
            "network.client_count": 38.0,
            "sensor.not_a_counter": 5.0,  # an entity id: not this path's business
            "network.client.bad.usage_up_mbps": float("inf"),
            "network.client.bool.blocked_day": True,
        }
    )
    assert kept == 2
    # The offer itself touches no database; the loop's write does.
    assert upserts == []
    await updater._write_offered_counters()
    ids = {p[0] for p in upserts}
    assert ids == {
        "network.client.3fa2c1b0.data_up_day_bytes",
        "network.client_count",
    }
    # rolling + hourly per counter, and no day-of-week rows even though
    # weekly patterns are on.
    assert len(upserts) == 4
    assert all(not str(p[1]).startswith("hourly_stddev_") for p in upserts)
    # No notice was posted, so no notice store was ever created.
    assert hass.data == {}
    # A later offer replaces the earlier one; nothing offered writes nothing.
    updater.offer_counters({"network.client_count": 39.0})
    await updater._write_offered_counters()
    assert len(upserts) == 6
    assert updater.offer_counters({"sensor.x": 1.0}) == 0
    await updater._write_offered_counters()
    assert len(upserts) == 6


@pytest.mark.asyncio
async def test_counter_rows_of_departed_clients_are_pruned_once_a_day() -> None:
    pool, _upserts, _selects = _recording_pool()
    cur = pool.connection.return_value.cursor.return_value
    deletes: list[tuple[Any, ...]] = []
    original = cur.execute

    async def _execute(sql: str, params: tuple[Any, ...] = ()) -> None:
        if "DELETE" in sql:
            deletes.append(params)
            return
        await original(sql, params)

    cur.execute = _execute
    updater = SentinelBaselineUpdater(MagicMock(), pool, {})
    await updater._write_offered_counters()
    await updater._write_offered_counters()
    assert deletes == [("network.%", COUNTER_ROW_RETENTION_DAYS)]
    updater._last_counter_prune = datetime.now(tz=UTC) - timedelta(days=2)
    await updater._write_offered_counters()
    assert len(deletes) == 2


@pytest.mark.asyncio
async def test_ready_entity_ids_leave_the_network_counters_out() -> None:
    pool, _upserts, _selects = _recording_pool()
    conn = pool.connection.return_value
    cur = conn.cursor.return_value
    cur.fetchall = AsyncMock(
        return_value=[
            {"entity_id": "sensor.washer_power"},
            {"entity_id": f"{NETWORK_COUNTER_PREFIX}client.3fa2c1b0.data_up_day_bytes"},
        ]
    )
    updater = SentinelBaselineUpdater(MagicMock(), pool, {})
    assert await updater.async_fetch_ready_entity_ids() == ["sensor.washer_power"]


@pytest.mark.asyncio
async def test_fetch_counter_baselines_is_bounded_to_the_prefix_and_metrics() -> None:
    pool, _upserts, selects = _recording_pool()
    cur = pool.connection.return_value.cursor.return_value
    params: list[tuple[Any, ...]] = []
    original = cur.execute

    async def _execute(sql: str, p: tuple[Any, ...] = ()) -> None:
        params.append(p)
        await original(sql, p)

    cur.execute = _execute
    cur.fetchall = AsyncMock(
        return_value=[
            ("network.client.a.data_up_day_bytes", "hourly_avg_14", 800.0),
            ("network.client.a.data_up_day_bytes", "hourly_avg_15", float("nan")),
            ("network.client_count", "hourly_avg_14", 38.0),
            ("network.client.b.data_down_day_bytes", "hourly_avg_15", None),
        ]
    )
    updater = SentinelBaselineUpdater(MagicMock(), pool, {})
    result = await updater.async_fetch_counter_baselines(
        ["hourly_avg_14", "hourly_avg_15"]
    )
    assert result == {
        "network.client.a.data_up_day_bytes": {"hourly_avg_14": 800.0},
        "network.client_count": {"hourly_avg_14": 38.0},
    }
    assert any("LIKE" in sql and "ANY" in sql for sql in selects)
    assert params[-1][:2] == ("network.%", ["hourly_avg_14", "hourly_avg_15"])
    assert await updater.async_fetch_counter_baselines([]) == {}


def test_health_stats_leave_the_network_counters_out() -> None:
    from custom_components.home_generative_agent.sentinel.baseline import (  # noqa: PLC0415
        _FETCH_STATS_SQL,
    )

    assert "NOT LIKE 'network.%%'" in _FETCH_STATS_SQL


@pytest.mark.asyncio
async def test_router_integration_sensors_are_not_baselined_as_entities() -> None:
    """Eero makes a rate, signal, and traffic sensor per client: counters cover them."""
    pool, upserts, _selects = _recording_pool()
    cur = pool.connection.return_value.cursor.return_value
    deletes: list[tuple[Any, ...]] = []
    original = cur.execute

    async def _execute(sql: str, params: tuple[Any, ...] = ()) -> None:
        if "DELETE" in sql:
            deletes.append(params)
            return
        await original(sql, params)

    cur.execute = _execute
    updater = SentinelBaselineUpdater(MagicMock(), pool, {})
    eero = _entity(
        "sensor.family_room_tv_wireless_kro_family_room_tv_data_usage_day", "3e9"
    )
    eero["platform"] = "eero"
    plain = _entity("sensor.temperature", "22.5")
    plain["platform"] = "shelly"
    await updater._update_baselines(_snapshot([eero, plain]))
    assert {p[0] for p in upserts} == {"sensor.temperature"}
    # The rows it wrote before this rule are removed, once per process.
    assert deletes == [([eero["entity_id"]],)]
    await updater._update_baselines(_snapshot([eero, plain]))
    assert len(deletes) == 1


# ---------------------------------------------------------------------------
# Temperature and air pressure are judged by distance (#959)
# ---------------------------------------------------------------------------


def _unit_findings(
    state: str,
    baseline: float,
    unit: str,
    device_class: str = "",
    **params: Any,
) -> list[AnomalyFinding]:
    entity = _entity("sensor.outdoor", state)
    entity["attributes"] = {"unit_of_measurement": unit, "device_class": device_class}
    rule = _rule(entity_id="sensor.outdoor")
    # As discovery registers it: no threshold of its own.
    del rule["params"]["threshold_pct"]
    rule["params"].update(params)
    return evaluate_baseline_deviation(
        _snapshot([entity]),
        rule,
        {"sensor.outdoor": {METRIC_ROLLING_AVG: baseline}},
    )


@pytest.mark.parametrize(
    ("state", "baseline", "unit", "device_class", "fires"),
    [
        # Near zero a small swing was a huge percentage.
        ("1.0", 0.1, "°C", "temperature", False),
        ("1.0", 0.0, "°C", "temperature", False),
        ("-9.0", 0.5, "°C", "temperature", False),
        ("10.0", 0.0, "°C", "temperature", True),
        ("-11.0", 0.0, "°C", "", True),
        # A room at 20 needs what it needed: 10 degrees.
        ("29.0", 20.0, "°C", "temperature", False),
        ("30.0", 20.0, "°C", "temperature", True),
        # Fahrenheit: 18 degrees.
        ("49.0", 32.0, "°F", "temperature", False),
        ("50.5", 32.0, "°F", "temperature", True),
        ("305.0", 294.0, "K", "temperature", True),
        # K without the class is a lamp's colour, not a temperature.
        ("2710", 2700.0, "K", "", False),
        ("2710", 2700.0, "K", "color_temperature", False),
        # Air pressure could never move 50%.
        ("1030", 1013.0, "hPa", "atmospheric_pressure", True),
        ("1020", 1013.0, "hPa", "atmospheric_pressure", False),
        ("995", 1013.0, "mbar", "pressure", True),
        ("30.4", 29.92, "inHg", "", True),
        ("30.1", 29.92, "inHg", "pressure", False),
        ("103.0", 101.3, "kPa", "atmospheric_pressure", True),
        # A station at altitude says what it is.
        ("650", 700.0, "hPa", "atmospheric_pressure", True),
        ("650", 700.0, "hPa", "pressure", False),
        # The edges of the weather range, for a sensor that only says pressure.
        ("784", 800.0, "hPa", "pressure", True),
        ("784", 799.9, "hPa", "pressure", False),
        ("1116", 1100.0, "hPa", "pressure", True),
        ("1117", 1100.1, "hPa", "pressure", False),
        ("-20", 0.0, "hPa", "pressure", True),  # by percentage: zero average
        # Not air: a boiler, a pool filter, a tyre keep the percentage.
        ("1.07", 1.05, "bar", "pressure", False),
        ("1.6", 1.05, "bar", "pressure", True),
        ("14.3", 14.0, "psi", "pressure", False),
        ("103.0", 101.3, "kPa", "pressure", False),
        ("50", 32.0, "psi", "pressure", True),
        # A unit with another device class is not a temperature.
        ("30.0", 20.0, "°C", "humidity", True),
        ("29.0", 20.0, "°C", "humidity", False),
        # Everything else keeps the percentage.
        ("58", 40.0, "%", "humidity", False),
        ("61", 40.0, "%", "humidity", True),
        ("900", 500.0, "ppm", "carbon_dioxide", True),
        ("10", 0.0, "W", "power", True),
    ],
)
def test_unusual_means_far_enough_for_the_kind_of_sensor(
    state: str,
    baseline: float,
    unit: str,
    device_class: str,
    fires: bool,  # noqa: FBT001
) -> None:
    """A percentage is wrong for a temperature and for air pressure (#959)."""
    assert bool(_unit_findings(state, baseline, unit, device_class)) is fires


def test_a_finding_by_distance_carries_the_distance_and_no_percentage() -> None:
    """One degree against 0.1 read "900% above"; this replaces that."""
    findings = _unit_findings("11.0", 0.5, "°C", "temperature")

    assert len(findings) == 1
    evidence = findings[0].evidence
    assert evidence["deviation_abs"] == 10.5
    assert evidence["threshold_abs"] == 10.0
    assert evidence["deviation_direction"] == "above"
    assert "deviation_pct" not in evidence
    assert "threshold_pct" not in evidence


def test_a_finding_by_percentage_is_what_it_was() -> None:
    """Same evidence, in the same order: the alert id hashes it in order."""
    findings = _unit_findings("61", 40.0, "%", "humidity")

    assert len(findings) == 1
    evidence = findings[0].evidence
    assert list(evidence) == [
        "rule_id",
        "template_id",
        "entity_id",
        "friendly_name",
        "unit_of_measurement",
        "device_class",
        "current_value",
        "baseline_value",
        "deviation_pct",
        "deviation_direction",
        "threshold_pct",
        "metric",
        "last_changed",
    ]
    assert evidence["deviation_pct"] == 52.5
    assert evidence["threshold_pct"] == 50.0


@pytest.mark.parametrize(
    ("state", "baseline", "unit", "threshold_abs", "fires"),
    [
        ("3.0", 0.0, "°C", 2.0, True),
        ("12.0", 0.0, "°C", 20.0, False),
        ("3.0", 0.0, "°C", "2", True),
        # On any sensor, the percentage included.
        ("45", 40.0, "%", 4.0, True),
        ("61", 40.0, "%", 30.0, False),
        # Not a usable distance: the sensor's own rule stands.
        ("11.0", 0.0, "°C", 0.0, True),
        ("3.0", 0.0, "°C", -1.0, False),
        ("3.0", 0.0, "°C", True, False),
        ("3.0", 0.0, "°C", float("nan"), False),
        ("3.0", 0.0, "°C", float("inf"), False),
        ("3.0", 0.0, "°C", "soon", False),
    ],
)
def test_a_rule_can_set_its_own_distance(
    state: str,
    baseline: float,
    unit: str,
    threshold_abs: object,
    fires: bool,  # noqa: FBT001
) -> None:
    """The threshold_abs param is in the sensor's unit."""
    findings = _unit_findings(state, baseline, unit, threshold_abs=threshold_abs)

    assert bool(findings) is fires


@pytest.mark.parametrize(
    ("state", "threshold_pct", "fires"),
    [("22.0", 5.0, True), ("28.0", 300.0, False), ("35.0", 300.0, False)],
)
def test_a_rule_tuned_by_percentage_keeps_its_percentage(
    state: str,
    threshold_pct: float,
    fires: bool,  # noqa: FBT001
) -> None:
    """Only a user sets threshold_pct; the upgrade must not drop it."""
    findings = _unit_findings(
        state, 20.0, "°C", "temperature", threshold_pct=threshold_pct
    )

    assert bool(findings) is fires
    if findings:
        assert findings[0].evidence["threshold_pct"] == threshold_pct


@pytest.mark.parametrize(
    ("state", "unit", "mean", "std", "params", "fires"),
    [
        # No spread yet: the floor alone. 30% of 1013 hPa was never reached.
        ("1030", "hPa", 1013.0, None, {}, True),
        ("1020", "hPa", 1013.0, None, {}, False),
        # 30% of 1 degree made 1.5 an anomaly.
        ("1.5", "°C", 1.0, None, {}, False),
        ("12.0", "°C", 1.0, None, {}, True),
        # A wide spread still wins over the floor.
        ("14.0", "°C", 1.0, 7.0, {}, False),
        ("16.0", "°C", 1.0, 7.0, {}, True),
        # Other sensors keep the percentage floor.
        ("52", "%", 40.0, None, {}, False),
        ("53", "%", 40.0, None, {}, True),
        # ... unless the rule sets a distance, or a temperature a percentage.
        ("45", "%", 40.0, None, {"threshold_abs": 4.0}, True),
        ("1.5", "°C", 1.0, None, {"threshold_pct": 50.0}, True),
    ],
)
def test_the_hour_of_week_floor_is_a_distance_for_these_sensors(  # noqa: PLR0913
    state: str,
    unit: str,
    mean: float,
    std: float | None,
    params: dict[str, Any],
    fires: bool,  # noqa: FBT001
) -> None:
    """The day-of-week path had the same percentage floor (#959)."""
    snapshot = _dow_snapshot("sensor.temp", state, hour=10, dow=0)
    snapshot["entities"][0]["attributes"] = {"unit_of_measurement": unit}
    rule = _dow_rule()
    rule["params"].update(params)
    dow_data: dict[str, dict[str, tuple[float, int]]] = {
        "sensor.temp": {"hourly_avg_0_10": (mean, 50)}
    }
    if std is not None:
        dow_data["sensor.temp"]["hourly_stddev_0_10"] = (std, 50)

    findings = evaluate_time_of_day_anomaly(
        snapshot, rule, {}, dow_data=dow_data, dow_min_samples=4
    )

    assert bool(findings) is fires
