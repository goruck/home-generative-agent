# ruff: noqa: S101
"""Appliances that are off most of the day are not anomalies in use (#1264)."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.core import State
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.sentinel.baseline import (
    METRIC_ACTIVE_SHARE,
    METRIC_ROLLING_AVG,
    MOSTLY_IDLE_MAX_SHARE,
    SentinelBaselineUpdater,
    evaluate_baseline_deviation,
    evaluate_time_of_day_anomaly,
)
from custom_components.home_generative_agent.sentinel.discovery_engine import (
    SentinelDiscoveryEngine,
    _reports_ordinary_use,
)

if TYPE_CHECKING:
    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
    )

KETTLE = "sensor.kettle_power"
NOW = "2025-01-01T10:00:00+00:00"


def _snapshot(  # noqa: PLR0913
    state: str,
    entity_id: str = KETTLE,
    unit: str | None = "W",
    *,
    home: bool = True,
    people: bool = True,
    last_changed: str = NOW,
) -> FullStateSnapshot:
    person = ["person.a"] if people else []
    return cast(
        "FullStateSnapshot",
        {
            "entities": [
                {
                    "entity_id": entity_id,
                    "domain": "sensor",
                    "state": state,
                    "friendly_name": None,
                    "area": None,
                    "attributes": {
                        "device_class": "power",
                        "unit_of_measurement": unit,
                    },
                    "last_changed": last_changed,
                    "last_updated": last_changed,
                }
            ],
            "derived": {
                "now": NOW,
                "is_night": False,
                "anyone_home": home,
                "people_home": person if home else [],
                "people_away": [] if home else person,
            },
        },
    )


def _rule(entity_id: str = KETTLE, **params: Any) -> dict[str, Any]:
    return {
        "rule_id": "r",
        "template_id": "baseline_deviation",
        "params": {"entity_id": entity_id, **params},
    }


def _baselines(
    share: float | None = 0.02, average: float = 4.0, entity_id: str = KETTLE
) -> dict[str, dict[str, float]]:
    values = {METRIC_ROLLING_AVG: average, "hourly_avg_10": average}
    if share is not None:
        values[METRIC_ACTIVE_SHARE] = share
    return {entity_id: values}


def test_use_while_home_is_not_reported() -> None:
    """A kettle at 1.8 kW with someone home is a kettle in use."""
    snapshot = _snapshot("1800")
    assert evaluate_baseline_deviation(snapshot, _rule(), _baselines()) == []
    assert evaluate_time_of_day_anomaly(snapshot, _rule(), _baselines()) == []


def test_day_of_week_path_is_gated_too() -> None:
    """The weekly-pattern branch has its own finding and its own gate."""
    local = dt_util.as_local(dt_util.parse_datetime(NOW))  # type: ignore[arg-type]
    dow = {KETTLE: {f"hourly_avg_{local.weekday()}_{local.hour}": (4.0, 9)}}
    baselines = _baselines()
    home = _snapshot("1800")
    away = _snapshot("1800", home=False)
    assert evaluate_time_of_day_anomaly(home, _rule(), baselines, dow) == []
    assert len(evaluate_time_of_day_anomaly(away, _rule(), baselines, dow)) == 1


def test_use_while_everyone_is_away_is_reported() -> None:
    """Nobody is there to have switched it on."""
    snapshot = _snapshot("1800", home=False)
    assert len(evaluate_baseline_deviation(snapshot, _rule(), _baselines())) == 1


def test_home_without_person_entities_counts_as_occupied() -> None:
    """anyone_home is always False there, which does not mean empty."""
    snapshot = _snapshot("1800", home=False, people=False)
    assert evaluate_baseline_deviation(snapshot, _rule(), _baselines()) == []


@pytest.mark.parametrize(
    ("baselines", "rule"),
    [
        (_baselines(share=None), _rule()),
        (_baselines(share=MOSTLY_IDLE_MAX_SHARE), _rule()),
        (_baselines(share=0.9), _rule()),
        (_baselines(), _rule(threshold_pct=50.0)),
        (_baselines(), _rule(threshold_abs=100.0)),
    ],
    ids=["not measured", "at limit", "always on", "own percent", "own distance"],
)
def test_other_rules_still_report_while_home(
    baselines: dict[str, dict[str, float]], rule: dict[str, Any]
) -> None:
    """Only a sensor measured as idle, under an untuned rule, is held."""
    assert len(evaluate_baseline_deviation(_snapshot("1800"), rule, baselines)) == 1


def test_freezer_keeps_its_own_gate() -> None:
    """A stuck compressor must reach the sustained-deviation gate."""
    entity_id = "sensor.freezer_power"
    findings = evaluate_baseline_deviation(
        _snapshot("300", entity_id),
        _rule(entity_id),
        _baselines(entity_id=entity_id),
    )
    assert len(findings) == 1


def test_cycle_finished_notice_survives() -> None:
    """A dryer averages over 100 W, is idle by share, and still reports done."""
    entity_id = "sensor.dryer_power"
    recent = (dt_util.utcnow() - timedelta(minutes=2)).isoformat()
    findings = evaluate_baseline_deviation(
        _snapshot("1", entity_id, last_changed=recent),
        _rule(entity_id),
        _baselines(average=130.0, entity_id=entity_id),
    )
    assert len(findings) == 1
    assert findings[0].evidence["is_completion"] is True


def _updater(cursor: MagicMock) -> SentinelBaselineUpdater:
    cursor.__aenter__ = AsyncMock(return_value=cursor)
    cursor.__aexit__ = AsyncMock(return_value=False)
    conn = MagicMock()
    conn.cursor = MagicMock(return_value=cursor)
    conn.__aenter__ = AsyncMock(return_value=conn)
    conn.__aexit__ = AsyncMock(return_value=False)
    transaction = MagicMock()
    transaction.__aenter__ = AsyncMock()
    transaction.__aexit__ = AsyncMock(return_value=False)
    conn.transaction = MagicMock(return_value=transaction)
    pool = MagicMock()
    pool.connection = MagicMock(return_value=conn)
    return SentinelBaselineUpdater(MagicMock(), pool, {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "unit", "expected"),
    [
        ("9.9", "W", [0.0]),
        ("10", "W", [1.0]),
        ("0.05", "kW", [1.0]),
        ("-500", "W", [1.0]),
        ("500", "VA", []),
    ],
)
async def test_active_share_is_sampled_in_watts(
    state: str, unit: str, expected: list[float]
) -> None:
    """Each power sample is stored as active or idle, whatever its unit."""
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.fetchone = AsyncMock(return_value=None)
    await _updater(cursor)._update_baselines(_snapshot(state, unit=unit))
    written = [
        call.args[1][3]
        for call in cursor.execute.await_args_list
        if call.args[1][1] == METRIC_ACTIVE_SHARE
    ]
    assert written == expected


@pytest.mark.asyncio
async def test_fetch_mostly_idle_leaves_cyclical_loads_out() -> None:
    """A fridge is no idle appliance, by entity ID or by friendly name."""
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.fetchall = AsyncMock(
        return_value=[
            {"entity_id": KETTLE},
            ("sensor.fridge_power",),
            ("sensor.plug_7_power",),
        ]
    )
    updater = _updater(cursor)
    names = {"sensor.plug_7_power": "Garage Freezer Power"}
    updater._hass.states.get = lambda entity_id: (
        State(entity_id, "0", {"friendly_name": names[entity_id]})
        if entity_id in names
        else None
    )
    assert await updater.async_fetch_mostly_idle_entity_ids() == {KETTLE}
    cursor.execute.side_effect = RuntimeError("db down")
    assert await updater.async_fetch_mostly_idle_entity_ids() == set()


@pytest.mark.parametrize(
    ("paths", "summary", "kept"),
    [
        (["derived.anyone_home"], "Kettle power deviates from normal.", False),
        ([], "Kettle power deviates from normal.", False),
        (["not derived.anyone_home"], "Kettle power deviates from normal.", True),
        (["derived.anyone_home"], "Kettle power is above 2500 W.", True),
    ],
    ids=["home", "any time", "away", "threshold"],
)
def test_discovery_drops_ordinary_use(
    paths: list[str], summary: str, *, kept: bool
) -> None:
    """Discovery keeps only what a rule on an idle appliance can report."""
    engine = object.__new__(SentinelDiscoveryEngine)
    hass = MagicMock()
    hass.states.get.return_value = None
    engine._hass = hass
    candidate = {
        "candidate_id": "kettle",
        "title": "Kettle power",
        "summary": summary,
        "pattern": "power",
        "evidence_paths": [f"entities[entity_ids contains {KETTLE}].state", *paths],
    }
    novel, dropped = engine._filter_novel_candidates(
        [candidate], set(), [KETTLE], [], {KETTLE}
    )
    assert bool(novel) is kept
    if not kept:
        assert [d["dedupe_reason"] for d in dropped] == ["mostly_idle_sensor"]


def test_away_stated_in_suggested_type_is_kept() -> None:
    """The normalizer reads the occupancy from that field too."""
    candidate = {
        "candidate_id": "kettle",
        "title": "Kettle power",
        "summary": "Kettle power deviates from normal.",
        "pattern": "power",
        "suggested_type": "power anomaly while away",
        "evidence_paths": [f"entities[entity_ids contains {KETTLE}].state"],
    }
    assert not _reports_ordinary_use(candidate, {KETTLE})
