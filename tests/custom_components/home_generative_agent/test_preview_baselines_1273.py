# ruff: noqa: S101
"""The rule preview compares average-based rules as the engine does (#1273)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

import custom_components.home_generative_agent as hga_component
from custom_components.home_generative_agent.const import (
    CONF_SENTINEL_BASELINE_WEEKLY_PATTERNS,
)
from custom_components.home_generative_agent.sentinel.proposal_store import (
    ProposalStore,
)

SENSOR = "sensor.crawlspace_temperature"
# Wednesday 20:00 UTC, 12:00 in the test home's time zone (US/Pacific).
NOW = "2026-12-30T20:00:00+00:00"
HOURLY = "hourly_avg_20"
WEEKDAY_AVG = "hourly_avg_2_12"

UNUSUAL = "Crawlspace temperature is unusual."
UNUSUAL_FOR_HOUR = "Crawlspace temperature is unusual for the time of day."


@pytest.fixture(autouse=True)
def _frozen_home(hass, freezer) -> None:
    freezer.move_to(NOW)
    hass.states.async_set(
        SENSOR, "4.5", {"device_class": "temperature", "unit_of_measurement": "°C"}
    )


async def _preview(
    hass: Any,
    summary: str,
    *,
    baselines: dict[str, float] | None,
    weekday: dict[str, tuple[float, int]] | None = None,
) -> dict[str, Any]:
    """Preview a proposal; *baselines* None means baselines are off."""
    store = ProposalStore(hass)
    await store.async_append(
        {
            "candidate_id": "c1",
            "candidate": {
                "candidate_id": "c1",
                "title": "Crawlspace temperature",
                "summary": summary,
                "pattern": "",
                "suggested_type": "environmental",
                "confidence_hint": 0.7,
                "evidence_paths": [f"entities[entity_id={SENSOR}].state"],
            },
            "notes": "",
            "status": "draft",
        }
    )
    updater = None
    if baselines is not None:
        updater = SimpleNamespace(
            async_fetch_baselines=AsyncMock(
                return_value={SENSOR: baselines} if baselines else {}
            ),
            async_fetch_dow_data=AsyncMock(
                return_value={SENSOR: weekday} if weekday else {}
            ),
        )
    entry: Any = SimpleNamespace(
        entry_id="entry1",
        runtime_data=SimpleNamespace(
            options={CONF_SENTINEL_BASELINE_WEEKLY_PATTERNS: weekday is not None},
            proposal_store=store,
            baseline_updater=updater,
        ),
    )
    return await hga_component._preview_rule_proposal(hass, entry, candidate_id="c1")


@pytest.mark.parametrize(
    ("summary", "template_id", "metric"),
    [
        (UNUSUAL, "baseline_deviation", "rolling_avg"),
        (UNUSUAL_FOR_HOUR, "time_of_day_anomaly", HOURLY),
    ],
)
@pytest.mark.parametrize(("average", "would_trigger"), [(20.0, True), (4.6, False)])
async def test_preview_compares_with_the_stored_average(  # noqa: PLR0913
    hass, summary, template_id, metric, average, would_trigger
) -> None:
    response = await _preview(hass, summary, baselines={metric: average})

    assert response["status"] == "ok"
    assert response["template_id"] == template_id
    assert response["would_trigger"] is would_trigger
    assert response["matching_entity_ids"] == ([SENSOR] if would_trigger else [])


@pytest.mark.parametrize(
    ("summary", "baselines", "reason"),
    [
        (UNUSUAL, None, "baselines_off"),
        (UNUSUAL_FOR_HOUR, None, "baselines_off"),
        # The fetch leaves out an average with too few samples.
        (UNUSUAL, {}, "baseline_not_ready"),
        (UNUSUAL, {HOURLY: 20.0}, "baseline_not_ready"),
        (UNUSUAL, {"rolling_avg": float("nan")}, "baseline_not_ready"),
        (UNUSUAL_FOR_HOUR, {"rolling_avg": 20.0}, "baseline_not_ready"),
        (UNUSUAL_FOR_HOUR, {"hourly_avg_12": 20.0}, "baseline_not_ready"),
    ],
)
async def test_preview_without_an_average_does_not_say_it_would_not_trigger(
    hass, summary, baselines, reason
) -> None:
    response = await _preview(hass, summary, baselines=baselines)

    assert response["status"] == "baseline_unavailable"
    assert response["reason_code"] == reason
    assert "would_trigger" not in response


@pytest.mark.parametrize(
    ("baselines", "weekday", "would_trigger"),
    [
        # A full weekday average outweighs the hourly one, either way.
        ({HOURLY: 4.6}, {WEEKDAY_AVG: (20.0, 4)}, True),
        ({HOURLY: 20.0}, {WEEKDAY_AVG: (4.6, 4)}, False),
        # No hourly average yet: the engine compares with the weekday alone.
        ({}, {WEEKDAY_AVG: (20.0, 1)}, True),
        # No row for this weekday and hour: the hourly average decides.
        ({HOURLY: 20.0}, {"hourly_avg_3_12": (4.6, 4)}, True),
    ],
)
async def test_preview_uses_weekday_patterns_when_they_are_on(
    hass, baselines, weekday, would_trigger
) -> None:
    response = await _preview(
        hass, UNUSUAL_FOR_HOUR, baselines=baselines, weekday=weekday
    )

    assert response["status"] == "ok"
    assert response["would_trigger"] is would_trigger


async def test_preview_with_no_average_for_this_weekday_or_hour(hass) -> None:
    response = await _preview(
        hass,
        UNUSUAL_FOR_HOUR,
        baselines={},
        weekday={"hourly_avg_3_12": (20.0, 4)},
    )

    assert response["status"] == "baseline_unavailable"
    assert response["reason_code"] == "baseline_not_ready"
