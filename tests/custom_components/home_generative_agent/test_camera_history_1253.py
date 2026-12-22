# ruff: noqa: S101
"""
Assist can answer questions about past camera activity (#1253).

The video analyzer stores every caption for 30 days, but no tool read them:
asked for a week of camera activity, Assist said it could only see the latest
event per camera. get_camera_history reads them for a period.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import homeassistant.util.dt as dt_util
import psycopg
import pytest
import yaml
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import entity_registry as er

from custom_components.home_generative_agent.agent import tools as hga_tools
from custom_components.home_generative_agent.agent.tool_failure import ToolFailure
from custom_components.home_generative_agent.const import CONF_VIDEO_ANALYZER_MODE
from custom_components.home_generative_agent.core import caption_store

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from homeassistant.core import HomeAssistant

_NOW = datetime(2026, 12, 22, 15, 0, tzinfo=UTC)
_POOL = object()


class _Calls:
    """Stands in for async_caption_history, recording what it was asked."""

    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = rows or []
        self.kwargs: list[dict[str, Any]] = []

    async def __call__(self, pool: Any, **kwargs: Any) -> list[dict[str, Any]]:
        assert pool is not None
        self.kwargs.append(kwargs)
        return self.rows


def _row(  # noqa: PLR0913
    camera: str,
    content: str,
    hours_ago: float,
    total: int,
    *,
    notified: Any = None,
    unknown_person: Any = None,
) -> dict[str, Any]:
    return {
        "camera": camera,
        "content": content,
        "notified": notified,
        "unknown_person": unknown_person,
        "created_at": _NOW - timedelta(hours=hours_ago),
        "total": total,
    }


def _config(hass: HomeAssistant, *, pool: Any = _POOL, **options: Any) -> Any:
    return {
        "configurable": {
            "hass": hass,
            "hga_runtime_data": SimpleNamespace(pool=pool),
            "options": options,
        }
    }


async def _call(
    hass: HomeAssistant, calls: _Calls, config: Any = None, **args: Any
) -> Any:
    tool: Any = hga_tools.get_camera_history
    with (
        patch.object(hga_tools, "async_caption_history", calls),
        patch.object(dt_util, "utcnow", return_value=_NOW),
    ):
        return await tool.coroutine(config=config or _config(hass), **args)


def _history(result: str) -> dict[str, Any]:
    assert not isinstance(result, ToolFailure), result
    return yaml.safe_load(result)["camera_history"]


async def test_no_database_is_a_refusal(hass: HomeAssistant) -> None:
    result = await _call(hass, _Calls(), _config(hass, pool=None))
    assert isinstance(result, ToolFailure)
    assert "no database" in result


async def test_no_period_reads_the_last_day_and_says_so(hass: HomeAssistant) -> None:
    calls = _Calls()
    history = _history(await _call(hass, calls))

    assert calls.kwargs == [
        {
            "since": _NOW - timedelta(days=1),
            "until": _NOW,
            "cap": hga_tools.CAMERA_HISTORY_MAX_PER_CAMERA_ALL,
            "camera": None,
        }
    ]
    assert history["period_used"].startswith("No period was given")
    assert history["cameras"] == "No camera captions are stored for this period."


async def test_a_week_is_read_in_local_time(hass: HomeAssistant) -> None:
    await hass.config.async_set_time_zone("America/Los_Angeles")
    calls = _Calls()
    history = _history(
        await _call(
            hass,
            calls,
            local_start_time="2026-12-15T07:00:00",
            local_end_time="2026-12-22T07:00:00",
        )
    )

    # 07:00 Pacific is 15:00 UTC, whatever offset the model writes.
    assert calls.kwargs[0]["since"] == _NOW - timedelta(days=7)
    assert calls.kwargs[0]["until"] == _NOW
    assert history["period_used"] == "2026-12-15 07:00 to 2026-12-22 07:00."


async def test_captions_are_grouped_by_camera_with_their_flags(
    hass: HomeAssistant,
) -> None:
    area = ar.async_get(hass).async_create("Porch")
    er.async_get(hass).async_get_or_create(
        "camera", "test", "front", suggested_object_id="front_door"
    )
    er.async_get(hass).async_update_entity("camera.front_door", area_id=area.id)
    calls = _Calls(
        [
            _row("front_door", "A courier leaves a parcel.", 1, 40, notified=True),
            _row("front_door", "A courier again.", 2, 40, notified=False),
            _row("front_door", "x" * 500, 3, 40, unknown_person=True),
            _row("side", "A cat crosses the lawn.", 5, 1),
        ]
    )
    history = _history(await _call(hass, calls))

    front, side = history["cameras"]
    assert front["camera_entity_id"] == "camera.front_door"
    assert front["area"] == "Porch"
    assert front["captions_in_period"] == 40
    assert front["shown"] == 3
    first, repeat, long = front["captions"]
    assert first == {
        "time": dt_util.as_local(_NOW - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M"),
        "caption": "A courier leaves a parcel.",
    }
    assert repeat["not_notified"] is True
    assert long["unknown_face"] is True
    assert len(long["caption"]) == hga_tools.CAMERA_HISTORY_CAPTION_MAX_CHARS
    # Every caption of the camera is shown: nothing to say about thinning.
    assert side == {
        "camera_entity_id": "camera.side",
        "captions_in_period": 1,
        "captions": [
            {
                "time": dt_util.as_local(_NOW - timedelta(hours=5)).strftime(
                    "%Y-%m-%d %H:%M"
                ),
                "caption": "A cat crosses the lawn.",
            }
        ],
    }


async def test_one_camera_is_read_by_its_name(hass: HomeAssistant) -> None:
    hass.states.async_set("camera.front_door", "idle", {"friendly_name": "Front Door"})
    calls = _Calls()
    await _call(hass, calls, camera_name="front door")

    assert calls.kwargs[0]["camera"] == "front_door"
    assert calls.kwargs[0]["cap"] == hga_tools.CAMERA_HISTORY_MAX_PER_CAMERA


async def test_an_unknown_camera_lists_the_cameras(hass: HomeAssistant) -> None:
    hass.states.async_set("camera.front_door", "idle", {"friendly_name": "Front"})
    calls = _Calls()
    result = await _call(hass, calls, camera_name="garage")

    assert isinstance(result, ToolFailure)
    assert "Front" in result
    assert calls.kwargs == []


@pytest.mark.parametrize("blank", ["", "null", "None"])
async def test_a_blank_camera_means_every_camera(
    hass: HomeAssistant, blank: str
) -> None:
    calls = _Calls()
    await _call(hass, calls, camera_name=blank, local_start_time="")
    assert calls.kwargs[0]["camera"] is None


@pytest.mark.parametrize(
    ("start", "end", "said"),
    [
        ("last week", None, "start_time not valid"),
        ("2026-12-22T08:00:00", "2026-12-22T07:00:00", "before the end"),
    ],
)
async def test_a_bad_period_is_a_refusal(
    hass: HomeAssistant, start: str, end: str | None, said: str
) -> None:
    calls = _Calls()
    result = await _call(hass, calls, local_start_time=start, local_end_time=end)
    assert isinstance(result, ToolFailure)
    assert said in result
    assert calls.kwargs == []


async def test_a_period_past_the_retention_says_so(hass: HomeAssistant) -> None:
    start = dt_util.as_local(_NOW - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%S")
    history = _history(await _call(hass, _Calls(), local_start_time=start))
    assert "kept for 30 days" in history["retention_note"]


async def test_no_captions_with_video_analysis_off_says_why(
    hass: HomeAssistant,
) -> None:
    config = _config(hass, **{CONF_VIDEO_ANALYZER_MODE: "disable"})
    history = _history(await _call(hass, _Calls(), config))
    assert "Video analysis is turned off" in history["cameras"]


@pytest.mark.parametrize("error", [TimeoutError(), psycopg.OperationalError("gone")])
async def test_a_database_failure_is_a_refusal(
    hass: HomeAssistant, error: Exception
) -> None:
    async def _fail(_pool: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise error

    tool: Any = hga_tools.get_camera_history
    with patch.object(hga_tools, "async_caption_history", _fail):
        result = await tool.coroutine(config=_config(hass))
    assert isinstance(result, ToolFailure)
    assert "could not be read" in result


# The query itself, against a pool that records it (the SQL was run against
# Postgres 16 by hand: thinning, prefix matching and pre-field captions).


class _Cursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    async def fetchall(self) -> list[dict[str, Any]]:
        return self._rows


class _Conn:
    def __init__(self) -> None:
        self.executed: list[tuple[str, Any]] = []

    async def execute(self, query: str, params: Any = None) -> _Cursor:
        self.executed.append((query, params))
        return _Cursor([{"camera": "side"}])

    @asynccontextmanager
    async def transaction(self) -> AsyncGenerator[None]:
        yield


class _Pool:
    def __init__(self) -> None:
        self.conn = _Conn()

    @asynccontextmanager
    async def connection(self) -> AsyncGenerator[_Conn]:
        yield self.conn


@pytest.mark.parametrize(
    ("camera", "prefix"), [(None, None), ("side", "video_analysis.side")]
)
async def test_the_query_matches_a_camera_on_its_whole_namespace(
    camera: str | None, prefix: str | None
) -> None:
    pool: Any = _Pool()
    rows = await caption_store.async_caption_history(
        pool, since=_NOW - timedelta(days=7), until=_NOW, cap=15, camera=camera
    )

    assert rows == [{"camera": "side"}]
    (timeout, _), (query, params) = pool.conn.executed
    assert "statement_timeout" in timeout
    # "_" escaped: video_analysis_x.* is not a caption namespace.
    assert params["pattern"] == r"video\_analysis.%"
    assert params["prefix"] == prefix
    assert "prefix = %(prefix)s" in query
    assert params["cap"] == 15


async def test_many_cameras_share_the_total(hass: HomeAssistant) -> None:
    cameras = 20
    rows = [
        _row(f"cam_{c:02}", f"cam {c} caption {i}", i, 50)
        for c in range(cameras)
        for i in range(hga_tools.CAMERA_HISTORY_MAX_PER_CAMERA_ALL)
    ]
    history = _history(await _call(hass, _Calls(rows)))

    share = hga_tools.CAMERA_HISTORY_MAX_TOTAL // cameras
    assert len(history["cameras"]) == cameras
    for entry in history["cameras"]:
        assert entry["shown"] == share
        texts = [c["caption"] for c in entry["captions"]]
        # Newest and oldest of the camera's sample are both kept.
        assert texts[0].endswith("caption 0")
        assert texts[-1].endswith(
            f"caption {hga_tools.CAMERA_HISTORY_MAX_PER_CAMERA_ALL - 1}"
        )
    total = sum(len(e["captions"]) for e in history["cameras"])
    assert total <= hga_tools.CAMERA_HISTORY_MAX_TOTAL


def test_spread_keeps_both_ends() -> None:
    assert hga_tools._spread(list(range(10)), 4) == [0, 3, 6, 9]
    assert hga_tools._spread(list(range(10)), 1) == [0]
    assert hga_tools._spread([1, 2], 5) == [1, 2]


async def test_the_time_shown_is_when_the_frame_was_captured(
    hass: HomeAssistant,
) -> None:
    await hass.config.async_set_time_zone("America/Los_Angeles")
    # Captured 23:59 local, stored (analyzed) after midnight.
    row = _row("side", "A fox.", 0, 1)
    row["key"] = "snapshot_20261221_235930.jpg"
    late = _row("side", "Odd key.", 0, 2)
    late["key"] = "not-a-snapshot"
    history = _history(await _call(hass, _Calls([row, late])))

    seen, fallback = history["cameras"][0]["captions"]
    assert seen["time"] == "2026-12-21 23:59"
    assert fallback["time"] == "2026-12-22 07:00"


async def test_a_future_period_is_a_refusal(hass: HomeAssistant) -> None:
    await hass.config.async_set_time_zone("UTC")
    calls = _Calls()
    result = await _call(
        hass,
        calls,
        local_start_time="2026-12-23T08:00:00",
        local_end_time="2026-12-23T10:00:00",
    )
    assert isinstance(result, ToolFailure)
    assert "before now" in result
    assert calls.kwargs == []


async def test_a_period_running_past_now_ends_now(hass: HomeAssistant) -> None:
    await hass.config.async_set_time_zone("UTC")
    calls = _Calls()
    history = _history(
        await _call(
            hass,
            calls,
            local_start_time="2026-12-22T08:00:00",
            local_end_time="2026-12-23T10:00:00",
        )
    )
    assert calls.kwargs[0]["until"] == _NOW
    assert history["period_used"] == "2026-12-22 08:00 to 2026-12-22 15:00."


async def test_an_impossible_date_is_a_refusal(hass: HomeAssistant) -> None:
    result = await _call(hass, _Calls(), local_start_time="2026-02-29T10:00:00")
    assert isinstance(result, ToolFailure)
    assert "start_time not valid" in result
