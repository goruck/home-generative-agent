# ruff: noqa: S101
"""
Tests for telling a failing Sentinel discovery from a quiet one (#1173).

Every hourly cycle timed out for 2.5 days on the maintainer's box and nothing
in the UI said so: the health sensor read 0 candidates, as after a cycle that
found nothing new.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.config_entries import ConfigEntryDisabler
from homeassistant.helpers import issue_registry as ir
from pytest_homeassistant.common import MockConfigEntry

import custom_components.home_generative_agent as hga_component
from custom_components.home_generative_agent.const import DOMAIN
from custom_components.home_generative_agent.core import discovery_guard as guard
from custom_components.home_generative_agent.core.sentinel_health_sensor import (
    SentinelHealthSensor,
)
from custom_components.home_generative_agent.core.utils import SentinelLLMDeferredError
from custom_components.home_generative_agent.sentinel import discovery_engine as de
from custom_components.home_generative_agent.sentinel.discovery_engine import (
    SentinelDiscoveryEngine,
)

from .test_fallback_setup import _fallback_setup_data, _patch_setup_dependencies

if TYPE_CHECKING:
    from collections.abc import Iterator

    from homeassistant.core import HomeAssistant

    from custom_components.home_generative_agent.sentinel.discovery_store import (
        DiscoveryStore,
    )

ENTRY_ID = "entry-1"
LIMIT = guard.DISCOVERY_FAILURES_BEFORE_ISSUE
GOOD = json.dumps({"candidates": []})
COMPONENT = Path(__file__).parents[3] / "custom_components" / "home_generative_agent"


class _Store:
    def __init__(self, records: list[dict[str, Any]] | None = None) -> None:
        self.records = records or []

    async def async_get_latest(self, limit: int) -> list[dict[str, Any]]:
        return list(reversed(self.records[-limit:]))

    async def async_append(self, payload: dict[str, Any]) -> None:
        self.records.append(payload)

    def close(self, _latch: Any = None) -> None:
        pass


@pytest.fixture(autouse=True)
def _quiet_cycle() -> Iterator[None]:
    """Leave only the model call of a cycle to the tests."""
    with (
        patch.object(
            de,
            "async_build_full_state_snapshot",
            AsyncMock(return_value={"entities": [], "derived": {}}),
        ),
        patch.object(de, "reduce_snapshot_for_discovery", return_value={}),
        patch.object(de, "wait_sentinel_call_gap", AsyncMock()),
    ):
        yield


def _engine(
    hass: HomeAssistant, store: _Store | None = None, model: Any = None
) -> SentinelDiscoveryEngine:
    return SentinelDiscoveryEngine(
        hass=hass,
        options={},
        model=model or SimpleNamespace(model="qwen-test"),
        store=cast("DiscoveryStore", store or _Store()),
        entry_id=ENTRY_ID,
    )


async def _cycle(
    engine: SentinelDiscoveryEngine, reply: Any = GOOD, times: int = 1
) -> None:
    """Run cycles whose model call answers with *reply*, or raises it."""
    call = (
        AsyncMock(side_effect=reply)
        if isinstance(reply, BaseException)
        else AsyncMock(return_value=SimpleNamespace(content=reply))
    )
    with patch.object(de, "run_sentinel_model_call", call):
        for _ in range(times):
            await engine.async_run_now()


def _issues(hass: HomeAssistant) -> dict[str, ir.IssueEntry]:
    """Return this entry's active discovery issues by translation key."""
    return {
        str(issue.translation_key): issue
        for (domain, issue_id), issue in ir.async_get(hass).issues.items()
        if domain == DOMAIN
        and issue_id.startswith(guard.ISSUE_DISCOVERY_FAILING)
        and issue_id.endswith(ENTRY_ID)
        and issue.active
    }


TIMEOUT_ISSUE = "sentinel_discovery_failing_timeout"
DEFERRED_ISSUE = "sentinel_discovery_failing_deferred"


@pytest.mark.parametrize(
    ("reply", "outcome", "issue"),
    [
        (TimeoutError(), "timeout", TIMEOUT_ISSUE),
        (OSError("refused"), "llm_error", "sentinel_discovery_failing_llm_error"),
        (
            SentinelLLMDeferredError("discovery", "deferred"),
            "deferred",
            DEFERRED_ISSUE,
        ),
        ("", "empty_output", "sentinel_discovery_failing_invalid_output"),
        ("not json", "invalid_output", "sentinel_discovery_failing_invalid_output"),
        ("{}", "invalid_output", "sentinel_discovery_failing_invalid_output"),
    ],
)
@pytest.mark.asyncio
async def test_each_failure_is_named_and_raised_after_the_limit(
    hass: HomeAssistant, reply: Any, outcome: str, issue: str
) -> None:
    """A failed cycle shows its outcome; the Nth in a row raises its notice."""
    engine = _engine(hass)
    await _cycle(engine, reply, LIMIT - 1)
    assert await engine.async_health() == {
        "last_outcome": outcome,
        "last_success": None,
        "consecutive_failures": LIMIT - 1,
    }
    assert not _issues(hass)

    await _cycle(engine, reply)
    raised = _issues(hass)
    assert list(raised) == [issue]
    assert raised[issue].translation_placeholders == {"model": "qwen-test"}


@pytest.mark.asyncio
async def test_a_good_cycle_clears_the_notice_and_the_count(
    hass: HomeAssistant,
) -> None:
    """The first finished cycle resets everything, also with no candidates."""
    engine = _engine(hass)
    await _cycle(engine, TimeoutError(), LIMIT)
    assert _issues(hass)
    await _cycle(engine)
    assert not _issues(hass)
    health = await engine.async_health()
    assert health["last_outcome"] == "ok"
    assert health["last_success"]
    assert health["consecutive_failures"] == 0

    await _cycle(engine, TimeoutError(), LIMIT - 1)
    assert not _issues(hass)
    assert (await engine.async_health())["last_success"] == health["last_success"]


@pytest.mark.asyncio
async def test_a_snapshot_failure_and_an_unexpected_error_count(
    hass: HomeAssistant,
) -> None:
    """Cycles that never reach the model are failed cycles too."""
    engine = _engine(hass)
    with patch.object(
        de, "async_build_full_state_snapshot", AsyncMock(side_effect=ValueError)
    ):
        await engine.async_run_now()
    assert (await engine.async_health())["last_outcome"] == "snapshot_error"
    with (
        patch.object(
            de, "async_build_full_state_snapshot", AsyncMock(side_effect=LookupError)
        ),
        pytest.raises(LookupError),
    ):
        await engine.async_run_now()
    health = await engine.async_health()
    assert health["last_outcome"] == "error"
    assert health["consecutive_failures"] == 2


@pytest.mark.asyncio
async def test_the_placeholder_model_is_no_model(hass: HomeAssistant) -> None:
    """A provider down at setup reads as no model, not as an empty reply."""
    engine = _engine(hass, model=cast("Any", hga_component).NullChat())
    for _ in range(LIMIT):
        await engine.async_run_now()
    assert (await engine.async_health())["last_outcome"] == "no_model"
    assert list(_issues(hass)) == ["sentinel_discovery_failing_no_model"]


@pytest.mark.asyncio
async def test_alternating_causes_keep_one_notice_and_its_dismissal(
    hass: HomeAssistant,
) -> None:
    """Causes that take turns raise one notice, and an Ignore on it holds."""
    engine = _engine(hass)
    deferred = SentinelLLMDeferredError("discovery", "deferred")
    for _ in range(LIMIT // 2):
        await _cycle(engine, deferred)
        await _cycle(engine, TimeoutError())
    assert list(_issues(hass)) == [TIMEOUT_ISSUE]
    ir.async_ignore_issue(hass, DOMAIN, f"{TIMEOUT_ISSUE}_{ENTRY_ID}", ignore=True)

    for _ in range(LIMIT):
        await _cycle(engine, deferred)
        await _cycle(engine, TimeoutError())
    issues = _issues(hass)
    assert list(issues) == [TIMEOUT_ISSUE]
    assert issues[TIMEOUT_ISSUE].dismissed_version


@pytest.mark.asyncio
async def test_a_new_lasting_cause_replaces_an_ignored_notice(
    hass: HomeAssistant,
) -> None:
    """An Ignore on one cause does not hide another that lasts as long."""
    engine = _engine(hass)
    await _cycle(engine, TimeoutError(), LIMIT)
    ir.async_ignore_issue(hass, DOMAIN, f"{TIMEOUT_ISSUE}_{ENTRY_ID}", ignore=True)
    deferred = SentinelLLMDeferredError("discovery", "deferred")
    await _cycle(engine, deferred, LIMIT - 1)
    assert list(_issues(hass)) == [TIMEOUT_ISSUE]
    await _cycle(engine, deferred)
    issues = _issues(hass)
    assert list(issues) == [DEFERRED_ISSUE]
    assert issues[DEFERRED_ISSUE].dismissed_version is None


@pytest.mark.asyncio
async def test_a_reload_keeps_the_notice_until_a_cycle_finishes(
    hass: HomeAssistant,
) -> None:
    """The reloaded engine names its new model at once and clears on success."""
    old = _engine(hass)
    await _cycle(old, TimeoutError(), LIMIT)
    ir.async_ignore_issue(hass, DOMAIN, f"{TIMEOUT_ISSUE}_{ENTRY_ID}", ignore=True)
    await old.stop()

    new = _engine(hass, model=SimpleNamespace(model="other"))
    await _cycle(new, TimeoutError())
    issue = _issues(hass)[TIMEOUT_ISSUE]
    assert issue.translation_placeholders == {"model": "other"}
    assert issue.dismissed_version
    await _cycle(new)
    assert not _issues(hass)


@pytest.mark.asyncio
async def test_a_cycle_that_outlives_the_stop_changes_nothing(
    hass: HomeAssistant,
) -> None:
    """A stopped engine neither raises nor clears the next one's notice."""
    engine = _engine(hass)
    await _cycle(engine, TimeoutError(), LIMIT)
    await engine.stop()
    engine._note_outcome("ok")
    assert list(_issues(hass)) == [TIMEOUT_ISSUE]


@pytest.mark.asyncio
async def test_last_success_survives_a_restart_and_is_not_the_models_word(
    hass: HomeAssistant,
) -> None:
    """The stored record gives the time, on Home Assistant's clock."""
    store = _Store()
    engine = _engine(hass, store)
    reply = {"candidates": [], "generated_at": "1999-01-01T00:00:00"}
    reply["completed_at"] = "1999-01-01T00:00:00"
    await _cycle(engine, json.dumps(reply))
    completed = store.records[-1]["completed_at"]
    assert not completed.startswith("1999")

    restarted = await _engine(hass, store).async_health()
    assert restarted == {
        "last_outcome": None,
        "last_success": completed,
        "consecutive_failures": 0,
    }
    # A record stored before this field existed says nothing.
    old = _Store([{"generated_at": "1999-01-01T00:00:00", "candidates": []}])
    assert (await _engine(hass, old).async_health())["last_success"] is None


@pytest.mark.parametrize("with_engine", [True, False])
@pytest.mark.asyncio
async def test_the_health_sensor_shows_it(
    hass: HomeAssistant,
    with_engine: bool,  # noqa: FBT001
) -> None:
    """The three attributes are there with discovery, and null without it."""
    engine = _engine(hass) if with_engine else None
    if engine is not None:
        await _cycle(engine, TimeoutError())
    sensor = SentinelHealthSensor(
        hass,
        {"sentinel_enabled": True},
        None,
        None,
        ENTRY_ID,
        discovery_engine=engine,
    )
    with patch.object(sensor, "async_write_ha_state"):
        await sensor._async_refresh()
    attrs = sensor.extra_state_attributes or {}
    assert attrs["discovery_last_outcome"] == ("timeout" if with_engine else None)
    assert attrs["discovery_consecutive_failures"] == (1 if with_engine else None)
    assert attrs["discovery_last_success"] is None


@pytest.mark.parametrize(
    "name",
    [
        "strings.json",
        "translations/en.json",
        "translations/cs.json",
        "translations/zh-Hans.json",
    ],
)
def test_every_cause_has_its_text(name: str) -> None:
    """Each notice exists, fills only {model}, and names the way to retry."""
    issues = json.loads((COMPONENT / name).read_text(encoding="utf-8"))["issues"]
    for cause in set(guard._CAUSES.values()):
        text = issues[cause]["description"]
        assert set(re.findall(r"{(\w+)}", text)) <= {"model"}
        assert "trigger_sentinel_discovery" in text
        assert "discovery_last_success" in text


@pytest.mark.asyncio
async def test_setup_with_discovery_off_and_a_disable_clear_the_notice(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no cycle left to clear it, setup and unload do; a reload keeps it."""
    entry = MockConfigEntry(domain=DOMAIN, entry_id=ENTRY_ID, options={})
    entry.add_to_hass(hass)
    component = cast("Any", hga_component)

    def _raise() -> None:
        guard.async_note_discovery_failure(
            hass,
            ENTRY_ID,
            cause=TIMEOUT_ISSUE,
            model="qwen-test",
            failures=LIMIT,
            cause_failures=LIMIT,
        )
        assert _issues(hass)

    data = _fallback_setup_data()
    data.options["sentinel_enabled"] = False
    _patch_setup_dependencies(hass, monkeypatch, data)
    _raise()
    assert await component.async_setup_entry(hass, entry)
    assert not _issues(hass)

    _raise()
    assert await component.async_unload_entry(hass, entry) is True
    assert _issues(hass)

    assert await component.async_setup_entry(hass, entry)
    _raise()
    object.__setattr__(entry, "disabled_by", ConfigEntryDisabler.USER)
    assert await component.async_unload_entry(hass, entry) is True
    assert not _issues(hass)

    _raise()
    await component.async_remove_entry(hass, entry)
    assert not _issues(hass)
