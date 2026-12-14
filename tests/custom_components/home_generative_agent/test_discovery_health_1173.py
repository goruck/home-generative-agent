# ruff: noqa: S101
"""
Tests for telling a failing Sentinel discovery from a quiet one (#1173).

Every hourly cycle timed out for 2.5 days on the maintainer's box and nothing
in the UI said so: the health sensor read 0 candidates, as after a cycle that
found nothing new.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from homeassistant.config_entries import ConfigEntryDisabler
from homeassistant.helpers import issue_registry as ir
from pytest_homeassistant.common import MockConfigEntry

import custom_components.home_generative_agent as hga_component
from custom_components.home_generative_agent.const import DOMAIN
from custom_components.home_generative_agent.core import discovery_guard as guard
from custom_components.home_generative_agent.core.fallback import (
    EmptyModelContentError,
    ModelChainTimeoutError,
    ProviderStalledError,
)
from custom_components.home_generative_agent.core.sentinel_health_sensor import (
    SentinelHealthSensor,
)
from custom_components.home_generative_agent.core.subentry_resolver import (
    configured_sentinel_model,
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
        patch.object(guard, "_now", lambda: _Clock.now),
    ):
        yield


def _engine(
    hass: HomeAssistant,
    store: _Store | None = None,
    model: Any = None,
    model_key: str = "",
) -> SentinelDiscoveryEngine:
    return SentinelDiscoveryEngine(
        hass=hass,
        options={},
        model=model or SimpleNamespace(model="qwen-test"),
        store=cast("DiscoveryStore", store or _Store()),
        entry_id=ENTRY_ID,
        model_key=model_key,
    )


class _Clock:
    """The guard's clock; an hour passes before every cycle."""

    now = 0.0


async def _run(engine: SentinelDiscoveryEngine, after_s: float = 3600) -> None:
    _Clock.now += after_s
    await engine.async_run_now()


async def _cycle(
    engine: SentinelDiscoveryEngine, reply: Any = GOOD, times: int = 1
) -> None:
    """Run hourly cycles whose model call answers with *reply*, or raises it."""
    call = (
        AsyncMock(side_effect=reply)
        if isinstance(reply, BaseException)
        else AsyncMock(return_value=SimpleNamespace(content=reply))
    )
    with patch.object(de, "run_sentinel_model_call", call):
        for _ in range(times):
            await _run(engine)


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
        (
            ProviderStalledError("Ollama is not answering"),
            "timeout",
            TIMEOUT_ISSUE,
        ),
        (
            EmptyModelContentError("Empty model content after length-limited"),
            "empty_output",
            "sentinel_discovery_failing_invalid_output",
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
        await _run(engine)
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
async def test_the_count_survives_reloads(hass: HomeAssistant) -> None:
    """An entry reloaded about once an hour still gets its notice."""
    for _ in range(LIMIT - 1):
        engine = _engine(hass)
        await _cycle(engine, TimeoutError())
        await engine.stop()
    assert not _issues(hass)
    await _cycle(_engine(hass), TimeoutError())
    assert list(_issues(hass)) == [TIMEOUT_ISSUE]


@pytest.mark.asyncio
async def test_another_model_starts_over(hass: HomeAssistant) -> None:
    """The new model is not blamed for what the old one did."""
    await _cycle(_engine(hass, model_key="a"), TimeoutError(), LIMIT - 1)
    new = _engine(hass, model_key="b")
    await _cycle(new, TimeoutError())
    assert (await new.async_health())["consecutive_failures"] == 1
    assert not _issues(hass)

    await _cycle(new, TimeoutError(), LIMIT - 1)
    assert _issues(hass)
    _engine(hass, model_key="c")
    assert not _issues(hass)


@pytest.mark.asyncio
async def test_a_notice_whose_cause_is_gone_is_replaced(
    hass: HomeAssistant,
) -> None:
    """Also when no other cause comes six times in a row."""
    engine = _engine(hass)
    await _cycle(engine, TimeoutError(), LIMIT)
    for _ in range(LIMIT // 2):
        assert list(_issues(hass)) == [TIMEOUT_ISSUE]
        await _cycle(engine, OSError("x"))
        await _cycle(engine, "not json")
    assert list(_issues(hass)) == ["sentinel_discovery_failing_invalid_output"]


@pytest.mark.asyncio
async def test_a_brief_spell_does_not_replace_a_notice(hass: HomeAssistant) -> None:
    """With a short interval an evening of chat keeps the notice and Ignore."""
    engine = _engine(hass)
    await _cycle(engine, TimeoutError(), LIMIT)
    deferred = SentinelLLMDeferredError("discovery", "x")
    with patch.object(de, "run_sentinel_model_call", side_effect=deferred):
        for _ in range(LIMIT * 2):
            await _run(engine, after_s=300)
    assert list(_issues(hass)) == [TIMEOUT_ISSUE]


@pytest.mark.asyncio
async def test_the_notice_names_the_model_that_answered(hass: HomeAssistant) -> None:
    """Behind a dead primary it is the fallback whose replies are unusable."""
    engine = _engine(hass)
    reply = SimpleNamespace(content="no", response_metadata={"model": "fallback"})
    with patch.object(de, "run_sentinel_model_call", AsyncMock(return_value=reply)):
        for _ in range(LIMIT):
            await _run(engine)
    (issue,) = _issues(hass).values()
    assert issue.translation_placeholders == {"model": "fallback"}


@pytest.mark.asyncio
async def test_the_notice_names_the_model_its_cause_was_seen_on(
    hass: HomeAssistant,
) -> None:
    """A fallback's one bad reply does not make it the model that timed out."""
    engine = _engine(hass)
    await _cycle(engine, TimeoutError(), LIMIT - 1)
    reply = SimpleNamespace(content="no", response_metadata={"model": "fallback"})
    with patch.object(de, "run_sentinel_model_call", AsyncMock(return_value=reply)):
        await _run(engine)
    issue = _issues(hass)[TIMEOUT_ISSUE]
    assert issue.translation_placeholders == {"model": "qwen-test"}


@pytest.mark.asyncio
async def test_a_cancelled_cycle_leaves_the_counts(hass: HomeAssistant) -> None:
    """It has no outcome, so the last cycle's counts and outcome both stay."""
    engine = _engine(hass)
    engine._discovery_cycle_stats = {"candidates_generated": 3}
    with (
        patch.object(de, "run_sentinel_model_call", side_effect=asyncio.CancelledError),
        pytest.raises(asyncio.CancelledError),
    ):
        await engine._run_once()
    assert engine.discovery_cycle_stats == {"candidates_generated": 3}


def test_the_configured_model_is_read_from_the_settings() -> None:
    """Sentinel's own model, else Conversation's, whatever is up or down."""
    provider = SimpleNamespace(entry_id="p1")
    feature = SimpleNamespace()
    chat = (feature, "chat", provider, "big")
    own = (feature, "sentinel", provider, None)
    base = "custom_components.home_generative_agent.core.subentry_resolver."
    for paired, expected in (([chat], "p1|big"), ([chat, own], "p1|"), ([], "")):
        with (
            patch(base + "_options_for", return_value={}),
            patch(base + "resolve_model_provider_configs", return_value={}),
            patch(base + "resolve_feature_configs", return_value={}),
            patch(base + "resolved_feature_models", return_value=paired),
        ):
            assert configured_sentinel_model(cast("Any", None)) == expected


@pytest.mark.asyncio
async def test_failures_in_a_brief_outage_raise_nothing(hass: HomeAssistant) -> None:
    """Retries by hand, or a short interval, must also last long enough."""
    engine = _engine(hass)
    with patch.object(de, "run_sentinel_model_call", side_effect=TimeoutError()):
        for _ in range(LIMIT * 2):
            await _run(engine, after_s=60)
        assert not _issues(hass)
        await _run(engine, after_s=guard.DISCOVERY_FAILING_BEFORE_ISSUE_S)
    assert list(_issues(hass)) == [TIMEOUT_ISSUE]


@pytest.mark.asyncio
async def test_the_first_notice_names_the_usual_cause(hass: HomeAssistant) -> None:
    """One odd failure at the end does not name the notice."""
    engine = _engine(hass)
    await _cycle(engine, SentinelLLMDeferredError("discovery", "x"), LIMIT - 1)
    await _cycle(engine, TimeoutError())
    assert list(_issues(hass)) == [DEFERRED_ISSUE]


def _caused(err: Exception, cause: Exception) -> Exception:
    err.__cause__ = cause
    return err


@pytest.mark.parametrize(
    ("err", "outcome"),
    [
        (httpx.ReadTimeout("slow"), "timeout"),
        (ModelChainTimeoutError("all timed out"), "timeout"),
        # A server that is off is not a slow one.
        (httpx.ConnectTimeout("no answer"), "llm_error"),
        (
            _caused(ModelChainTimeoutError("all"), httpx.ConnectTimeout("off")),
            "llm_error",
        ),
        (ConnectionError("refused"), "llm_error"),
        (_caused(OSError("chain"), EmptyModelContentError("length")), "empty_output"),
    ],
)
def test_a_failed_call_is_sorted_by_what_went_wrong(
    err: Exception, outcome: str
) -> None:
    """Client timeouts and chain errors get the notice that fits them."""
    assert guard.failed_call_outcome(err) == outcome


@pytest.mark.asyncio
async def test_each_kind_of_failure_logs_its_first_occurrence(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """The notice names a log line; earlier timeouts must not use it up."""
    engine = _engine(hass)
    await _cycle(engine, TimeoutError(), 3)
    await _cycle(engine, OSError("model not found"))
    assert caplog.text.count("Discovery LLM call timed out") == 1
    assert "Discovery LLM call failed: model not found" in caplog.text


@pytest.mark.asyncio
async def test_counts_change_only_with_the_outcome(hass: HomeAssistant) -> None:
    """A running cycle does not show zeros beside the last one's ok."""
    engine = _engine(hass)
    engine._discovery_cycle_stats = {"candidates_generated": 3}
    seen: list[int] = []

    async def _call(*_args: Any, **_kwargs: Any) -> Any:
        seen.append(engine.discovery_cycle_stats["candidates_generated"])
        raise TimeoutError

    with patch.object(de, "run_sentinel_model_call", _call):
        await _run(engine)
    assert seen == [3]
    assert engine.discovery_cycle_stats["candidates_generated"] == 0


@pytest.mark.asyncio
async def test_with_discovery_off_manual_runs_raise_nothing(
    hass: HomeAssistant,
) -> None:
    """The trigger action works with discovery off, without a notice."""
    engine = _engine(hass)
    off = SentinelDiscoveryEngine(
        hass=hass,
        options={},
        model=engine._model,
        store=cast("DiscoveryStore", _Store()),
    )
    await _cycle(off, TimeoutError(), LIMIT)
    assert off.last_outcome == "timeout"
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

    hass.data[DOMAIN].clear()  # what a restart forgets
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
        health = guard.discovery_health(
            hass, ENTRY_ID, configured_sentinel_model(entry)
        )
        for _ in range(LIMIT):
            health.note_failure("timeout", "qwen-test")
            _Clock.now += 3600
        guard.async_sync_discovery_issue(hass, ENTRY_ID, health)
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


@pytest.mark.asyncio
async def test_the_prompt_shows_units_as_written(hass: HomeAssistant) -> None:
    """The model copies the unit it sees; an escape would reach the card (#1196)."""
    call = AsyncMock(return_value=SimpleNamespace(content=GOOD))
    reduced: dict[str, Any] = {
        "entities": [{"entity_ids": ["sensor.attic"], "unit": "°F"}]
    }
    with (
        patch.object(de, "reduce_snapshot_for_discovery", return_value=reduced),
        patch.object(de, "run_sentinel_model_call", call),
    ):
        await _run(_engine(hass))
    assert call.await_args is not None
    prompt = call.await_args.args[1][1].content
    assert '"unit":"°F"' in prompt
    assert "\\u00b0" not in prompt
