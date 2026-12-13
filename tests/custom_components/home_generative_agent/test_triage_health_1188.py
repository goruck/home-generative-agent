# ruff: noqa: S101
"""
Tests for telling a failing Sentinel triage from a working one (#1188).

Triage fails open: a model that times out on every call lets every alert
through, and the only sign was more alerts than usual.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.helpers import issue_registry as ir

from custom_components.home_generative_agent.const import DOMAIN
from custom_components.home_generative_agent.core import discovery_guard as guard
from custom_components.home_generative_agent.core.sentinel_health_sensor import (
    SentinelHealthSensor,
)
from custom_components.home_generative_agent.core.utils import SentinelLLMDeferredError
from custom_components.home_generative_agent.sentinel import triage as triage_mod
from custom_components.home_generative_agent.sentinel.engine import SentinelEngine
from custom_components.home_generative_agent.sentinel.models import AnomalyFinding
from custom_components.home_generative_agent.sentinel.triage import (
    TRIAGE_NOTIFY,
    TRIAGE_REASON_ERROR,
    SentinelTriageService,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from homeassistant.core import HomeAssistant

    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
    )

ENTRY_ID = "entry-1"
LIMIT = guard.TRIAGE_FAILURES_BEFORE_ISSUE
DECIDED = json.dumps(
    {"decision": "suppress", "reason_code": "benign", "triage_confidence": 0.9}
)
COMPONENT = Path(__file__).parents[3] / "custom_components" / "home_generative_agent"
SNAPSHOT = cast("FullStateSnapshot", {"entities": [], "derived": {}})
TIMEOUT_ISSUE = "sentinel_triage_failing_timeout"


class _Clock:
    """The guard's clock; two hours pass before every run."""

    now = 0.0


@pytest.fixture(autouse=True)
def _quiet_gate() -> Iterator[None]:
    """Run calls at once, on a clock the tests move."""
    _Clock.now = 0.0
    with (
        patch.object(triage_mod, "wait_sentinel_call_gap", AsyncMock()),
        patch.object(guard, "_now", lambda: _Clock.now),
    ):
        yield


def _finding(n: int = 0) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id=f"f-{n}",
        type="open_entry_while_away",
        severity="medium",
        confidence=0.8,
        triggering_entities=["binary_sensor.front_door"],
        evidence={},
        suggested_actions=[],
        is_sensitive=False,
    )


def _service(
    hass: HomeAssistant,
    model: Any = None,
    model_key: str = "",
    deployment: str = "cloud",
    max_per_run: int = 5,
) -> SentinelTriageService:
    return SentinelTriageService(
        model or SimpleNamespace(model="qwen-test"),
        deployment=deployment,
        max_per_run=max_per_run,
        hass=hass,
        entry_id=ENTRY_ID,
        model_key=model_key,
    )


async def _run(
    service: SentinelTriageService,
    *replies: Any,
    after_s: float = 7200,
) -> list[Any]:
    """Run one Sentinel run with a triage call per reply (raised if an error)."""
    _Clock.now += after_s
    side = [
        r if isinstance(r, BaseException) else SimpleNamespace(content=r)
        for r in replies
    ]
    service.begin_run()
    with patch.object(
        triage_mod, "run_sentinel_model_call", AsyncMock(side_effect=side)
    ):
        decisions = [
            await service.triage(_finding(n), SNAPSHOT) for n in range(len(replies))
        ]
    service.end_run()
    return decisions


def _issues(hass: HomeAssistant, prefix: str = guard.ISSUE_TRIAGE_FAILING) -> set[str]:
    """Return this entry's active issues of one feature, by translation key."""
    return {
        str(issue.translation_key)
        for (domain, issue_id), issue in ir.async_get(hass).issues.items()
        if domain == DOMAIN
        and issue_id.startswith(prefix)
        and issue_id.endswith(ENTRY_ID)
        and issue.active
    }


@pytest.mark.parametrize(
    ("reply", "outcome", "issue"),
    [
        (TimeoutError(), "timeout", TIMEOUT_ISSUE),
        (ConnectionError("refused"), "llm_error", "sentinel_triage_failing_llm_error"),
        ("not json", "invalid_output", "sentinel_triage_failing_invalid_output"),
        ("", "invalid_output", "sentinel_triage_failing_invalid_output"),
    ],
)
@pytest.mark.asyncio
async def test_runs_with_no_decision_raise_the_notice_that_fits(
    hass: HomeAssistant, reply: Any, outcome: str, issue: str
) -> None:
    """Every alert still goes out; after enough failed runs, a notice says why."""
    service = _service(hass)
    for _ in range(LIMIT - 1):
        decisions = await _run(service, reply)
        assert decisions[0].decision == TRIAGE_NOTIFY
        assert not _issues(hass)
    await _run(service, reply)
    assert _issues(hass) == {issue}
    health = service.health()
    assert health["last_outcome"] == outcome
    assert health["consecutive_failures"] == LIMIT
    assert health["last_success"] is None


@pytest.mark.asyncio
async def test_failures_close_together_wait_for_the_time_span(
    hass: HomeAssistant,
) -> None:
    """A brief outage that fails several runs in a row raises nothing yet."""
    service = _service(hass)
    for _ in range(LIMIT * 2):
        await _run(service, TimeoutError(), after_s=60)
    assert not _issues(hass)
    await _run(service, TimeoutError(), after_s=guard.TRIAGE_FAILING_BEFORE_ISSUE_S)
    assert _issues(hass) == {TIMEOUT_ISSUE}


@pytest.mark.asyncio
async def test_one_decision_in_a_run_makes_it_a_good_run(hass: HomeAssistant) -> None:
    """Several failed calls, one decided: triage still works, and it clears."""
    service = _service(hass)
    for _ in range(LIMIT):
        await _run(service, TimeoutError())
    assert _issues(hass)
    await _run(service, TimeoutError(), DECIDED, TimeoutError())
    assert not _issues(hass)
    health = service.health()
    assert health["last_outcome"] == "ok"
    assert health["consecutive_failures"] == 0
    assert health["last_success"] is not None


@pytest.mark.asyncio
async def test_a_run_that_asked_the_model_nothing_changes_nothing(
    hass: HomeAssistant,
) -> None:
    """No findings, or only ones past the run's limit: not a failure, nor a fix."""
    service = _service(hass, deployment="edge", max_per_run=1)
    for _ in range(LIMIT):
        await _run(service, TimeoutError())
    assert _issues(hass)
    await _run(service)
    # Past the limit the second finding passes through without a call.
    service.begin_run()
    with patch.object(
        triage_mod,
        "run_sentinel_model_call",
        AsyncMock(side_effect=[TimeoutError()]),
    ):
        await service.triage(_finding(1), SNAPSHOT)
        await service.triage(_finding(2), SNAPSHOT)
    service.end_run()
    assert service.health()["consecutive_failures"] == LIMIT + 1
    assert _issues(hass) == {TIMEOUT_ISSUE}


@pytest.mark.asyncio
async def test_chat_holding_the_model_every_run_is_deferred(
    hass: HomeAssistant,
) -> None:
    """On a shared GPU, chat that always takes the model leaves triage nothing."""
    service = _service(hass, deployment="edge")
    with patch.object(triage_mod, "sentinel_calls_gated", return_value=True):
        for _ in range(LIMIT):
            await _run(service, SentinelLLMDeferredError("triage", "deferred"))
    assert _issues(hass) == {"sentinel_triage_failing_deferred"}


@pytest.mark.asyncio
async def test_a_placeholder_model_is_no_model_and_is_not_called(
    hass: HomeAssistant,
) -> None:
    """A provider down at setup: no call, the alert goes out, the notice says so."""
    null = SimpleNamespace(is_null_model=True, model="placeholder")
    service = _service(hass, model=null)
    call = AsyncMock()
    for _ in range(LIMIT):
        _Clock.now += 7200
        service.begin_run()
        with patch.object(triage_mod, "run_sentinel_model_call", call):
            decision = await service.triage(_finding(), SNAPSHOT)
        service.end_run()
        assert decision.decision == TRIAGE_NOTIFY
        assert decision.reason_code == TRIAGE_REASON_ERROR
    call.assert_not_awaited()
    assert _issues(hass) == {"sentinel_triage_failing_no_model"}


@pytest.mark.asyncio
async def test_the_notice_names_the_model(hass: HomeAssistant) -> None:
    service = _service(hass)
    for _ in range(LIMIT):
        await _run(service, TimeoutError())
    issue = ir.async_get(hass).async_get_issue(DOMAIN, f"{TIMEOUT_ISSUE}_{ENTRY_ID}")
    assert issue is not None
    assert issue.translation_placeholders == {"model": "qwen-test"}


@pytest.mark.asyncio
async def test_the_notice_names_the_fallback_that_sent_the_bad_reply(
    hass: HomeAssistant,
) -> None:
    """The primary was down and a fallback answered: name the one that did."""
    service = _service(hass)
    reply = SimpleNamespace(
        content="not json", response_metadata={"model_name": "cloud-fallback"}
    )
    for _ in range(LIMIT):
        _Clock.now += 7200
        service.begin_run()
        with patch.object(
            triage_mod, "run_sentinel_model_call", AsyncMock(return_value=reply)
        ):
            await service.triage(_finding(), SNAPSHOT)
        service.end_run()
    issue = ir.async_get(hass).async_get_issue(
        DOMAIN, f"sentinel_triage_failing_invalid_output_{ENTRY_ID}"
    )
    assert issue is not None
    assert issue.translation_placeholders == {"model": "cloud-fallback"}


@pytest.mark.asyncio
async def test_record_survives_a_reload_and_restarts_for_a_new_model(
    hass: HomeAssistant,
) -> None:
    """A reload builds a new service on the same record; a new model starts over."""
    service = _service(hass, model_key="p|a")
    for _ in range(LIMIT - 1):
        await _run(service, TimeoutError())
    reloaded = _service(hass, model_key="p|a")
    await _run(reloaded, TimeoutError())
    assert _issues(hass) == {TIMEOUT_ISSUE}

    other = _service(hass, model_key="p|b")
    assert not _issues(hass)
    assert other.health()["consecutive_failures"] == 0


async def _fail_discovery(hass: HomeAssistant) -> guard.ModelHealth:
    health = guard.discovery_health(hass, ENTRY_ID, "")
    for _ in range(guard.DISCOVERY_FAILURES_BEFORE_ISSUE):
        _Clock.now += 3600
        health.note_failure("timeout", "qwen-test")
    guard.async_sync_discovery_issue(hass, ENTRY_ID, health)
    return health


@pytest.mark.parametrize("ignored", [False, True])
@pytest.mark.asyncio
async def test_one_notice_for_the_shared_model(
    hass: HomeAssistant,
    ignored: bool,  # noqa: FBT001
) -> None:
    """Discovery's notice up, ignored or not: triage's waits until it clears."""
    discovery = await _fail_discovery(hass)
    discovery_issues = _issues(hass, guard.ISSUE_DISCOVERY_FAILING)
    assert discovery_issues == {"sentinel_discovery_failing_timeout"}
    if ignored:
        ir.async_ignore_issue(
            hass, DOMAIN, f"sentinel_discovery_failing_timeout_{ENTRY_ID}", ignore=True
        )

    service = _service(hass)
    for _ in range(LIMIT + 1):
        await _run(service, TimeoutError())
    assert not _issues(hass)

    discovery.note_success("2026-12-11T00:00:00+00:00")
    guard.async_sync_discovery_issue(hass, ENTRY_ID, discovery)
    await _run(service, TimeoutError())
    assert _issues(hass) == {TIMEOUT_ISSUE}


@pytest.mark.asyncio
async def test_triage_notice_first_holds_back_discovery(hass: HomeAssistant) -> None:
    service = _service(hass)
    for _ in range(LIMIT):
        await _run(service, TimeoutError())
    assert _issues(hass) == {TIMEOUT_ISSUE}
    await _fail_discovery(hass)
    assert not _issues(hass, guard.ISSUE_DISCOVERY_FAILING)


@pytest.mark.asyncio
async def test_clear_drops_the_notice_and_the_count(hass: HomeAssistant) -> None:
    service = _service(hass)
    for _ in range(LIMIT):
        await _run(service, TimeoutError())
    guard.async_clear_triage_issue(hass, ENTRY_ID)
    assert not _issues(hass)
    assert _service(hass).health()["consecutive_failures"] == 0


@pytest.mark.asyncio
async def test_a_service_without_an_entry_keeps_no_record() -> None:
    service = SentinelTriageService(SimpleNamespace(model="qwen-test"))
    service.begin_run()
    with patch.object(
        triage_mod,
        "run_sentinel_model_call",
        AsyncMock(side_effect=TimeoutError()),
    ):
        await service.triage(_finding(), SNAPSHOT)
    service.end_run()
    assert service.health() == dict.fromkeys(triage_mod.TRIAGE_HEALTH_KEYS)


def _engine(hass: HomeAssistant, triage: Any) -> SentinelEngine:
    return SentinelEngine(
        hass=hass,
        options={},
        suppression=MagicMock(),
        notifier=MagicMock(),
        audit_store=MagicMock(),
        explainer=None,
        triage_service=triage,
    )


@pytest.mark.asyncio
async def test_engine_ends_the_triage_run_unless_it_was_stopped(
    hass: HomeAssistant,
) -> None:
    triage = MagicMock()
    engine = _engine(hass, triage)
    with patch.object(engine, "_run_once", AsyncMock()):
        await engine._timed_run()
    triage.end_run.assert_called_once()

    # A run that raised still counts the calls it made.
    triage.reset_mock()
    with (
        patch.object(engine, "_run_once", AsyncMock(side_effect=RuntimeError)),
        pytest.raises(RuntimeError),
    ):
        await engine._timed_run()
    triage.end_run.assert_called_once()

    triage.reset_mock()

    async def _cancelled(_source: str) -> None:
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        # A library that swallows the cancel returns normally.
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(0)

    with patch.object(engine, "_run_once", AsyncMock(side_effect=_cancelled)):
        await engine._timed_run()
    triage.end_run.assert_not_called()


@pytest.mark.asyncio
async def test_a_failing_health_record_never_ends_the_sentinel_run(
    hass: HomeAssistant,
) -> None:
    """Bookkeeping that raises is logged; the run loop must not die of it."""
    triage = MagicMock()
    triage.end_run.side_effect = RuntimeError("registry")
    engine = _engine(hass, triage)
    with patch.object(engine, "_run_once", AsyncMock()):
        await engine._timed_run()
    triage.end_run.assert_called_once()
    assert engine.run_stats["last_run_end"]


@pytest.mark.asyncio
async def test_a_floor_battery_with_a_placeholder_model_stays_a_floor_battery(
    hass: HomeAssistant,
) -> None:
    """Never sent to a model anyway: no model failure, its own reason code."""
    null = SimpleNamespace(is_null_model=True, model="placeholder")
    service = _service(hass, model=null)
    service.begin_run()
    with patch.object(triage_mod, "battery_at_floor", return_value=True):
        decision = await service.triage(_finding(), SNAPSHOT)
    service.end_run()
    assert decision.reason_code == triage_mod.TRIAGE_REASON_BATTERY_FLOOR
    assert service.health()["last_outcome"] is None


@pytest.mark.parametrize(
    "discovery_outcome", ["snapshot_error", "error", "invalid_output", "deferred"]
)
@pytest.mark.asyncio
async def test_a_notice_about_another_cause_holds_nothing_back(
    hass: HomeAssistant, discovery_outcome: str
) -> None:
    """Discovery's notice names a different fix: triage's timeout still shows."""
    health = guard.discovery_health(hass, ENTRY_ID, "")
    for _ in range(guard.DISCOVERY_FAILURES_BEFORE_ISSUE):
        _Clock.now += 3600
        health.note_failure(discovery_outcome, "qwen-test")
    guard.async_sync_discovery_issue(hass, ENTRY_ID, health)
    assert _issues(hass, guard.ISSUE_DISCOVERY_FAILING)

    service = _service(hass)
    for _ in range(LIMIT):
        await _run(service, TimeoutError())
    assert _issues(hass) == {TIMEOUT_ISSUE}


@pytest.mark.asyncio
async def test_a_notice_turning_to_a_cause_already_shown_is_dropped(
    hass: HomeAssistant,
) -> None:
    """Triage's llm_error notice, then timeouts that discovery's notice names."""
    service = _service(hass)
    for _ in range(LIMIT):
        await _run(service, ConnectionError("refused"))
    assert _issues(hass) == {"sentinel_triage_failing_llm_error"}
    await _fail_discovery(hass)
    assert _issues(hass, guard.ISSUE_DISCOVERY_FAILING) == {
        "sentinel_discovery_failing_timeout"
    }

    for _ in range(LIMIT):
        await _run(service, TimeoutError())
    assert not _issues(hass)


@pytest.mark.parametrize("with_triage", [True, False])
@pytest.mark.asyncio
async def test_health_sensor_shows_triage_record(
    hass: HomeAssistant,
    with_triage: bool,  # noqa: FBT001
) -> None:
    service = _service(hass)
    await _run(service, TimeoutError())
    engine = _engine(hass, service if with_triage else None)
    sensor = SentinelHealthSensor(hass, {}, None, engine, ENTRY_ID)
    with patch.object(sensor, "async_write_ha_state"):
        await sensor._async_refresh()
    attrs = sensor.extra_state_attributes or {}
    assert attrs["triage_last_outcome"] == ("timeout" if with_triage else None)
    assert attrs["triage_consecutive_failures"] == (1 if with_triage else None)
    assert attrs["triage_last_success"] is None


@pytest.mark.parametrize(
    "name",
    [
        "strings.json",
        "translations/en.json",
        "translations/cs.json",
        "translations/zh-Hans.json",
    ],
)
def test_every_triage_cause_has_its_text(name: str) -> None:
    """Each notice exists, fills only {model}, and names where to look."""
    issues = json.loads((COMPONENT / name).read_text(encoding="utf-8"))["issues"]
    for cause in set(guard._TRIAGE.causes.values()):
        text = issues[cause]["description"]
        assert set(re.findall(r"{(\w+)}", text)) <= {"model"}
        assert "triage_last_success" in text


# --- #1195: the notice outlives a level under 1 --------------------------- #


@pytest.fixture
def _no_overrides() -> Iterator[None]:
    """Keep a level set by one test out of the next."""
    engine_mod = importlib.import_module(SentinelEngine.__module__)
    engine_mod._AUTONOMY_OVERRIDES.clear()
    engine_mod._OVERRIDE_BASES.clear()
    yield
    engine_mod._AUTONOMY_OVERRIDES.clear()
    engine_mod._OVERRIDE_BASES.clear()


async def _raise_notice(hass: HomeAssistant) -> SentinelTriageService:
    service = _service(hass)
    for _ in range(LIMIT):
        await _run(service, TimeoutError())
    assert _issues(hass) == {TIMEOUT_ISSUE}
    return service


@pytest.mark.asyncio
async def test_hide_drops_the_notice_but_keeps_the_count(hass: HomeAssistant) -> None:
    """A raised level that fails again shows the notice at once (#1195)."""
    service = await _raise_notice(hass)
    service.hide_issue()
    assert not _issues(hass)
    assert service.health()["consecutive_failures"] == LIMIT
    await _run(service, TimeoutError(), after_s=60)
    assert _issues(hass) == {TIMEOUT_ISSUE}


@pytest.mark.asyncio
async def test_hide_keeps_a_dismissed_notice_dismissed(hass: HomeAssistant) -> None:
    service = await _raise_notice(hass)
    issue_id = f"{TIMEOUT_ISSUE}_{ENTRY_ID}"
    ir.async_get(hass).async_ignore(DOMAIN, issue_id, ignore=True)
    service.hide_issue()
    issue = ir.async_get(hass).async_get_issue(DOMAIN, issue_id)
    assert issue is not None
    assert issue.dismissed_version is not None


@pytest.mark.asyncio
async def test_hide_leaves_discovery_be(hass: HomeAssistant) -> None:
    await _fail_discovery(hass)
    _service(hass).hide_issue()
    assert _issues(hass, guard.ISSUE_DISCOVERY_FAILING)


def _entry_engine(
    hass: HomeAssistant, triage: Any, *, read_only: bool = False
) -> SentinelEngine:
    suppression = MagicMock()
    suppression.is_read_only = read_only
    suppression.state.actions_stopped = {}
    return SentinelEngine(
        hass=hass,
        options={"sentinel_autonomy_level": 1},
        suppression=suppression,
        notifier=MagicMock(),
        audit_store=MagicMock(),
        explainer=None,
        triage_service=triage,
        entry_id=ENTRY_ID,
    )


@pytest.mark.usefixtures("_no_overrides")
@pytest.mark.asyncio
async def test_setting_level_0_takes_the_notice_down(hass: HomeAssistant) -> None:
    service = await _raise_notice(hass)
    engine = _entry_engine(hass, service)
    engine.set_autonomy_level(ENTRY_ID, 1)
    assert _issues(hass) == {TIMEOUT_ISSUE}
    engine.set_autonomy_level(ENTRY_ID, 0)
    assert not _issues(hass)
    assert service.health()["consecutive_failures"] == LIMIT


@pytest.mark.usefixtures("_no_overrides")
@pytest.mark.asyncio
async def test_a_bad_registry_never_blocks_lowering_the_level(
    hass: HomeAssistant,
) -> None:
    triage = MagicMock()
    triage.hide_issue.side_effect = RuntimeError("registry")
    engine = _entry_engine(hass, triage)
    engine.set_autonomy_level(ENTRY_ID, 0)
    assert engine.get_autonomy_level(ENTRY_ID) == 0


@pytest.mark.usefixtures("_no_overrides")
@pytest.mark.parametrize(
    ("level", "read_only", "hidden"),
    [(1, False, False), (0, False, True), (1, True, True)],
)
@pytest.mark.asyncio
async def test_a_run_with_triage_off_takes_the_notice_down(
    hass: HomeAssistant,
    level: int,
    read_only: bool,  # noqa: FBT001
    hidden: bool,  # noqa: FBT001
) -> None:
    """Covers a notice raised again in the run the level dropped in, too."""
    triage = MagicMock()
    engine = _entry_engine(hass, triage, read_only=read_only)
    engine.set_autonomy_level(ENTRY_ID, level)
    triage.reset_mock()
    with patch.object(engine, "_run_once", AsyncMock()):
        await engine._timed_run()
    triage.end_run.assert_called_once()
    assert triage.hide_issue.called is hidden
