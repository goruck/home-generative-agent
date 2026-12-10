# ruff: noqa: S101
"""
The four #789 questions settled on 2026-12-10.

1. Undo has no admin check (nothing to test: unchanged).
2. An action that ran is announced even when level 0 overtook its alert.
3. Execute on a finding with its own actions makes those calls, through the
   floor only, never through a model.
4. The dry-run and action lines say how long everyone has been away.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from homeassistant.core import State

from custom_components.home_generative_agent.audit.store import _acted
from custom_components.home_generative_agent.const import (
    CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES,
)
from custom_components.home_generative_agent.core.sentinel_health_sensor import (
    _compute_kpis,
)
from custom_components.home_generative_agent.notify.actions import ActionHandler
from custom_components.home_generative_agent.sentinel import engine as engine_mod
from custom_components.home_generative_agent.sentinel.engine import _away_minutes
from custom_components.home_generative_agent.sentinel.models import (
    AnomalyFinding,
    FindingAction,
)
from custom_components.home_generative_agent.sentinel.notifier import (
    action_line,
    canary_line,
)

from .test_audit_schema import _make_store
from .test_sentinel_action_record_789 import _finding, _outcome
from .test_sentinel_end_to_end import _AE_SNAPSHOT, DummyAudit, _make_ae_engine
from .test_sentinel_notifier import DummySuppressionManager
from .test_sentinel_undo_789 import _Home

_EXECUTE = "hga_sentinel_execute_plug-1"
_DRIER = "switch.drier"


def _lock_finding(service: str = "lock.lock") -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id="tap-1",
        type="stub_auto_exec",
        severity="medium",
        confidence=0.9,
        triggering_entities=["lock.front_door"],
        evidence={},
        suggested_actions=[service],
        is_sensitive=False,
        actions=(FindingAction(service, ("lock.front_door",)),),
    )


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "_ACTION_CONFIRM_WAIT_S", 0)


# ---------------------------------------------------------------------------
# 2. Level 0 set after the action ran
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_level_zero_set_after_the_action_still_announces_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The push is the record of what Sentinel did, with its Undo."""
    engine, hass = _make_ae_engine(monkeypatch)
    audit = cast("DummyAudit", engine._audit_store)
    notifier = cast("Any", engine._notifier)
    # Level 0 is set the moment the action has been called.
    monkeypatch.setattr(
        engine, "_is_passive", lambda: bool(hass.services.async_call.call_count)
    )

    await engine._run_once()

    hass.services.async_call.assert_called_once()
    assert len(notifier.calls) == 1
    assert notifier.calls[0]["action_line"].startswith("Sentinel ran lock.lock on ")
    assert len(audit.calls) == 1
    assert audit.calls[0]["suppression_reason_code"] == "not_suppressed"


@pytest.mark.asyncio
async def test_level_zero_set_before_any_call_keeps_the_alert_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing ran, so there is nothing to announce: level 0 holds."""
    engine, hass = _make_ae_engine(monkeypatch, autonomy_level=1)
    notifier = cast("Any", engine._notifier)
    monkeypatch.setattr(engine, "_is_passive", lambda: True)

    await engine._run_once()

    hass.services.async_call.assert_not_called()
    assert notifier.calls == []


# ---------------------------------------------------------------------------
# 3. Execute on a finding with its own actions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_tap_makes_the_stored_call_without_the_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The list says what Sentinel may do by itself; a tap is the user's."""
    engine, hass = _make_ae_engine(monkeypatch, autonomy_level=1)
    engine._options[CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES] = []
    engine._execution_service._options = engine._options
    recent = list(engine._execution_service._recent_action_times)

    outcome = await engine.async_run_on_tap(_lock_finding(), "user-1")

    assert outcome["status"] == "success"
    hass.services.async_call.assert_called_once()
    args, kwargs = hass.services.async_call.call_args
    assert args[:3] == ("lock", "lock", {"entity_id": ["lock.front_door"]})
    assert kwargs["context"].user_id == "user-1"
    # Not counted against the hourly limit of automatic actions.
    assert engine._execution_service._recent_action_times == recent


@pytest.mark.asyncio
async def test_a_tap_never_passes_the_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, hass = _make_ae_engine(monkeypatch)

    outcome = await engine.async_run_on_tap(_lock_finding("lock.unlock"), None)

    assert outcome["status"] == "blocked"
    assert outcome["reason"] == "critical_action"
    hass.services.async_call.assert_not_called()


@pytest.mark.asyncio
async def test_a_tap_on_an_unreachable_target_is_not_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, hass = _make_ae_engine(monkeypatch)
    hass.states.get.return_value = State("lock.front_door", "unavailable")

    outcome = await engine.async_run_on_tap(_lock_finding(), None)

    assert outcome == {
        "status": "blocked",
        "reason": "target_unavailable",
        "actions": [
            {
                "service": "lock.lock",
                "entity_ids": ["lock.front_door"],
                "status": "stopped",
                "error": "not called: target_unavailable",
            }
        ],
    }
    hass.services.async_call.assert_not_called()


async def _tap_handler(
    home: _Home, run_on_tap: Any
) -> tuple[ActionHandler, Any, list[Any]]:
    """Return a handler over a store holding one dry-run plug alert."""
    store = _make_store()
    await store.async_append_finding(
        _AE_SNAPSHOT, _finding(), None, suppression_reason_code="not_suppressed"
    )
    handler = ActionHandler(
        home,  # type: ignore[arg-type]
        DummySuppressionManager(),  # type: ignore[arg-type]
        store,
        notify_service="notify.mobile_app_phone",
    )
    handler.register_finding(_finding())
    taps: list[Any] = []

    async def _run(finding: AnomalyFinding, user_id: str | None) -> dict[str, Any]:
        taps.append((finding.anomaly_id, user_id))
        return await run_on_tap(finding)

    handler.run_on_tap = _run if run_on_tap is not None else None
    return handler, store, taps


@pytest.mark.asyncio
async def test_execute_on_a_plug_alert_makes_its_call_not_a_model_turn() -> None:
    home = _Home(**{_DRIER: "on"})

    async def _ran(_finding: AnomalyFinding) -> dict[str, Any]:
        return {**_outcome("ok"), "finished_at": "2026-12-10T10:00:00+00:00"}

    handler, store, taps = await _tap_handler(home, _ran)

    await handler.handle_action(_EXECUTE, {}, user_id="user-1")

    assert taps == [("plug-1", "user-1")]
    # No conversation.process: the only call is the push answering the tap.
    assert home.calls == []
    assert home.pushes[-1]["message"] == "Done: switch.turn_off on switch.plug_0."
    record = store._records[-1]
    assert record["action_outcome"]["status"] == "executed"
    assert record["action_outcome"]["calls"][0]["service"] == "switch.turn_off"
    assert "actions" not in record["action_outcome"]
    assert _acted(record)
    kpis = _compute_kpis(store._records)
    assert kpis["action_success_rate"] == pytest.approx(100.0)
    # A tap is not an automatic action.
    assert kpis["auto_exec_count"] == 0
    assert store.action_record("plug-1") is None


@pytest.mark.asyncio
async def test_a_tap_whose_device_does_not_show_it_is_a_failure() -> None:
    home = _Home(**{_DRIER: "on"})

    async def _deaf(_finding: AnomalyFinding) -> dict[str, Any]:
        outcome = _outcome("ok")
        outcome["actions"][0]["not_confirmed"] = ["switch.plug_0"]
        return outcome

    handler, store, _taps = await _tap_handler(home, _deaf)

    await handler.handle_action(_EXECUTE, {})

    assert "does not report the change" in home.pushes[-1]["message"]
    assert store._records[-1]["action_outcome"]["status"] == "execute_failed"
    assert _compute_kpis(store._records)["action_success_rate"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_a_tap_the_floor_refuses_tells_the_user_to_ask() -> None:
    home = _Home(**{_DRIER: "on"})

    async def _refused(_finding: AnomalyFinding) -> dict[str, Any]:
        return {"status": "blocked", "reason": "critical_action", "actions": []}

    handler, store, _taps = await _tap_handler(home, _refused)

    await handler.handle_action(_EXECUTE, {})

    message = home.pushes[-1]["message"]
    assert message.startswith("Not run from the alert: switch.turn_off on ")
    assert "Ask the agent" in message
    assert store._records[-1]["action_outcome"] == {
        "status": "blocked",
        "reason": "critical_action",
        "calls": [],
    }


@pytest.mark.asyncio
async def test_a_tap_with_sentinel_not_running_makes_no_call() -> None:
    home = _Home(**{_DRIER: "on"})
    handler, store, _taps = await _tap_handler(home, None)

    await handler.handle_action(_EXECUTE, {})

    assert home.calls == []
    assert store._records[-1]["action_outcome"]["status"] == "blocked"


# ---------------------------------------------------------------------------
# 4. How long everyone has been away
# ---------------------------------------------------------------------------


def test_the_dry_run_line_says_how_long_everyone_has_been_away() -> None:
    line = canary_line([FindingAction("switch.turn_off", (_DRIER,))], None, away_min=12)

    assert line == (
        "Dry run: Sentinel would have run switch.turn_off on Drier "
        "(everyone away 12 min)."
    )


def test_the_action_line_says_it_too() -> None:
    line = action_line(_outcome("ok"), None, away_min=40)

    assert line == "Sentinel ran switch.turn_off on Plug 0 (everyone away 40 min)."


def test_a_line_without_minutes_is_unchanged() -> None:
    assert action_line(_outcome("ok"), None) == (
        "Sentinel ran switch.turn_off on Plug 0."
    )


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        ({"away_min": 25}, 25),
        ({"away_min": 0}, 0),
        ({}, None),
        ({"away_min": True}, None),
        ({"away_min": -3}, None),
        ({"away_min": "25"}, None),
    ],
)
def test_only_a_whole_number_of_minutes_is_said(
    evidence: dict[str, Any], expected: int | None
) -> None:
    finding = _finding()
    finding.evidence.update(evidence)

    assert _away_minutes(finding) == expected


@pytest.mark.asyncio
async def test_the_engine_passes_the_plug_rules_minutes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _hass = _make_ae_engine(monkeypatch)
    finding = _finding()
    finding.evidence["away_min"] = 18

    kwargs = engine._notice_kwargs(
        finding, canary_would_execute=True, action_outcome=_outcome("ok")
    )

    assert kwargs["canary_line"].endswith("(everyone away 18 min).")
    assert kwargs["action_line"].endswith("(everyone away 18 min).")


# ---------------------------------------------------------------------------
# Review fixes (2026-12-10)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_level_zero_stays_silent_when_every_call_was_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call refused before it was made did nothing: nothing to announce."""
    engine, hass = _make_ae_engine(monkeypatch)
    audit = cast("DummyAudit", engine._audit_store)
    notifier = cast("Any", engine._notifier)
    refused: list[str] = []

    def _busy(_hass: Any, action: FindingAction) -> str:
        refused.append(action.service)
        return "busy"

    monkeypatch.setattr(engine_mod, "_not_callable_now", _busy)
    monkeypatch.setattr(engine, "_is_passive", lambda: bool(refused))
    monkeypatch.setattr(
        audit, "async_complete_action_record", _completes(audit), raising=False
    )

    await engine._run_once()

    hass.services.async_call.assert_not_called()
    assert notifier.calls == []
    assert [call["suppression_reason_code"] for call in audit.calls] == [
        "autonomy_passive"
    ]


def _completes(audit: DummyAudit) -> Any:
    """Finish the early record in place, as the real store does."""

    async def _complete(
        _execution_id: str, _explanation: Any, reason: str, **_kwargs: Any
    ) -> bool:
        audit.calls[-1]["suppression_reason_code"] = reason
        return True

    return _complete


@pytest.mark.asyncio
async def test_a_tap_on_an_alert_that_no_longer_holds_calls_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, hass = _make_ae_engine(monkeypatch)
    monkeypatch.setattr(engine, "_no_longer_due", lambda _f: "person.ann is home")

    outcome = await engine.async_run_on_tap(_lock_finding(), "user-1")

    assert outcome["status"] == "no_longer_due"
    assert outcome["reason"] == "person.ann is home"
    hass.services.async_call.assert_not_called()


@pytest.mark.asyncio
async def test_a_tap_with_no_action_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, hass = _make_ae_engine(monkeypatch)
    finding = _lock_finding()
    empty = AnomalyFinding(**{**finding.__dict__, "actions": ()})

    outcome = await engine.async_run_on_tap(empty, None)

    assert outcome["status"] == "blocked"
    assert outcome["reason"] == "no_executable_action"
    hass.services.async_call.assert_not_called()


async def _answered(
    outcome: dict[str, Any],
) -> tuple[_Home, Any]:
    home = _Home(**{_DRIER: "on"})

    async def _run(_finding: AnomalyFinding) -> dict[str, Any]:
        return outcome

    handler, store, _taps = await _tap_handler(home, _run)
    await handler.handle_action(_EXECUTE, {})
    return home, store


@pytest.mark.asyncio
async def test_a_tap_answered_as_no_longer_needed_is_not_an_action() -> None:
    home, store = await _answered(
        {
            "status": "no_longer_due",
            "reason": "person.ann is home",
            "reason_code": "someone_home",
            "actions": [],
        }
    )

    assert home.pushes[-1]["message"].startswith("Not run: someone is home")
    record = store._records[-1]
    assert record["action_outcome"]["status"] == "no_longer_due"
    assert not _acted(record)


@pytest.mark.asyncio
async def test_a_tap_whose_calls_were_never_made_is_blocked_not_failed() -> None:
    stopped = {**_outcome("stopped"), "status": "stopped"}
    home, store = await _answered(stopped)

    message = home.pushes[-1]["message"]
    assert message.startswith("Not run: switch.turn_off on ")
    assert "may not have worked" not in message
    record = store._records[-1]
    assert record["action_outcome"]["status"] == "blocked"
    assert record["action_outcome"]["reason"] == "not_called"
    assert not _acted(record)


@pytest.mark.asyncio
async def test_an_unreachable_plug_is_said_to_be_unreachable() -> None:
    home, _store = await _answered(
        {"status": "blocked", "reason": "target_unavailable", "actions": []}
    )

    assert home.pushes[-1]["message"].startswith("Not run: ")
    assert "cannot be reached now" in home.pushes[-1]["message"]


@pytest.mark.asyncio
async def test_what_did_not_work_is_said_first() -> None:
    mixed = _outcome("ok", "error")
    home, store = await _answered(mixed)

    message = home.pushes[-1]["message"]
    assert message.index("may not have worked") < message.index("Done:")
    record = store._records[-1]
    assert record["action_outcome"]["status"] == "execute_failed"
    assert _acted(record)


@pytest.mark.asyncio
async def test_a_second_tap_keeps_what_the_first_did() -> None:
    home = _Home(**{_DRIER: "on"})

    async def _ran(_finding: AnomalyFinding) -> dict[str, Any]:
        return _outcome("ok")

    handler, store, _taps = await _tap_handler(home, _ran)
    await handler.handle_action(_EXECUTE, {})
    # The other phone: the finding was claimed by the first tap.
    await handler.handle_action(_EXECUTE, {})

    assert store._records[-1]["action_outcome"]["status"] == "executed"


def test_the_time_away_is_said_once_per_line() -> None:
    line = action_line(_outcome("ok", "timeout"), None, away_min=12)

    assert line is not None
    assert line.count("everyone away 12 min") == 1


# ---------------------------------------------------------------------------
# Review pass 2 (2026-12-10)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_false_alarm_after_execute_keeps_what_execute_did() -> None:
    home = _Home(**{_DRIER: "on"})

    async def _ran(_finding: AnomalyFinding) -> dict[str, Any]:
        return _outcome("ok")

    handler, store, _taps = await _tap_handler(home, _ran)
    await handler.handle_action(_EXECUTE, {})
    await handler.handle_action("hga_sentinel_dismiss_plug-1", {})

    record = store._records[-1]
    assert record["action_outcome"]["status"] == "executed"
    assert _acted(record)


@pytest.mark.asyncio
async def test_an_unknown_location_is_not_told_as_everyone_home() -> None:
    home, store = await _answered(
        {
            "status": "no_longer_due",
            "reason": "the location of person.ann is not known",
            "reason_code": "presence_unknown",
            "actions": [],
        }
    )

    message = home.pushes[-1]["message"]
    assert "cannot tell whether everyone is still away" in message
    assert "someone is home" not in message
    assert store._records[-1]["action_outcome"]["reason_code"] == "presence_unknown"


@pytest.mark.asyncio
async def test_someone_home_between_two_calls_stops_the_rest_and_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, hass = _make_ae_engine(monkeypatch)
    monkeypatch.setattr(engine_mod, "_ACTION_CONFIRM_WAIT_S", 0)

    def _due(_finding: AnomalyFinding) -> str | None:
        # Someone comes home once the first call is made.
        return "person.ann is home" if hass.services.async_call.call_count else None

    monkeypatch.setattr(engine, "_no_longer_due", _due)
    lock = _lock_finding()
    finding = AnomalyFinding(**{**lock.__dict__, "actions": lock.actions * 2})

    outcome = await engine.async_run_on_tap(finding, None)

    assert hass.services.async_call.call_count == 1
    assert outcome["reason"] == "person.ann is home"
    assert outcome["reason_code"] == "someone_home"
    statuses = [result["status"] for result in outcome["actions"]]
    assert statuses[1] == "stopped"


@pytest.mark.asyncio
async def test_a_call_refused_mid_tap_is_said_not_run_not_failed() -> None:
    mixed = _outcome("ok", "stopped")
    mixed["actions"][1]["error"] = "not called: someone is home"
    home, store = await _answered(mixed)

    message = home.pushes[-1]["message"]
    assert "may not have worked" not in message
    assert message.startswith("Not run: switch.turn_off on ")
    assert "Done:" in message
    assert store._records[-1]["action_outcome"]["status"] == "execute_failed"


@pytest.mark.parametrize(
    ("reason", "code"),
    [
        ("person.ann is home", "someone_home"),
        ("the trip it was found on has ended", "trip_ended"),
        ("switch.plug_0 was turned back on with Undo", "left_on"),
        ("the location of person.ann is not known", "presence_unknown"),
        ("no person to tell that everyone is away", "presence_unknown"),
    ],
)
def test_no_longer_due_reasons_are_told_apart(reason: str, code: str) -> None:
    assert engine_mod._no_longer_due_code(reason) == code
