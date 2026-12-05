# ruff: noqa: S101
"""
Undo, and the check that an automatic action shows (#789, step 4).

Automatic actions are still forced off for users. Once they run, the alert
offers to put back what Sentinel did, and says so when a device does not show
the change.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.core import State

from custom_components.home_generative_agent.const import CONF_SENTINEL_AWAY_PLUGS
from custom_components.home_generative_agent.notify.actions import ActionHandler
from custom_components.home_generative_agent.sentinel import engine as engine_mod
from custom_components.home_generative_agent.sentinel.notifier import action_line

from .test_audit_schema import _make_store
from .test_plug_on_while_away_789 import _DRIER, _engine, _snapshot
from .test_sentinel_action_record_789 import _finding, _outcome
from .test_sentinel_end_to_end import _AE_SNAPSHOT
from .test_sentinel_notifier import DummySuppressionManager

_PLUG = "switch.plug_0"
_UNDO = "hga_sentinel_undo_plug-1"


def _hass(**states: str) -> Any:
    hass = MagicMock()
    hass.states.get.side_effect = lambda entity_id: (
        State(entity_id, states[entity_id]) if entity_id in states else None
    )
    hass.services.async_call = AsyncMock()
    return hass


async def _handler(
    hass: Any, outcome: dict[str, Any] | None = None
) -> tuple[ActionHandler, Any, list[list[str]]]:
    """Return a handler over a store holding one automatic action."""
    store = _make_store()
    await store.async_append_finding(
        _AE_SNAPSHOT,
        _finding(),
        None,
        suppression_reason_code="not_suppressed",
        execution_id="exec-1",
        action_outcome=outcome or _outcome("ok"),
    )
    handler = ActionHandler(
        hass,
        DummySuppressionManager(),  # type: ignore[arg-type]
        store,
        notify_service="notify.mobile_app_phone",
    )
    left_on: list[list[str]] = []
    handler.on_undo = left_on.append
    return handler, store, left_on


def _turn_on_calls(hass: Any) -> list[Any]:
    return [
        call
        for call in hass.services.async_call.await_args_list
        if call.args[:2] == ("switch", "turn_on")
    ]


@pytest.mark.asyncio
async def test_undo_turns_back_on_what_sentinel_turned_off() -> None:
    hass = _hass(**{_PLUG: "off"})
    handler, store, left_on = await _handler(hass)

    await handler.handle_action(_UNDO, {})

    (call,) = _turn_on_calls(hass)
    assert call.args[2] == {"entity_id": [_PLUG]}
    record = store._records[-1]
    # What Sentinel did stays on record, with the Undo beside it.
    assert record["action_outcome"]["status"] == "success"
    assert record["response_outcome"]["status"] == "undone"
    assert left_on == [[_PLUG]]


@pytest.mark.asyncio
async def test_a_second_undo_does_nothing() -> None:
    hass = _hass(**{_PLUG: "off"})
    handler, store, _left_on = await _handler(hass)

    await handler.handle_action(_UNDO, {})
    await handler.handle_action(_UNDO, {})
    # Nor after a restart, which forgets the handler's own memory of it.
    handler._undone.clear()
    await handler.handle_action(_UNDO, {})

    assert len(_turn_on_calls(hass)) == 1
    assert store._records[-1]["response_outcome"]["status"] == "undone"


@pytest.mark.asyncio
async def test_a_plug_already_back_on_is_left_as_it_is() -> None:
    hass = _hass(**{_PLUG: "on"})
    handler, store, left_on = await _handler(hass)

    await handler.handle_action(_UNDO, {})

    assert _turn_on_calls(hass) == []
    assert store._records[-1]["response_outcome"]["status"] == "nothing_to_undo"
    assert left_on == []


@pytest.mark.asyncio
async def test_undo_names_only_what_the_record_says_sentinel_did() -> None:
    """A failed call and a device that never showed the change are not put back."""
    outcome = _outcome("ok", "error", "ok")
    outcome["actions"][2]["not_confirmed"] = ["switch.plug_2"]
    hass = _hass(**{f"switch.plug_{n}": "off" for n in range(3)})
    handler, _store, _left_on = await _handler(hass, outcome)

    await handler.handle_action(_UNDO, {})

    (call,) = _turn_on_calls(hass)
    assert call.args[2] == {"entity_id": [_PLUG]}


@pytest.mark.asyncio
async def test_undo_on_an_alert_sentinel_did_not_act_on_touches_nothing() -> None:
    hass = _hass(**{_PLUG: "off"})
    store = _make_store()
    await store.async_append_finding(
        _AE_SNAPSHOT, _finding(), None, suppression_reason_code="not_suppressed"
    )
    handler = ActionHandler(hass, DummySuppressionManager(), store)  # type: ignore[arg-type]

    await handler.handle_action(_UNDO, {})

    hass.services.async_call.assert_not_awaited()
    assert store._records[-1]["user_response"] is None


@pytest.mark.asyncio
async def test_undo_from_an_old_alert_does_nothing() -> None:
    hass = _hass(**{_PLUG: "off"})
    handler, store, _left_on = await _handler(hass)
    old = datetime.now(UTC) - timedelta(hours=25)
    store._records[-1]["notification"]["notified_at"] = old.isoformat()

    await handler.handle_action(_UNDO, {})

    assert _turn_on_calls(hass) == []


@pytest.mark.asyncio
async def test_a_failed_undo_is_recorded_and_may_be_tried_again() -> None:
    hass = _hass(**{_PLUG: "off"})
    handler, store, left_on = await _handler(hass)
    hass.services.async_call.side_effect = [RuntimeError("no route"), None, None, None]

    await handler.handle_action(_UNDO, {})
    assert store._records[-1]["response_outcome"]["status"] == "undo_failed"
    # The user asked for it on: the rule leaves it alone either way.
    assert left_on == [[_PLUG]]

    await handler.handle_action(_UNDO, {})
    assert store._records[-1]["response_outcome"]["status"] == "undone"


# ---------------------------------------------------------------------------
# The plug rule leaves an undone plug alone
# ---------------------------------------------------------------------------


def test_a_plug_the_user_turned_back_on_is_left_alone_for_the_trip() -> None:
    engine = _engine(MagicMock(), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    rule = engine._plug_rule
    rule._delay = rule._delay * 0
    assert rule.evaluate(_snapshot(30))

    engine.leave_on([_DRIER])
    assert rule.evaluate(_snapshot(31)) == []

    # The next trip starts afresh.
    started = rule.trip_start
    assert started is not None
    rule.note_home(started)
    assert rule._left_on == set()


def test_an_undo_between_trips_is_not_carried_into_the_next() -> None:
    engine = _engine(MagicMock(), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    engine.leave_on([_DRIER])
    assert engine._plug_rule._left_on == set()


# ---------------------------------------------------------------------------
# The check that the change shows
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_plug_that_still_reports_on_is_said_so_and_execute_stays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_mod, "_ACTION_CONFIRM_WAIT_S", 0)
    engine = _engine(_hass(**{_PLUG: "on"}), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    outcome = _outcome("ok")

    await engine._confirm(outcome)

    assert outcome["actions"][0]["not_confirmed"] == [_PLUG]
    kwargs = engine._notice_kwargs(
        _finding(), canary_would_execute=None, action_outcome=outcome
    )
    assert "acted" not in kwargs
    assert "does not report the change" in kwargs["action_line"]
    assert "Sentinel ran switch.turn_off on Plug 0." not in kwargs["action_line"]


@pytest.mark.asyncio
async def test_a_plug_that_reports_off_is_confirmed_with_no_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _never(_seconds: float) -> None:
        raise AssertionError

    monkeypatch.setattr(engine_mod.asyncio, "sleep", _never)
    engine = _engine(_hass(**{_PLUG: "off"}), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    outcome = _outcome("ok")

    await engine._confirm(outcome)

    assert "not_confirmed" not in outcome["actions"][0]
    kwargs = engine._notice_kwargs(
        _finding(), canary_would_execute=None, action_outcome=outcome
    )
    assert kwargs["acted"] is True


@pytest.mark.asyncio
async def test_a_plug_that_reports_late_is_confirmed_after_the_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    states = {_PLUG: "on"}
    hass = MagicMock()
    hass.states.get.side_effect = lambda entity_id: State(entity_id, states[entity_id])

    async def _arrives(_seconds: float) -> None:
        states[_PLUG] = "off"

    monkeypatch.setattr(engine_mod.asyncio, "sleep", _arrives)
    engine = _engine(hass, {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    outcome = _outcome("ok")

    await engine._confirm(outcome)

    assert "not_confirmed" not in outcome["actions"][0]


def test_the_line_tells_confirmed_devices_from_the_rest() -> None:
    outcome = _outcome("ok")
    outcome["actions"][0]["entity_ids"] = ["switch.a", "switch.b"]
    outcome["actions"][0]["not_confirmed"] = ["switch.b"]
    line = action_line(outcome, None)
    assert line is not None
    ran, unconfirmed = line.split(". ", 1)
    assert "A" in ran
    assert "B" not in ran
    assert "B" in unconfirmed
    assert "does not report the change" in unconfirmed
