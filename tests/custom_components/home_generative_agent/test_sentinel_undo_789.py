# ruff: noqa: S101
"""
Undo, and the check that an automatic action shows (#789, step 4).

Automatic actions are still forced off for users. Once they run, the alert
offers to put back what Sentinel did, and says so when a device does not show
the change.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest
from homeassistant.core import State
from homeassistant.exceptions import ServiceNotFound

from custom_components.home_generative_agent.const import CONF_SENTINEL_AWAY_PLUGS
from custom_components.home_generative_agent.core.sentinel_health_sensor import (
    _compute_kpis,
)
from custom_components.home_generative_agent.notify import actions as actions_mod
from custom_components.home_generative_agent.notify.actions import ActionHandler
from custom_components.home_generative_agent.sentinel import engine as engine_mod
from custom_components.home_generative_agent.sentinel.notifier import action_line

from .test_audit_schema import _make_store
from .test_plug_on_while_away_789 import _DRIER, _engine, _snapshot
from .test_sentinel_action_record_789 import _finding, _outcome
from .test_sentinel_end_to_end import _AE_SNAPSHOT, _make_ae_engine
from .test_sentinel_notifier import DummySuppressionManager


def _hass(**states: str) -> Any:
    hass = MagicMock()
    hass.states.get.side_effect = lambda entity_id: (
        State(entity_id, states[entity_id]) if entity_id in states else None
    )
    return hass


_PLUG = "switch.plug_0"
_UNDO = "hga_sentinel_undo_plug-1"
_ACTED_AT = datetime.now(UTC) - timedelta(minutes=5)


class _Home:
    """States that a switch call changes, as a plug that works would."""

    def __init__(self, **states: str) -> None:
        self.states_now = {
            entity_id: State(entity_id, state, last_changed=_ACTED_AT)
            for entity_id, state in states.items()
        }
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.fail: list[BaseException] = []
        self.deaf = False
        self.pushes: list[dict[str, Any]] = []
        self.states = MagicMock()
        self.states.get.side_effect = self.states_now.get
        self.services = MagicMock()
        self.services.async_call = self._call
        self.config.language = "en"

    config = MagicMock()

    def async_create_task(self, coro: Any) -> Any:
        return asyncio.ensure_future(coro)

    async def _call(
        self, domain: str, service: str, data: dict[str, Any], **_kwargs: Any
    ) -> None:
        if domain == "notify":
            self.pushes.append(data)
            return
        self.calls.append((domain, service, data))
        if self.fail:
            raise self.fail.pop(0)
        if not self.deaf:
            for entity_id in data["entity_id"]:
                self.states_now[entity_id] = State(
                    entity_id, "on" if service == "turn_on" else "off"
                )

    def turned_on(self) -> list[list[str]]:
        return [data["entity_id"] for _d, service, data in self.calls]


def _acted(*statuses: str) -> dict[str, Any]:
    return {**_outcome(*statuses), "finished_at": _ACTED_AT.isoformat()}


async def _handler(
    home: _Home, outcome: dict[str, Any] | None = None
) -> tuple[ActionHandler, Any, list[list[str]]]:
    """Return a handler over a store holding one automatic action."""
    store = _make_store()
    await store.async_append_finding(
        _AE_SNAPSHOT,
        _finding(),
        None,
        suppression_reason_code="not_suppressed",
        execution_id="exec-1",
        action_outcome=outcome or _acted("ok"),
    )
    handler = ActionHandler(
        home,  # type: ignore[arg-type]
        DummySuppressionManager(),  # type: ignore[arg-type]
        store,
        notify_service="notify.mobile_app_phone",
    )
    left_on: list[list[str]] = []
    handler.on_undo = left_on.append
    return handler, store, left_on


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(actions_mod, "_UNDO_CONFIRM_WAIT_S", 0)


@pytest.mark.asyncio
async def test_undo_turns_back_on_what_sentinel_turned_off() -> None:
    home = _Home(**{_PLUG: "off"})
    handler, store, left_on = await _handler(home)

    await handler.handle_action(_UNDO, {})

    assert home.turned_on() == [[_PLUG]]
    record = store._records[-1]
    # What Sentinel did stays on record, with the Undo beside it.
    assert record["action_outcome"]["status"] == "success"
    assert record["undo_outcome"]["status"] == "undone"
    assert record["undo_outcome"]["turned_on"] == [_PLUG]
    assert left_on == [[_PLUG]]
    assert "Turned back on: plug 0" in home.pushes[-1]["message"]


@pytest.mark.asyncio
async def test_the_rule_is_told_before_the_plug_is_switched() -> None:
    """The plug's own state change wakes the rule: it must find it left alone."""
    home = _Home(**{_PLUG: "off"})
    handler, _store, _left_on = await _handler(home)
    order: list[str] = []
    handler.on_undo = lambda _ids: order.append("told")
    call = home._call

    async def _spy(*args: Any, **kwargs: Any) -> None:
        order.append(args[1])
        await call(*args, **kwargs)

    home.services.async_call = _spy
    await handler.handle_action(_UNDO, {})

    assert order[:2] == ["told", "turn_on"]


@pytest.mark.asyncio
async def test_a_second_undo_does_nothing() -> None:
    home = _Home(**{_PLUG: "off"})
    handler, store, _left_on = await _handler(home)

    await handler.handle_action(_UNDO, {})
    home.states_now[_PLUG] = State(_PLUG, "off", last_changed=_ACTED_AT)
    await handler.handle_action(_UNDO, {})
    # Nor after a restart, which forgets the handler's own memory of it, and
    # another tap on the alert in between.
    handler._undone.clear()
    await handler.handle_action("hga_sentinel_dismiss_plug-1", {})
    await handler.handle_action(_UNDO, {})

    assert len(home.calls) == 1
    record = store._records[-1]
    assert record["undo_outcome"]["status"] == "undone"
    assert record["response_outcome"] == {"status": "dismissed"}


@pytest.mark.asyncio
async def test_a_plug_already_back_on_is_only_left_alone() -> None:
    """Turned on by hand, then Undo: the tap still says "leave it on"."""
    home = _Home(**{_PLUG: "on"})
    handler, store, left_on = await _handler(home)

    await handler.handle_action(_UNDO, {})

    assert home.calls == []
    assert store._records[-1]["undo_outcome"]["status"] == "nothing_to_undo"
    assert left_on == [[_PLUG]]
    assert "Nothing to undo" in home.pushes[-1]["message"]
    # Not used up: nothing was done.
    assert handler._undone == set()


@pytest.mark.asyncio
async def test_a_plug_someone_switched_since_is_theirs() -> None:
    """On and off again after Sentinel's action: off is now what they want."""
    home = _Home(**{_PLUG: "off"})
    home.states_now[_PLUG] = State(
        _PLUG, "off", last_changed=_ACTED_AT + timedelta(minutes=2)
    )
    handler, store, left_on = await _handler(home)

    await handler.handle_action(_UNDO, {})

    assert home.calls == []
    assert store._records[-1]["undo_outcome"]["status"] == "nothing_to_undo"
    assert left_on == []


@pytest.mark.asyncio
async def test_undo_names_only_what_the_record_says_sentinel_did() -> None:
    """A failed call and a device that never showed the change are not put back."""
    outcome = _acted("ok", "error", "ok")
    outcome["actions"][2]["not_confirmed"] = ["switch.plug_2"]
    home = _Home(**{f"switch.plug_{n}": "off" for n in range(3)})
    handler, _store, _left_on = await _handler(home, outcome)

    await handler.handle_action(_UNDO, {})

    assert home.turned_on() == [[_PLUG]]


@pytest.mark.asyncio
async def test_an_ignored_undo_leaves_the_alert_as_it_was() -> None:
    """No action of Sentinel's: nothing switched, written, popped or resolved."""
    home = _Home(**{_PLUG: "off"})
    store = _make_store()
    await store.async_append_finding(
        _AE_SNAPSHOT, _finding(), None, suppression_reason_code="not_suppressed"
    )
    suppression = DummySuppressionManager()
    handler = ActionHandler(home, suppression, store)  # type: ignore[arg-type]
    handler.register_finding(_finding())
    suppression.state.pending_prompts["plug-1"] = datetime.now(UTC).isoformat()

    await handler.handle_action(_UNDO, {})

    assert home.calls == []
    assert store._records[-1]["user_response"] is None
    assert "plug-1" in handler._pending_findings
    assert "plug-1" in suppression.state.pending_prompts


@pytest.mark.asyncio
async def test_an_undo_keeps_the_alerts_other_buttons_working() -> None:
    home = _Home(**{_PLUG: "off"})
    handler, _store, _left_on = await _handler(home)
    handler.register_finding(_finding())

    await handler.handle_action(_UNDO, {})

    assert "plug-1" in handler._pending_findings


@pytest.mark.asyncio
@pytest.mark.parametrize("age", [timedelta(hours=25), timedelta(hours=-1)])
async def test_undo_from_an_old_alert_does_nothing(age: timedelta) -> None:
    home = _Home(**{_PLUG: "off"})
    handler, store, _left_on = await _handler(home)
    store._records[-1]["notification"]["notified_at"] = (
        datetime.now(UTC) - age
    ).isoformat()

    await handler.handle_action(_UNDO, {})

    assert home.calls == []
    assert "undo_outcome" not in store._records[-1]


@pytest.mark.asyncio
async def test_undo_of_an_earlier_trips_action_does_nothing() -> None:
    """Everyone came home and left again: the home is empty for another reason."""
    home = _Home(**{_PLUG: "off"})
    handler, store, _left_on = await _handler(home)
    store._records[-1]["finding"]["evidence"] = {"away_since": "trip-1"}
    asked: list[str | None] = []

    def _allowed(away_since: str | None) -> bool:
        asked.append(away_since)
        return False

    handler.undo_allowed = _allowed
    await handler.handle_action(_UNDO, {})

    assert asked == ["trip-1"]
    assert home.calls == []
    # The tap is answered, not left with nothing said.
    assert "no longer available" in home.pushes[-1]["message"]


@pytest.mark.asyncio
async def test_a_failed_undo_is_recorded_and_may_be_tried_again() -> None:
    home = _Home(**{_PLUG: "off"})
    handler, store, left_on = await _handler(home)
    home.fail.append(RuntimeError("no route"))

    await handler.handle_action(_UNDO, {})
    failed = store._records[-1]["undo_outcome"]
    assert failed["status"] == "undo_failed"
    assert failed["actions"][0]["error"] == "no route"
    # The user asked for it on: the rule leaves it alone either way.
    assert left_on == [[_PLUG]]
    assert "Could not turn back on: plug 0" in home.pushes[-1]["message"]

    await handler.handle_action(_UNDO, {})
    assert store._records[-1]["undo_outcome"]["status"] == "undone"


@pytest.mark.asyncio
async def test_a_plug_that_ignores_the_undo_is_not_said_to_be_on() -> None:
    home = _Home(**{_PLUG: "off"})
    home.deaf = True
    handler, store, _left_on = await _handler(home)

    await handler.handle_action(_UNDO, {})

    undo = store._records[-1]["undo_outcome"]
    assert undo["status"] == "undo_failed"
    assert undo["failed"] == [_PLUG]
    assert "Could not turn back on" in home.pushes[-1]["message"]
    assert handler._undone == set()


@pytest.mark.asyncio
async def test_a_call_that_never_answers_does_not_hold_the_undo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(actions_mod, "_UNDO_TIMEOUT_S", 0.01)
    home = _Home(**{_PLUG: "off"})
    handler, store, _left_on = await _handler(home)
    never = asyncio.Event()
    released = asyncio.Event()

    async def _hang(domain: str, *_args: Any, **_kwargs: Any) -> None:
        if domain == "notify":
            return
        try:
            await never.wait()
        except asyncio.CancelledError:
            # A call that does not end when cancelled.
            await released.wait()

    home.services.async_call = _hang
    await asyncio.wait_for(handler.handle_action(_UNDO, {}), 2)

    undo = store._records[-1]["undo_outcome"]
    assert undo["status"] == "undo_failed"
    assert undo["actions"][0]["error"].startswith("no answer within")
    released.set()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_the_undo_is_on_record_when_its_answer_cannot_be_sent() -> None:
    home = _Home(**{_PLUG: "off"})
    handler, store, _left_on = await _handler(home)
    call = home._call

    async def _no_notify(domain: str, *args: Any, **kwargs: Any) -> None:
        if domain == "notify":
            raise ServiceNotFound(domain, "mobile_app_phone")
        await call(domain, *args, **kwargs)

    home.services.async_call = _no_notify
    await handler.handle_action(_UNDO, {})

    assert store._records[-1]["undo_outcome"]["status"] == "undone"


# ---------------------------------------------------------------------------
# The plug rule leaves an undone plug alone
# ---------------------------------------------------------------------------


def test_a_plug_the_user_turned_back_on_is_left_alone_for_the_trip() -> None:
    engine = _engine(_people_away(), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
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


def test_an_undo_with_someone_home_exempts_nothing() -> None:
    """There is no trip to leave the plug alone for; the next one starts clean."""
    hass = MagicMock()
    hass.states.async_all.side_effect = lambda domain: (
        [State("person.ann", "home")] if domain == "person" else []
    )
    engine = _engine(hass, {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})

    engine.leave_on([_DRIER])

    assert not engine._plug_rule.is_left_on(_DRIER)


def test_an_undo_before_the_rules_first_run_holds_for_the_trip() -> None:
    """After a reload the rule knows of no trip until it has run once."""
    engine = _engine(_people_away(), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    rule = engine._plug_rule
    rule._delay = rule._delay * 0
    engine.leave_on([_DRIER])

    assert rule.evaluate(_snapshot(30)) == []


def test_a_finding_built_before_the_undo_does_not_act_after_it() -> None:
    engine = _engine(_people_away(), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    rule = engine._plug_rule
    rule._delay = rule._delay * 0
    (finding,) = rule.evaluate(_snapshot(30))
    assert engine._no_longer_due(finding) is None

    engine.leave_on([_DRIER])

    assert engine._no_longer_due(finding) == (f"{_DRIER} was turned back on with Undo")


def test_an_undo_is_refused_once_everyone_left_again() -> None:
    engine = _engine(MagicMock(), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    rule = engine._plug_rule
    # Between trips (someone home, or not yet run): the Undo stands.
    assert engine.undo_allowed("2026-12-05T10:00:00+00:00")
    rule.evaluate(_snapshot(30))
    started = rule.trip_start
    assert started is not None
    assert engine.undo_allowed(started.isoformat())
    assert not engine.undo_allowed("2026-12-01T10:00:00+00:00")


def _people_away() -> Any:
    hass = MagicMock()
    hass.states.async_all.side_effect = lambda domain: (
        [State("person.ann", "not_home")] if domain == "person" else []
    )
    return hass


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


@pytest.mark.asyncio
async def test_the_check_runs_in_the_dispatch_before_the_level_is_read_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It can wait: level 0 set meanwhile must still stop the alert (#783)."""
    engine, hass = _make_ae_engine(monkeypatch)
    order: list[str] = []
    confirm = engine._confirm
    passive = engine._is_passive

    async def _confirm(outcome: dict[str, Any] | None) -> None:
        order.append("confirm")
        await confirm(outcome)

    def _passive() -> bool:
        if hass.services.async_call.call_count:
            order.append("level")
        return passive()

    monkeypatch.setattr(engine, "_confirm", _confirm)
    monkeypatch.setattr(engine, "_is_passive", _passive)
    monkeypatch.setattr(engine_mod, "_ACTION_CONFIRM_WAIT_S", 0)

    await engine._run_once()

    assert "confirm" in order
    assert "level" in order[order.index("confirm") :]


@pytest.mark.asyncio
async def test_the_finished_record_takes_what_the_check_found() -> None:
    store = _make_store()
    await store.async_append_finding(
        _AE_SNAPSHOT,
        _finding(),
        None,
        suppression_reason_code="action_before_notice",
        execution_id="exec-1",
        action_outcome=_outcome("ok"),
    )
    checked = _outcome("ok")
    checked["actions"][0]["not_confirmed"] = [_PLUG]

    assert await store.async_complete_action_record(
        "exec-1", None, "not_suppressed", action_outcome=checked
    )
    assert store._records[-1]["action_outcome"] == checked

    # Without one, the early outcome stays.
    assert await store.async_complete_action_record("exec-1", None, "not_suppressed")
    assert store._records[-1]["action_outcome"] == checked


def test_an_action_a_device_never_showed_counts_as_failed() -> None:
    outcome = _outcome("ok")
    outcome["actions"][0]["not_confirmed"] = [_PLUG]
    kpis = _compute_kpis(
        [{"action_outcome": outcome, "suppression_reason_code": "not_suppressed"}]
    )
    assert kpis["action_success_rate"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_calls_that_are_not_checked_cost_no_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed call, and a service with no state to expect."""

    async def _never(_seconds: float) -> None:
        raise AssertionError

    monkeypatch.setattr(engine_mod.asyncio, "sleep", _never)
    engine = _engine(_hass(**{_PLUG: "on"}), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    outcome = _outcome("error", "ok")
    outcome["actions"][1]["service"] = "light.toggle"

    await engine._confirm(outcome)
    await engine._confirm(None)

    assert all("not_confirmed" not in result for result in outcome["actions"])


@pytest.mark.asyncio
async def test_a_plug_that_came_on_after_a_failed_call_is_on() -> None:
    """The device's state decides, not the call's answer."""
    home = _Home(**{_PLUG: "off"})
    handler, store, _left_on = await _handler(home)
    call = home._call

    async def _acts_then_raises(domain: str, *args: Any, **kwargs: Any) -> None:
        await call(domain, *args, **kwargs)
        if domain != "notify":
            msg = "one of the entities failed"
            raise RuntimeError(msg)

    home.services.async_call = _acts_then_raises
    await handler.handle_action(_UNDO, {})

    undo = store._records[-1]["undo_outcome"]
    assert undo["status"] == "undone"
    assert undo["actions"][0]["status"] == "error"
    assert "Turned back on" in home.pushes[-1]["message"]


@pytest.mark.asyncio
async def test_the_undo_is_made_and_recorded_as_the_user_who_tapped() -> None:
    home = _Home(**{_PLUG: "off"})
    handler, store, _left_on = await _handler(home)
    contexts: list[Any] = []
    call = home._call

    async def _spy(domain: str, *args: Any, **kwargs: Any) -> None:
        if domain != "notify":
            contexts.append(kwargs.get("context"))
        await call(domain, *args, **kwargs)

    home.services.async_call = _spy
    await handler.handle_action(_UNDO, {}, user_id="user-ann")

    assert contexts[0].user_id == "user-ann"
    assert store._records[-1]["undo_response"]["user_id"] == "user-ann"


@pytest.mark.asyncio
async def test_a_grouped_alerts_undo_reads_the_trip_of_the_part_shown() -> None:
    home = _Home(**{_PLUG: "off"})
    handler, store, _left_on = await _handler(home)
    record = store._records[-1]
    record["notification"]["shown_anomaly_id"] = "plug-1"
    record["finding"] = {
        "constituent_findings": [
            {"anomaly_id": "other", "evidence": {"away_since": "trip-0"}},
            {"anomaly_id": "plug-1", "evidence": {"away_since": "trip-1"}},
        ]
    }
    asked: list[str | None] = []
    handler.undo_allowed = lambda away_since: asked.append(away_since) is None

    await handler.handle_action(_UNDO, {})

    assert asked == ["trip-1"]
    assert home.turned_on() == [[_PLUG]]


# ---------------------------------------------------------------------------
# What turning back on starts (#831 review)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_undo_the_floor_refuses_makes_no_call_and_says_why() -> None:
    """Turning back on may start what turning off did not: the user decides."""
    home = _Home(**{_PLUG: "off"})
    handler, store, left_on = await _handler(home)
    asked: list[dict[str, list[str]]] = []

    def _blocked(calls: dict[str, list[str]]) -> str | None:
        asked.append(calls)
        return "critical_action"

    handler.undo_block_reason = _blocked
    await handler.handle_action(_UNDO, {})

    assert asked == [{"switch.turn_on": [_PLUG]}]
    assert home.calls == []
    # The user still wants it on: the rule leaves it alone if they turn it
    # on in Home Assistant.
    assert left_on == [[_PLUG]]
    assert "undo_outcome" not in store._records[-1]
    assert "needs you" in home.pushes[-1]["message"]
    # Nothing was done, so the tap may be tried again.
    handler.undo_block_reason = lambda _calls: None
    await handler.handle_action(_UNDO, {})
    assert home.turned_on() == [[_PLUG]]


@pytest.mark.asyncio
async def test_an_undo_whose_check_fails_is_refused() -> None:
    home = _Home(**{_PLUG: "off"})
    handler, _store, _left_on = await _handler(home)

    def _broken(_calls: dict[str, list[str]]) -> str | None:
        msg = "registry unreadable"
        raise RuntimeError(msg)

    handler.undo_block_reason = _broken
    await handler.handle_action(_UNDO, {})

    assert home.calls == []
    assert "needs you" in home.pushes[-1]["message"]
