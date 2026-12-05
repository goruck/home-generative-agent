# ruff: noqa: S101
"""
The record and the notice of an automatic action (#789, step 4).

Automatic actions are still forced off for users; these tests pin what
happens once they run: the record survives a stop and a button tap, the alert
says what Sentinel did and does not offer to do it again, and a plug is not
turned off once someone is back.
"""

from __future__ import annotations

import asyncio
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from homeassistant.core import State

from custom_components.home_generative_agent.const import CONF_SENTINEL_AWAY_PLUGS
from custom_components.home_generative_agent.sentinel.models import (
    AnomalyFinding,
    FindingAction,
)
from custom_components.home_generative_agent.sentinel.notifier import (
    _build_actions,
    action_line,
)

from .test_audit_schema import _make_store
from .test_plug_on_while_away_789 import _DRIER, _engine
from .test_sentinel_end_to_end import (
    _AE_FROZEN_NOW,
    _AE_SNAPSHOT,
    DummyAudit,
    _make_ae_engine,
)

_TAP = {"action": "dismiss"}


def _parts(engine: Any) -> tuple[DummyAudit, Any]:
    return cast("DummyAudit", engine._audit_store), engine._notifier


# ---------------------------------------------------------------------------
# The audit record
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_action_that_ran_is_one_record_with_its_alert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _hass = _make_ae_engine(monkeypatch)
    audit, _notifier = _parts(engine)

    await engine._run_once()

    assert len(audit.calls) == 1
    record = audit.calls[0]
    assert cast("dict[str, Any]", record["action_outcome"])["status"] == "success"
    assert record["suppression_reason_code"] == "not_suppressed"


@pytest.mark.asyncio
async def test_a_stop_during_the_push_keeps_the_record_of_the_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The record is written when the action ran, not after the alert."""
    engine, hass = _make_ae_engine(monkeypatch)
    audit, notifier = _parts(engine)

    async def _stopped(*_args: Any, **_kwargs: Any) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(notifier, "async_notify", _stopped)
    with pytest.raises(asyncio.CancelledError):
        await engine._run_once()

    hass.services.async_call.assert_called_once()
    assert len(audit.calls) == 1
    record = audit.calls[0]
    assert cast("dict[str, Any]", record["action_outcome"])["status"] == "success"
    assert record["suppression_reason_code"] == "action_before_notice"


@pytest.mark.asyncio
async def test_a_failed_action_is_on_record_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _hass = _make_ae_engine(
        monkeypatch, service_side_effect=RuntimeError("no answer")
    )
    audit, _notifier = _parts(engine)

    await engine._run_once()

    assert len(audit.calls) == 1
    assert cast("dict[str, Any]", audit.calls[0]["action_outcome"])["status"] == "error"
    assert audit.calls[0]["suppression_reason_code"] == "not_suppressed"


def _outcome(*statuses: str, execution_id: str = "exec-1") -> dict[str, Any]:
    return {
        "status": "success" if set(statuses) == {"ok"} else "partial",
        "actions": [
            {
                "service": "switch.turn_off",
                "entity_ids": [f"switch.plug_{index}"],
                "status": status,
                "error": None,
            }
            for index, status in enumerate(statuses)
        ],
        "execution_id": execution_id,
    }


def _finding(anomaly_id: str = "plug-1") -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id=anomaly_id,
        type="plug_on_while_away",
        severity="medium",
        confidence=0.9,
        triggering_entities=[_DRIER],
        evidence={},
        suggested_actions=["turn_off_plug"],
        is_sensitive=False,
        actions=(FindingAction("switch.turn_off", (_DRIER,)),),
    )


@pytest.mark.asyncio
async def test_a_button_tap_does_not_overwrite_what_sentinel_did() -> None:
    """Issue #789 item 1: the tap's outcome is kept beside the action's."""
    store = _make_store()
    acted = _outcome("ok")
    await store.async_append_finding(
        _AE_SNAPSHOT,
        _finding(),
        None,
        suppression_reason_code="not_suppressed",
        execution_id="exec-1",
        action_outcome=acted,
    )

    await store.async_update_response("plug-1", _TAP, {"status": "dismissed"})

    record = store._records[-1]
    assert record["action_outcome"] == acted
    assert record["response_outcome"] == {"status": "dismissed"}
    assert record["user_response"] == _TAP


@pytest.mark.asyncio
async def test_a_tap_on_an_ordinary_alert_is_recorded_as_before() -> None:
    store = _make_store()
    await store.async_append_finding(
        _AE_SNAPSHOT, _finding(), None, suppression_reason_code="not_suppressed"
    )

    await store.async_update_response("plug-1", _TAP, {"status": "dismissed"})

    record = store._records[-1]
    assert record["action_outcome"] == {"status": "dismissed"}
    assert "response_outcome" not in record


@pytest.mark.asyncio
async def test_the_action_record_is_finished_when_the_alert_goes_out() -> None:
    store = _make_store()
    await store.async_append_finding(
        _AE_SNAPSHOT,
        _finding(),
        None,
        suppression_reason_code="action_before_notice",
        execution_id="exec-1",
        action_outcome=_outcome("ok"),
    )

    assert await store.async_complete_action_record(
        "exec-1", "Drier was left on.", "not_suppressed", named_anomaly_ids=["door-1"]
    )
    record = store._records[-1]
    assert record["suppression_reason_code"] == "not_suppressed"
    assert record["notification"]["explanation"] == "Drier was left on."
    assert record["notification"]["named_anomaly_ids"] == ["door-1"]
    assert len(store._records) == 1
    # No such record: the caller appends one instead.
    assert not await store.async_complete_action_record("exec-2", None, "x")


# ---------------------------------------------------------------------------
# The notice
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_alert_says_what_sentinel_did_and_offers_no_execute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _hass = _make_ae_engine(monkeypatch)
    _audit, notifier = _parts(engine)

    await engine._run_once()

    call = notifier.calls[0]
    assert call["action_line"].startswith("Sentinel ran lock.lock on ")
    assert call["acted"] is True


@pytest.mark.asyncio
async def test_a_failed_action_is_said_to_be_tried_and_execute_stays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _hass = _make_ae_engine(
        monkeypatch, service_side_effect=RuntimeError("no answer")
    )
    _audit, notifier = _parts(engine)

    await engine._run_once()

    call = notifier.calls[0]
    assert call["action_line"].startswith("Sentinel tried lock.lock on ")
    assert "acted" not in call


def test_the_line_names_what_ran_and_what_may_not_have() -> None:
    line = action_line(_outcome("ok", "timeout", "stopped"), None)
    assert line == (
        "Sentinel ran switch.turn_off on Plug 0. "
        "Sentinel tried switch.turn_off on Plug 1; it may not have worked."
    )


def test_a_call_that_was_never_made_is_not_mentioned() -> None:
    outcome = _outcome("stopped")
    outcome["actions"].append(
        {
            "service": "switch.turn_off",
            "entity_ids": ["switch.gone"],
            "status": "error",
            "error": "not called: switch.gone is unavailable",
        }
    )
    assert action_line(outcome, None) is None


def test_no_execute_button_once_sentinel_acted() -> None:
    titles = [action["title"] for action in _build_actions(_finding())]
    assert titles[0] == "Execute"
    acted = [action["title"] for action in _build_actions(_finding(), acted=True)]
    assert "Execute" not in acted
    assert acted[0] == "False Alarm"


# ---------------------------------------------------------------------------
# The plug's condition, read again right before the call
# ---------------------------------------------------------------------------


def _hass(*people: State) -> Any:
    hass = MagicMock()
    by_domain = {"person": list(people)}
    hass.states.async_all.side_effect = lambda domain: by_domain.get(domain, [])
    return hass


@pytest.mark.parametrize(
    ("people", "reason"),
    [
        ([State("person.ann", "not_home")], None),
        ([State("person.ann", "home")], "person.ann is home"),
        (
            [State("person.ann", "not_home"), State("person.bob", "unknown")],
            "the location of person.bob is not known",
        ),
        ([], "no person to tell that everyone is away"),
    ],
)
def test_a_plug_is_turned_off_only_while_everyone_is_still_away(
    people: list[State], reason: str | None
) -> None:
    engine = _engine(_hass(*people), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    assert engine._no_longer_due(_finding()) == reason


def test_other_findings_are_not_rechecked() -> None:
    engine = _engine(_hass(), {})
    other = AnomalyFinding(
        anomaly_id="lock-1",
        type="unlocked_lock_at_night",
        severity="high",
        confidence=0.9,
        triggering_entities=["lock.front"],
        evidence={},
        suggested_actions=[],
        is_sensitive=False,
    )
    assert engine._no_longer_due(other) is None


@pytest.mark.asyncio
async def test_someone_back_home_means_no_call_and_nothing_counted() -> None:
    hass = _hass(State("person.ann", "home"))
    engine = _engine(hass, {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    engine._execution_service = MagicMock()

    outcome = await engine._run_actions(_finding(), "exec-1", _AE_FROZEN_NOW)

    assert outcome["status"] == "stopped"
    assert outcome["actions"][0]["error"] == "not called: person.ann is home"
    hass.services.async_call.assert_not_called()
    engine._execution_service.commit_auto_execute.assert_not_called()
    # Nothing was done, so nothing is said and no early record is written.
    assert action_line(outcome, None) is None
    assert not await engine._record_action(
        _AE_SNAPSHOT, _finding(), MagicMock(execution_id="exec-1"), outcome, 2, "poll"
    )
