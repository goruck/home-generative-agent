# ruff: noqa: S101
"""
A listed plug still on after everyone left (#789).

The first rule whose finding names its own action. Automatic actions are
still forced off, so what users get is the alert; these tests also pin what
the action gate will see once they are on.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import voluptuous as vol
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import async_fire_time_changed

from custom_components.home_generative_agent.const import (
    ACTION_POLICY_AUTO_EXECUTE,
    ACTION_POLICY_PROMPT_USER,
    CONF_SENTINEL_AUTO_EXEC_CANARY_MODE,
    CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES,
    CONF_SENTINEL_AUTO_EXECUTION_ENABLED,
    CONF_SENTINEL_AUTONOMY_LEVEL,
    CONF_SENTINEL_AWAY_PLUG_DELAY_MIN,
    CONF_SENTINEL_AWAY_PLUGS,
    CONF_SENTINEL_DAILY_DIGEST_ENABLED,
    CONF_SENTINEL_DAILY_DIGEST_TIME,
    CONF_SENTINEL_ENABLED,
    CONF_SENTINEL_QUIET_HOURS_START,
    CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS,
    SUBENTRY_TYPE_SENTINEL,
)
from custom_components.home_generative_agent.core.subentry_resolver import (
    resolve_runtime_options,
)
from custom_components.home_generative_agent.explain.llm_explain import LLMExplainer
from custom_components.home_generative_agent.flows.sentinel_subentry_flow import (
    _away_plug_delay,
    _away_plugs,
)
from custom_components.home_generative_agent.sentinel.correlator import (
    SentinelCorrelator,
)
from custom_components.home_generative_agent.sentinel.engine import SentinelEngine
from custom_components.home_generative_agent.sentinel.execution import (
    SentinelExecutionService,
)
from custom_components.home_generative_agent.sentinel.models import (
    AnomalyFinding,
    CompoundFinding,
    FindingAction,
    occurrence_key,
)
from custom_components.home_generative_agent.sentinel.notifier import (
    _persistent_message,
    _plug_on_while_away_mobile_message,
)
from custom_components.home_generative_agent.sentinel.rules.plug_on_while_away import (
    PlugOnWhileAwayRule,
)
from custom_components.home_generative_agent.sentinel.suppression import (
    SuppressionState,
    register_finding,
    register_prompt,
    renew_prompt,
    should_suppress,
)
from custom_components.home_generative_agent.sentinel.triage import (
    _SYSTEM_PROMPT,
    _build_prompt,
    triage_memo_key,
)
from custom_components.home_generative_agent.snapshot.schema import (
    FullStateSnapshot,
    validate_snapshot,
)

from .test_llm_explain import CapturingModel
from .test_sentinel_autonomy_level import DummyAudit, DummyNotifier, DummySuppression
from .test_sentinel_autonomy_settings import _settings
from .test_subentries import DummyEntry, DummySubentry, _make_sentinel_flow_for_mode

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

_START = datetime(2025, 1, 1, 12, 0, 0, tzinfo=UTC)
_DRIER = "switch.drier"


def _entity(entity_id: str, state: str, changed: datetime) -> dict[str, Any]:
    return {
        "entity_id": entity_id,
        "domain": entity_id.split(".", 1)[0],
        "state": state,
        "friendly_name": entity_id.split(".", 1)[1].replace("_", " ").title(),
        "area": "Utility",
        "attributes": {},
        "last_changed": changed.isoformat(),
        "last_updated": changed.isoformat(),
    }


def _snapshot(  # noqa: PLR0913
    minutes: int,
    *,
    people: dict[str, str] | None = None,
    plugs: dict[str, str] | None = None,
    left: int = 0,
    start: datetime = _START,
    switched: int | None = None,
) -> FullStateSnapshot:
    """
    Return the home *minutes* after *start*.

    The people last changed *left* minutes after *start* (when they left, for
    people away); the plugs three hours before it, or *switched* minutes
    after it.
    """
    now = start + timedelta(minutes=minutes)
    people = {"person.ann": "not_home"} if people is None else people
    plugs = {_DRIER: "on"} if plugs is None else plugs
    home = sorted(p for p, state in people.items() if state == "home")
    entities = [
        _entity(person, state, start + timedelta(minutes=left))
        for person, state in people.items()
    ] + [
        _entity(
            plug,
            state,
            start
            + (
                timedelta(hours=-3) if switched is None else timedelta(minutes=switched)
            ),
        )
        for plug, state in plugs.items()
    ]
    return validate_snapshot(
        {
            "schema_version": 1,
            "generated_at": now.isoformat(),
            "entities": entities,
            "camera_activity": [],
            "derived": {
                "now": now.isoformat(),
                "timezone": "UTC",
                "is_night": False,
                "anyone_home": bool(home),
                "people_home": home,
                "people_away": sorted(set(people) - set(home)),
                "last_motion_by_area": {},
            },
        }
    )


def _rule(
    delay_min: int = 10, plugs: Any = (_DRIER,), **kwargs: Any
) -> PlugOnWhileAwayRule:
    return PlugOnWhileAwayRule(plugs=plugs, delay_min=delay_min, **kwargs)


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


def test_a_listed_plug_still_on_is_reported_once_the_home_was_empty_long_enough() -> (
    None
):
    """Not before the delay, counted from when the last person left."""
    rule = _rule(delay_min=10)

    assert rule.evaluate(_snapshot(0)) == []
    assert rule.evaluate(_snapshot(9)) == []
    findings = rule.evaluate(_snapshot(10))

    assert [f.type for f in findings] == ["plug_on_while_away"]
    finding = findings[0]
    assert finding.triggering_entities == [_DRIER]
    assert finding.evidence["away_min"] == 10
    assert finding.evidence["threshold_min"] == 10
    assert finding.is_sensitive is False


def test_the_trip_starts_when_the_last_person_left_not_when_sentinel_looked() -> None:
    """After a reload the rule knows the home has been empty for hours."""
    rule = _rule(delay_min=10)
    people = {"person.ann": "not_home", "person.bob": "work"}

    findings = rule.evaluate(_snapshot(180, people=people, left=0))

    assert findings[0].evidence["away_min"] == 180
    assert findings[0].evidence["away_since"] == _START.isoformat()


def test_the_trip_starts_with_the_last_person_to_leave() -> None:
    """Not the first: the home was occupied until the last one went."""
    snapshot = _snapshot(30, people={"person.ann": "not_home"}, left=0)
    snapshot["entities"].append(
        cast("Any", _entity("person.bob", "work", _START + timedelta(minutes=25)))
    )
    rule = _rule(delay_min=10)

    assert rule.evaluate(snapshot) == []
    assert rule.due_at() == _START + timedelta(minutes=35)


def test_a_last_change_in_the_future_starts_the_trip_now() -> None:
    """Clock skew must not make the home empty for longer than it was."""
    rule = _rule(delay_min=0)
    findings = rule.evaluate(_snapshot(0, left=90))
    assert findings[0].evidence["away_since"] == _START.isoformat()


def test_a_person_with_no_tracker_is_named_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Home Assistant holds them unknown for good, which pauses every trip."""
    snapshot = _snapshot(0, people={"person.ann": "not_home", "person.kid": "unknown"})
    for entity in snapshot["entities"]:
        if entity["entity_id"] == "person.kid":
            entity["attributes"] = {"device_trackers": []}
    rule = _rule(delay_min=0)
    with caplog.at_level("WARNING"):
        assert rule.evaluate(snapshot) == []
        assert rule.evaluate(snapshot) == []
    assert caplog.text.count("person.kid has no device tracker") == 1


def test_one_area_is_kept_in_the_evidence() -> None:
    """For correlation with the room's other findings and the explanation."""
    finding = _rule(delay_min=0).evaluate(_snapshot(0))[0]
    assert finding.evidence["area"] == "Utility"
    assert finding.evidence["areas"] == ["Utility"]


def test_several_plugs_are_one_alert_and_one_action() -> None:
    """A type cooldown must not space them out: one finding names them all."""
    rule = _rule(delay_min=0, plugs=(_DRIER, "switch.iron"))
    plugs = {_DRIER: "on", "switch.iron": "on", "switch.freezer": "on"}

    findings = rule.evaluate(_snapshot(0, plugs=plugs))

    assert len(findings) == 1
    finding = findings[0]
    assert finding.triggering_entities == [_DRIER, "switch.iron"]
    assert finding.actions == (
        FindingAction("switch.turn_off", (_DRIER, "switch.iron")),
    )
    assert finding.standing_condition is True


def test_each_area_gets_its_own_alert_for_its_own_recipient() -> None:
    """Plugs in one room share an alert; another room gets its own."""
    snapshot = _snapshot(
        0, plugs={_DRIER: "on", "switch.iron": "on", "switch.kettle": "on"}
    )
    for entity in snapshot["entities"]:
        if entity["entity_id"] == "switch.kettle":
            entity["area"] = "Kitchen"
    rule = _rule(delay_min=0, plugs=(_DRIER, "switch.iron", "switch.kettle"))

    findings = rule.evaluate(snapshot)

    assert sorted(
        (f.evidence.get("area"), f.triggering_entities) for f in findings
    ) == [("Kitchen", ["switch.kettle"]), ("Utility", [_DRIER, "switch.iron"])]
    assert len({f.anomaly_id for f in findings}) == 2


def test_a_second_areas_alert_is_not_held_by_the_type_cooldown() -> None:
    """Held by each plug's own cooldown, so areas are not spaced out."""
    snapshot = _snapshot(0, plugs={_DRIER: "on", "switch.kettle": "on"})
    for entity in snapshot["entities"]:
        if entity["entity_id"] == "switch.kettle":
            entity["area"] = "Kitchen"
    state = SuppressionState()
    first, second = _rule(delay_min=0, plugs=(_DRIER, "switch.kettle")).evaluate(
        snapshot
    )
    register_finding(state, first, _START)

    decision = should_suppress(
        state, second, _START, timedelta(minutes=30), timedelta(minutes=30)
    )

    assert not decision.suppress


_ENTITY_COOLDOWN = timedelta(minutes=240)
_SWITCHED = "switched_on_again"


def _alerted_then_switched(
    switched: int = 5, *, from_off: bool = True, alerted: bool = True
) -> tuple[PlugOnWhileAwayRule, AnomalyFinding, AnomalyFinding]:
    """
    Alert about the drier at minute 0, then see it on since *switched*.

    *from_off*: the state event said it was switched on from off, not back
    from unavailable. *alerted*: the first alert went out.
    """
    rule = _rule(delay_min=0)
    (first,) = rule.evaluate(_snapshot(0))
    if alerted:
        rule.note_alerted(first.triggering_entities, first.evidence["away_since"])
    if from_off:
        rule.note_switched_on(_DRIER, _START + timedelta(minutes=switched))
    (again,) = rule.evaluate(_snapshot(switched + 1, switched=switched))
    return rule, first, again


def test_a_plug_switched_on_again_after_its_alert_is_a_new_event() -> None:
    _, first, again = _alerted_then_switched()

    # The same anomaly: the same plugs, the same trip.
    assert again.anomaly_id == first.anomaly_id
    assert again.evidence[_SWITCHED] == {
        _DRIER: (_START + timedelta(minutes=5)).isoformat()
    }
    assert occurrence_key(again) != occurrence_key(first) == first.anomaly_id


def test_a_plug_back_from_unavailable_is_not_a_new_event() -> None:
    """A network blip moves last_changed with no switch from off."""
    _, _first, again = _alerted_then_switched(from_off=False)

    assert _SWITCHED not in again.evidence


def test_a_plug_whose_alert_did_not_go_out_is_not_a_new_event() -> None:
    """Its first alert is still owed: the switch is the same event."""
    _, _first, again = _alerted_then_switched(alerted=False)

    assert _SWITCHED not in again.evidence


def test_a_plug_still_on_as_alerted_is_not_a_new_event() -> None:
    rule = _rule(delay_min=0)
    (first,) = rule.evaluate(_snapshot(0))
    rule.note_alerted(first.triggering_entities, first.evidence["away_since"])
    # The switch the first alert was built from.
    rule.note_switched_on(_DRIER, _START - timedelta(hours=3))

    (same,) = rule.evaluate(_snapshot(60))

    assert _SWITCHED not in same.evidence


def test_a_blip_after_the_switch_keeps_it_a_new_event() -> None:
    """Switched on at 5, then back from unavailable at 8: still switched at 5."""
    rule = _rule(delay_min=0)
    (first,) = rule.evaluate(_snapshot(0))
    rule.note_alerted(first.triggering_entities, first.evidence["away_since"])
    rule.note_switched_on(_DRIER, _START + timedelta(minutes=5))

    (again,) = rule.evaluate(_snapshot(9, switched=8))

    assert again.evidence[_SWITCHED] == {
        _DRIER: (_START + timedelta(minutes=5)).isoformat()
    }


def test_the_alert_about_a_switch_ends_it_as_a_new_event() -> None:
    rule, _first, again = _alerted_then_switched()
    rule.note_alerted(again.triggering_entities, again.evidence["away_since"])

    (later,) = rule.evaluate(_snapshot(60, switched=5))

    assert _SWITCHED not in later.evidence


def test_a_new_trip_forgets_the_alerts_and_switches() -> None:
    rule, _first, _again = _alerted_then_switched()
    rule.evaluate(_snapshot(30, people={"person.ann": "home"}, switched=5))

    (next_trip,) = rule.evaluate(_snapshot(60, left=40, switched=5))

    assert _SWITCHED not in next_trip.evidence


def test_a_switch_of_a_plug_off_the_list_is_not_kept() -> None:
    rule = _rule(delay_min=0)
    rule.note_switched_on("switch.freezer", _START)

    assert rule._switched_on == {}


def _held(again: AnomalyFinding, minutes: int, cooldown: timedelta) -> Any:
    """Suppress *again* at *minutes*, after the first alert's dispatch at 0."""
    state = SuppressionState()
    register_finding(state, again, _START)
    register_prompt(state, again, _START)
    return state, should_suppress(
        state, again, _START + timedelta(minutes=minutes), timedelta(0), cooldown
    )


@pytest.mark.parametrize(
    ("cooldown", "held_at", "told_at"),
    [
        # The recommended entity cooldown: 15 minutes.
        (timedelta(minutes=15), 14, 15),
        # A longer one is capped at 30 minutes for a new event.
        (_ENTITY_COOLDOWN, 29, 30),
    ],
)
def test_a_plug_switched_on_again_passes_the_prompt_after_its_cooldown(
    cooldown: timedelta, held_at: int, told_at: int
) -> None:
    _, _first, again = _alerted_then_switched()

    _state, held = _held(again, held_at, cooldown)
    _state, told = _held(again, told_at, cooldown)

    # The prompt holds it until its own cooldown has ended.
    assert held.suppress
    assert held.reason_code == "pending_prompt"
    assert not told.suppress


def test_a_plug_not_switched_again_is_still_held_by_its_prompt() -> None:
    _, first, _again = _alerted_then_switched()

    _state, decision = _held(first, 60, timedelta(minutes=15))

    assert decision.suppress
    assert decision.reason_code == "pending_prompt"


def test_a_false_alarm_lengthens_the_cap_for_a_new_event() -> None:
    _, _first, again = _alerted_then_switched()

    def at(minutes: int) -> bool:
        state = SuppressionState()
        register_finding(state, again, _START)
        state.learned_cooldown_multipliers[f"plug_on_while_away:{_DRIER}"] = 2
        return should_suppress(
            state,
            again,
            _START + timedelta(minutes=minutes),
            timedelta(0),
            _ENTITY_COOLDOWN,
        ).suppress

    assert at(59)
    assert not at(60)


def test_a_false_alarm_press_still_holds_a_plug_switched_on_again() -> None:
    """The dismissal holds for the prompt's whole duration, as for any alert."""
    _, _first, again = _alerted_then_switched()
    state = SuppressionState()
    register_finding(state, again, _START)
    renew_prompt(state, again.anomaly_id, _START + timedelta(minutes=1))

    decision = should_suppress(
        state, again, _START + timedelta(minutes=60), timedelta(0), _ENTITY_COOLDOWN
    )

    assert decision.suppress
    assert decision.reason_code == "pending_prompt"


@pytest.mark.parametrize("switched", [None, "not a map", [_DRIER], {}])
def test_an_unreadable_switch_is_held_like_any_alert(switched: Any) -> None:
    _, _first, again = _alerted_then_switched()
    finding = replace(again, evidence={**again.evidence, _SWITCHED: switched})

    _state, decision = _held(finding, 60, timedelta(minutes=15))

    assert decision.reason_code == "pending_prompt"
    assert occurrence_key(finding) == finding.anomaly_id


def test_another_plugs_ended_cooldown_does_not_carry_one_still_held() -> None:
    """Both alerted at 0; the drier's cooldown is lengthened to 30 by a False Alarm."""
    plugs = (_DRIER, "switch.iron")
    rule = _rule(delay_min=0, plugs=plugs)
    (first,) = rule.evaluate(_snapshot(0, plugs=dict.fromkeys(plugs, "on")))
    rule.note_alerted(first.triggering_entities, first.evidence["away_since"])
    rule.note_switched_on(_DRIER, _START + timedelta(minutes=10))
    snapshot = _snapshot(16, plugs=dict.fromkeys(plugs, "on"))
    for entity in snapshot["entities"]:
        if entity["entity_id"] == _DRIER:
            entity["last_changed"] = (_START + timedelta(minutes=10)).isoformat()
    (again,) = rule.evaluate(snapshot)
    assert set(again.evidence[_SWITCHED]) == {_DRIER}
    state = SuppressionState()
    register_finding(state, first, _START)
    register_prompt(state, first, _START)
    state.learned_cooldown_multipliers[f"plug_on_while_away:{_DRIER}"] = 2

    def at(minutes: int) -> str | None:
        decision = should_suppress(
            state,
            again,
            _START + timedelta(minutes=minutes),
            timedelta(0),
            timedelta(minutes=15),
        )
        return decision.reason_code if decision.suppress else None

    assert at(16) == "pending_prompt"
    assert at(30) is None


def test_triage_judges_a_plug_switched_on_again_afresh() -> None:
    _, first, again = _alerted_then_switched()
    snapshot = _snapshot(6, switched=5)

    assert triage_memo_key(again, snapshot) != triage_memo_key(first, snapshot)


@pytest.mark.asyncio
async def test_the_explanation_is_not_given_the_switch() -> None:
    """Bookkeeping for suppression, not a fact to explain."""
    _, _first, again = _alerted_then_switched()
    model = CapturingModel("Drier on.")

    await LLMExplainer(model).async_explain(again)

    assert model.messages is not None
    prompt = cast("str", model.messages[1].content)
    assert "Utility" in prompt
    assert _SWITCHED not in prompt
    assert _SWITCHED in again.evidence


def test_the_engine_notes_a_switch_from_off_only() -> None:
    """Not back from unavailable, not an update, not an automation's switch."""
    engine = _engine(_hass(**_AWAY), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    later = _START + timedelta(minutes=5)

    engine._on_state_changed(_state_event(_DRIER, "on", old="unavailable"))
    engine._on_state_changed(_state_event(_DRIER, "on", old="on"))
    engine._on_state_changed(_state_event(_DRIER, "on", parent_id="automation-1"))
    assert engine._plug_rule._switched_on == {}

    engine._on_state_changed(_state_event(_DRIER, "on", changed=later))
    assert engine._plug_rule._switched_on == {_DRIER: later}


def test_a_switch_by_a_timer_triggered_automation_is_not_noted() -> None:
    """A time trigger gives the automation no parent: its context is known."""
    engine = _engine(_hass(**_AWAY), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    started = MagicMock()
    started.context.id = "automation-run-1"
    engine._on_automated(started)
    event = _state_event(_DRIER, "on")
    event.data["new_state"].context.id = "automation-run-1"

    engine._on_state_changed(event)

    assert engine._plug_rule._switched_on == {}


def test_turning_the_plug_off_or_an_automation_on_drops_the_switch() -> None:
    engine = _engine(_hass(**_AWAY), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    rule = engine._plug_rule

    engine._on_state_changed(_state_event(_DRIER, "on"))
    engine._on_state_changed(_state_event(_DRIER, "off", old="on"))
    assert rule._switched_on == {}

    engine._on_state_changed(_state_event(_DRIER, "on"))
    engine._on_state_changed(_state_event(_DRIER, "on", old="off", parent_id="a"))
    assert rule._switched_on == {}

    # Back from unavailable keeps it.
    engine._on_state_changed(_state_event(_DRIER, "on"))
    engine._on_state_changed(_state_event(_DRIER, "on", old="unavailable"))
    assert rule._switched_on == {_DRIER: _START}


def test_old_automation_contexts_are_dropped() -> None:
    engine = _engine(_hass(**_AWAY), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    engine._automated_contexts = {"old": dt_util.utcnow() - timedelta(hours=1)}
    started = MagicMock()
    started.context.id = "new"

    engine._on_automated(started)

    assert set(engine._automated_contexts) == {"new"}


def test_a_switch_after_the_snapshot_waits_for_the_next_run() -> None:
    """The snapshot still shows the plug as alerted: the next one shows it."""
    rule = _rule(delay_min=0)
    (first,) = rule.evaluate(_snapshot(0))
    rule.note_alerted(first.triggering_entities, first.evidence["away_since"])
    rule.note_switched_on(_DRIER, _START + timedelta(minutes=5))

    (same,) = rule.evaluate(_snapshot(4))

    assert _SWITCHED not in same.evidence


def test_a_plug_gets_at_most_two_alerts_a_trip_for_switches() -> None:
    """A device's own timer switches it like a person: bounded per trip."""
    rule = _rule(delay_min=0)
    (finding,) = rule.evaluate(_snapshot(0))
    rule.note_alerted(finding.triggering_entities, finding.evidence["away_since"])
    seen = []
    for minute in (5, 40, 80):
        rule.note_switched_on(_DRIER, _START + timedelta(minutes=minute))
        (finding,) = rule.evaluate(_snapshot(minute + 1, switched=minute))
        seen.append(_SWITCHED in finding.evidence)
        rule.note_alerted(finding.triggering_entities, finding.evidence["away_since"])

    assert seen == [True, True, False]


def test_a_switch_triage_judged_is_not_a_new_event_again() -> None:
    """The model saw the plugs switched: later runs are the same event."""
    engine = _engine(
        _hass(**_AWAY),
        {CONF_SENTINEL_AWAY_PLUGS: [_DRIER], CONF_SENTINEL_AWAY_PLUG_DELAY_MIN: 0},
    )
    rule = engine._plug_rule
    (first,) = rule.evaluate(_snapshot(0))
    rule.note_alerted(first.triggering_entities, first.evidence["away_since"])
    rule.note_switched_on(_DRIER, _START + timedelta(minutes=5))
    snapshot = _snapshot(6, switched=5)
    (again,) = rule.evaluate(snapshot)
    assert _SWITCHED in again.evidence

    engine._remember_triage_suppression(
        again, snapshot, _START + timedelta(minutes=6), timedelta(minutes=30)
    )

    (later,) = rule.evaluate(_snapshot(40, switched=5))
    assert _SWITCHED not in later.evidence


@pytest.mark.asyncio
@pytest.mark.parametrize(("sent", "noted"), [(True, True), (False, False)])
async def test_the_engine_notes_only_a_plug_alert_that_went_out(
    sent: bool,  # noqa: FBT001
    noted: bool,  # noqa: FBT001
) -> None:
    engine = _engine(_hass(**_AWAY), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    rule = engine._plug_rule
    snapshot = _snapshot(10)
    rule.evaluate(_snapshot(0))
    (finding,) = rule.evaluate(snapshot)
    notifier = cast("Any", engine._notifier)
    notifier.async_notify = AsyncMock(return_value=sent)

    await engine._dispatch_item(
        finding, snapshot, _START, timedelta(0), timedelta(0), explain_enabled=False
    )

    notifier.async_notify.assert_awaited_once()
    assert (_DRIER in rule._alerted_changed) is noted


def test_nothing_off_the_list_is_ever_reported() -> None:
    """The list is the opt-in; an empty one turns the rule off."""
    plugs = {_DRIER: "on", "switch.freezer": "on"}

    assert _rule(delay_min=0, plugs=()).evaluate(_snapshot(0, plugs=plugs)) == []
    assert _rule(delay_min=0, plugs=()).due_at() is None
    listed = _rule(delay_min=0).evaluate(_snapshot(0, plugs=plugs))
    assert [f.triggering_entities for f in listed] == [[_DRIER]]


def test_an_excluded_plug_is_left_out_not_the_whole_alert() -> None:
    """The engine drops a finding when any of its devices is excluded."""
    excluded = {"switch.iron"}
    rule = _rule(
        delay_min=0,
        plugs=(_DRIER, "switch.iron"),
        is_entity_excluded=lambda entity_id, _type: entity_id in excluded,
    )
    plugs = {_DRIER: "on", "switch.iron": "on"}

    findings = rule.evaluate(_snapshot(0, plugs=plugs))

    assert [f.triggering_entities for f in findings] == [[_DRIER]]


@pytest.mark.parametrize("state", ["off", "unavailable", "unknown"])
def test_a_plug_that_is_not_on_is_not_reported(state: str) -> None:
    """Only a plug Home Assistant says is on."""
    assert _rule(delay_min=0).evaluate(_snapshot(0, plugs={_DRIER: state})) == []


@pytest.mark.parametrize(
    "people",
    [
        {"person.ann": "home"},
        {"person.ann": "not_home", "person.bob": "home"},
        {"person.ann": "not_home", "person.bob": "unknown"},
        {"person.ann": "not_home", "person.bob": "unavailable"},
    ],
)
def test_the_home_must_be_known_to_be_empty(people: dict[str, str]) -> None:
    """A tracker that is unknown or unavailable is not a person who left."""
    assert _rule(delay_min=0).evaluate(_snapshot(0, people=people)) == []


def test_a_home_with_no_people_is_never_empty_and_says_so_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Otherwise the rule would do nothing with nothing in the log."""
    rule = _rule(delay_min=0)
    with caplog.at_level("WARNING"):
        assert rule.evaluate(_snapshot(0, people={})) == []
        assert rule.evaluate(_snapshot(5, people={})) == []
    assert caplog.text.count("no person entities") == 1


def test_a_named_zone_counts_as_away() -> None:
    """A person at "work" is away; only `home` is home."""
    people = {"person.ann": "work", "person.bob": "not_home"}
    assert len(_rule(delay_min=0).evaluate(_snapshot(0, people=people))) == 1


def test_someone_coming_home_ends_the_trip() -> None:
    """The next time everyone leaves, the delay starts again from then."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(0))
    assert rule.evaluate(_snapshot(10))

    assert rule.evaluate(_snapshot(11, people={"person.ann": "home"}, left=11)) == []
    assert rule.due_at() is None
    assert rule.evaluate(_snapshot(12, left=12)) == []
    assert rule.evaluate(_snapshot(21, left=12)) == []
    assert rule.evaluate(_snapshot(22, left=12))


def test_an_unknown_tracker_pauses_the_trip() -> None:
    """A blip reports nothing meanwhile and does not start a new trip."""
    rule = _rule(delay_min=10)
    first = rule.evaluate(_snapshot(0)) or rule.evaluate(_snapshot(10))

    assert rule.evaluate(_snapshot(15, people={"person.ann": "unknown"}, left=15)) == []
    again = rule.evaluate(_snapshot(16, left=16))

    assert again[0].anomaly_id == first[0].anomaly_id
    assert again[0].evidence["away_min"] == 16


def test_the_same_trip_is_the_same_anomaly() -> None:
    """One alert per set of plugs per trip, not one per run."""
    rule = _rule(delay_min=0)
    first = rule.evaluate(_snapshot(0))[0]
    later = rule.evaluate(_snapshot(30))[0]
    assert later.anomaly_id == first.anomaly_id
    assert later.evidence["away_min"] == 30

    rule.evaluate(_snapshot(31, people={"person.ann": "home"}, left=31))
    again = rule.evaluate(_snapshot(60, left=32))[0]
    assert again.anomaly_id != first.anomaly_id


def test_the_rule_says_when_its_wait_ends() -> None:
    """For the engine's one-shot wake-up."""
    rule = _rule(delay_min=10)
    assert rule.due_at() is None
    rule.evaluate(_snapshot(3))
    assert rule.due_at() == _START + timedelta(minutes=10)


@pytest.mark.parametrize(
    "plugs",
    [None, "switch.drier", [1, None], ["light.lamp", "sensor.drier_power"]],
)
def test_a_list_that_is_not_switches_watches_nothing(plugs: Any) -> None:
    """A hand-edited setting must not break the run or watch another domain."""
    rule = PlugOnWhileAwayRule(plugs=plugs or (), delay_min=0)
    snapshot = _snapshot(0, plugs={_DRIER: "on", "light.lamp": "on"})
    assert rule.evaluate(snapshot) == []


# ---------------------------------------------------------------------------
# The action gate: a standing condition is not stale data
# ---------------------------------------------------------------------------

_ACTING: dict[str, Any] = {
    CONF_SENTINEL_AUTO_EXECUTION_ENABLED: True,
    CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES: ["switch.turn_off"],
}


def test_a_plug_on_for_hours_is_not_stale_data() -> None:
    """How long it has been on is the condition, not the age of the reading."""
    finding = _rule(delay_min=0).evaluate(_snapshot(0))[0]
    svc = SentinelExecutionService(_ACTING)

    # The plug last changed three hours ago, far past the 30-minute threshold.
    result = svc.evaluate_canary(finding, _snapshot(0), 2, _START)

    assert result.data_quality == "fresh"
    assert result.action_policy_path == ACTION_POLICY_AUTO_EXECUTE


@pytest.mark.parametrize("state", ["unavailable", "unknown", None])
def test_a_plug_home_assistant_no_longer_hears_from_is_not_acted_on(
    state: str | None,
) -> None:
    """Found on, then gone before the gate: the alert is sent, nothing runs."""
    finding = _rule(delay_min=0).evaluate(_snapshot(0))[0]
    svc = SentinelExecutionService(_ACTING)
    later = _snapshot(1, plugs={} if state is None else {_DRIER: state})

    result = svc.evaluate_canary(finding, later, 2, _START)

    assert result.action_policy_path == ACTION_POLICY_PROMPT_USER
    assert result.block_reason == "data_quality_unavailable"


def test_an_ordinary_finding_is_still_judged_by_its_age() -> None:
    """Only a rule that says so skips the age test."""
    finding = replace(
        _rule(delay_min=0).evaluate(_snapshot(0))[0], standing_condition=False
    )
    svc = SentinelExecutionService(_ACTING)

    result = svc.evaluate_canary(finding, _snapshot(0), 2, _START)

    assert result.block_reason == "data_quality_stale"


# ---------------------------------------------------------------------------
# The alert text
# ---------------------------------------------------------------------------


def test_the_alert_names_the_plug_and_the_time_away() -> None:
    """Fixed copy: the figures come from the finding, not from a model."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(0))
    finding = rule.evaluate(_snapshot(25))[0]

    assert _plug_on_while_away_mobile_message(finding) == (
        "Drier is still on and everyone has been away at least 25 min."
    )


def test_a_long_list_of_names_never_cuts_off_the_time_away() -> None:
    """Fewer names and a count, not the end of the sentence."""
    plugs = {f"switch.plug_with_a_long_name_{i}": "on" for i in range(8)}
    finding = _rule(delay_min=0, plugs=tuple(plugs)).evaluate(
        _snapshot(25, plugs=plugs)
    )[0]
    msg = _plug_on_while_away_mobile_message(finding, cap=120)
    assert len(msg) <= 120
    assert msg.endswith("everyone has been away at least 25 min.")
    assert "+" in msg


def test_one_very_long_name_never_cuts_off_the_time_away() -> None:
    """The name is shortened, not the sentence."""
    plug = "switch." + "very_long_plug_name_" * 10
    finding = _rule(delay_min=0, plugs=(plug,)).evaluate(
        _snapshot(25, plugs={plug: "on"})
    )[0]
    msg = _plug_on_while_away_mobile_message(finding, cap=120)
    assert len(msg) <= 120
    assert msg.endswith("everyone has been away at least 25 min.")


def test_several_plugs_are_named_in_one_alert() -> None:
    """One push for all of them."""
    finding = _rule(delay_min=0, plugs=(_DRIER, "switch.iron")).evaluate(
        _snapshot(25, plugs={_DRIER: "on", "switch.iron": "on"})
    )[0]
    assert _plug_on_while_away_mobile_message(finding) == (
        "Drier, Iron are still on and everyone has been away at least 25 min."
    )


@pytest.mark.parametrize(
    ("language", "one", "two"),
    [
        (
            "cs",
            "Drier: stále zapnuto, všichni jsou pryč nejméně 25 min.",
            "Drier, Iron: stále zapnuto, všichni jsou pryč nejméně 25 min.",
        ),
        (
            "zh-Hans",
            "Drier仍开着，所有人已离家至少 25 分钟。",
            "Drier, Iron仍开着，所有人已离家至少 25 分钟。",
        ),
    ],
)
def test_the_alert_follows_the_home_assistant_language(
    language: str, one: str, two: str
) -> None:
    """The words around the names and figures are translated."""
    hass = MagicMock()
    hass.config.language = language
    single = _rule(delay_min=0).evaluate(_snapshot(25))[0]
    double = _rule(delay_min=0, plugs=(_DRIER, "switch.iron")).evaluate(
        _snapshot(25, plugs={_DRIER: "on", "switch.iron": "on"})
    )[0]
    assert _plug_on_while_away_mobile_message(single, hass) == one
    assert _plug_on_while_away_mobile_message(double, hass) == two


def test_the_persistent_record_keeps_the_figures_without_an_explanation() -> None:
    """With the explainer off, the record must not fall back to generic text."""
    finding = _rule(delay_min=0).evaluate(_snapshot(25))[0]
    assert _persistent_message(None, finding) == (
        "Drier is still on and everyone has been away at least 25 min."
    )


# ---------------------------------------------------------------------------
# The setting
# ---------------------------------------------------------------------------


def test_the_default_watches_nothing() -> None:
    """Upgrading turns nothing on."""
    options = resolve_runtime_options(cast("Any", DummyEntry()))
    assert options[CONF_SENTINEL_AWAY_PLUGS] == []
    assert options[CONF_SENTINEL_AWAY_PLUG_DELAY_MIN] == 10


@pytest.mark.asyncio
async def test_the_form_stores_the_plug_list_and_the_delay(
    hass: HomeAssistant,
) -> None:
    """Switches only, each once, and the delay as a whole number."""
    flow = _make_sentinel_flow_for_mode(hass, DummyEntry())
    result = await flow.async_step_settings(
        _settings(
            **{
                CONF_SENTINEL_AWAY_PLUGS: [_DRIER, "switch.iron", _DRIER],
                CONF_SENTINEL_AWAY_PLUG_DELAY_MIN: 15.0,
            }
        )
    )
    assert result.get("type") == "create_entry"
    data = result.get("data") or {}
    assert data[CONF_SENTINEL_AWAY_PLUGS] == [_DRIER, "switch.iron"]
    assert data[CONF_SENTINEL_AWAY_PLUG_DELAY_MIN] == 15


@pytest.mark.asyncio
async def test_emptying_the_plug_list_turns_the_rule_off(hass: HomeAssistant) -> None:
    """An emptied selector sends no key; the stored list must not come back."""
    existing = DummySubentry(
        "sent1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {CONF_SENTINEL_ENABLED: True, CONF_SENTINEL_AWAY_PLUGS: [_DRIER]},
    )
    entry = DummyEntry()
    entry.subentries[existing.subentry_id] = existing
    flow = _make_sentinel_flow_for_mode(hass, entry)
    updates: list[Any] = []
    flow.async_update_and_abort = lambda *_a, **kw: (  # type: ignore[assignment]
        updates.append(kw) or {"type": "abort", "reason": "reconfigure_successful"}
    )
    submitted = _settings()
    submitted.pop(CONF_SENTINEL_AWAY_PLUGS, None)

    await flow.async_step_settings(submitted)

    assert updates[0]["data"][CONF_SENTINEL_AWAY_PLUGS] == []


@pytest.mark.asyncio
async def test_basic_setup_keeps_the_plug_list(hass: HomeAssistant) -> None:
    """The list is what an automatic action may touch: a re-run keeps it."""
    existing = DummySubentry(
        "sent1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_AWAY_PLUGS: [_DRIER],
            CONF_SENTINEL_AWAY_PLUG_DELAY_MIN: 25,
        },
    )
    entry = DummyEntry()
    entry.subentries[existing.subentry_id] = existing
    flow = _make_sentinel_flow_for_mode(hass, entry)
    updates: list[Any] = []
    flow.async_update_and_abort = lambda *_a, **kw: (  # type: ignore[assignment]
        updates.append(kw) or {"type": "abort", "reason": "reconfigure_successful"}
    )
    await flow.async_step_setup_mode({"setup_mode": "basic"})
    await flow.async_step_basic_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_DAILY_DIGEST_ENABLED: False,
            CONF_SENTINEL_DAILY_DIGEST_TIME: "08:00:00",
        }
    )
    assert updates[0]["data"][CONF_SENTINEL_AWAY_PLUGS] == [_DRIER]
    assert updates[0]["data"][CONF_SENTINEL_AWAY_PLUG_DELAY_MIN] == 25


@pytest.mark.asyncio
async def test_an_emptied_list_stays_empty_after_another_fields_error(
    hass: HomeAssistant,
) -> None:
    """The redisplay must not bring the stored plugs back."""
    existing = DummySubentry(
        "sent1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {CONF_SENTINEL_ENABLED: True, CONF_SENTINEL_AWAY_PLUGS: [_DRIER]},
    )
    entry = DummyEntry()
    entry.subentries[existing.subentry_id] = existing
    flow = _make_sentinel_flow_for_mode(hass, entry)
    submitted = _settings(**{CONF_SENTINEL_QUIET_HOURS_START: "22"})
    submitted.pop(CONF_SENTINEL_AWAY_PLUGS, None)

    form = await flow.async_step_settings(submitted)

    assert cast("Any", form).get("errors") == {"base": "quiet_hours_incomplete"}
    schema = cast("Any", form).get("data_schema")
    suggested = {
        key.schema: key.description["suggested_value"]
        for key in schema.schema
        if key.description and "suggested_value" in key.description
    }
    assert suggested.get(CONF_SENTINEL_AWAY_PLUGS, []) == []
    # No default either: an emptied selector must stay empty.
    field = cast(
        "Any", next(key for key in schema.schema if key == CONF_SENTINEL_AWAY_PLUGS)
    )
    assert field.default is vol.UNDEFINED


@pytest.mark.asyncio
async def test_basic_setup_keeps_the_delay_with_no_plugs_picked(
    hass: HomeAssistant,
) -> None:
    """Emptying the list for a while must not reset the chosen wait."""
    existing = DummySubentry(
        "sent1",
        SUBENTRY_TYPE_SENTINEL,
        "Sentinel",
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_AWAY_PLUGS: [],
            CONF_SENTINEL_AWAY_PLUG_DELAY_MIN: 60,
        },
    )
    entry = DummyEntry()
    entry.subentries[existing.subentry_id] = existing
    flow = _make_sentinel_flow_for_mode(hass, entry)
    updates: list[Any] = []
    flow.async_update_and_abort = lambda *_a, **kw: (  # type: ignore[assignment]
        updates.append(kw) or {"type": "abort", "reason": "reconfigure_successful"}
    )
    await flow.async_step_setup_mode({"setup_mode": "basic"})
    await flow.async_step_basic_settings(
        {
            CONF_SENTINEL_ENABLED: True,
            CONF_SENTINEL_DAILY_DIGEST_ENABLED: False,
            CONF_SENTINEL_DAILY_DIGEST_TIME: "08:00:00",
        }
    )
    assert updates[0]["data"][CONF_SENTINEL_AWAY_PLUG_DELAY_MIN] == 60


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------


def _engine(hass: Any, options: dict[str, object]) -> SentinelEngine:
    return SentinelEngine(
        hass=hass,
        options=options,
        suppression=DummySuppression(),
        notifier=cast("Any", DummyNotifier()),
        audit_store=cast("Any", DummyAudit()),
        explainer=None,
        entry_id="plug-entry",
    )


@pytest.mark.parametrize(
    ("options", "plugs", "delay"),
    [
        (
            {
                CONF_SENTINEL_AWAY_PLUGS: [_DRIER, "light.lamp"],
                CONF_SENTINEL_AWAY_PLUG_DELAY_MIN: 25,
            },
            {_DRIER},
            25,
        ),
        ({}, set(), 10),
        (
            {
                CONF_SENTINEL_AWAY_PLUGS: "switch.drier",
                CONF_SENTINEL_AWAY_PLUG_DELAY_MIN: "x",
            },
            set(),
            10,
        ),
    ],
)
def test_the_engine_builds_the_rule_from_the_settings(
    options: dict[str, object], plugs: set[str], delay: int
) -> None:
    """A wrong key here would make the rule silently do nothing."""
    engine = _engine(object(), options)
    rule = engine._plug_rule
    assert rule in engine._rules
    assert rule.plugs == plugs
    assert rule._delay == timedelta(minutes=delay)


def _hass(**people: str) -> Any:
    """Return a hass whose state machine holds only these people."""
    hass = MagicMock()
    hass.states.async_all.side_effect = lambda domain: (
        [MagicMock(entity_id=pid, state=state) for pid, state in people.items()]
        if domain == "person"
        else []
    )
    return hass


_AWAY = {"person.ann": "not_home"}


def _state_event(
    entity_id: str,
    state: str,
    *,
    old: str = "off",
    changed: datetime = _START,
    parent_id: str | None = None,
) -> Any:
    new_state = MagicMock()
    new_state.state = state
    new_state.context.parent_id = parent_id
    new_state.domain = entity_id.split(".", 1)[0]
    new_state.last_changed = changed
    new_state.last_updated = changed
    new_state.attributes = {}
    old_state = MagicMock()
    old_state.state = old
    event = MagicMock()
    event.data = {
        "entity_id": entity_id,
        "new_state": new_state,
        "old_state": old_state,
    }
    return event


def test_an_excluded_plug_turning_on_does_not_wake_sentinel() -> None:
    """The #481 contract: an excluded entity wakes nothing."""
    engine = _engine(
        _hass(**_AWAY),
        {
            CONF_SENTINEL_AWAY_PLUGS: [_DRIER],
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {"plug_on_while_away": [_DRIER]},
        },
    )
    engine._on_state_changed(_state_event(_DRIER, "on"))
    assert engine._trigger_scheduler._queue == []


def test_a_listed_plug_turning_on_wakes_sentinel() -> None:
    """Not one off the list, not one turning off, not an update of one on."""
    engine = _engine(_hass(**_AWAY), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    queue = engine._trigger_scheduler._queue

    engine._on_state_changed(_state_event("switch.freezer", "on"))
    engine._on_state_changed(_state_event(_DRIER, "off"))
    engine._on_state_changed(_state_event(_DRIER, "on", old="on"))
    assert queue == []

    engine._on_state_changed(_state_event(_DRIER, "on"))
    assert [record.anomaly_type for record in queue] == ["plug_on_while_away"]


@pytest.mark.asyncio
async def test_sentinel_wakes_when_the_wait_ends(hass: HomeAssistant) -> None:
    """One timer per trip, at the end of the wait, gone when someone is home."""
    engine = _engine(hass, {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    queue = engine._trigger_scheduler._queue
    start = dt_util.utcnow()

    engine._plug_rule.evaluate(_snapshot(0, start=start))
    engine._schedule_plug_wake()
    assert engine._plug_wake_at == start + timedelta(minutes=10)

    engine._plug_rule.evaluate(_snapshot(1, people={"person.ann": "home"}, start=start))
    engine._schedule_plug_wake()
    assert engine._plug_wake is None

    engine._plug_rule.evaluate(_snapshot(2, left=2, start=start))
    engine._schedule_plug_wake()
    due = start + timedelta(minutes=12)
    assert engine._plug_wake_at == due

    async_fire_time_changed(hass, due + timedelta(seconds=1))
    await hass.async_block_till_done()
    assert [record.anomaly_type for record in queue] == ["plug_on_while_away"]
    assert engine._plug_wake is None


@pytest.mark.asyncio
async def test_a_stopped_engine_leaves_no_timer(hass: HomeAssistant) -> None:
    """The timer must not outlive a reload."""
    engine = _engine(hass, {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    engine._plug_rule.evaluate(_snapshot(0, start=dt_util.utcnow()))
    engine._schedule_plug_wake()
    assert engine._plug_wake is not None

    await engine.stop()

    assert engine._plug_wake is None


def test_the_engine_passes_the_users_exclusions_to_the_rule() -> None:
    """An excluded plug is left out of the alert, as the rule tests show."""
    engine = _engine(
        object(),
        {
            CONF_SENTINEL_AWAY_PLUGS: [_DRIER, "switch.iron"],
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {
                "plug_on_while_away": ["switch.iron"]
            },
        },
    )
    assert engine._plug_rule._excluded("switch.iron")
    assert not engine._plug_rule._excluded(_DRIER)


@pytest.mark.asyncio
async def test_a_run_sets_the_timer(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wake-up comes from the run that saw everyone leave."""
    engine = _engine(hass, {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    cast("Any", engine)._suppression._read_only = False
    start = dt_util.utcnow()

    async def _fake_build(_hass: Any, **_kwargs: Any) -> FullStateSnapshot:
        return _snapshot(0, start=start)

    monkeypatch.setattr(
        "custom_components.home_generative_agent.sentinel.engine."
        "async_build_full_state_snapshot",
        _fake_build,
    )
    try:
        await engine._run_once()
        assert engine._plug_wake_at == start + timedelta(minutes=10)
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_a_run_left_behind_by_a_stop_sets_no_timer(hass: HomeAssistant) -> None:
    """After stop() begins, a run still going must not arm a new wake."""
    engine = _engine(hass, {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    engine._plug_rule.evaluate(_snapshot(0, start=dt_util.utcnow()))
    engine._stopped = True

    engine._schedule_plug_wake()

    assert engine._plug_wake is None


@pytest.mark.asyncio
async def test_a_wake_that_fires_after_a_stop_does_nothing(hass: HomeAssistant) -> None:
    """The callback checks the stop itself, in case its cancel came too late."""
    engine = _engine(hass, {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    start = dt_util.utcnow()
    engine._plug_rule.evaluate(_snapshot(0, start=start))
    engine._schedule_plug_wake()
    engine._stopped = True

    async_fire_time_changed(hass, start + timedelta(minutes=10, seconds=1))
    await hass.async_block_till_done()

    assert engine._trigger_scheduler._queue == []


@pytest.mark.asyncio
async def test_a_wait_that_ended_while_the_run_was_busy_still_wakes(
    hass: HomeAssistant,
) -> None:
    """Due after the snapshot was taken but before scheduling: wake at once."""
    engine = _engine(hass, {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    start = dt_util.utcnow() - timedelta(minutes=10, seconds=30)
    # The snapshot was taken 9 min 59 s into the trip; the run ends after 10.
    engine._plug_rule._away_since = start
    engine._plug_rule.evaluated_at = start + timedelta(minutes=9, seconds=59)

    engine._schedule_plug_wake()
    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=1))
    await hass.async_block_till_done()

    assert [r.anomaly_type for r in engine._trigger_scheduler._queue] == [
        "plug_on_while_away"
    ]


def test_a_plug_that_comes_on_later_is_not_held_by_the_first_ones_cooldown() -> None:
    """One alert names several plugs; it is held only while all of them are."""
    state = SuppressionState()
    rule = _rule(delay_min=0, plugs=(_DRIER, "switch.iron"))
    first = rule.evaluate(_snapshot(0))[0]
    register_finding(state, first, _START)

    later = rule.evaluate(_snapshot(35, plugs={_DRIER: "on", "switch.iron": "on"}))[0]
    entity_cooldown = timedelta(minutes=60)
    held_alone = should_suppress(
        state, first, _START + timedelta(minutes=35), timedelta(0), entity_cooldown
    )
    with_new = should_suppress(
        state, later, _START + timedelta(minutes=35), timedelta(0), entity_cooldown
    )

    assert held_alone.reason_code == "entity_cooldown"
    assert not with_new.suppress


# ---------------------------------------------------------------------------
# Review round 4: trip events, grouping, triage, untested branches
# ---------------------------------------------------------------------------


def test_a_return_between_two_snapshots_ends_the_trip() -> None:
    """Home and gone again before the next run: the wait starts over."""
    rule = _rule(delay_min=10)
    assert rule.evaluate(_snapshot(0)) == []
    # Ann is home at minute 8 and leaves at minute 9; no run saw her home.
    rule.note_home(_START + timedelta(minutes=8))
    assert rule.due_at() is None

    assert rule.evaluate(_snapshot(12, left=9)) == []
    assert rule.due_at() == _START + timedelta(minutes=19)
    later = rule.evaluate(_snapshot(19, left=9))
    assert later[0].evidence["away_min"] == 10


def test_a_snapshot_taken_before_someone_came_home_reports_nothing() -> None:
    """A run still going when the home event arrived must not restart the trip."""
    rule = _rule(delay_min=0)
    rule.evaluate(_snapshot(0))
    rule.note_home(_START + timedelta(minutes=30))

    assert rule.evaluate(_snapshot(20)) == []
    assert rule.due_at() is None


def test_a_departure_before_the_last_return_does_not_start_the_trip() -> None:
    """
    A person's last change older than a seen return does not date the trip.

    They left after that return with no change of state (#1140), nobody knows
    when, so the trip counts from the run that first sees the home empty.
    """
    rule = _rule(delay_min=10)
    rule.note_home(_START + timedelta(minutes=5))
    assert rule.evaluate(_snapshot(6, left=0)) == []
    assert rule.due_at() == _START + timedelta(minutes=16)


def test_coming_home_during_a_pause_ends_the_trip() -> None:
    """Paused by an unknown tracker, then home: the next trip is a new one."""
    rule = _rule(delay_min=10)
    first = rule.evaluate(_snapshot(10))
    assert first
    assert rule.evaluate(_snapshot(15, people={"person.ann": "unknown"}, left=15)) == []
    assert rule.due_at() is not None

    assert rule.evaluate(_snapshot(16, people={"person.ann": "home"}, left=16)) == []
    assert rule.due_at() is None
    again = rule.evaluate(_snapshot(40, left=20))
    assert again[0].anomaly_id != first[0].anomaly_id
    assert again[0].evidence["away_min"] == 20


def test_an_unknown_tracker_before_any_trip_starts_none() -> None:
    """Unknown first: no trip is started, so none is resumed later."""
    rule = _rule(delay_min=10)
    assert rule.evaluate(_snapshot(30, people={"person.ann": "unknown"})) == []
    assert rule.due_at() is None


@pytest.mark.parametrize("attributes", [{"device_trackers": ["device_tracker.p"]}, {}])
def test_an_ordinary_tracker_blip_is_not_called_untracked(
    attributes: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    """Only a person with an empty tracker list is named, not every blip."""
    snapshot = _snapshot(0, people={"person.ann": "unknown"})
    snapshot["entities"][0]["attributes"] = attributes
    with caplog.at_level("WARNING"):
        _rule(delay_min=0).evaluate(snapshot)
    assert "no device tracker" not in caplog.text


def test_each_untracked_person_is_named_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Two people with no tracker: two warnings, once each."""
    snapshot = _snapshot(0, people={"person.kid": "unknown", "person.gran": "unknown"})
    for entity in snapshot["entities"]:
        if entity["domain"] == "person":
            entity["attributes"] = {"device_trackers": []}
    rule = _rule(delay_min=0)
    with caplog.at_level("WARNING"):
        rule.evaluate(snapshot)
        rule.evaluate(snapshot)
    assert caplog.text.count("person.kid has no device tracker") == 1
    assert caplog.text.count("person.gran has no device tracker") == 1


def test_a_long_list_names_as_many_as_fit_and_counts_the_rest() -> None:
    """The count is exact: the names shown plus the count make the list."""
    plugs = {f"switch.plug_with_a_long_name_{i}": "on" for i in range(8)}
    finding = _rule(delay_min=0, plugs=tuple(plugs)).evaluate(
        _snapshot(25, plugs=plugs)
    )[0]
    msg = _plug_on_while_away_mobile_message(finding, cap=120)
    listed = msg.split(" are still on")[0]
    names, _, more = listed.rpartition(" +")
    assert len(names.split(", ")) + int(more) == 8


def test_a_first_name_too_long_among_several_keeps_the_count_and_the_time() -> None:
    """Shortened first name, then the count of the others, then the sentence."""
    long_plug = "switch.a_" + "long_name_" * 12
    plugs = {long_plug: "on", "switch.b": "on"}
    finding = _rule(delay_min=0, plugs=tuple(plugs)).evaluate(
        _snapshot(25, plugs=plugs)
    )[0]
    msg = _plug_on_while_away_mobile_message(finding, cap=100)
    assert len(msg) <= 100
    assert "… +1 are still on" in msg
    assert msg.endswith("everyone has been away at least 25 min.")


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ([_DRIER, _DRIER, "light.lamp", 3, "switch.iron"], [_DRIER, "switch.iron"]),
        ("switch.drier", []),
        (None, []),
    ],
)
def test_the_stored_plug_list_is_normalized(stored: Any, expected: list[str]) -> None:
    """Switches only, each once, in the order picked."""
    assert _away_plugs({CONF_SENTINEL_AWAY_PLUGS: stored}) == expected


@pytest.mark.parametrize(
    ("stored", "expected"),
    [(0, 1), (-5, 1), (25.6, 25), ("x", 10), (float("inf"), 10), (None, 1)],
)
def test_the_stored_delay_is_normalized(stored: Any, expected: int) -> None:
    """At least one whole minute; the default for what is no number."""
    assert _away_plug_delay({CONF_SENTINEL_AWAY_PLUG_DELAY_MIN: stored}) == expected


@pytest.mark.asyncio
async def test_a_trip_already_reported_arms_no_wake(hass: HomeAssistant) -> None:
    """A run that saw the wait end reported it: no timer, an old one cancelled."""
    engine = _engine(hass, {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    start = dt_util.utcnow() - timedelta(minutes=20)
    engine._plug_rule._away_since = start
    engine._plug_rule.evaluated_at = start + timedelta(minutes=5)
    engine._schedule_plug_wake()
    assert engine._plug_wake is not None

    for seen in (start + timedelta(minutes=10), start + timedelta(minutes=15)):
        engine._plug_rule.evaluated_at = seen
        engine._schedule_plug_wake()
        assert engine._plug_wake is None
        assert engine._plug_wake_at is None


def test_a_person_coming_home_ends_the_trip_at_once() -> None:
    """Told by the state event, before any run sees it."""
    engine = _engine(_hass(**_AWAY), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    engine._plug_rule.evaluate(_snapshot(0))
    assert engine._plug_rule.due_at() is not None

    engine._on_state_changed(
        _state_event("person.ann", "home", old="not_home", changed=_START)
    )
    assert engine._plug_rule.due_at() is None


def test_a_plug_turning_on_with_someone_home_does_not_wake_sentinel() -> None:
    """It cannot be reported, so it costs no run; nor with no people at all."""
    for hass in (_hass(**{"person.ann": "home"}), _hass()):
        engine = _engine(hass, {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
        engine._on_state_changed(_state_event(_DRIER, "on"))
        assert engine._trigger_scheduler._queue == []


def test_a_person_kept_from_the_open_entry_rule_still_wakes_the_plug_rule() -> None:
    """Excluded for open entry, not for plugs: the trip still wakes Sentinel."""
    engine = _engine(
        _hass(**_AWAY),
        {
            CONF_SENTINEL_AWAY_PLUGS: [_DRIER],
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {
                "open_entry_while_away": ["person.ann"]
            },
        },
    )
    engine._on_state_changed(_state_event("person.ann", "not_home", old="home"))
    assert [r.anomaly_type for r in engine._trigger_scheduler._queue] == [
        "plug_on_while_away"
    ]


def test_a_person_excluded_everywhere_still_wakes_nothing() -> None:
    """The #481 contract holds: excluded for plugs too, no wake-up."""
    engine = _engine(
        _hass(**_AWAY),
        {
            CONF_SENTINEL_AWAY_PLUGS: [_DRIER],
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {"*": ["person.ann"]},
        },
    )
    engine._on_state_changed(_state_event("person.ann", "not_home", old="home"))
    assert engine._trigger_scheduler._queue == []


def test_a_plug_alert_is_never_grouped_with_a_door_in_the_same_room() -> None:
    """Grouped, only the door was shown while the plug's cooldown ran."""
    plug = _rule(delay_min=0).evaluate(_snapshot(25))[0]
    door = AnomalyFinding(
        anomaly_id="door-1",
        type="open_entry_while_away",
        severity="high",
        confidence=0.9,
        triggering_entities=["binary_sensor.utility_door"],
        evidence={"area": plug.evidence["area"]},
        suggested_actions=["close_entry"],
        is_sensitive=False,
    )
    output = SentinelCorrelator().correlate([door, plug])
    assert not any(isinstance(item, CompoundFinding) for item in output)
    assert plug in output
    assert door in output


def _in_utility(
    anomaly_id: str, kind: str, entity_id: str, **more: Any
) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id=anomaly_id,
        type=kind,
        severity="high",
        confidence=0.9,
        triggering_entities=[entity_id],
        evidence={"area": "Utility"},
        suggested_actions=["close_entry"],
        is_sensitive=False,
        **more,
    )


def test_any_finding_with_an_action_is_never_grouped() -> None:
    """
    Issue #789 item 9, for a rule that does not exist yet.

    Grouped, a partner with an action used up its cooldown while its action
    was neither run nor said. Without the action the same two are grouped.
    """
    door = _in_utility("door-1", "open_entry_while_away", "binary_sensor.door")
    lock = _in_utility("lock-1", "unlocked_lock_at_night", "lock.utility")
    grouped = SentinelCorrelator().correlate([door, lock])
    assert [type(item) for item in grouped] == [CompoundFinding]

    acting = _in_utility(
        "lock-1",
        "unlocked_lock_at_night",
        "lock.utility",
        actions=(FindingAction("lock.lock", ("lock.utility",)),),
    )
    output = SentinelCorrelator().correlate([acting, door])

    # Each on its own, the one that acts after the alert-only one.
    assert output == [door, acting]


def test_a_network_finding_with_an_action_stays_a_posture_finding() -> None:
    """Once in the output, first, and not moved behind the event findings."""
    door = _in_utility("door-1", "open_entry_while_away", "binary_sensor.door")
    network = _in_utility(
        "net-1",
        "network_unknown_device_joined",
        "switch.router",
        actions=(FindingAction("switch.turn_off", ("switch.router",)),),
    )
    assert SentinelCorrelator().correlate([door, network]) == [network, door]


def _away_lines(delay: int, minutes: int) -> list[str]:
    rule = _rule(delay_min=delay)
    rule.evaluate(_snapshot(0))
    prompt = _build_prompt(rule.evaluate(_snapshot(minutes))[0], _snapshot(minutes))
    return [
        line.strip()
        for line in prompt.splitlines()
        if line.strip().startswith(("away_min", "threshold_min"))
    ]


def test_triage_is_told_how_long_the_home_has_been_empty() -> None:
    """Numbers only, in doubling steps so the next poll keeps the answer."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(0))
    at_25 = rule.evaluate(_snapshot(25))[0]
    at_39 = rule.evaluate(_snapshot(39))[0]
    at_41 = rule.evaluate(_snapshot(41))[0]
    snapshot = _snapshot(25)

    prompt = _build_prompt(at_25, snapshot)
    assert "away_min: 20" in prompt
    assert "threshold_min: 10" in prompt
    assert "drier" not in prompt.lower()
    assert triage_memo_key(at_25, snapshot) == triage_memo_key(at_39, snapshot)
    assert triage_memo_key(at_25, snapshot) != triage_memo_key(at_41, snapshot)


@pytest.mark.parametrize(
    ("delay", "minutes", "away"),
    [(7, 7, 7), (7, 13, 7), (7, 14, 14), (1, 1, 1), (10, 10, 10), (10, 300, 160)],
)
def test_triage_never_sees_a_wait_that_is_not_over(
    delay: int, minutes: int, away: int
) -> None:
    """The finding exists once the wait is over; the figure must say so."""
    assert _away_lines(delay, minutes) == [
        f"away_min: {away}",
        f"threshold_min: {delay}",
    ]


@pytest.mark.parametrize(("threshold", "shown"), [(0.5, 1), (20_000, 10080)])
def test_triage_bounds_the_wait(threshold: float, shown: int) -> None:
    """A wait under a minute reads as one; past a week, as a week."""
    finding = _rule(delay_min=0).evaluate(_snapshot(25))[0]
    finding.evidence["threshold_min"] = threshold
    assert f"threshold_min: {shown}" in _build_prompt(finding, _snapshot(25))


def test_triage_is_told_a_listed_plug_left_on_should_be_notified() -> None:
    """The system prompt explains the two figures."""
    assert "away_min is at least how long everyone has been away" in _SYSTEM_PROMPT


def test_triage_caps_the_time_away_at_a_week() -> None:
    """A trip of a month reads as the last step under a week."""
    lines = _away_lines(10, 40 * 24 * 60)
    assert lines == ["away_min: 5120", "threshold_min: 10"]


def test_triage_gets_no_plug_figures_without_a_wait_or_for_other_types() -> None:
    """Nothing half-said, and nothing on another finding."""
    finding = _rule(delay_min=0).evaluate(_snapshot(25))[0]
    finding.evidence.pop("threshold_min")
    prompt = _build_prompt(finding, _snapshot(25))
    assert "away_min" not in prompt
    assert "threshold_min" not in prompt

    door = AnomalyFinding(
        anomaly_id="door-1",
        type="open_entry_while_away",
        severity="high",
        confidence=0.9,
        triggering_entities=["binary_sensor.utility_door"],
        evidence={"away_min": 30, "threshold_min": 10},
        suggested_actions=["close_entry"],
        is_sensitive=False,
    )
    prompt = _build_prompt(door, _snapshot(25))
    assert "away_min" not in prompt
    assert "threshold_min" not in prompt


def test_a_later_home_time_is_kept_over_an_earlier_one() -> None:
    """An older home event arriving late does not move the time back."""
    rule = _rule(delay_min=0)
    rule.note_home(_START + timedelta(minutes=30))
    rule.note_home(_START + timedelta(minutes=10))
    assert rule.evaluate(_snapshot(20)) == []


def test_a_home_time_before_the_trip_began_keeps_the_trip() -> None:
    """Someone home before the last person left says nothing of this trip."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(15, left=5))
    rule.note_home(_START + timedelta(minutes=4))
    assert rule.due_at() == _START + timedelta(minutes=15)
    assert rule.evaluate(_snapshot(16, left=5))


def test_coming_home_while_paused_ends_the_trip() -> None:
    """Told by the event while the tracker is unknown: the trip is over."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(10))
    rule.evaluate(_snapshot(15, people={"person.ann": "unknown"}, left=15))
    rule.note_home(_START + timedelta(minutes=16))
    assert rule.due_at() is None
    assert rule.evaluate(_snapshot(16, people={"person.ann": "unknown"}, left=16)) == []
    assert rule.evaluate(_snapshot(16, left=16)) == []


def test_a_home_time_ahead_of_the_clock_is_taken_as_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A clock set back later must not silence the rule until it catches up."""
    monkeypatch.setattr(
        "custom_components.home_generative_agent.sentinel.rules."
        "plug_on_while_away.dt_util.utcnow",
        lambda: _START,
    )
    rule = _rule(delay_min=0)
    rule.note_home(_START + timedelta(days=1))
    assert rule._home_seen_at == _START
    assert rule.evaluate(_snapshot(5, left=1))


def test_no_plugs_listed_leaves_person_events_as_they_were() -> None:
    """No trip, no wake-up for plugs, no exclusion bypass."""
    engine = _engine(
        _hass(**_AWAY),
        {
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {
                "open_entry_while_away": ["person.ann"]
            }
        },
    )
    engine._on_state_changed(_state_event("person.ann", "home", old="not_home"))
    engine._on_state_changed(_state_event("person.ann", "not_home", old="home"))
    assert engine._trigger_scheduler._queue == []
    assert engine._plug_rule._home_seen_at is None


def test_a_gps_update_of_an_excluded_person_wakes_nothing() -> None:
    """#481: a person who stays put, with new coordinates, stays quiet."""
    engine = _engine(
        _hass(**_AWAY),
        {
            CONF_SENTINEL_AWAY_PLUGS: [_DRIER],
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {
                "open_entry_while_away": ["person.ann"]
            },
        },
    )
    engine._on_state_changed(_state_event("person.ann", "not_home", old="not_home"))
    assert engine._trigger_scheduler._queue == []


def test_plug_alerts_come_after_the_event_groups() -> None:
    """A run's triage and explanation budget reaches a door before a plug."""
    plug = _rule(delay_min=0).evaluate(_snapshot(25))[0]
    door = AnomalyFinding(
        anomaly_id="door-1",
        type="open_entry_while_away",
        severity="high",
        confidence=0.9,
        triggering_entities=["binary_sensor.utility_door"],
        evidence={"area": plug.evidence["area"]},
        suggested_actions=["close_entry"],
        is_sensitive=False,
    )
    network = AnomalyFinding(
        anomaly_id="net-1",
        type="network_unknown_device_joined",
        severity="medium",
        confidence=0.9,
        triggering_entities=[],
        evidence={"area": plug.evidence["area"]},
        suggested_actions=[],
        is_sensitive=False,
    )
    output = SentinelCorrelator().correlate([plug, door, network])
    assert output == [network, door, plug]


# ---------------------------------------------------------------------------
# The dry run reports a plug once per trip (#789)
# ---------------------------------------------------------------------------


def _reported(rule: PlugOnWhileAwayRule, minutes: int, **snapshot: Any) -> list[str]:
    """Return the plugs the rule reports *minutes* into the trip."""
    return [
        entity_id
        for finding in rule.evaluate(_snapshot(minutes, **snapshot))
        for entity_id in finding.triggering_entities
    ]


def _dry_run_reports(rule: PlugOnWhileAwayRule, minutes: int, **snapshot: Any) -> None:
    """Report what is on *minutes* into the trip, as a delivered dry run does."""
    for finding in rule.evaluate(_snapshot(minutes, **snapshot)):
        rule.note_dry_run(finding.triggering_entities, finding.evidence["away_since"])


def test_a_plug_the_dry_run_reported_is_not_reported_again_on_the_trip() -> None:
    """Live would have turned it off: its alert could not come back."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(0))
    _dry_run_reports(rule, 10)

    assert _reported(rule, 11) == []
    assert _reported(rule, 300) == []


def test_a_plug_not_reported_by_a_dry_run_keeps_coming_back() -> None:
    """An ordinary alert is a standing one, as before."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(0))

    assert _reported(rule, 10) == [_DRIER]
    assert _reported(rule, 300) == [_DRIER]


def test_the_next_trip_reports_the_plug_again() -> None:
    """A new trip with the plug still on is a new report."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(0))
    _dry_run_reports(rule, 10)

    rule.evaluate(_snapshot(20, people={"person.ann": "home"}, left=20))
    rule.evaluate(_snapshot(30, left=30))

    assert _reported(rule, 39, left=30) == []
    assert _reported(rule, 40, left=30) == [_DRIER]


def test_another_plug_in_the_room_is_reported_without_the_first() -> None:
    """Only the plug not yet reported is named, and it gets its own action."""
    iron = "switch.iron"
    rule = _rule(delay_min=10, plugs=(_DRIER, iron))
    rule.evaluate(_snapshot(0, plugs={_DRIER: "on", iron: "off"}))
    _dry_run_reports(rule, 10, plugs={_DRIER: "on", iron: "off"})

    findings = rule.evaluate(_snapshot(20, plugs={_DRIER: "on", iron: "on"}))

    assert [f.triggering_entities for f in findings] == [[iron]]
    assert findings[0].actions[0].entity_ids == (iron,)


def test_a_dry_run_report_for_a_trip_that_ended_is_not_kept() -> None:
    """The finding was built on a trip that is over: the new trip reports it."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(0))
    finding = rule.evaluate(_snapshot(10))[0]
    rule.evaluate(_snapshot(20, people={"person.ann": "home"}, left=20))
    rule.evaluate(_snapshot(30, left=30))

    rule.note_dry_run(finding.triggering_entities, finding.evidence["away_since"])

    assert _reported(rule, 40, left=30) == [_DRIER]


@pytest.mark.parametrize(
    ("would_execute", "sent", "again"),
    [
        (True, True, []),
        # A notifier that reports nothing did not drop it.
        (True, None, []),
        # The notifier dropped the push: nobody saw the line.
        (True, False, [_DRIER]),
        # No dry-run line on the alert: it stays a standing alert.
        (False, True, [_DRIER]),
        (None, True, [_DRIER]),
    ],
)
def test_the_engine_notes_only_a_dry_run_alert_that_went_out(
    would_execute: bool | None,  # noqa: FBT001
    sent: bool | None,  # noqa: FBT001
    again: list[str],
) -> None:
    """The plug is held back only once its dry-run line reached the user."""
    engine = _engine(
        _hass(**_AWAY),
        {
            CONF_SENTINEL_AWAY_PLUGS: [_DRIER],
            CONF_SENTINEL_AUTO_EXEC_CANARY_MODE: True,
            CONF_SENTINEL_AUTONOMY_LEVEL: 2,
        },
    )
    rule = engine._plug_rule
    rule.evaluate(_snapshot(0))
    finding = rule.evaluate(_snapshot(10))[0]

    engine._note_dry_run_sent(finding, would_execute=would_execute, sent=sent)

    assert _reported(rule, 20) == again


def test_the_engine_notes_no_dry_run_for_another_rules_finding() -> None:
    """Another rule's finding naming a listed plug holds nothing back."""
    engine = _engine(object(), {CONF_SENTINEL_AWAY_PLUGS: [_DRIER]})
    rule = engine._plug_rule
    rule.evaluate(_snapshot(0))
    finding = replace(rule.evaluate(_snapshot(10))[0], type="other_rule")

    engine._note_dry_run_sent(finding, would_execute=True, sent=True)

    assert _reported(rule, 20) == [_DRIER]


def test_a_reported_plug_that_was_off_and_is_on_again_is_reported() -> None:
    """After a real action, a plug turned on again would be acted on again."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(0))
    _dry_run_reports(rule, 10)

    assert _reported(rule, 20, plugs={_DRIER: "off"}, switched=15) == []
    assert _reported(rule, 30, switched=25) == [_DRIER]


def test_a_reported_plug_off_and_on_between_two_runs_is_reported() -> None:
    """No run saw it off: its last change says it was."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(0))
    _dry_run_reports(rule, 10)

    assert _reported(rule, 11) == []
    assert _reported(rule, 12, switched=11) == [_DRIER]


def test_a_plug_off_and_on_while_its_alert_was_prepared_is_not_held_back() -> None:
    """The alert was about the plug as the run saw it: on again is new."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(0))
    finding = rule.evaluate(_snapshot(10))[0]

    rule.note_dry_run(finding.triggering_entities, finding.evidence["away_since"])

    assert _reported(rule, 11, switched=10) == [_DRIER]
    # The next alert, with no change after it, is the one that holds it back.
    _dry_run_reports(rule, 12, switched=10)
    assert _reported(rule, 13, switched=10) == []


def test_a_reported_plug_turned_off_and_on_while_the_trip_is_paused() -> None:
    """A pause keeps the trip, not a plug that changed during it."""
    rule = _rule(delay_min=10)
    rule.evaluate(_snapshot(0))
    _dry_run_reports(rule, 10)

    paused = {"person.ann": "unknown"}
    assert _reported(rule, 20, people=paused, left=20) == []
    assert _reported(rule, 30, left=30, switched=25) == [_DRIER]


@pytest.mark.parametrize(
    ("level", "stopped", "dry_run", "again"),
    [
        (2, False, True, []),
        (3, False, True, []),
        # The level was lowered, or a raised one ran out.
        (1, False, True, [_DRIER]),
        (2, True, True, [_DRIER]),
        (2, False, False, [_DRIER]),
    ],
)
def test_a_reported_plug_is_held_back_only_while_the_dry_run_is_in_force(
    level: int,
    stopped: bool,  # noqa: FBT001
    dry_run: bool,  # noqa: FBT001
    again: list[str],
) -> None:
    """With the dry run ended, a plug still on is a standing alert again."""
    engine = _engine(
        _hass(**_AWAY),
        {
            CONF_SENTINEL_AWAY_PLUGS: [_DRIER],
            CONF_SENTINEL_AUTO_EXEC_CANARY_MODE: True,
            CONF_SENTINEL_AUTONOMY_LEVEL: 2,
        },
    )
    rule = engine._plug_rule
    rule.evaluate(_snapshot(0))
    _dry_run_reports(rule, 10)
    assert _reported(rule, 11) == []

    engine._options[CONF_SENTINEL_AUTO_EXEC_CANARY_MODE] = dry_run
    with (
        patch.object(engine, "get_autonomy_level", return_value=level),
        patch.object(engine, "actions_stopped", return_value=stopped),
    ):
        assert _reported(rule, 12) == again
    # Back in force, the plug is still the one already reported.
    engine._options[CONF_SENTINEL_AUTO_EXEC_CANARY_MODE] = True
    assert _reported(rule, 13) == []


def test_a_raised_level_that_runs_out_ends_the_hold() -> None:
    """Nothing calls the engine when an override expires: the run reads it."""
    engine = _engine(
        _hass(**_AWAY),
        {
            CONF_SENTINEL_AWAY_PLUGS: [_DRIER],
            CONF_SENTINEL_AUTO_EXEC_CANARY_MODE: True,
            CONF_SENTINEL_AUTONOMY_LEVEL: 1,
        },
    )
    engine.set_autonomy_level("plug-entry", 2)
    rule = engine._plug_rule
    rule.evaluate(_snapshot(0))
    _dry_run_reports(rule, 10)
    assert _reported(rule, 11) == []

    with patch.object(
        dt_util, "utcnow", return_value=dt_util.utcnow() + timedelta(days=2)
    ):
        assert _reported(rule, 12) == [_DRIER]
