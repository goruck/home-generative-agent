# ruff: noqa: S101
"""An appliance left running in an empty home: one plain alert (#1270)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

import pytest

from custom_components.home_generative_agent.sentinel.dynamic_rules import (
    drop_covered_by_appliance_away,
    evaluate_dynamic_rules,
)
from custom_components.home_generative_agent.sentinel.engine import SentinelEngine
from custom_components.home_generative_agent.sentinel.models import is_appliance_away
from custom_components.home_generative_agent.sentinel.notifier import (
    _display_type,
    _mobile_message,
    _persistent_message,
)
from custom_components.home_generative_agent.sentinel.suppression import (
    register_snooze,
)
from custom_components.home_generative_agent.snapshot.schema import (
    FullStateSnapshot,
    validate_snapshot,
)

from .test_sentinel_end_to_end import DummyAudit, DummyNotifier, DummySuppression

if TYPE_CHECKING:
    from custom_components.home_generative_agent.audit.store import AuditStore
    from custom_components.home_generative_agent.sentinel.notifier import (
        SentinelNotifier,
    )

_WASHER = "sensor.washing_machine_switch_0_power"
_START = datetime(2026, 12, 29, 2, 46, tzinfo=UTC)


def _rule(rule_id: str, threshold: float, **params: Any) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "template_id": "sensor_threshold_condition",
        "params": {"sensor_entity_id": _WASHER, "threshold": threshold, **params},
        "severity": "low",
        "confidence": 0.8,
        "is_sensitive": False,
        "suggested_actions": ["check_appliance"],
    }


_AWAY = _rule("washing_machine_phantom_load_away", 5, require_away=True)
_NIGHT = {
    **_rule("washing_machine_active_night", 50.0, require_night=True),
    "confidence": 0.85,
}


def _snapshot(  # noqa: PLR0913
    watts: str = "108.5",
    *,
    home: bool = False,
    night: bool = True,
    now: datetime = _START,
    entity_id: str = _WASHER,
    name: str = "washing machine Power",
    unit: str = "W",
) -> FullStateSnapshot:
    stamp = now.isoformat()
    return validate_snapshot(
        {
            "schema_version": 1,
            "generated_at": stamp,
            "entities": [
                {
                    "entity_id": entity_id,
                    "domain": "sensor",
                    "state": watts,
                    "friendly_name": name,
                    "area": None,
                    "attributes": {
                        "device_class": "power",
                        "unit_of_measurement": unit,
                    },
                    "last_changed": stamp,
                    "last_updated": stamp,
                }
            ],
            "camera_activity": [],
            "derived": {
                "now": stamp,
                "timezone": "UTC",
                "is_night": night,
                "anyone_home": home,
                "people_home": ["person.a"] if home else [],
                "people_away": [] if home else ["person.a"],
                "last_motion_by_area": {},
            },
        }
    )


def _finding(rule: dict[str, Any] = _AWAY, **kwargs: Any) -> Any:
    since = kwargs.pop("away_since", _START)
    (finding,) = evaluate_dynamic_rules(_snapshot(**kwargs), [rule], away_since=since)
    return finding


def test_the_alert_says_what_runs_and_that_nobody_is_home() -> None:
    """The fixed copy wins over model prose, in the push and without prose."""
    finding = _finding()
    body = "Washing machine is using about 108 W and nobody is home."
    assert _display_type(finding) == "Washing machine running while away"
    assert _mobile_message("Above its usual level.", finding) == body
    assert _persistent_message(None, finding).replace("\\", "") == body


def test_kilowatts_are_shown_in_watts() -> None:
    """A sensor in kW is worded in watts like any other."""
    rule = _rule("washer_kw", 0.05, require_away=True)
    finding = _finding(rule, watts="1.2", unit="kW")
    assert "about 1200 W" in _mobile_message(None, finding)


def test_one_trip_is_one_anomaly() -> None:
    """The reading and nightfall do not make a new alert; a new trip does."""
    first = _finding(watts="116.4", night=False)
    assert _finding(watts="237.1", night=True).anomaly_id == first.anomaly_id
    later = _finding(away_since=_START + timedelta(hours=2))
    assert later.anomaly_id != first.anomaly_id


@pytest.mark.parametrize(
    ("rule", "kwargs"),
    [
        (_NIGHT, {}),
        (_rule("standby", 1, require_away=True), {}),
        (_rule("low", 500, require_away=True, below=True), {}),
        (_AWAY, {"name": "Solar inverter", "entity_id": _WASHER}),
        (_AWAY, {"unit": "VA"}),
    ],
)
def test_other_threshold_findings_keep_their_wording(
    rule: dict[str, Any], kwargs: dict[str, Any]
) -> None:
    """Only an appliance clearly on in an empty home is called running."""
    if "name" in kwargs:
        kwargs = {**kwargs, "entity_id": "sensor.environment_power"}
        params = {**rule["params"], "sensor_entity_id": kwargs["entity_id"]}
        rule = {**rule, "params": params}
    assert not is_appliance_away(_finding(rule, **kwargs))


def test_the_away_rule_speaks_for_the_appliance() -> None:
    """A rule with no away condition adds nothing; the others stay."""
    severe = {**_NIGHT, "rule_id": "severe", "severity": "high"}
    second_away = _rule("very_high_away", 100, require_away=True)
    findings = evaluate_dynamic_rules(
        _snapshot(), [_NIGHT, _AWAY, severe, second_away], away_since=_START
    )
    kept = drop_covered_by_appliance_away(findings, lambda _finding: False)
    assert {f.type for f in kept} == {_AWAY["rule_id"], "severe", "very_high_away"}
    # Silenced by the user: it covers nothing.
    assert drop_covered_by_appliance_away(findings, lambda _finding: True) == findings


class _Harness:
    """The engine with a snapshot and a clock the test moves."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = _START
        self.snapshot = _snapshot()
        self.notifier = DummyNotifier()
        self.suppression = DummySuppression()
        registry = MagicMock()
        registry.list_rules.return_value = [_NIGHT, _AWAY]

        async def _build(_hass: Any, **_kwargs: Any) -> FullStateSnapshot:
            return self.snapshot

        monkeypatch.setattr(
            "custom_components.home_generative_agent.sentinel.engine."
            "async_build_full_state_snapshot",
            _build,
        )
        monkeypatch.setattr("homeassistant.util.dt.utcnow", lambda: self.now)
        self.engine = SentinelEngine(
            hass=MagicMock(),
            options={
                "sentinel_cooldown_minutes": 30,
                "sentinel_entity_cooldown_minutes": 15,
                "explain_enabled": False,
            },
            suppression=self.suppression,
            notifier=cast("SentinelNotifier", self.notifier),
            audit_store=cast("AuditStore", DummyAudit()),
            explainer=None,
            rule_registry=registry,
        )

    async def run(self, minutes: int, watts: str, *, home: bool = False) -> list[str]:
        """Run at *minutes* and return the rules that alerted."""
        self.now = _START + timedelta(minutes=minutes)
        self.snapshot = _snapshot(watts, home=home, now=self.now)
        before = len(self.notifier.calls)
        await self.engine._run_once()
        return [cast("Any", c["finding"]).type for c in self.notifier.calls[before:]]


@pytest.mark.asyncio
async def test_one_wash_on_one_trip_alerts_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The evening of the report: three alerts in 33 minutes are now one."""
    harness = _Harness(monkeypatch)
    away = [_AWAY["rule_id"]]
    assert await harness.run(0, "116.4") == away
    assert await harness.run(5, "0.6") == []
    assert await harness.run(24, "237.1") == []
    assert await harness.run(33, "108.5") == []
    assert await harness.run(50, "371.9") == []
    # Home, then away again with the washer on: a new trip.
    assert await harness.run(90, "0.6", home=True) == []
    assert await harness.run(100, "112.1") == away


@pytest.mark.asyncio
async def test_a_return_between_two_runs_starts_a_new_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Someone who pops home and leaves again is told again."""
    harness = _Harness(monkeypatch)
    assert len(await harness.run(0, "116.4")) == 1
    event = MagicMock()
    state = MagicMock(state="home", domain="person")
    event.data = {"entity_id": "person.a", "new_state": state, "old_state": None}
    harness.engine._on_state_changed(event)
    assert len(await harness.run(40, "116.4")) == 1


@pytest.mark.asyncio
async def test_a_snoozed_away_rule_does_not_silence_the_night_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Snoozing one rule leaves the other rule's alert as it was."""
    harness = _Harness(monkeypatch)
    register_snooze(harness.suppression.state, _AWAY["rule_id"], "24h", harness.now)
    assert await harness.run(1, "116.4") == [_NIGHT["rule_id"]]
