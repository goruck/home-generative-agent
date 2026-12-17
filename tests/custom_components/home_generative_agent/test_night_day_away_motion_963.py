# ruff: noqa: S101
"""
Night and day away-motion rules on one sensor send one alert (#963).

Both rules fire on a night motion event. The correlator groups findings that
share a triggering entity, so the two reach the user as one grouped alert,
and the day rule's alert still goes out while the night rule is snoozed.
Dropping the day finding in the evaluator was tried and reverted: it lost the
alert when the night rule was snoozed. These tests pin both halves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest

from custom_components.home_generative_agent.sentinel.models import (
    AnomalyFinding,
    CompoundFinding,
)
from custom_components.home_generative_agent.snapshot.schema import validate_snapshot
from tests.custom_components.home_generative_agent import (
    test_sentinel_rule_exclusions as harness,
)

if TYPE_CHECKING:
    from custom_components.home_generative_agent.sentinel.engine import SentinelEngine
    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
    )

_NOW = "2025-01-01T02:00:00+00:00"


class _Notifier(harness.DummyNotifier):
    """Takes the grouped push's arguments and reports the push as sent."""

    last_record_kept = True

    async def async_notify(  # type: ignore[override]
        self, finding: Any, snapshot: Any, explanation: Any, **kwargs: Any
    ) -> bool:
        del explanation, kwargs
        self.calls.append({"finding": finding, "snapshot": snapshot})
        return True


def _night_motion_snapshot() -> FullStateSnapshot:
    return validate_snapshot(
        {
            "schema_version": 1,
            "generated_at": _NOW,
            "entities": [
                {
                    "entity_id": "binary_sensor.hall_motion",
                    "domain": "binary_sensor",
                    "state": "on",
                    "friendly_name": "Hall Motion",
                    "area": "Hall",
                    "attributes": {"device_class": "motion"},
                    "last_changed": _NOW,
                    "last_updated": _NOW,
                }
            ],
            "camera_activity": [],
            "derived": {
                "now": _NOW,
                "timezone": "UTC",
                "is_night": True,
                "anyone_home": False,
                "people_home": [],
                "people_away": [],
                "last_motion_by_area": {},
            },
        }
    )


def _rule(rule_id: str, template_id: str) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "template_id": template_id,
        "params": {"motion_entity_ids": ["binary_sensor.hall_motion"]},
        "severity": "medium",
        "confidence": 0.8,
        "is_sensitive": False,
        "suggested_actions": [],
    }


def _engine(monkeypatch: pytest.MonkeyPatch) -> tuple[SentinelEngine, _Notifier]:
    harness._patch_snapshot(monkeypatch, _night_motion_snapshot())
    engine = harness._make_engine({})
    notifier = _Notifier()
    cast("Any", engine)._notifier = notifier
    registry = harness._ListRegistry()
    registry.rules = [
        _rule("night_motion", "motion_detected_at_night_while_away"),
        _rule("day_motion", "motion_detected_while_away"),
    ]
    engine._rule_registry = cast("Any", registry)
    return engine, notifier


@pytest.mark.asyncio
async def test_both_rules_on_one_sensor_send_one_alert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, notifier = _engine(monkeypatch)

    await engine._run_once()

    assert len(notifier.calls) == 1
    audit = cast("Any", engine)._audit_store
    assert len(audit.calls) == 1
    grouped = audit.calls[0]["finding"]
    assert isinstance(grouped, CompoundFinding)
    assert {part.type for part in grouped.constituent_findings} == {
        "night_motion",
        "day_motion",
    }


@pytest.mark.asyncio
async def test_day_rule_still_alerts_while_the_night_rule_is_snoozed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, notifier = _engine(monkeypatch)
    cast("Any", engine)._suppression.state.snoozed_until["night_motion"] = {
        "until": "permanent",
        "code": "user_snooze_permanent",
    }

    await engine._run_once()

    assert len(notifier.calls) == 1
    shown = notifier.calls[0]["finding"]
    assert isinstance(shown, AnomalyFinding)
    assert shown.type == "day_motion"
