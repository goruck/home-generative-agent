# ruff: noqa: S101
"""End-to-end sentinel test with synthetic snapshot."""

from __future__ import annotations

import asyncio
import dataclasses
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.home_generative_agent.const import (
    ACTION_POLICY_AUTO_EXECUTE,
    ACTION_POLICY_PROMPT_USER,
    CONF_SENTINEL_AUTO_EXEC_CANARY_MODE,
    CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES,
    CONF_SENTINEL_AUTO_EXECUTE_MAX_ACTIONS_PER_HOUR,
    CONF_SENTINEL_AUTO_EXECUTION_ENABLED,
    CONF_SENTINEL_PENDING_PROMPT_TTL_MINUTES,
    CONF_SENTINEL_STALENESS_THRESHOLD_SECONDS,
    SNOOZE_PERMANENT,
)
from custom_components.home_generative_agent.core.stop_latch import StopLatch
from custom_components.home_generative_agent.sentinel import engine as engine_module
from custom_components.home_generative_agent.sentinel.engine import (
    SentinelEngine,
    _delivered_reason,
)
from custom_components.home_generative_agent.sentinel.execution import (
    ActionPolicyResult,
)
from custom_components.home_generative_agent.sentinel.models import (
    AnomalyFinding,
    CompoundFinding,
    FindingAction,
)
from custom_components.home_generative_agent.sentinel.notifier import (
    MAX_ALSO_LINE_CHARS,
)
from custom_components.home_generative_agent.sentinel.rules.plug_on_while_away import (
    PlugOnWhileAwayRule,
)
from custom_components.home_generative_agent.sentinel.suppression import (
    SUPPRESSION_REASON_TRIAGE_SUPPRESSED,
    SuppressionManager,
    SuppressionState,
    prompt_is_dismissal,
    register_snooze,
    renew_prompt,
    resolve_prompt,
)
from custom_components.home_generative_agent.sentinel.triage import (
    TRIAGE_NOTIFY,
    TRIAGE_REASON_BATTERY_FLOOR,
    TRIAGE_SUPPRESS,
    SentinelTriageService,
    TriageDecision,
)
from custom_components.home_generative_agent.snapshot.schema import (
    FullStateSnapshot,
    validate_snapshot,
)

from .sentinel_actions import service_actions

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from custom_components.home_generative_agent.audit.store import AuditStore
    from custom_components.home_generative_agent.sentinel.notifier import (
        SentinelNotifier,
    )


class DummySuppression(SuppressionManager):
    """Suppression manager stub."""

    def __init__(self) -> None:  # type: ignore[override]
        self._latch = StopLatch("Sentinel")
        self._state = SuppressionState()
        self._read_only = False

    @property
    def state(self) -> SuppressionState:  # type: ignore[override]
        return self._state

    @property
    def is_read_only(self) -> bool:  # type: ignore[override]
        return self._read_only

    async def async_save(self) -> None:  # type: ignore[override]
        return None


class DummyNotifier:
    """Notification dispatcher stub."""

    def stop(self) -> None:
        """Unsubscribe; nothing to unsubscribe here."""

    def set_silence_check(self, check: object) -> None:
        """Accept the engine's level-0 check; unused by this stub."""
        del check

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.last_record_kept = False

    async def async_notify(  # type: ignore[no-untyped-def]
        self,
        finding,
        snapshot,
        explanation,
        also_line=None,
        canary_line=None,
        **more: Any,
    ) -> bool | None:
        self.calls.append(
            {
                "finding": finding,
                "snapshot": snapshot,
                "also_line": also_line,
                "canary_line": canary_line,
                **more,
            }
        )
        return None


class DummyAudit:
    """Audit store stub."""

    def close(self) -> None:
        """Refuse later sends or writes; nothing to refuse here."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def async_append_finding(  # type: ignore[no-untyped-def]
        self, snapshot, finding, explanation, **kwargs: Any
    ) -> None:
        self.calls.append(
            {
                "finding": finding,
                "snapshot": snapshot,
                "suppression_reason_code": kwargs.get("suppression_reason_code"),
                "shown_anomaly_id": kwargs.get("shown_anomaly_id"),
                "named_anomaly_ids": kwargs.get("named_anomaly_ids"),
                "constituent_reasons": kwargs.get("constituent_reasons"),
                "triage_decision": kwargs.get("triage_decision"),
                "data_quality": kwargs.get("data_quality"),
                "triage_reason_code": kwargs.get("triage_reason_code"),
                "canary_would_execute": kwargs.get("canary_would_execute"),
                "action_policy_path": kwargs.get("action_policy_path"),
                "action_block_reason": kwargs.get("action_block_reason"),
                "action_outcome": kwargs.get("action_outcome"),
                "trigger_source": kwargs.get("trigger_source"),
                "execution_id": kwargs.get("execution_id"),
                "explanation": explanation,
            }
        )

    async def async_complete_action_record(
        self,
        execution_id: str,
        explanation: Any,
        suppression_reason_code: str,
        **kwargs: Any,
    ) -> bool:
        """Finish the record the action wrote, as the real store does."""
        for call in reversed(self.calls):
            if call["execution_id"] == execution_id and call["action_outcome"]:
                call["suppression_reason_code"] = suppression_reason_code
                call["explanation"] = explanation
                call.update(kwargs)
                return True
        return False


@pytest.mark.asyncio
async def test_sentinel_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sentinel processes a snapshot and emits a finding."""
    snapshot: FullStateSnapshot = validate_snapshot(
        {
            "schema_version": 1,
            "generated_at": "2025-01-01T00:00:00+00:00",
            "entities": [
                {
                    "entity_id": "binary_sensor.front_door",
                    "domain": "binary_sensor",
                    "state": "on",
                    "friendly_name": "Front Door",
                    "area": "Front",
                    "attributes": {"device_class": "door"},
                    "last_changed": "2025-01-01T00:00:00+00:00",
                    "last_updated": "2025-01-01T00:00:00+00:00",
                }
            ],
            "camera_activity": [],
            "derived": {
                "now": "2025-01-01T00:00:00+00:00",
                "timezone": "UTC",
                "is_night": False,
                "anyone_home": False,
                "people_home": [],
                "people_away": [],
                "last_motion_by_area": {},
            },
        }
    )

    async def _fake_build(_hass: HomeAssistant, **_kwargs: Any) -> FullStateSnapshot:
        return snapshot

    monkeypatch.setattr(
        "custom_components.home_generative_agent.sentinel.engine.async_build_full_state_snapshot",
        _fake_build,
    )

    engine = SentinelEngine(
        hass=cast("HomeAssistant", object()),
        options={
            "sentinel_cooldown_minutes": 0,
            "sentinel_entity_cooldown_minutes": 0,
            "sentinel_interval_seconds": 60,
            "explain_enabled": False,
        },
        suppression=DummySuppression(),
        notifier=cast("SentinelNotifier", DummyNotifier()),
        audit_store=cast("AuditStore", DummyAudit()),
        explainer=None,
    )

    await engine._run_once()

    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    audit_store = cast("DummyAudit", cast("Any", engine)._audit_store)
    assert notifier.calls
    assert audit_store.calls
    assert audit_store.calls[0]["suppression_reason_code"] == "not_suppressed"


def test_delivered_reason_keeps_the_code_unless_the_push_was_dropped() -> None:
    assert _delivered_reason("not_suppressed", sent=True) == "not_suppressed"
    assert _delivered_reason("not_suppressed", sent=None) == "not_suppressed"
    assert _delivered_reason("not_suppressed", sent=False) == "notifier_duplicate"
    assert _delivered_reason("type_cooldown", sent=False) == "notifier_duplicate"


class _DroppingNotifier(DummyNotifier):
    """A notifier that drops every push as a repeat within its cooldown."""

    async def async_notify(  # type: ignore[no-untyped-def]
        self, finding, snapshot, explanation, also_line=None
    ) -> bool:
        await super().async_notify(finding, snapshot, explanation, also_line)
        return False


@pytest.mark.asyncio
async def test_sentinel_audits_a_notifier_dropped_repeat_as_not_delivered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A push the notifier drops as a repeat is not audited as reaching the user."""
    snapshot: FullStateSnapshot = validate_snapshot(
        {
            "schema_version": 1,
            "generated_at": "2025-01-01T00:00:00+00:00",
            "entities": [
                {
                    "entity_id": "binary_sensor.front_door",
                    "domain": "binary_sensor",
                    "state": "on",
                    "friendly_name": "Front Door",
                    "area": "Front",
                    "attributes": {"device_class": "door"},
                    "last_changed": "2025-01-01T00:00:00+00:00",
                    "last_updated": "2025-01-01T00:00:00+00:00",
                }
            ],
            "camera_activity": [],
            "derived": {
                "now": "2025-01-01T00:00:00+00:00",
                "timezone": "UTC",
                "is_night": False,
                "anyone_home": False,
                "people_home": [],
                "people_away": [],
                "last_motion_by_area": {},
            },
        }
    )

    async def _fake_build(_hass: HomeAssistant, **_kwargs: Any) -> FullStateSnapshot:
        return snapshot

    monkeypatch.setattr(
        "custom_components.home_generative_agent.sentinel.engine.async_build_full_state_snapshot",
        _fake_build,
    )

    engine = SentinelEngine(
        hass=cast("HomeAssistant", object()),
        options={
            "sentinel_cooldown_minutes": 0,
            "sentinel_entity_cooldown_minutes": 0,
            "sentinel_interval_seconds": 60,
            "explain_enabled": False,
        },
        suppression=DummySuppression(),
        notifier=cast("SentinelNotifier", _DroppingNotifier()),
        audit_store=cast("AuditStore", DummyAudit()),
        explainer=None,
    )

    await engine._run_once()

    notifier = cast("_DroppingNotifier", cast("Any", engine)._notifier)
    audit_store = cast("DummyAudit", cast("Any", engine)._audit_store)
    assert notifier.calls
    assert audit_store.calls
    assert audit_store.calls[0]["suppression_reason_code"] == "notifier_duplicate"


@pytest.mark.asyncio
async def test_sentinel_canary_mode_records_would_execute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canary mode records canary_would_execute=True without executing services."""
    snapshot: FullStateSnapshot = validate_snapshot(
        {
            "schema_version": 1,
            "generated_at": "2025-01-01T01:00:00+00:00",
            "entities": [
                {
                    "entity_id": "binary_sensor.front_door",
                    "domain": "binary_sensor",
                    "state": "on",
                    "friendly_name": "Front Door",
                    "area": "Front",
                    "attributes": {"device_class": "door"},
                    "last_changed": "2025-01-01T00:59:50+00:00",
                    "last_updated": "2025-01-01T00:59:50+00:00",
                }
            ],
            "camera_activity": [],
            "derived": {
                "now": "2025-01-01T01:00:00+00:00",
                "timezone": "UTC",
                "is_night": False,
                "anyone_home": False,
                "people_home": [],
                "people_away": [],
                "last_motion_by_area": {},
            },
        }
    )

    async def _fake_build(_hass: HomeAssistant, **_kwargs: Any) -> FullStateSnapshot:
        return snapshot

    monkeypatch.setattr(
        "custom_components.home_generative_agent.sentinel.engine.async_build_full_state_snapshot",
        _fake_build,
    )

    engine = SentinelEngine(
        hass=cast("HomeAssistant", object()),
        options={
            "sentinel_cooldown_minutes": 0,
            "sentinel_entity_cooldown_minutes": 0,
            "sentinel_interval_seconds": 60,
            "explain_enabled": False,
            CONF_SENTINEL_AUTO_EXEC_CANARY_MODE: True,
            CONF_SENTINEL_AUTO_EXECUTION_ENABLED: True,
            CONF_SENTINEL_AUTO_EXECUTE_MAX_ACTIONS_PER_HOUR: 10,
            CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES: [],
            CONF_SENTINEL_STALENESS_THRESHOLD_SECONDS: 3600,
            "sentinel_autonomy_level": 2,
        },
        suppression=DummySuppression(),
        notifier=cast("SentinelNotifier", DummyNotifier()),
        audit_store=cast("AuditStore", DummyAudit()),
        explainer=None,
    )

    # Patch get_autonomy_level so the engine uses level 2.
    monkeypatch.setattr(engine, "get_autonomy_level", lambda _entry_id: 2)
    engine._entry_id = "test_entry"

    await engine._run_once()

    audit_store = cast("DummyAudit", cast("Any", engine)._audit_store)
    assert audit_store.calls
    # At least one finding should have canary_would_execute recorded (True or False).
    canary_values = [c["canary_would_execute"] for c in audit_store.calls]
    assert any(v is not None for v in canary_values)


@pytest.mark.asyncio
async def test_sentinel_canary_mode_does_not_consume_live_auto_execute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A canary-only pass must not burn the later live auto-execute slot."""
    engine, hass = _make_ae_engine(monkeypatch)
    # The gate holds its own copy of the options, and counts each mode apart.
    gate_options = cast("Any", engine)._execution_service._options
    engine._options[CONF_SENTINEL_AUTO_EXEC_CANARY_MODE] = True
    gate_options[CONF_SENTINEL_AUTO_EXEC_CANARY_MODE] = True

    await engine._run_once()

    hass.services.async_call.assert_not_called()
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)
    assert audit.calls
    assert audit.calls[0]["canary_would_execute"] is True
    assert audit.calls[0]["action_policy_path"] == "auto_execute"
    # The dry run is named in the notification (#783).
    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    assert notifier.calls[0]["canary_line"] == (
        "Dry run: Sentinel would have run lock.lock on Front Door."
    )

    engine._options[CONF_SENTINEL_AUTO_EXEC_CANARY_MODE] = False
    gate_options[CONF_SENTINEL_AUTO_EXEC_CANARY_MODE] = False
    await engine._run_once()

    hass.services.async_call.assert_called_once_with(
        "lock",
        "lock",
        {"entity_id": ["lock.front_door"]},
        blocking=True,
    )
    assert len(audit.calls) >= 2
    assert audit.calls[-1]["action_policy_path"] == "auto_execute"


async def test_level_zero_records_but_never_notifies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Level 0 (passive) silences Sentinel: audited, not notified (#783)."""
    engine, hass = _make_ae_engine(monkeypatch, autonomy_level=0)

    await engine._run_once()

    hass.services.async_call.assert_not_called()
    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    assert notifier.calls == []
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)
    assert audit.calls
    assert all(c["suppression_reason_code"] == "autonomy_passive" for c in audit.calls)


async def test_dry_run_with_execution_off_never_acts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dry-run mode reports with live execution off, and never calls HA (#783)."""
    engine, hass = _make_ae_engine(monkeypatch)
    engine._options[CONF_SENTINEL_AUTO_EXEC_CANARY_MODE] = True
    engine._options[CONF_SENTINEL_AUTO_EXECUTION_ENABLED] = False

    await engine._run_once()

    hass.services.async_call.assert_not_called()
    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    assert notifier.calls[0]["canary_line"] == (
        "Dry run: Sentinel would have run lock.lock on Front Door."
    )


# ---------------------------------------------------------------------------
# Issue #264 — Level 2 live auto-execute integration tests
# ---------------------------------------------------------------------------

_AE_SNAPSHOT: FullStateSnapshot = validate_snapshot(
    {
        "schema_version": 1,
        "generated_at": "2025-01-01T01:00:00+00:00",
        "entities": [
            {
                "entity_id": "lock.front_door",
                "domain": "lock",
                "state": "unlocked",
                "friendly_name": "Front Door Lock",
                "area": "Front",
                "attributes": {},
                "last_changed": "2025-01-01T00:59:50+00:00",
                "last_updated": "2025-01-01T00:59:50+00:00",
            }
        ],
        "camera_activity": [],
        "derived": {
            "now": "2025-01-01T01:00:00+00:00",
            "timezone": "UTC",
            "is_night": False,
            "anyone_home": False,
            "people_home": [],
            "people_away": [],
            "last_motion_by_area": {},
        },
    }
)


class StubAutoExecRule:
    """Rule that always emits a finding with a lock.lock service action."""

    rule_id = "stub_auto_exec"

    requires: frozenset[str] = frozenset()

    cooldown_minutes = 0

    def evaluate(self, snapshot: FullStateSnapshot) -> list[AnomalyFinding]:  # type: ignore[override]
        """Return a fixed finding with a service-type suggested action."""
        return [
            AnomalyFinding(
                anomaly_id="stub-ae-finding",
                type="stub_auto_exec",
                severity="medium",
                confidence=0.9,
                triggering_entities=["lock.front_door"],
                evidence={},
                suggested_actions=["lock.lock"],
                is_sensitive=False,
                actions=service_actions(["lock.lock"], ["lock.front_door"]),
            )
        ]


_AE_FROZEN_NOW = datetime(2025, 1, 1, 1, 0, 0, tzinfo=UTC)


def _make_ae_engine(
    monkeypatch: pytest.MonkeyPatch,
    *,
    autonomy_level: int = 2,
    max_actions_per_hour: int = 5,
    service_side_effect: Any = None,
) -> tuple[SentinelEngine, MagicMock]:
    """
    Build a live-auto-execute engine backed by a MagicMock hass.

    ``dt_util.utcnow`` is frozen to ``_AE_FROZEN_NOW`` so that the snapshot
    entity (last_changed 10 s before now) is always considered fresh, and
    time-sensitive guardrails (rate limit, idempotency) behave deterministically.
    ``CONF_SENTINEL_PENDING_PROMPT_TTL_MINUTES`` is set to 0 so that pending
    prompts expire immediately — allowing consecutive ``_run_once()`` calls to
    reach the execution-policy layer without being short-circuited by suppression.
    """
    hass = MagicMock()
    if service_side_effect is None:
        hass.services.async_call = AsyncMock(return_value=None)
    else:
        hass.services.async_call = AsyncMock(side_effect=service_side_effect)
    # A MagicMock registry reads as unreadable, so the stored-action check
    # (#831) would fail closed on every action; these tests cover the
    # engine's flow, and test_sentinel_stored_actions covers that check.
    monkeypatch.setattr(
        "custom_components.home_generative_agent.agent.indirect_pin.stored_action_calls",
        lambda *_args, **_kwargs: [],
    )

    # Freeze time so snapshot entities are always fresh and guardrails are deterministic.
    monkeypatch.setattr(
        "homeassistant.util.dt.utcnow",
        lambda: _AE_FROZEN_NOW,
    )

    async def _fake_build(_hass: Any, **_kwargs: Any) -> FullStateSnapshot:
        return _AE_SNAPSHOT

    monkeypatch.setattr(
        "custom_components.home_generative_agent.sentinel.engine.async_build_full_state_snapshot",
        _fake_build,
    )

    engine = SentinelEngine(
        hass=hass,
        options={
            "sentinel_cooldown_minutes": 0,
            "sentinel_entity_cooldown_minutes": 0,
            "sentinel_interval_seconds": 60,
            "explain_enabled": False,
            CONF_SENTINEL_AUTO_EXEC_CANARY_MODE: False,
            CONF_SENTINEL_AUTO_EXECUTION_ENABLED: True,
            CONF_SENTINEL_AUTO_EXECUTE_MAX_ACTIONS_PER_HOUR: max_actions_per_hour,
            CONF_SENTINEL_AUTO_EXECUTE_ALLOWED_SERVICES: ["lock.lock"],
            CONF_SENTINEL_STALENESS_THRESHOLD_SECONDS: 3600,
            CONF_SENTINEL_PENDING_PROMPT_TTL_MINUTES: 0,
            "sentinel_autonomy_level": autonomy_level,
        },
        suppression=DummySuppression(),
        notifier=cast("SentinelNotifier", DummyNotifier()),
        audit_store=cast("AuditStore", DummyAudit()),
        explainer=None,
    )
    engine._rules = [StubAutoExecRule()]  # type: ignore[assignment]
    monkeypatch.setattr(engine, "get_autonomy_level", lambda _entry_id: autonomy_level)
    engine._entry_id = "test_entry"
    return engine, hass


@pytest.mark.asyncio
async def test_live_auto_execute_calls_ha_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engine dispatches auto-execute finding and calls hass.services.async_call."""
    engine, hass = _make_ae_engine(monkeypatch)

    await engine._run_once()

    hass.services.async_call.assert_called_once_with(
        "lock",
        "lock",
        {"entity_id": ["lock.front_door"]},
        blocking=True,
    )


@pytest.mark.asyncio
async def test_a_stopped_engine_auto_executes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run left behind by the stop runs no action through dispatch (#988)."""
    engine, hass = _make_ae_engine(monkeypatch)
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)
    engine._latch.close()  # what stop() does once its wait is over

    # Every action refused: the run ends before the cooldown and audit, so
    # the reloaded engine sees the finding as new and acts on it.
    with pytest.raises(asyncio.CancelledError):
        await engine._run_once()

    hass.services.async_call.assert_not_called()
    assert audit.calls == []


@pytest.mark.asyncio
async def test_live_auto_execute_audit_outcome_populated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit record includes action_policy_path=auto_execute and action_outcome."""
    engine, _hass = _make_ae_engine(monkeypatch)

    await engine._run_once()

    audit = cast("DummyAudit", cast("Any", engine)._audit_store)
    ae_calls = [c for c in audit.calls if c["action_policy_path"] == "auto_execute"]
    assert ae_calls, "Expected at least one auto_execute audit record"
    assert cast("dict[str, str]", ae_calls[0]["action_outcome"])["status"] == "success"


@pytest.mark.asyncio
async def test_live_auto_execute_blocked_below_level_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Autonomy level < 2 prevents hass.services.async_call from being invoked."""
    engine, hass = _make_ae_engine(monkeypatch, autonomy_level=1)

    await engine._run_once()

    hass.services.async_call.assert_not_called()
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)
    assert audit.calls, "Expected audit records"
    assert all(c["action_policy_path"] != "auto_execute" for c in audit.calls)


@pytest.mark.asyncio
async def test_live_auto_execute_idempotency_prevents_double_fire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same finding in two consecutive runs triggers hass.services.async_call only once."""
    # Use a high rate limit so only idempotency can block the second run.
    engine, hass = _make_ae_engine(monkeypatch, max_actions_per_hour=100)

    await engine._run_once()
    await engine._run_once()

    assert hass.services.async_call.call_count == 1
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)
    paths = [c["action_policy_path"] for c in audit.calls]
    assert "auto_execute" in paths
    assert "prompt_user" in paths


@pytest.mark.asyncio
async def test_live_auto_execute_rate_limit_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rate limiter blocks auto-execution once max_actions_per_hour is exhausted."""
    engine, hass = _make_ae_engine(monkeypatch, max_actions_per_hour=1)

    await engine._run_once()
    await engine._run_once()

    assert hass.services.async_call.call_count == 1
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)
    paths = [c["action_policy_path"] for c in audit.calls]
    assert "auto_execute" in paths
    assert "prompt_user" in paths


@pytest.mark.asyncio
async def test_stopped_actions_are_left_to_the_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stop holds at the configured level: alerted, nothing run (#789)."""
    engine, hass = _make_ae_engine(monkeypatch)
    cast("Any", engine)._suppression.state.actions_stopped = {"at": "x", "base": 2}

    await engine._run_once()

    hass.services.async_call.assert_not_called()
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)
    assert audit.calls[0]["action_policy_path"] == "prompt_user"
    assert audit.calls[0]["action_block_reason"] == "actions_stopped"
    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    assert len(notifier.calls) == 1


@pytest.mark.asyncio
async def test_a_dry_run_line_shown_by_a_stopping_engine_still_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counted once shown: the engine that replaced it shares the counts (#1194)."""
    engine, _hass = _make_ae_engine(monkeypatch)
    result = MagicMock(execution_id="exec-1", idempotency_key="key-1")
    counts = cast("Any", engine)._execution_service._states.live

    cast("Any", engine)._count_dry_run(result, _AE_FROZEN_NOW, would_execute=None)
    cast("Any", engine)._count_dry_run(result, _AE_FROZEN_NOW, would_execute=False)
    assert counts.recent_action_times == []
    cast("Any", engine)._stopped = True
    cast("Any", engine)._count_dry_run(result, _AE_FROZEN_NOW, would_execute=True)
    assert len(counts.recent_action_times) == 1
    assert set(counts.idempotency_seen) == {"key-1"}


@pytest.mark.asyncio
async def test_a_dry_run_meets_the_hourly_limit_as_live_execution_would(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uncounted, every dry-run alert said "would have run" (#789)."""
    engine, hass = _make_ae_engine(monkeypatch, max_actions_per_hour=1)
    engine._options[CONF_SENTINEL_AUTO_EXEC_CANARY_MODE] = True
    cast("Any", engine)._execution_service._options[
        CONF_SENTINEL_AUTO_EXEC_CANARY_MODE
    ] = True

    await engine._run_once()
    await engine._run_once()

    hass.services.async_call.assert_not_called()
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)
    assert [c["canary_would_execute"] for c in audit.calls] == [True, False]
    assert audit.calls[1]["action_block_reason"] == "rate_limit_exceeded"


@pytest.mark.asyncio
async def test_a_live_action_is_held_by_its_event_key_not_its_record_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The repeat guard holds the same event; each decision has its own id."""
    engine, hass = _make_ae_engine(monkeypatch)

    await engine._run_once()
    await engine._run_once()

    hass.services.async_call.assert_called_once()
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)
    assert audit.calls[1]["action_block_reason"] == "idempotency_duplicate"
    assert audit.calls[0]["execution_id"] != audit.calls[1]["execution_id"]


@pytest.mark.asyncio
async def test_live_auto_execute_failure_does_not_consume_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed service call must not burn idempotency or the rate-limit slot."""
    first_call = True

    async def _service_side_effect(*_args: Any, **_kwargs: Any) -> None:
        nonlocal first_call
        if first_call:
            first_call = False
            msg = "temporary HA failure"
            raise RuntimeError(msg)

    engine, hass = _make_ae_engine(
        monkeypatch,
        service_side_effect=_service_side_effect,
    )

    await engine._run_once()
    await engine._run_once()

    assert hass.services.async_call.call_count == 2
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)
    first_outcome = cast("dict[str, Any]", audit.calls[0]["action_outcome"])
    second_outcome = cast("dict[str, Any]", audit.calls[1]["action_outcome"])
    assert first_outcome == {
        "status": "error",
        "actions": [
            {
                "service": "lock.lock",
                "entity_ids": ["lock.front_door"],
                "status": "error",
                "error": "temporary HA failure",
            }
        ],
        "execution_id": first_outcome["execution_id"],
        "finished_at": first_outcome["finished_at"],
    }
    assert second_outcome == {
        "status": "success",
        "actions": [
            {
                "service": "lock.lock",
                "entity_ids": ["lock.front_door"],
                "status": "ok",
                "error": None,
            }
        ],
        "execution_id": second_outcome["execution_id"],
        "finished_at": second_outcome["finished_at"],
    }


# ---------------------------------------------------------------------------
# Helpers shared by Gap 1/2/3 tests
# ---------------------------------------------------------------------------


def _make_snapshot() -> FullStateSnapshot:
    return validate_snapshot(
        {
            "schema_version": 1,
            "generated_at": "2025-01-01T00:00:00+00:00",
            "entities": [
                {
                    "entity_id": "binary_sensor.front_door",
                    "domain": "binary_sensor",
                    "state": "on",
                    "friendly_name": "Front Door",
                    "area": "Front",
                    "attributes": {"device_class": "door"},
                    "last_changed": "2025-01-01T00:00:00+00:00",
                    "last_updated": "2025-01-01T00:00:00+00:00",
                }
            ],
            "camera_activity": [],
            "derived": {
                "now": "2025-01-01T00:00:00+00:00",
                "timezone": "UTC",
                "is_night": False,
                "anyone_home": False,
                "people_home": [],
                "people_away": [],
                "last_motion_by_area": {},
            },
        }
    )


def _make_engine(
    monkeypatch: pytest.MonkeyPatch,
    snapshot: FullStateSnapshot,
    *,
    cooldown_minutes: int = 30,
) -> tuple[SentinelEngine, DummyNotifier, DummyAudit]:
    """Return a wired SentinelEngine with DummyNotifier and DummyAudit."""

    async def _fake_build(_hass: HomeAssistant, **_kwargs: Any) -> FullStateSnapshot:
        return snapshot

    monkeypatch.setattr(
        "custom_components.home_generative_agent.sentinel.engine.async_build_full_state_snapshot",
        _fake_build,
    )
    notifier = DummyNotifier()
    audit = DummyAudit()
    engine = SentinelEngine(
        hass=cast("HomeAssistant", object()),
        options={
            "sentinel_cooldown_minutes": cooldown_minutes,
            "sentinel_entity_cooldown_minutes": cooldown_minutes,
            "sentinel_interval_seconds": 60,
            "explain_enabled": False,
        },
        suppression=DummySuppression(),
        notifier=cast("SentinelNotifier", notifier),
        audit_store=cast("AuditStore", audit),
        explainer=None,
    )
    return engine, notifier, audit


# ---------------------------------------------------------------------------
# Gap 1: suppressed findings produce an audit record
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_suppressed_finding_creates_audit_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finding suppressed by cooldown must still produce an audit record."""
    snapshot = _make_snapshot()
    engine, notifier, audit = _make_engine(monkeypatch, snapshot, cooldown_minutes=30)

    # First run: finding fires and registers a cooldown.
    await engine._run_once("poll")
    assert len(notifier.calls) == 1

    # Second run: same finding is in cooldown — suppressed.
    await engine._run_once("poll")

    # Notifier must not have fired a second time.
    assert len(notifier.calls) == 1

    # Audit must have a second record for the suppressed finding.
    assert len(audit.calls) == 2
    suppressed_record = audit.calls[1]
    assert suppressed_record["suppression_reason_code"] is not None
    assert suppressed_record["suppression_reason_code"] != "not_suppressed"
    assert suppressed_record["action_policy_path"] is None


@pytest.mark.asyncio
async def test_suppression_gate_fires_before_triage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A suppressed finding must produce exactly one audit record (no triage call)."""
    snapshot = _make_snapshot()
    engine, _notifier, audit = _make_engine(monkeypatch, snapshot, cooldown_minutes=30)

    # Prime the cooldown with first run.
    await engine._run_once("poll")
    first_count = len(audit.calls)

    # Second run: suppressed — must produce exactly one more audit record.
    await engine._run_once("poll")
    assert len(audit.calls) == first_count + 1

    # The suppressed record must have no triage decision (triage never ran).
    suppressed = audit.calls[-1]
    assert suppressed.get("suppression_reason_code") not in (None, "not_suppressed")


# ---------------------------------------------------------------------------
# Gap 2: a finding whose action is refused is still sent (#789)
# ---------------------------------------------------------------------------


def _missing_sensor_finding() -> AnomalyFinding:
    """Return a finding with an allowlisted action whose trigger sensor is gone."""
    return AnomalyFinding(
        anomaly_id="stub-missing-sensor",
        type="stub_auto_exec",
        severity="medium",
        confidence=0.9,
        triggering_entities=["sensor.gone"],
        evidence={},
        suggested_actions=["lock.lock"],
        is_sensitive=False,
        actions=service_actions(["lock.lock"], ["lock.front_door"]),
    )


@pytest.mark.asyncio
async def test_a_missing_sensor_stops_the_action_and_the_alert_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real gate: no service call, one notification, the audit says why."""
    engine, hass = _make_ae_engine(monkeypatch)
    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)

    delivered = await engine._dispatch_item(
        _missing_sensor_finding(),
        _AE_SNAPSHOT,
        _AE_FROZEN_NOW,
        timedelta(0),
        timedelta(0),
        explain_enabled=False,
    )

    assert delivered is True
    hass.services.async_call.assert_not_called()
    assert len(notifier.calls) == 1
    assert audit.calls[0]["action_policy_path"] == ACTION_POLICY_PROMPT_USER
    assert audit.calls[0]["data_quality"] == {"quality": "unavailable"}


@pytest.mark.asyncio
async def test_a_missing_sensor_does_not_drop_a_compound_alert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same through the compound path, which dropped every constituent."""
    engine, hass = _make_ae_engine(monkeypatch)
    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)

    delivered = await engine._dispatch_compound(
        CompoundFinding.from_findings([_missing_sensor_finding()]),
        _AE_SNAPSHOT,
        _AE_FROZEN_NOW,
        timedelta(0),
        timedelta(0),
        False,  # noqa: FBT003
    )

    assert delivered is True
    hass.services.async_call.assert_not_called()
    assert len(notifier.calls) == 1
    assert audit.calls[0]["action_policy_path"] == ACTION_POLICY_PROMPT_USER


@pytest.mark.asyncio
async def test_a_level_lowered_before_the_first_call_does_not_end_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a stop cancels the run; here the finding is sent, nothing ran."""
    engine, hass = _make_ae_engine(monkeypatch)
    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    audit = cast("DummyAudit", cast("Any", engine)._audit_store)
    lowered = {"now": False}
    monkeypatch.setattr(
        engine, "get_autonomy_level", lambda _entry_id: 1 if lowered["now"] else 2
    )
    approve = engine._execution_service.evaluate_canary

    def _approve_then_lower(*args: Any) -> ActionPolicyResult:
        result = approve(*args)
        lowered["now"] = True  # an override runs out right after the decision
        return result

    monkeypatch.setattr(
        engine._execution_service, "evaluate_canary", _approve_then_lower
    )

    await engine._run_once()

    hass.services.async_call.assert_not_called()
    assert len(notifier.calls) == 1
    outcome = cast("dict[str, Any]", audit.calls[0]["action_outcome"])
    assert outcome["status"] == "stopped"
    assert engine._execution_service._recent_action_times == []


@pytest.mark.asyncio
async def test_triage_suppressed_finding_audit_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A triage-suppressed finding must audit as triage_suppressed, not notify."""
    snapshot = _make_snapshot()
    engine, notifier, audit = _make_engine(monkeypatch, snapshot, cooldown_minutes=0)

    triage_service = MagicMock()
    triage_service.triage = AsyncMock(
        return_value=TriageDecision(
            decision=TRIAGE_SUPPRESS,
            reason_code="routine_state",
            triage_confidence=0.9,
            summary="routine",
        )
    )
    cast("Any", engine)._triage_service = triage_service

    await engine._run_once("poll")

    assert len(notifier.calls) == 0
    assert len(audit.calls) == 1
    assert (
        audit.calls[0]["suppression_reason_code"]
        == SUPPRESSION_REASON_TRIAGE_SUPPRESSED
    )
    assert audit.calls[0]["triage_decision"] == TRIAGE_SUPPRESS
    assert audit.calls[0]["triage_reason_code"] == "routine_state"


_TRIAGE_WINDOW = timedelta(minutes=30)


def _triage_answering(decision: str = TRIAGE_SUPPRESS) -> MagicMock:
    service = MagicMock()
    service.triage = AsyncMock(
        return_value=TriageDecision(
            decision=decision,
            reason_code="routine_state",
            triage_confidence=0.9,
            summary="routine",
        )
    )
    return service


def _triaged_engine(
    monkeypatch: pytest.MonkeyPatch, decision: str = TRIAGE_SUPPRESS
) -> tuple[Any, Any, MagicMock]:
    engine, _notifier, audit = _make_engine(
        monkeypatch, _make_snapshot(), cooldown_minutes=0
    )
    service = _triage_answering(decision)
    cast("Any", engine)._triage_service = service
    return engine, audit, service


async def _dispatch_triaged(
    engine: Any,
    finding: AnomalyFinding,
    now: datetime,
    *,
    snapshot: FullStateSnapshot | None = None,
    window: timedelta = _TRIAGE_WINDOW,
) -> bool:
    return await engine._dispatch_item(
        finding,
        snapshot or _make_snapshot(),
        now,
        window,
        timedelta(0),
        explain_enabled=False,
    )


def _acting_result(path: str) -> ActionPolicyResult:
    return ActionPolicyResult(
        action_policy_path=path,
        data_quality="fresh",
        data_quality_details={},
        execution_id="exec-1",
        block_reason=None if path == ACTION_POLICY_AUTO_EXECUTE else "critical_action",
    )


@pytest.mark.parametrize("dry_run", [False, True])
async def test_a_finding_whose_action_runs_is_never_triaged(
    monkeypatch: pytest.MonkeyPatch,
    dry_run: bool,  # noqa: FBT001
) -> None:
    """No model may cancel a rule's action, so none is asked (#789)."""
    engine, _audit, service = _triaged_engine(monkeypatch)
    cast("Any", engine)._options[CONF_SENTINEL_AUTO_EXEC_CANARY_MODE] = dry_run
    finding = replace(
        _standing_finding("drier", "appliance_power_duration"),
        actions=(FindingAction("switch.turn_off", ("switch.drier",)),),
    )
    ran = AsyncMock(return_value={"status": "success", "actions": []})

    with (
        patch.object(
            engine._execution_service,
            "evaluate_canary",
            return_value=_acting_result(ACTION_POLICY_AUTO_EXECUTE),
        ),
        patch.object(engine, "_auto_execute", ran),
    ):
        delivered = await _dispatch_triaged(engine, finding, datetime.now(UTC))

    assert delivered is True
    # A dry run is judged as the live run would be, and runs nothing.
    assert ran.await_count == (0 if dry_run else 1)
    service.triage.assert_not_awaited()


@pytest.mark.parametrize(("dry_run", "would_execute"), [(True, True), (False, None)])
async def test_the_dispatch_tells_the_dry_run_what_went_out(
    monkeypatch: pytest.MonkeyPatch,
    dry_run: bool,  # noqa: FBT001
    would_execute: bool | None,  # noqa: FBT001
) -> None:
    """After the push, with its result: the plug rule reports once per trip."""
    engine, _audit, _service = _triaged_engine(monkeypatch)
    cast("Any", engine)._options[CONF_SENTINEL_AUTO_EXEC_CANARY_MODE] = dry_run
    finding = replace(
        _standing_finding("drier", "appliance_power_duration"),
        actions=(FindingAction("switch.turn_off", ("switch.drier",)),),
    )
    noted = MagicMock()

    with (
        patch.object(
            engine._execution_service,
            "evaluate_canary",
            return_value=_acting_result(ACTION_POLICY_AUTO_EXECUTE),
        ),
        patch.object(
            engine,
            "_auto_execute",
            AsyncMock(return_value={"status": "success", "actions": []}),
        ),
        patch.object(engine, "_note_dry_run_sent", noted),
    ):
        await _dispatch_triaged(engine, finding, datetime.now(UTC))

    noted.assert_called_once_with(finding, would_execute=would_execute, sent=None)


def _dry_run_engine(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any]:
    """Return an engine in a dry run, its notifier, and its audit (#1194)."""
    engine, audit, _service = _triaged_engine(monkeypatch)
    cast("Any", engine)._options[CONF_SENTINEL_AUTO_EXEC_CANARY_MODE] = True
    cast("Any", engine)._execution_service._options[
        CONF_SENTINEL_AUTO_EXEC_CANARY_MODE
    ] = True
    return engine, engine._notifier, audit


def _dry_run_finding() -> AnomalyFinding:
    return replace(
        _standing_finding("drier", "appliance_power_duration"),
        actions=(FindingAction("switch.turn_off", ("switch.drier",)),),
    )


def _would_run() -> ActionPolicyResult:
    return replace(_acting_result(ACTION_POLICY_AUTO_EXECUTE), idempotency_key="key-1")


def _dry_run_counts(engine: Any) -> Any:
    return engine._execution_service._states.dry_run


async def test_a_dry_run_is_not_judged_again_after_the_explanation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The line says what live execution would have done when it decided.

    Live execution switches the plug off before the explanation and announces
    it whatever happens meanwhile; the dry run mirrors that, with no second
    look once the explanation is done (#1194).
    """
    engine, notifier, _audit = _dry_run_engine(monkeypatch)
    state = {"ended": False, "stopped": False}

    async def _ended_and_stopped_meanwhile(_outcome: object) -> None:
        state["ended"] = state["stopped"] = True

    with (
        patch.object(
            engine._execution_service, "evaluate_canary", return_value=_would_run()
        ),
        patch.object(engine, "_ended", lambda _finding: state["ended"]),
        patch.object(engine, "actions_stopped", lambda: state["stopped"]),
        patch.object(engine, "_confirm", _ended_and_stopped_meanwhile),
    ):
        delivered = await _dispatch_triaged(
            engine, _dry_run_finding(), datetime.now(UTC)
        )

    assert delivered is True
    assert notifier.calls[0]["canary_line"]
    assert len(_dry_run_counts(engine).recent_action_times) == 1


async def test_a_dry_run_silenced_by_level_zero_counts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Level 0 set while the alert was prepared: no line, no count (#1194)."""
    engine, notifier, _audit = _dry_run_engine(monkeypatch)
    passive = {"on": False}

    async def _level_zero_meanwhile(_outcome: object) -> None:
        passive["on"] = True

    with (
        patch.object(
            engine._execution_service, "evaluate_canary", return_value=_would_run()
        ),
        patch.object(engine, "_confirm", _level_zero_meanwhile),
        patch.object(engine, "_is_passive", lambda: passive["on"]),
    ):
        await _dispatch_triaged(engine, _dry_run_finding(), datetime.now(UTC))

    assert notifier.calls == []
    assert _dry_run_counts(engine).recent_action_times == []
    assert _dry_run_counts(engine).idempotency_seen == {}


async def test_a_dry_run_push_dropped_as_a_repeat_counts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nobody saw the line: no slot of the hourly limit is spent (#1194)."""
    engine, notifier, _audit = _dry_run_engine(monkeypatch)
    notifier.async_notify = AsyncMock(return_value=False)

    with patch.object(
        engine._execution_service, "evaluate_canary", return_value=_would_run()
    ):
        await _dispatch_triaged(engine, _dry_run_finding(), datetime.now(UTC))

    assert _dry_run_counts(engine).recent_action_times == []
    assert _dry_run_counts(engine).idempotency_seen == {}


async def test_a_shown_dry_run_line_keeps_its_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The line went out: the dry run counts as live execution would."""
    engine, notifier, _audit = _dry_run_engine(monkeypatch)

    with patch.object(
        engine._execution_service, "evaluate_canary", return_value=_would_run()
    ):
        await _dispatch_triaged(engine, _dry_run_finding(), datetime.now(UTC))

    assert notifier.calls[0]["canary_line"]
    assert len(_dry_run_counts(engine).recent_action_times) == 1
    assert set(_dry_run_counts(engine).idempotency_seen) == {"key-1"}


@pytest.mark.parametrize(
    ("outcome", "record_kept", "alerted"),
    [(True, False, 1), (False, False, 0), ("raise", True, 1), ("raise", False, 0)],
)
async def test_a_plug_is_noted_as_alerted_only_when_its_alert_was_shown(
    monkeypatch: pytest.MonkeyPatch,
    outcome: object,
    record_kept: bool,  # noqa: FBT001
    alerted: int,
) -> None:
    """A dropped alert leaves the plug owed; a kept record counts as shown."""
    engine, notifier, _audit = _dry_run_engine(monkeypatch)

    async def _notify(*_args: Any, **_kwargs: Any) -> object:
        notifier.last_record_kept = record_kept
        if outcome == "raise":
            msg = "notify.removed_phone not found"
            raise RuntimeError(msg)
        return outcome

    notifier.async_notify = _notify
    note_alerted = MagicMock()
    finding = replace(_dry_run_finding(), type=PlugOnWhileAwayRule.rule_id)

    send = engine._send_notice(
        finding,
        _make_snapshot(),
        "Dryer on, nobody home.",
        _would_run(),
        datetime.now(UTC),
        canary_would_execute=True,
        action_outcome=None,
    )
    with (
        patch.object(engine, "_note_dry_run_sent", MagicMock()),
        patch.object(engine._plug_rule, "note_alerted", note_alerted),
    ):
        if outcome == "raise":
            with pytest.raises(RuntimeError):
                await send
        else:
            await send

    assert note_alerted.call_count == alerted
    assert len(_dry_run_counts(engine).recent_action_times) == alerted


@pytest.mark.parametrize(
    ("outcome", "record_kept", "counted"),
    [(True, False, 1), (False, False, 0), ("raise", True, 1), ("raise", False, 0)],
)
async def test_a_grouped_dry_run_counts_only_what_was_shown(
    monkeypatch: pytest.MonkeyPatch,
    outcome: object,
    record_kept: bool,  # noqa: FBT001
    counted: int,
) -> None:
    """The grouped path counts as a single finding does (#1194)."""
    engine, notifier, _audit = _dry_run_engine(monkeypatch)

    async def _notify(*_args: Any, **_kwargs: Any) -> object:
        notifier.last_record_kept = record_kept
        if outcome == "raise":
            msg = "notify.removed_phone not found"
            raise RuntimeError(msg)
        return outcome

    notifier.async_notify = _notify

    with patch.object(
        engine._execution_service, "evaluate_canary", return_value=_would_run()
    ):
        dispatch = engine._dispatch_compound(
            CompoundFinding.from_findings([_dry_run_finding()]),
            _make_snapshot(),
            datetime.now(UTC),
            timedelta(0),
            timedelta(0),
            False,  # noqa: FBT003
        )
        if outcome == "raise":
            with pytest.raises(RuntimeError):
                await dispatch
        else:
            await dispatch

    counts = _dry_run_counts(engine)
    assert len(counts.recent_action_times) == counted
    assert set(counts.idempotency_seen) == ({"key-1"} if counted else set())


@pytest.mark.parametrize("record_kept", [True, False])
async def test_a_notify_service_that_raises_settles_the_dry_run_by_the_record(
    monkeypatch: pytest.MonkeyPatch,
    record_kept: bool,  # noqa: FBT001
) -> None:
    """The full-text record is what was shown, when there is one (#1194)."""
    engine, notifier, _audit = _dry_run_engine(monkeypatch)

    async def _raise(*_args: Any, **_kwargs: Any) -> bool:
        notifier.last_record_kept = record_kept
        msg = "notify.removed_phone not found"
        raise RuntimeError(msg)

    notifier.async_notify = _raise
    noted = MagicMock()

    with (
        patch.object(
            engine._execution_service, "evaluate_canary", return_value=_would_run()
        ),
        patch.object(engine, "_note_dry_run_sent", noted),
        pytest.raises(RuntimeError),
    ):
        await _dispatch_triaged(engine, _dry_run_finding(), datetime.now(UTC))

    counts = _dry_run_counts(engine)
    if record_kept:
        noted.assert_called_once()
        assert noted.call_args.kwargs == {"would_execute": True, "sent": True}
        assert len(counts.recent_action_times) == 1
        assert set(counts.idempotency_seen) == {"key-1"}
    else:
        noted.assert_not_called()
        assert counts.recent_action_times == []
        assert counts.idempotency_seen == {}


async def test_a_finding_whose_action_is_refused_is_triaged_like_any_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing to protect, the alert keeps triage's noise filter."""
    _engine_audit_service = _triaged_engine(monkeypatch)
    engine, _audit, service = _engine_audit_service
    finding = replace(
        _standing_finding("drier", "appliance_power_duration"),
        actions=(FindingAction("switch.turn_off", ("switch.drier",)),),
    )
    ran = AsyncMock()

    with (
        patch.object(
            engine._execution_service,
            "evaluate_canary",
            return_value=_acting_result(ACTION_POLICY_PROMPT_USER),
        ),
        patch.object(engine, "_auto_execute", ran),
    ):
        delivered = await _dispatch_triaged(engine, finding, datetime.now(UTC))

    engine, audit, service = _engine_audit_service
    # Triage suppresses in this fixture: the alert is stopped, nothing ran.
    assert delivered is False
    service.triage.assert_awaited_once()
    ran.assert_not_awaited()
    # Why the action was held back is on the record triage wrote (#789).
    assert audit.calls[-1]["action_policy_path"] == ACTION_POLICY_PROMPT_USER
    assert audit.calls[-1]["action_block_reason"] == "critical_action"


async def test_an_unchanged_suppressed_finding_is_triaged_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A standing condition costs one model call and one audit per cooldown."""
    engine, audit, service = _triaged_engine(monkeypatch)
    finding = _standing_finding("battery", "phone_battery_low_at_night")
    now = datetime.now(UTC)

    first = await _dispatch_triaged(engine, finding, now)
    second = await _dispatch_triaged(engine, finding, now + timedelta(minutes=5))

    assert (first, second) == (False, False)
    assert service.triage.await_count == 1
    assert len(audit.calls) == 1
    # Callers read this to tell triage's stop from one that settles the alert.
    assert engine._last_dispatch_reason == SUPPRESSION_REASON_TRIAGE_SUPPRESSED


async def test_a_suppressed_finding_is_triaged_again_once_its_cooldown_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The answer holds only as long as the cooldown would have."""
    engine, audit, service = _triaged_engine(monkeypatch)
    finding = _standing_finding("battery", "phone_battery_low_at_night")
    now = datetime.now(UTC)

    await _dispatch_triaged(engine, finding, now)
    await _dispatch_triaged(engine, finding, now + _TRIAGE_WINDOW)

    assert service.triage.await_count == 2
    assert len(audit.calls) == 2


async def test_the_longer_cooldown_sets_how_long_the_answer_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The entity cooldown counts when it is the longer of the two."""
    engine, _audit, service = _triaged_engine(monkeypatch)
    finding = _standing_finding("battery", "phone_battery_low_at_night")
    now = datetime.now(UTC)

    for minutes in (0, 45):
        await engine._dispatch_item(
            finding,
            _make_snapshot(),
            now + timedelta(minutes=minutes),
            timedelta(minutes=30),
            timedelta(minutes=60),
            explain_enabled=False,
        )

    assert service.triage.await_count == 1


async def test_a_high_severity_finding_is_triaged_every_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One wrong answer on a serious alert is corrected by the next run."""
    engine, audit, service = _triaged_engine(monkeypatch)
    finding = _standing_finding("lock", "unlocked_lock_at_night", severity="high")
    now = datetime.now(UTC)

    await _dispatch_triaged(engine, finding, now)
    await _dispatch_triaged(engine, finding, now + timedelta(minutes=5))

    assert service.triage.await_count == 2
    assert len(audit.calls) == 2


async def test_a_changed_finding_is_triaged_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changed details give the finding another id, and another question."""
    engine, _audit, service = _triaged_engine(monkeypatch)
    now = datetime.now(UTC)

    await _dispatch_triaged(
        engine, _standing_finding("battery-15", "phone_battery_low_at_night"), now
    )
    await _dispatch_triaged(
        engine,
        _standing_finding("battery-5", "phone_battery_low_at_night"),
        now + timedelta(minutes=5),
    )

    assert service.triage.await_count == 2


@pytest.mark.parametrize("changed", ["is_night", "anyone_home"])
async def test_a_change_the_model_can_see_is_triaged_at_once(
    monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    """Night and occupancy are in the prompt but not always in the finding."""
    engine, _audit, service = _triaged_engine(monkeypatch)
    finding = _standing_finding("door", "open_entry_while_away")
    now = datetime.now(UTC)
    later = _make_snapshot()
    cast("Any", later)["derived"][changed] = True

    await _dispatch_triaged(engine, finding, now)
    await _dispatch_triaged(engine, finding, now + timedelta(minutes=5), snapshot=later)

    assert service.triage.await_count == 2


async def test_a_suppression_does_not_hold_back_another_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model cannot silence a device it never saw, unlike a type cooldown."""
    engine, _audit, service = _triaged_engine(monkeypatch)
    now = datetime.now(UTC)

    await _dispatch_triaged(
        engine,
        _standing_finding(
            "a", "open_entry_while_away", entities=["binary_sensor.door_a"]
        ),
        now,
    )
    await _dispatch_triaged(
        engine,
        _standing_finding(
            "b", "open_entry_while_away", entities=["binary_sensor.door_b"]
        ),
        now,
    )

    assert service.triage.await_count == 2


async def test_a_notify_answer_is_not_remembered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a suppression is held; a delivered finding uses its cooldown."""
    engine, _audit, _service = _triaged_engine(monkeypatch, TRIAGE_NOTIFY)
    finding = _standing_finding("door", "open_entry_while_away")

    assert await _dispatch_triaged(engine, finding, datetime.now(UTC)) is True
    assert engine._triage_suppressed == {}


async def test_no_cooldown_leaves_nothing_remembered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With both cooldowns at zero every run still asks, as configured."""
    engine, _audit, service = _triaged_engine(monkeypatch)
    finding = _standing_finding("door", "open_entry_while_away")
    now = datetime.now(UTC)

    for _ in range(2):
        await _dispatch_triaged(engine, finding, now, window=timedelta(0))

    assert service.triage.await_count == 2
    assert engine._triage_suppressed == {}


async def test_expired_suppressions_are_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The memory does not grow with every finding ever suppressed."""
    engine, _audit, _service = _triaged_engine(monkeypatch)
    now = datetime.now(UTC)

    await _dispatch_triaged(
        engine, _standing_finding("old", "open_entry_while_away"), now
    )
    await _dispatch_triaged(
        engine,
        _standing_finding("new", "open_entry_while_away"),
        now + _TRIAGE_WINDOW,
    )

    assert [key[0] for key in engine._triage_suppressed] == ["new"]


_HEATING = {"hvac_context": {"explained_by": "heating"}}


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param({"severity": "low"}, {"severity": "high"}, id="raised_to_high"),
        pytest.param({"confidence": 0.9}, {"confidence": 0.5}, id="confidence"),
        pytest.param(
            {"evidence": {**_HEATING, "power_w": 1000}},
            {"evidence": {**_HEATING, "power_w": 10000}},
            id="power_draw_grew",
        ),
        pytest.param(
            {"evidence": _HEATING},
            {"evidence": {"hvac_context": {"explained_by": "none"}}},
            id="heating_stopped_explaining_it",
        ),
        pytest.param(
            {"evidence": {"recognized_people": ["Indeterminate"]}},
            {"evidence": {"recognized_people": ["Unknown Person"]}},
            id="became_a_stranger",
        ),
    ],
)
async def test_anything_the_model_is_shown_changing_is_triaged_at_once(
    monkeypatch: pytest.MonkeyPatch, before: dict[str, Any], after: dict[str, Any]
) -> None:
    """The id can stay the same while what the model weighed does not."""
    engine, _audit, service = _triaged_engine(monkeypatch)
    finding = _standing_finding("same-id", "appliance_power_duration")
    now = datetime.now(UTC)

    await _dispatch_triaged(engine, dataclasses.replace(finding, **before), now)
    await _dispatch_triaged(
        engine, dataclasses.replace(finding, **after), now + timedelta(minutes=5)
    )

    assert service.triage.await_count == 2


@pytest.mark.parametrize(
    "rule",
    [
        "radio_new_device_joined",
        "network_unknown_device_joined",
        "network_public_ip_changed",
        "network_upnp_port_mapping_added",
    ],
)
async def test_a_change_alert_is_never_remembered(
    monkeypatch: pytest.MonkeyPatch, rule: str
) -> None:
    """A new change can repeat an old one's id: it is a new event to judge."""
    engine, audit, service = _triaged_engine(monkeypatch)
    finding = _standing_finding("two-to-three", rule, severity="low")
    now = datetime.now(UTC)

    await _dispatch_triaged(engine, finding, now)
    await _dispatch_triaged(engine, finding, now + timedelta(minutes=5))

    assert service.triage.await_count == 2
    assert len(audit.calls) == 2
    assert engine._triage_suppressed == {}


async def test_a_finding_with_no_device_ignores_the_entity_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The entity cooldown never applies to it, so it must not set the wait."""
    engine, _audit, service = _triaged_engine(monkeypatch)
    finding = _standing_finding("posture", "network_router_posture", entities=[])
    now = datetime.now(UTC)

    for minutes in (0, 5):
        await engine._dispatch_item(
            finding,
            _make_snapshot(),
            now + timedelta(minutes=minutes),
            timedelta(0),
            timedelta(minutes=15),
            explain_enabled=False,
        )

    assert service.triage.await_count == 2


@pytest.mark.asyncio
async def test_a_compound_whose_action_is_refused_still_notifies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing data stops a compound's action, never its alert."""
    snapshot = _make_snapshot()
    engine, notifier, audit = _make_engine(monkeypatch, snapshot, cooldown_minutes=0)

    finding = AnomalyFinding(
        anomaly_id="test-compound-1",
        type="unlocked_lock_at_night",
        severity="high",
        confidence=0.9,
        triggering_entities=["lock.front_door"],
        evidence={"state": "unlocked"},
        suggested_actions=["lock.lock"],
        is_sensitive=False,
        actions=(FindingAction("lock.lock", ("lock.front_door",)),),
    )
    compound = CompoundFinding.from_findings([finding])

    refused = ActionPolicyResult(
        action_policy_path=ACTION_POLICY_PROMPT_USER,
        data_quality="unavailable",
        data_quality_details={},
        execution_id=None,
        block_reason="data_quality_unavailable",
    )

    with patch.object(
        cast("Any", engine)._execution_service,
        "evaluate_canary",
        return_value=refused,
    ):
        await engine._dispatch_compound(
            compound,
            snapshot,
            datetime.now(UTC),
            timedelta(minutes=0),
            timedelta(minutes=0),
            False,  # noqa: FBT003
        )

    assert len(notifier.calls) == 1
    assert len(audit.calls) == 1
    assert audit.calls[0]["action_policy_path"] == ACTION_POLICY_PROMPT_USER
    # Why the gate held the action back is on record with it (#789).
    assert audit.calls[0]["action_block_reason"] == "data_quality_unavailable"
    assert audit.calls[0]["constituent_reasons"] == {
        "test-compound-1": "not_suppressed"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("notifier_factory", "expected"),
    [
        (_DroppingNotifier, "notifier_duplicate"),
        (DummyNotifier, "not_suppressed"),
    ],
)
async def test_compound_audit_reason_follows_the_notifier(
    monkeypatch: pytest.MonkeyPatch, notifier_factory: Any, expected: str
) -> None:
    """The compound path labels a dropped repeat the same way as a plain one."""
    snapshot = _make_snapshot()
    engine, _notifier, audit = _make_engine(monkeypatch, snapshot, cooldown_minutes=0)
    notifier = notifier_factory()
    cast("Any", engine)._notifier = notifier

    finding = AnomalyFinding(
        anomaly_id="test-compound-dup",
        type="open_entry_when_home_window",
        severity="medium",
        confidence=0.9,
        triggering_entities=["binary_sensor.kitchen_window"],
        evidence={"state": "on"},
        suggested_actions=[],
        is_sensitive=False,
    )
    compound = CompoundFinding.from_findings([finding])

    await engine._dispatch_compound(
        compound,
        snapshot,
        datetime.now(UTC),
        timedelta(minutes=0),
        timedelta(minutes=0),
        False,  # noqa: FBT003
    )

    assert len(notifier.calls) == 1
    assert len(audit.calls) == 1
    assert audit.calls[0]["suppression_reason_code"] == expected


def _standing_finding(
    anomaly_id: str,
    finding_type: str,
    *,
    severity: Literal["low", "medium", "high"] = "medium",
    confidence: float = 0.9,
    entities: list[str] | None = None,
) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id=anomaly_id,
        type=finding_type,
        severity=severity,
        confidence=confidence,
        triggering_entities=(
            ["lock.garage_door_lock"] if entities is None else entities
        ),
        evidence={"state": "unlocked"},
        suggested_actions=[],
        is_sensitive=False,
    )


async def _dispatch_group(
    engine: SentinelEngine, *findings: AnomalyFinding, at: datetime
) -> bool:
    return await engine._dispatch_compound(
        CompoundFinding.from_findings(list(findings)),
        _make_snapshot(),
        at,
        timedelta(minutes=30),
        timedelta(minutes=15),
        False,  # noqa: FBT003
    )


@pytest.mark.asyncio
async def test_compound_shows_the_constituent_that_came_due(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A compound push shows a constituent that passed, never a pending partner.

    Issue #723: the confident lock finding was still pending when the duration
    finding joined it, yet every push showed the lock again.  The pending
    lock's own prompt clock is left alone: it reminds when it runs out.
    """
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    lock = _standing_finding("lock-id", "unlocked_lock_when_home", confidence=0.9)
    duration = _standing_finding(
        "duration-id", "garage_door_unlocked_duration", confidence=0.5
    )

    assert await _dispatch_group(engine, lock, at=t0)
    assert await _dispatch_group(engine, lock, duration, at=t0 + timedelta(hours=2))

    assert notifier.calls[1]["finding"] is duration
    assert suppression.state.pending_prompts["lock-id"] == t0.isoformat()


@pytest.mark.asyncio
async def test_compound_does_not_mark_a_held_safety_finding_as_prompted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A constituent held back this cycle is not registered by its partner's push.

    The open door is inside presence grace when the lock alerts; the push
    shows the lock, so the door must still alert once grace ends.
    """
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 22, 0, tzinfo=UTC)
    suppression.state.presence_grace_until["person.someone"] = (
        t0 + timedelta(minutes=10)
    ).isoformat()
    lock = _standing_finding("lock-id", "unlocked_lock_at_night", confidence=0.9)
    door = _standing_finding("door-id", "open_entry_while_away", confidence=0.6)

    assert await _dispatch_group(engine, lock, door, at=t0)
    assert notifier.calls[0]["finding"] is lock
    assert "door-id" not in suppression.state.pending_prompts
    assert "open_entry_while_away" not in suppression.state.last_by_type

    assert await _dispatch_group(engine, lock, door, at=t0 + timedelta(minutes=15))
    assert notifier.calls[1]["finding"] is door


@pytest.mark.asyncio
async def test_compound_prompts_only_the_constituent_it_showed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A passing constituent the push neither showed nor named is not prompted.

    With stable ids, a held loser matched its pending prompt and lost the
    pick again whenever both prompts expired, so it was never pushed while its
    partner stood.  It now only cools down and comes due on its own.  A
    finding with no devices cannot go on the also line (issue #727).
    """
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    door = _standing_finding("door-id", "open_entry_while_away", confidence=0.9)
    lock = _standing_finding(
        "lock-id", "garage_door_unlocked_duration", confidence=0.5, entities=[]
    )

    assert await _dispatch_group(engine, door, lock, at=t0)
    assert notifier.calls[0]["finding"] is door
    assert "lock-id" not in suppression.state.pending_prompts
    assert suppression.state.last_by_type["garage_door_unlocked_duration"] == (
        t0.isoformat()
    )

    # Inside the cooldown nothing is due; after it the lock is pushed itself.
    assert not await _dispatch_group(engine, door, lock, at=t0 + timedelta(minutes=20))
    assert await _dispatch_group(engine, door, lock, at=t0 + timedelta(minutes=31))
    assert notifier.calls[1]["finding"] is lock


@pytest.mark.asyncio
async def test_compound_shows_the_most_severe_due_constituent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A confident low-severity finding does not hide a high-severity one."""
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    appliance = _standing_finding(
        "appliance-id", "appliance_power_duration", severity="low", confidence=0.95
    )
    lock = _standing_finding(
        "lock-id", "unlocked_lock_at_night", severity="high", confidence=0.4
    )

    assert await _dispatch_group(
        engine, appliance, lock, at=datetime(2025, 1, 1, tzinfo=UTC)
    )

    assert notifier.calls[0]["finding"] is lock


@pytest.mark.asyncio
async def test_compound_keeps_the_alarm_leading_and_names_the_stranger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The alarm's button and wording stay; the sighting is told and prompted."""
    engine, notifier, audit = _make_engine(monkeypatch, _make_snapshot())
    alarm = _standing_finding(
        "alarm-id",
        "alarm_disarmed_during_external_threat",
        severity="low",
        confidence=0.9,
        entities=["alarm_control_panel.home", "camera.front"],
    )
    stranger = dataclasses.replace(
        _standing_finding(
            "stranger-id",
            "unknown_person_camera_night_home",
            severity="low",
            confidence=0.7,
            entities=["camera.front"],
        ),
        evidence={"camera_entity_id": "camera.front"},
    )

    assert await _dispatch_group(
        engine, alarm, stranger, at=datetime(2025, 1, 1, tzinfo=UTC)
    )

    assert notifier.calls[0]["finding"] is alarm
    assert "Unknown person on" in str(notifier.calls[0]["also_line"])
    assert audit.calls[-1]["named_anomaly_ids"] == ["stranger-id"]


def _window(
    anomaly_id: str, entity_id: str, *, confidence: float = 0.6
) -> AnomalyFinding:
    return _standing_finding(
        anomaly_id,
        "open_entry_while_away_window",
        severity="medium",
        confidence=confidence,
        entities=[entity_id],
    )


def _open_door(
    anomaly_id: str, entity_id: str, *, confidence: float = 0.9
) -> AnomalyFinding:
    return _standing_finding(
        anomaly_id,
        "open_entry_while_away",
        severity="high",
        confidence=confidence,
        entities=[entity_id],
    )


@pytest.mark.asyncio
async def test_grouped_push_names_its_due_partners_and_prompts_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    One push covers the same condition: due partners are named and held.

    Issue #727: a 15-finding away group sent a push every 10-30 minutes, one
    per finding.  The push now names the other open entries by device and a
    curated condition on the shown door by its phrase, and each named one
    gets the pending-prompt hold its own push would have given it.
    """
    engine, notifier, audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    door = _open_door("door-id", "binary_sensor.front_door")
    kitchen = _open_door("kitchen-id", "binary_sensor.kitchen_door", confidence=0.5)
    landing = _open_door("landing-id", "binary_sensor.landing_door", confidence=0.7)
    disarmed = _standing_finding(
        "disarmed-id",
        "alarm_disarmed_open_entry",
        severity="low",
        entities=["binary_sensor.front_door"],
    )

    assert await _dispatch_group(engine, door, kitchen, landing, disarmed, at=t0)

    assert notifier.calls[0]["finding"] is door
    # The alarm finding on the shown door is named by its condition; the
    # other doors by device, most severe, then most confident, first.
    assert notifier.calls[0]["also_line"] == (
        "Also: Front Door (alarm disarmed), Landing Door, Kitchen Door"
    )
    assert set(suppression.state.pending_prompts) == {
        "door-id",
        "kitchen-id",
        "landing-id",
        "disarmed-id",
    }
    assert audit.calls[-1]["shown_anomaly_id"] == "door-id"
    assert audit.calls[-1]["named_anomaly_ids"] == [
        "disarmed-id",
        "landing-id",
        "kitchen-id",
    ]
    # Every finding was told, so nothing comes due after the cooldown.
    assert not await _dispatch_group(
        engine, door, kitchen, landing, disarmed, at=t0 + timedelta(minutes=31)
    )


@pytest.mark.asyncio
async def test_grouped_push_keeps_an_unphrased_same_door_rule_due(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A rule on the shown door without a curated condition phrase pushes itself.

    Its label would be built from an id the discovery model wrote, which can
    describe another condition.
    """
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    door = _open_door("door-id", "binary_sensor.front_door")
    openings = _standing_finding(
        "openings-id",
        "multiple_openings_simultaneous",
        severity="medium",
        entities=["binary_sensor.front_door"],
    )

    assert await _dispatch_group(engine, door, openings, at=t0)

    assert notifier.calls[0]["also_line"] is None
    assert "openings-id" not in suppression.state.pending_prompts
    assert await _dispatch_group(engine, door, openings, at=t0 + timedelta(minutes=31))
    assert notifier.calls[1]["finding"] is openings


def _disarmed(anomaly_id: str = "disarmed-id") -> AnomalyFinding:
    return _standing_finding(
        anomaly_id,
        "alarm_disarmed_open_entry",
        severity="low",
        entities=["binary_sensor.front_door"],
    )


@pytest.mark.asyncio
async def test_grouped_push_restarts_a_held_same_door_conditions_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    One door's rules come due together after a push about the door.

    Issue #736: each rule on one open window kept the reminder clock its own
    first alert started, so they came due one at a time and the window pushed
    every hour or two all night. A push about the door now names a condition
    on it that is not due yet and restarts its clock, so the next reminder
    covers both.
    """
    engine, notifier, audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    door = _open_door("door-id", "binary_sensor.front_door")
    disarmed = _disarmed()

    assert await _dispatch_group(engine, disarmed, at=t0)
    t1 = t0 + timedelta(hours=1)
    assert await _dispatch_group(engine, door, disarmed, at=t1)

    assert notifier.calls[1]["finding"] is door
    assert notifier.calls[1]["also_line"] == "Also: Front Door (alarm disarmed)"
    assert audit.calls[-1]["named_anomaly_ids"] == ["disarmed-id"]
    assert suppression.state.pending_prompts["disarmed-id"] == t1.isoformat()
    # Only its prompt restarts: its device stamps, which the alarm panel's
    # other entries share, are left as they were.
    assert (
        suppression.state.last_by_entity["binary_sensor.front_door"][
            "alarm_disarmed_open_entry"
        ]
        == t0.isoformat()
    )
    # Its first clock would have run out here: nothing pushes on its own.
    assert not await _dispatch_group(
        engine, door, disarmed, at=t0 + timedelta(hours=4, minutes=1)
    )
    # Both come due together: one reminder names the other.
    assert await _dispatch_group(
        engine, door, disarmed, at=t1 + timedelta(hours=4, minutes=1)
    )
    assert notifier.calls[2]["finding"] is door
    assert notifier.calls[2]["also_line"] == "Also: Front Door (alarm disarmed)"
    assert len(notifier.calls) == 3


@pytest.mark.asyncio
async def test_grouped_push_audits_each_constituents_own_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The audit says why each partner was or was not due (#732).

    Two runs half a second apart each sent a push, the second about findings
    the first held back; the record showed only the compound's own reason.
    """
    engine, _notifier, audit = _make_engine(monkeypatch, _make_snapshot())
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    disarmed = _disarmed()
    assert await _dispatch_group(engine, disarmed, at=t0)

    assert await _dispatch_group(
        engine,
        _open_door("door-id", "binary_sensor.front_door"),
        disarmed,
        at=t0 + timedelta(hours=1),
    )

    assert audit.calls[-1]["constituent_reasons"] == {
        "door-id": "not_suppressed",
        "disarmed-id": "pending_prompt",
    }
    # A run that holds every constituent says why for each, too.
    assert not await _dispatch_group(
        engine, disarmed, at=t0 + timedelta(hours=1, minutes=1)
    )
    assert audit.calls[-1]["suppression_reason_code"] == "suppressed"
    assert audit.calls[-1]["constituent_reasons"] == {"disarmed-id": "pending_prompt"}


@pytest.mark.asyncio
async def test_grouped_push_leaves_a_snoozed_same_door_condition_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A condition the user snoozed is held by the user, not a clock.

    It was snoozed after its own push, so its pending prompt still runs, and
    that prompt is checked before the snooze: it must not hide the snooze.
    """
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    disarmed = _disarmed()
    assert await _dispatch_group(engine, disarmed, at=t0)
    register_snooze(
        suppression.state, "alarm_disarmed_open_entry", SNOOZE_PERMANENT, t0
    )

    t1 = t0 + timedelta(hours=1)
    assert await _dispatch_group(
        engine, _open_door("door-id", "binary_sensor.front_door"), disarmed, at=t1
    )

    assert notifier.calls[1]["also_line"] is None
    assert suppression.state.pending_prompts["disarmed-id"] == t0.isoformat()


@pytest.mark.asyncio
async def test_grouped_push_leaves_an_answered_condition_to_its_own_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A condition the user answered has no reminder hold to line up."""
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    disarmed = _disarmed()
    assert await _dispatch_group(engine, disarmed, at=t0)
    resolve_prompt(suppression.state, "disarmed-id")

    t1 = t0 + timedelta(minutes=10)
    assert await _dispatch_group(
        engine, _open_door("door-id", "binary_sensor.front_door"), disarmed, at=t1
    )

    assert notifier.calls[1]["also_line"] is None
    assert "disarmed-id" not in suppression.state.pending_prompts


@pytest.mark.asyncio
async def test_grouped_push_leaves_a_condition_in_presence_grace_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A condition presence grace holds is not named, prompt or not."""
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    door = _open_door("door-id", "binary_sensor.front_door")
    assert await _dispatch_group(engine, door, at=t0)

    t1 = t0 + timedelta(hours=1)
    suppression.state.presence_grace_until["person.someone"] = (
        t1 + timedelta(minutes=10)
    ).isoformat()
    disarmed = _standing_finding(
        "disarmed-id",
        "alarm_disarmed_open_entry",
        severity="high",
        entities=["binary_sensor.front_door"],
    )
    assert await _dispatch_group(engine, door, disarmed, at=t1)

    assert notifier.calls[1]["finding"] is disarmed
    assert notifier.calls[1]["also_line"] is None
    assert suppression.state.pending_prompts["door-id"] == t0.isoformat()


@pytest.mark.asyncio
async def test_grouped_push_names_an_equally_severe_held_condition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A held condition as severe as the shown one is folded in."""
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    disarmed = _standing_finding(
        "disarmed-id",
        "alarm_disarmed_open_entry",
        severity="high",
        entities=["binary_sensor.front_door"],
    )
    assert await _dispatch_group(engine, disarmed, at=t0)

    t1 = t0 + timedelta(hours=1)
    door = _open_door("door-id", "binary_sensor.front_door", confidence=0.95)
    assert await _dispatch_group(engine, door, disarmed, at=t1)

    assert notifier.calls[1]["finding"] is door
    assert notifier.calls[1]["also_line"] == "Also: Front Door (alarm disarmed)"
    assert suppression.state.pending_prompts["disarmed-id"] == t1.isoformat()


@pytest.mark.asyncio
async def test_grouped_push_leaves_a_condition_that_never_alerted_to_its_push(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    One held only by another door's alert of its type keeps its first push.

    The type cooldown is shared: the kitchen door's alarm-disarmed alert holds
    the front door's too, though the front door's never alerted.
    """
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    # The front door's own alert two days ago left its stamps, not a prompt.
    assert await _dispatch_group(engine, _disarmed(), at=t0 - timedelta(days=2))
    kitchen = _standing_finding(
        "kitchen-disarmed-id",
        "alarm_disarmed_open_entry",
        severity="low",
        entities=["binary_sensor.kitchen_door"],
    )
    assert await _dispatch_group(engine, kitchen, at=t0)

    t1 = t0 + timedelta(minutes=10)
    assert await _dispatch_group(
        engine, _open_door("door-id", "binary_sensor.front_door"), _disarmed(), at=t1
    )

    assert notifier.calls[-1]["also_line"] is None
    assert "disarmed-id" not in suppression.state.pending_prompts


@pytest.mark.asyncio
async def test_grouped_push_keeps_a_more_severe_held_condition_on_its_own_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A held condition more severe than the shown one keeps its own reminder."""
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    door = _open_door("door-id", "binary_sensor.front_door")
    assert await _dispatch_group(engine, door, at=t0)

    disarmed = _disarmed()
    t1 = t0 + timedelta(hours=1)
    assert await _dispatch_group(engine, door, disarmed, at=t1)

    assert notifier.calls[1]["finding"] is disarmed
    assert notifier.calls[1]["also_line"] is None
    assert suppression.state.pending_prompts["door-id"] == t0.isoformat()


@pytest.mark.asyncio
async def test_grouped_push_sees_a_false_alarm_pressed_while_it_was_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A False Alarm pressed during the push's awaits is not undone."""
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    disarmed = _disarmed()
    assert await _dispatch_group(engine, disarmed, at=t0)

    pressed = t0 + timedelta(minutes=50)

    async def _pressed_meanwhile() -> None:
        # What a False Alarm tap does (notify/actions.py, #1084).
        renew_prompt(suppression.state, "disarmed-id", pressed)
        suppression.state.learned_cooldown_multipliers[
            "alarm_disarmed_open_entry:binary_sensor.front_door"
        ] = 8

    monkeypatch.setattr(suppression, "async_save", _pressed_meanwhile)
    assert await _dispatch_group(
        engine,
        _open_door("door-id", "binary_sensor.front_door"),
        disarmed,
        at=t0 + timedelta(hours=1),
    )

    assert notifier.calls[1]["also_line"] is None
    assert suppression.state.pending_prompts["disarmed-id"] == pressed.isoformat()


@pytest.mark.asyncio
async def test_grouped_push_does_not_name_a_condition_held_by_a_false_alarm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A False Alarm hold is not a reminder clock a grouped push may restart.

    Issue #1084: the press keeps the condition's prompt for the full TTL. Once
    the cooldown the press lengthened (15 min entity cooldown, doubled) ran
    out, a push about the same door named the dismissed condition on its
    "Also" line inside that hold and restarted it.
    """
    engine, notifier, audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    disarmed = _disarmed()
    assert await _dispatch_group(engine, disarmed, at=t0)
    pressed = t0 + timedelta(minutes=10)
    renew_prompt(suppression.state, "disarmed-id", pressed)
    suppression.state.learned_cooldown_multipliers[
        "alarm_disarmed_open_entry:binary_sensor.front_door"
    ] = 2

    assert await _dispatch_group(
        engine,
        _open_door("door-id", "binary_sensor.front_door"),
        disarmed,
        at=t0 + timedelta(hours=1),
    )

    assert notifier.calls[1]["also_line"] is None
    assert audit.calls[-1]["named_anomaly_ids"] == []
    assert suppression.state.pending_prompts["disarmed-id"] == pressed.isoformat()
    assert prompt_is_dismissal(suppression.state, "disarmed-id")


@pytest.mark.asyncio
async def test_grouped_push_leaves_a_condition_marked_false_alarm_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cooldown a False Alarm press lengthened is not restarted or named."""
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    disarmed = _disarmed()
    assert await _dispatch_group(engine, disarmed, at=t0)
    suppression.state.learned_cooldown_multipliers[
        "alarm_disarmed_open_entry:binary_sensor.front_door"
    ] = 4  # The 15 min entity cooldown now holds it for an hour.

    t1 = t0 + timedelta(minutes=30)
    assert await _dispatch_group(
        engine, _open_door("door-id", "binary_sensor.front_door"), disarmed, at=t1
    )

    assert notifier.calls[1]["also_line"] is None
    assert suppression.state.pending_prompts["disarmed-id"] == t0.isoformat()


@pytest.mark.asyncio
async def test_grouped_push_keeps_a_false_alarm_pressed_while_it_was_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A press on a named partner while the push goes out keeps its own hold.

    The partners' prompts are restarted after delivery; restarting one the
    user just dismissed would put back the push time and drop the mark, so a
    later grouped push could name it inside the hold (#1084).
    """
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    disarmed = _disarmed()
    assert await _dispatch_group(engine, disarmed, at=t0)
    t1 = t0 + timedelta(hours=1)
    pressed = t1 + timedelta(seconds=1)
    send = notifier.async_notify

    async def _pressed_while_sent(*args: Any, **kwargs: Any) -> bool | None:
        result = await send(*args, **kwargs)
        renew_prompt(suppression.state, "disarmed-id", pressed)
        return result

    monkeypatch.setattr(notifier, "async_notify", _pressed_while_sent)
    assert await _dispatch_group(
        engine, _open_door("door-id", "binary_sensor.front_door"), disarmed, at=t1
    )

    assert notifier.calls[1]["also_line"] == "Also: Front Door (alarm disarmed)"
    assert suppression.state.pending_prompts["disarmed-id"] == pressed.isoformat()
    assert prompt_is_dismissal(suppression.state, "disarmed-id")


@pytest.mark.asyncio
async def test_grouped_push_names_a_held_finding_only_by_its_condition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Another door's held finding is not named: its device alone says nothing new.

    It was pushed when it first came due, and keeps its own clock.
    """
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    kitchen = _open_door("kitchen-id", "binary_sensor.kitchen_door", confidence=0.5)
    assert await _dispatch_group(engine, kitchen, at=t0)

    t1 = t0 + timedelta(hours=1)
    assert await _dispatch_group(
        engine, _open_door("door-id", "binary_sensor.front_door"), kitchen, at=t1
    )

    assert notifier.calls[1]["also_line"] is None
    assert suppression.state.pending_prompts["kitchen-id"] == t0.isoformat()


@pytest.mark.asyncio
async def test_grouped_push_never_names_a_partner_the_policy_acts_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partner bound for auto-execution is shown itself, not held for 4 h."""
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    door = _open_door("door-id", "binary_sensor.front_door")
    kitchen = _open_door("kitchen-id", "binary_sensor.kitchen_door", confidence=0.5)
    real = cast("Any", engine)._execution_service.evaluate_canary

    def _evaluate(finding: AnomalyFinding, *args: Any) -> ActionPolicyResult:
        result = real(finding, *args)
        if finding is kitchen:
            return ActionPolicyResult(
                action_policy_path=ACTION_POLICY_AUTO_EXECUTE,
                data_quality=result.data_quality,
                data_quality_details={},
                execution_id=None,
                block_reason=None,
            )
        return result

    monkeypatch.setattr(
        cast("Any", engine)._execution_service, "evaluate_canary", _evaluate
    )

    await _dispatch_group(engine, door, kitchen, at=datetime(2025, 1, 1, tzinfo=UTC))

    assert notifier.calls[0]["also_line"] is None
    assert "kitchen-id" not in suppression.state.pending_prompts


@pytest.mark.asyncio
async def test_grouped_push_never_names_a_held_condition_the_policy_acts_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A held condition bound for auto-execution keeps its own clock (#736)."""
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 20, 0, tzinfo=UTC)
    disarmed = _disarmed()
    assert await _dispatch_group(engine, disarmed, at=t0)
    real = cast("Any", engine)._execution_service.evaluate_canary

    def _evaluate(finding: AnomalyFinding, *args: Any) -> ActionPolicyResult:
        result = real(finding, *args)
        if finding is disarmed:
            return ActionPolicyResult(
                action_policy_path=ACTION_POLICY_AUTO_EXECUTE,
                data_quality=result.data_quality,
                data_quality_details={},
                execution_id=None,
                block_reason=None,
            )
        return result

    monkeypatch.setattr(
        cast("Any", engine)._execution_service, "evaluate_canary", _evaluate
    )
    assert await _dispatch_group(
        engine,
        _open_door("door-id", "binary_sensor.front_door"),
        disarmed,
        at=t0 + timedelta(hours=1),
    )

    assert notifier.calls[1]["also_line"] is None
    assert suppression.state.pending_prompts["disarmed-id"] == t0.isoformat()


@pytest.mark.asyncio
async def test_grouped_push_dropped_as_repeat_names_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A push the notifier dropped never reached the user: partners stay due."""
    engine, _notifier, audit = _make_engine(monkeypatch, _make_snapshot())
    notifier = _DroppingNotifier()
    cast("Any", engine)._notifier = notifier
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    door = _open_door("door-id", "binary_sensor.front_door")
    kitchen = _open_door("kitchen-id", "binary_sensor.kitchen_door", confidence=0.5)

    await _dispatch_group(engine, door, kitchen, at=datetime(2025, 1, 1, tzinfo=UTC))

    assert notifier.calls[0]["also_line"] == "Also: Kitchen Door"
    assert "kitchen-id" not in suppression.state.pending_prompts
    assert audit.calls[-1]["named_anomaly_ids"] == []


@pytest.mark.asyncio
async def test_grouped_push_leaves_out_what_does_not_fit_and_keeps_it_due(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The also line is capped; a finding it could not name gets its own push.

    Counting a finding as alerted when the push never named it would hide it
    for the prompt TTL behind a partner (the #723 review).
    """
    engine, notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    suppression = cast("DummySuppression", cast("Any", engine)._suppression)
    t0 = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    windows = [
        _window(
            f"w{i}-id",
            f"binary_sensor.upstairs_guest_bedroom_window_{i}",
            confidence=0.9 - i / 100,
        )
        for i in range(9)
    ]
    shown, partners = windows[0], windows[1:]

    assert await _dispatch_group(engine, *windows, at=t0)

    assert notifier.calls[0]["finding"] is shown
    also_line = cast("str", notifier.calls[0]["also_line"])
    assert len(also_line) <= MAX_ALSO_LINE_CHARS
    named = [w for w in partners if w.anomaly_id in suppression.state.pending_prompts]
    left_out = [w for w in partners if w not in named]
    assert named
    assert left_out
    assert also_line.endswith(f"+{len(left_out)} more")
    for window in named:
        name = window.triggering_entities[0].split(".")[1].replace("_", " ").title()
        assert name in also_line

    # After its cooldown the first one left out is shown itself.
    assert await _dispatch_group(engine, *windows, at=t0 + timedelta(minutes=31))
    assert notifier.calls[1]["finding"] is left_out[0]


# ---------------------------------------------------------------------------
# Gap 3: trigger_source is populated in audit records
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_trigger_source_poll_in_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit records from the polling path must have trigger_source='poll'."""
    snapshot = _make_snapshot()
    engine, _notifier, audit = _make_engine(monkeypatch, snapshot, cooldown_minutes=0)

    await engine._run_once("poll")

    assert audit.calls
    assert audit.calls[0]["trigger_source"] == "poll"


@pytest.mark.asyncio
async def test_trigger_source_event_in_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit records from the event-driven path must have trigger_source='event'."""
    snapshot = _make_snapshot()
    engine, _notifier, audit = _make_engine(monkeypatch, snapshot, cooldown_minutes=0)

    await engine._run_once("event")

    assert audit.calls
    assert audit.calls[0]["trigger_source"] == "event"


@pytest.mark.asyncio
async def test_trigger_source_on_demand_in_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit records from the on-demand path must have trigger_source='on_demand'."""
    snapshot = _make_snapshot()
    engine, _notifier, audit = _make_engine(monkeypatch, snapshot, cooldown_minutes=0)

    await engine._run_once("on_demand")

    assert audit.calls
    assert audit.calls[0]["trigger_source"] == "on_demand"


async def test_a_grouped_alert_is_silent_at_level_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compound path honours level 0 too: recorded, not notified (#783)."""
    snapshot = _make_snapshot()
    engine, notifier, audit = _make_engine(monkeypatch, snapshot, cooldown_minutes=0)
    engine._entry_id = "passive-entry"
    monkeypatch.setattr(engine, "get_autonomy_level", lambda _entry_id: 0)

    sent = await _dispatch_group(
        engine,
        _standing_finding("g1", "unlocked_lock_at_night"),
        _standing_finding("g2", "unlocked_lock_when_away"),
        at=datetime.now(UTC),
    )

    assert sent is False
    assert cast("Any", notifier).calls == []
    assert audit.calls[-1]["suppression_reason_code"] == "autonomy_passive"


async def test_a_level_zero_override_silences_a_notifying_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An override of 0 over a configured level 1, end to end, sends nothing."""
    engine, hass = _make_ae_engine(monkeypatch, autonomy_level=1)
    # The real level lookup. Through monkeypatch, so its undo stays consistent.
    monkeypatch.delattr(engine, "get_autonomy_level")
    engine._options["sentinel_autonomy_level"] = 1
    engine_module._AUTONOMY_OVERRIDES["test_entry"] = (
        0,
        _AE_FROZEN_NOW + timedelta(hours=1),
    )
    engine_module._OVERRIDE_BASES["test_entry"] = 1
    try:
        await engine._run_once()
    finally:
        engine_module._AUTONOMY_OVERRIDES.pop("test_entry", None)
        engine_module._OVERRIDE_BASES.pop("test_entry", None)

    hass.services.async_call.assert_not_called()
    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    assert notifier.calls == []
    status = engine.autonomy_status()
    assert status["autonomy_level"] == 1  # the override was cleaned up above


async def test_a_finding_held_at_level_zero_is_settled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Level 0 counts a finding as handled (#783): it starts its cooldown.

    Raising the level does not release a burst of every finding held while
    Sentinel was silent.
    """
    engine, notifier, audit = _make_engine(monkeypatch, _make_snapshot())
    engine._entry_id = "passive-entry"
    level = [0]
    monkeypatch.setattr(engine, "get_autonomy_level", lambda _entry_id: level[0])

    await engine._run_once()
    assert notifier.calls == []
    assert audit.calls
    assert all(c["suppression_reason_code"] == "autonomy_passive" for c in audit.calls)

    level[0] = 1
    await engine._run_once()
    assert notifier.calls == []


async def test_a_group_held_at_level_zero_is_settled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compound path starts the constituents' cooldowns at level 0 too."""
    engine, notifier, _audit = _make_engine(
        monkeypatch, _make_snapshot(), cooldown_minutes=30
    )
    engine._entry_id = "passive-entry"
    level = [0]
    monkeypatch.setattr(engine, "get_autonomy_level", lambda _entry_id: level[0])
    findings = (
        _standing_finding("g1", "unlocked_lock_at_night"),
        _standing_finding("g2", "unlocked_lock_when_away"),
    )
    now = datetime.now(UTC)

    assert await _dispatch_group(engine, *findings, at=now) is False
    level[0] = 1
    assert await _dispatch_group(engine, *findings, at=now) is False
    assert cast("Any", notifier).calls == []


def test_a_configured_level_zero_is_logged_at_start(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A level 0 from the settings is as visible as one set by the service."""
    engine, _notifier, _audit = _make_engine(monkeypatch, _make_snapshot())
    engine._entry_id = "passive-entry"
    engine._options["sentinel_autonomy_level"] = 0
    monkeypatch.setattr(engine, "_hass", MagicMock())
    with caplog.at_level("WARNING"):
        engine.start()
    assert any(
        r.levelname == "WARNING" and "level 0" in r.getMessage() for r in caplog.records
    )


def test_the_engine_tells_the_notifier_when_sentinel_is_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The notifier asks the engine before it flushes a batch or a digest."""
    checks: list[Any] = []
    notifier = DummyNotifier()
    cast("Any", notifier).set_silence_check = checks.append
    engine = SentinelEngine(
        hass=cast("HomeAssistant", object()),
        options={},
        suppression=DummySuppression(),
        notifier=cast("SentinelNotifier", notifier),
        audit_store=cast("AuditStore", DummyAudit()),
        explainer=None,
        entry_id="e",
    )
    monkeypatch.setattr(engine, "get_autonomy_level", lambda _entry_id: 0)
    assert len(checks) == 1
    assert checks[0]() is True


async def test_a_held_finding_mutes_only_its_own_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At level 0 the cooldown starts per device, not for the whole type."""
    engine, notifier, _audit = _make_engine(
        monkeypatch, _make_snapshot(), cooldown_minutes=30
    )
    engine._entry_id = "passive-entry"
    level = [0]
    monkeypatch.setattr(engine, "get_autonomy_level", lambda _entry_id: level[0])
    now = datetime.now(UTC)
    door_a = _standing_finding(
        "a", "open_entry_while_away", entities=["binary_sensor.door_a"]
    )
    door_b = _standing_finding(
        "b", "open_entry_while_away", entities=["binary_sensor.door_b"]
    )

    held = await engine._dispatch_item(
        door_a,
        _make_snapshot(),
        now,
        timedelta(minutes=30),
        timedelta(minutes=30),
        explain_enabled=False,
    )
    assert held is False
    level[0] = 1
    sent = await engine._dispatch_item(
        door_b,
        _make_snapshot(),
        now,
        timedelta(minutes=30),
        timedelta(minutes=30),
        explain_enabled=False,
    )
    assert sent is True
    assert [cast("Any", c["finding"]).anomaly_id for c in notifier.calls] == ["b"]


async def test_level_zero_set_while_an_alert_is_prepared_stops_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Silence is checked again right before sending (#783)."""
    engine, notifier, audit = _make_engine(
        monkeypatch, _make_snapshot(), cooldown_minutes=0
    )
    engine._entry_id = "passive-entry"
    level = [1]
    monkeypatch.setattr(engine, "get_autonomy_level", lambda _entry_id: level[0])

    class _SlowExplainer:
        last_call_deferred = False
        deployment = "edge"

        async def async_explain(self, _finding: Any) -> str:
            level[0] = 0  # set while the explanation was being written
            return "explained"

    monkeypatch.setattr(engine, "_explainer_for", lambda *_a: _SlowExplainer())
    finding = _standing_finding("late", "open_entry_while_away")

    sent = await engine._dispatch_item(
        finding,
        _make_snapshot(),
        datetime.now(UTC),
        timedelta(0),
        timedelta(0),
        explain_enabled=True,
    )

    assert sent is False
    assert notifier.calls == []
    assert audit.calls[-1]["suppression_reason_code"] == "autonomy_passive"
    state = cast("Any", engine)._suppression.state
    assert "late" not in state.pending_prompts


@pytest.mark.asyncio
async def test_level_zero_set_while_a_grouped_push_is_prepared_audits_reasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grouped push level 0 overtook still audits each constituent (#732)."""
    engine, notifier, audit = _make_engine(
        monkeypatch, _make_snapshot(), cooldown_minutes=0
    )
    engine._entry_id = "passive-entry"
    level = [1]
    monkeypatch.setattr(engine, "get_autonomy_level", lambda _entry_id: level[0])

    class _SlowExplainer:
        last_call_deferred = False
        deployment = "edge"

        async def async_explain(self, _finding: Any) -> str:
            level[0] = 0  # set while the explanation was being written
            return "explained"

    monkeypatch.setattr(engine, "_explainer_for", lambda *_a: _SlowExplainer())
    door = _open_door("door-id", "binary_sensor.front_door")

    sent = await engine._dispatch_compound(
        CompoundFinding.from_findings([door, _disarmed()]),
        _make_snapshot(),
        datetime.now(UTC),
        timedelta(0),
        timedelta(0),
        explain_enabled=True,
    )

    assert sent is False
    assert notifier.calls == []
    assert audit.calls[-1]["suppression_reason_code"] == "autonomy_passive"
    assert audit.calls[-1]["constituent_reasons"] == {
        "door-id": "not_suppressed",
        "disarmed-id": "not_suppressed",
    }


async def test_late_silence_leaves_no_cooldown_or_prompt_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Level 0 set while an alert is prepared undoes what the dispatch wrote.

    Another device of the same type is not muted when the level rises.
    """
    engine, notifier, _audit = _make_engine(
        monkeypatch, _make_snapshot(), cooldown_minutes=30
    )
    engine._entry_id = "passive-entry"
    level = [1]
    monkeypatch.setattr(engine, "get_autonomy_level", lambda _entry_id: level[0])

    class _SlowExplainer:
        last_call_deferred = False
        deployment = "edge"

        async def async_explain(self, _finding: Any) -> str:
            level[0] = 0
            return "explained"

    monkeypatch.setattr(engine, "_explainer_for", lambda *_a: _SlowExplainer())
    now = datetime.now(UTC)
    window = timedelta(minutes=30)
    door_a = _standing_finding(
        "a", "open_entry_while_away", entities=["binary_sensor.door_a"]
    )
    assert (
        await engine._dispatch_item(
            door_a, _make_snapshot(), now, window, window, explain_enabled=True
        )
        is False
    )
    state = cast("Any", engine)._suppression.state
    assert "open_entry_while_away" not in state.last_by_type

    level[0] = 1
    monkeypatch.setattr(engine, "_explainer_for", lambda *_a: None)
    door_b = _standing_finding(
        "b", "open_entry_while_away", entities=["binary_sensor.door_b"]
    )
    assert (
        await engine._dispatch_item(
            door_b, _make_snapshot(), now, window, window, explain_enabled=True
        )
        is True
    )
    assert [cast("Any", c["finding"]).anomaly_id for c in notifier.calls] == ["b"]


async def test_late_silence_in_a_group_stops_the_push(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The grouped path checks level 0 right before sending too."""
    engine, notifier, audit = _make_engine(
        monkeypatch, _make_snapshot(), cooldown_minutes=30
    )
    engine._entry_id = "passive-entry"
    level = [1]
    monkeypatch.setattr(engine, "get_autonomy_level", lambda _entry_id: level[0])

    class _SlowExplainer:
        last_call_deferred = False
        deployment = "edge"

        async def async_explain(self, _finding: Any) -> str:
            level[0] = 0
            return "explained"

    monkeypatch.setattr(engine, "_explainer_for", lambda *_a: _SlowExplainer())
    findings = (
        _standing_finding("g1", "unlocked_lock_at_night"),
        _standing_finding("g2", "unlocked_lock_when_away"),
    )
    now = datetime.now(UTC)
    sent = await engine._dispatch_compound(
        CompoundFinding.from_findings(list(findings)),
        _make_snapshot(),
        now,
        timedelta(minutes=30),
        timedelta(minutes=15),
        True,  # noqa: FBT003
    )
    assert sent is False
    assert cast("Any", notifier).calls == []
    assert audit.calls[-1]["suppression_reason_code"] == "autonomy_passive"
    state = cast("Any", engine)._suppression.state
    assert not state.pending_prompts
    assert "unlocked_lock_at_night" not in state.last_by_type


async def test_a_standing_condition_held_at_zero_is_audited_once_per_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Its device cooldown is short; its audit follows the rule's window.

    A posture condition held for days is not re-recorded every 15 minutes.
    """
    engine, _notifier, audit = _make_engine(monkeypatch, _make_snapshot())
    engine._entry_id = "passive-entry"
    monkeypatch.setattr(engine, "get_autonomy_level", lambda _entry_id: 0)
    finding = _standing_finding(
        "p1", "open_entry_while_away", entities=["binary_sensor.door_a"]
    )
    start = datetime.now(UTC)
    for minutes in (0, 20, 40):
        await engine._dispatch_item(
            finding,
            _make_snapshot(),
            start + timedelta(minutes=minutes),
            timedelta(hours=24),
            timedelta(minutes=15),
            explain_enabled=False,
        )
    held = [
        c for c in audit.calls if c["suppression_reason_code"] == "autonomy_passive"
    ]
    assert len(held) == 1


def test_the_change_alert_rules_are_the_ones_the_notifier_never_batches() -> None:
    from custom_components.home_generative_agent.sentinel.rules import (  # noqa: PLC0415
        network_common,
    )

    assert engine_module._CHANGE_ALERT_RULES == network_common.CHANGE_ALERT_RULE_TYPES


@pytest.mark.asyncio
async def test_power_enrichment_gets_the_same_memory_every_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Every run hands power enrichment the engine's one PowerOnSince map.

    A fresh map per run would make every run walk each 'on' power sensor's
    history back from scratch, up to the row cap, with nothing logged.
    """
    snapshot: FullStateSnapshot = validate_snapshot(
        {
            "schema_version": 1,
            "generated_at": "2025-01-01T00:00:00+00:00",
            "entities": [],
            "camera_activity": [],
            "derived": {
                "now": "2025-01-01T00:00:00+00:00",
                "timezone": "UTC",
                "is_night": False,
                "anyone_home": True,
                "people_home": [],
                "people_away": [],
                "last_motion_by_area": {},
            },
        }
    )

    async def _fake_build(_hass: HomeAssistant, **_kwargs: Any) -> FullStateSnapshot:
        return snapshot

    seen: list[Any] = []

    async def _fake_enrich(_hass: Any, _snapshot: Any, on_since: Any = None) -> None:
        seen.append(on_since)

    monkeypatch.setattr(engine_module, "async_build_full_state_snapshot", _fake_build)
    monkeypatch.setattr(engine_module, "async_enrich_power_last_changed", _fake_enrich)

    engine = SentinelEngine(
        hass=cast("HomeAssistant", object()),
        options={"sentinel_interval_seconds": 60, "explain_enabled": False},
        suppression=DummySuppression(),
        notifier=cast("SentinelNotifier", DummyNotifier()),
        audit_store=cast("AuditStore", DummyAudit()),
        explainer=None,
    )

    await engine._run_once()
    await engine._run_once()

    assert len(seen) == 2
    assert isinstance(seen[0], dict)
    assert seen[0] is seen[1]


class _SuppressingModel:
    """Chat model stub that always answers suppress."""

    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, _messages: list[Any]) -> Any:
        self.calls += 1
        return type(
            "Result",
            (),
            {
                "content": (
                    '{"decision": "suppress", "reason_code": "routine",'
                    ' "triage_confidence": 0.9, "summary": "routine"}'
                )
            },
        )()


def _battery_at(level: float) -> AnomalyFinding:
    """Return a low-battery finding shaped as an approved rule builds it."""
    return AnomalyFinding(
        anomaly_id="low-battery-lock",
        type="low_battery_lock_v1",
        severity="medium",
        confidence=0.7,
        triggering_entities=["sensor.lock_battery"],
        evidence={
            "rule_id": "low_battery_lock_v1",
            "template_id": "low_battery_sensors",
            "sensor_entity_ids": ["sensor.lock_battery"],
            "sensor_states": {"sensor.lock_battery": str(level)},
            "sensor_levels": {"sensor.lock_battery": level},
            "threshold": 40.0,
        },
        suggested_actions=[],
        is_sensitive=False,
    )


async def test_a_remembered_suppression_does_not_hold_a_battery_at_the_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A suppression at 12% does not silence the same battery at 10% (#1085).

    Both show the model ``battery_level_pct: 10``, so the remembered answer
    matches; the floor must still announce the nearly empty battery.
    """
    engine, _notifier, audit = _make_engine(
        monkeypatch, _make_snapshot(), cooldown_minutes=0
    )
    model = _SuppressingModel()
    cast("Any", engine)._triage_service = SentinelTriageService(
        model, deployment="cloud", call_gap_s=0.0
    )
    now = datetime.now(UTC)

    assert await _dispatch_triaged(engine, _battery_at(12.0), now) is False
    assert model.calls == 1

    delivered = await _dispatch_triaged(
        engine, _battery_at(10.0), now + timedelta(minutes=5)
    )

    assert delivered is True
    assert model.calls == 1
    assert audit.calls[-1]["triage_reason_code"] == TRIAGE_REASON_BATTERY_FLOOR
