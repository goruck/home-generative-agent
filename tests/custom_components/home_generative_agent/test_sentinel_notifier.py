# ruff: noqa: S101, PLC0415
"""Tests for SentinelNotifier — sentinel/notifier.py (Issue #261)."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
from homeassistant.core import Context
from homeassistant.exceptions import HomeAssistantError, ServiceNotFound

import custom_components.home_generative_agent.sentinel.notifier as _notifier_mod
from custom_components.home_generative_agent.const import (
    ACT_SNOOZE_24H,
    ACT_SNOOZE_ALWAYS,
    ACT_SNOOZE_CANCEL,
    ACT_SNOOZE_CONFIRM,
    ACTION_PREFIX,
    CONF_NOTIFY_SERVICE,
    CONF_SENTINEL_AREA_NOTIFY_MAP,
    CONF_SENTINEL_PERSISTENT_RECORD,
    CONF_SENTINEL_RESPONSE_LANGUAGE,
    SNOOZE_PERMANENT,
)
from custom_components.home_generative_agent.sentinel.dynamic_rules import (
    evaluate_dynamic_rules,
)
from custom_components.home_generative_agent.sentinel.models import AnomalyFinding
from custom_components.home_generative_agent.sentinel.notifier import (
    MAX_ALSO_LINE_CHARS,
    MAX_MOBILE_MESSAGE_CHARS,
    AlsoPartners,
    SentinelNotifier,
    _alarm_disarmed_mobile_message,
    _alarm_disarmed_open_entry_mobile_message,
    _appliance_power_duration_mobile_message,
    _baseline_deviation_mobile_message,
    _build_actions,
    _build_subtitle,
    _display_type,
    _entity_staleness_mobile_message,
    _friendly_type,
    _is_power_class_evidence,
    _mobile_message,
    _persistent_message,
    _pet_mobile_message,
    _redact_if_sensitive,
    escape_markdown,
    is_security_copy,
    related_findings_line,
)
from custom_components.home_generative_agent.sentinel.suppression import (
    SuppressionState,
)

# ---------------------------------------------------------------------------
# Minimal stubs
# ---------------------------------------------------------------------------


class DummyServices:
    """Records async_call() invocations."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def async_call(
        self,
        domain: str,
        service: str,
        data: dict[str, Any] | None = None,
        *,
        blocking: bool = False,
        return_response: bool = False,
    ) -> None:
        self.calls.append({"domain": domain, "service": service, "data": data or {}})


class DummyBus:
    """Records async_listen() subscriptions and returns a no-op unsub."""

    def async_listen(self, event_type: str, callback: Any) -> Any:
        return lambda: None


class DummyHass:
    """Minimal HomeAssistant stub with task draining support."""

    def __init__(self) -> None:
        self.services = DummyServices()
        self.bus = DummyBus()
        # Real HomeAssistant objects always carry a config with a language;
        # model that here so notifier tests exercise the normal language
        # resolution path (cs tests override .language after construction).
        self.config = SimpleNamespace(language="en")
        self._pending_tasks: list[asyncio.Task[Any]] = []

    def async_create_task(self, coro: Any) -> asyncio.Task[Any]:
        loop = asyncio.get_event_loop()
        task = loop.create_task(coro)
        self._pending_tasks.append(task)
        return task

    async def drain_tasks(self) -> None:
        while self._pending_tasks:
            task = self._pending_tasks.pop(0)
            await task


class DummySuppressionManager:
    """SuppressionManager stub."""

    def __init__(self) -> None:
        self.state = SuppressionState()
        self.is_read_only = False
        self.save_called = False
        self.save_count = 0

    async def async_save(self) -> None:
        self.save_called = True
        self.save_count += 1


class DummyActionHandler:
    """ActionHandler stub recording register_finding and handle_action calls."""

    def __init__(self) -> None:
        self._pending_findings: dict[str, AnomalyFinding] = {}
        self.register_calls: list[AnomalyFinding] = []
        self.handle_calls: list[tuple[str, dict[str, Any]]] = []
        self.user_ids: list[str | None] = []

    def register_finding(self, finding: AnomalyFinding) -> None:
        self._pending_findings[finding.anomaly_id] = finding
        self.register_calls.append(finding)

    async def handle_action(
        self, action_id: str, payload: dict[str, Any], *, user_id: str | None = None
    ) -> None:
        self.handle_calls.append((action_id, payload))
        self.user_ids.append(user_id)


class DummyEvent:
    """Minimal HA Event stub."""

    def __init__(self, data: dict[str, Any], user_id: str | None = None) -> None:
        self._data = data
        self.context = Context(user_id=user_id)

    @property
    def data(self) -> dict[str, Any]:
        return self._data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _finding(
    anomaly_id: str = "abc123",
    ftype: str = "open_entry_while_away",
    is_sensitive: bool = False,  # noqa: FBT001, FBT002
    recognized_people: list[str] | None = None,
    triggering_entities: list[str] | None = None,
) -> AnomalyFinding:
    evidence: dict[str, Any] = {}
    if recognized_people is not None:
        evidence["recognized_people"] = recognized_people
    return AnomalyFinding(
        anomaly_id=anomaly_id,
        type=ftype,
        severity="medium",
        confidence=0.75,
        triggering_entities=(
            triggering_entities
            if triggering_entities is not None
            else ["binary_sensor.front_door"]
        ),
        evidence=evidence,
        suggested_actions=["close_entry"],
        is_sensitive=is_sensitive,
    )


def _make_notifier(
    options: dict[str, Any] | None = None,
    hass: DummyHass | None = None,
    suppression: DummySuppressionManager | None = None,
    action_handler: DummyActionHandler | None = None,
) -> tuple[SentinelNotifier, DummyHass, DummySuppressionManager, DummyActionHandler]:
    h = hass or DummyHass()
    s = suppression or DummySuppressionManager()
    a = action_handler or DummyActionHandler()
    opts = options if options is not None else {}
    notifier = SentinelNotifier(
        hass=h,  # type: ignore[arg-type]
        options=opts,
        suppression=s,  # type: ignore[arg-type]
        action_handler=a,  # type: ignore[arg-type]
    )
    return notifier, h, s, a


def _minimal_snapshot(area: str = "Living Room") -> dict[str, Any]:
    return {
        "schema_version": 1,
        "generated_at": "2025-01-01T00:00:00+00:00",
        "entities": [
            {
                "entity_id": "binary_sensor.front_door",
                "state": "on",
                "domain": "binary_sensor",
                "area": area,
                "attributes": {},
                "last_changed": "2025-01-01T00:00:00+00:00",
                "last_updated": "2025-01-01T00:00:00+00:00",
            }
        ],
        "camera_activity": [],
        "derived": {
            "now": "2025-01-01T10:00:00+00:00",
            "timezone": "UTC",
            "is_night": False,
            "anyone_home": False,
            "people_home": [],
            "people_away": [],
            "last_motion_by_area": {},
        },
    }


# ---------------------------------------------------------------------------
# 1. ``always`` confirmation guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_snooze_always_sends_confirmation_not_snooze() -> None:
    """
    Tapping 'Snooze Always' sends a confirmation notification.

    register_snooze must NOT be called at this point.
    """
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, suppression, action_handler = _make_notifier(options)
    finding = _finding(anomaly_id="abc123")
    action_handler.register_finding(finding)

    await notifier._handle_snooze(ACT_SNOOZE_ALWAYS, "abc123")

    # A confirmation notification must have been sent.
    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert call["domain"] == "notify"
    assert call["service"] == "mobile_app_phone"
    assert "Confirm permanent snooze" in call["data"]["title"]

    # Snooze must NOT have been written to suppression state yet.
    assert finding.type not in suppression.state.snoozed_until
    assert suppression.save_called is False

    # The pending intent must be recorded.
    assert "abc123" in notifier._pending_always_snooze
    assert notifier._pending_always_snooze["abc123"] == finding.type


@pytest.mark.asyncio
async def test_snooze_confirm_writes_permanent_after_always() -> None:
    """After 'Snooze Always' → 'Confirm', SNOOZE_PERMANENT is written."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, _hass, suppression, action_handler = _make_notifier(options)
    finding = _finding(anomaly_id="abc123")
    action_handler.register_finding(finding)

    await notifier._handle_snooze(ACT_SNOOZE_ALWAYS, "abc123")
    assert finding.type not in suppression.state.snoozed_until

    await notifier._handle_snooze(ACT_SNOOZE_CONFIRM, "abc123")

    assert finding.type in suppression.state.snoozed_until
    entry = suppression.state.snoozed_until[finding.type]
    assert entry["until"] == SNOOZE_PERMANENT
    assert suppression.save_called is True
    assert "abc123" not in notifier._pending_always_snooze


@pytest.mark.asyncio
async def test_snooze_confirm_without_prior_always_is_noop() -> None:
    """A stray 'Confirm' with no prior 'Snooze Always' must be a no-op."""
    notifier, hass, suppression, action_handler = _make_notifier()
    finding = _finding(anomaly_id="abc123")
    action_handler.register_finding(finding)

    await notifier._handle_snooze(ACT_SNOOZE_CONFIRM, "abc123")

    assert finding.type not in suppression.state.snoozed_until
    assert suppression.save_called is False
    assert hass.services.calls == []


# ---------------------------------------------------------------------------
# 2. Snooze 24 h
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_snooze_24h_writes_to_suppression() -> None:
    """snooze24h registers a 24-hour snooze and calls async_save()."""
    notifier, _hass, suppression, action_handler = _make_notifier()
    finding = _finding(anomaly_id="abc123", ftype="open_entry_while_away")
    action_handler.register_finding(finding)

    await notifier._handle_snooze(ACT_SNOOZE_24H, "abc123")

    assert finding.type in suppression.state.snoozed_until
    entry = suppression.state.snoozed_until[finding.type]
    assert entry["until"] != SNOOZE_PERMANENT
    assert suppression.save_called is True
    assert suppression.save_count == 1


@pytest.mark.asyncio
async def test_snooze_24h_unknown_finding_is_noop() -> None:
    """snooze24h for an unknown anomaly_id must not crash or write state."""
    notifier, _hass, suppression, _action_handler = _make_notifier()

    await notifier._handle_snooze(ACT_SNOOZE_24H, "nonexistent")

    assert suppression.state.snoozed_until == {}
    assert suppression.save_called is False


@pytest.mark.asyncio
async def test_snooze_24h_records_feedback_for_each_triggering_entity() -> None:
    """snooze24h increments cooldown multiplier for every triggering entity."""
    notifier, _hass, suppression, action_handler = _make_notifier()
    finding = _finding(
        anomaly_id="abc123",
        ftype="unlocked_lock_at_night",
        triggering_entities=["lock.front", "lock.back"],
    )
    action_handler.register_finding(finding)

    await notifier._handle_snooze(ACT_SNOOZE_24H, "abc123")

    multipliers = suppression.state.learned_cooldown_multipliers
    assert multipliers.get("unlocked_lock_at_night:lock.front", 1) == 2
    assert multipliers.get("unlocked_lock_at_night:lock.back", 1) == 2
    assert suppression.save_called is True


@pytest.mark.asyncio
async def test_snooze_24h_finding_none_no_feedback() -> None:
    """snooze24h with an expired finding must not call record_cooldown_feedback."""
    notifier, _hass, suppression, _action_handler = _make_notifier()
    # No finding registered — simulates an expired/cleaned-up finding.
    await notifier._handle_snooze(ACT_SNOOZE_24H, "gone123")

    assert suppression.state.learned_cooldown_multipliers == {}
    assert suppression.save_called is False


# ---------------------------------------------------------------------------
# 3. Sensitive-flag redacts person names
# ---------------------------------------------------------------------------


def test_redact_if_sensitive_replaces_names() -> None:
    """_redact_if_sensitive replaces known names with 'a recognised person'."""
    finding = _finding(is_sensitive=True, recognized_people=["John Doe"])
    explanation = "John Doe was seen near the front door."

    result = _redact_if_sensitive(explanation, finding)

    assert result is not None
    assert "John Doe" not in result
    assert "a recognised person" in result


def test_redact_if_sensitive_multiple_names() -> None:
    """All names in recognized_people are redacted."""
    finding = _finding(
        is_sensitive=True, recognized_people=["Alice Smith", "Bob Jones"]
    )
    explanation = "Alice Smith and Bob Jones were detected."

    result = _redact_if_sensitive(explanation, finding)

    assert result is not None
    assert "Alice Smith" not in result
    assert "Bob Jones" not in result
    assert result.count("a recognised person") == 2


def test_redact_if_sensitive_case_insensitive() -> None:
    """Redaction is case-insensitive."""
    finding = _finding(is_sensitive=True, recognized_people=["John Doe"])
    explanation = "JOHN DOE was detected."

    result = _redact_if_sensitive(explanation, finding)

    assert result is not None
    assert "JOHN DOE" not in result
    assert "a recognised person" in result


def test_no_redaction_when_not_sensitive() -> None:
    """Names are NOT redacted when is_sensitive=False."""
    finding = _finding(is_sensitive=False, recognized_people=["John Doe"])
    explanation = "John Doe was seen near the front door."

    result = _redact_if_sensitive(explanation, finding)

    assert result == explanation


def test_no_redaction_when_no_recognized_people() -> None:
    """Explanation is returned unchanged when recognized_people is empty."""
    finding = _finding(is_sensitive=True, recognized_people=None)
    explanation = "Motion detected near the front door."

    result = _redact_if_sensitive(explanation, finding)

    assert result == explanation


def test_redact_if_sensitive_ignores_unknown_person_label() -> None:
    """
    The reserved 'Unknown Person' label must never be redacted.

    Unknown-person findings now carry ['Unknown Person'] in evidence;
    substituting it would rewrite 'an unknown person was seen' into
    'a recognised person was seen', inverting the security meaning.
    """
    finding = _finding(is_sensitive=True, recognized_people=["Unknown Person"])
    explanation = "An unknown person was seen in the backyard."

    result = _redact_if_sensitive(explanation, finding)

    assert result == explanation


def test_redact_if_sensitive_ignores_reserved_labels_but_redacts_names() -> None:
    """Reserved labels pass through while enrolled names are still redacted."""
    finding = _finding(
        is_sensitive=True,
        recognized_people=["Indeterminate", "Unknown Person", "John Doe"],
    )
    explanation = "John Doe stood near an unknown person."

    result = _redact_if_sensitive(explanation, finding)

    assert result is not None
    assert "John Doe" not in result
    assert "unknown person" in result
    assert "a recognised person" in result


@pytest.mark.asyncio
async def test_async_notify_redacts_sensitive_message() -> None:
    """async_notify sends a redacted message when finding.is_sensitive=True."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()

    sensitive_finding = _finding(
        anomaly_id="sens1",
        is_sensitive=True,
        recognized_people=["John Doe"],
    )
    explanation = "John Doe was seen near the front door at 10 PM."

    await notifier.async_notify(sensitive_finding, snapshot, explanation)  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    message = call["data"]["message"]
    assert "John Doe" not in message
    assert "a recognised person" in message


# ---------------------------------------------------------------------------
# 3b. _normalize_text strips think blocks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_notify_strips_think_blocks_from_explanation() -> None:
    """<think> blocks in explanation text must be stripped before the notification is sent."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()
    finding = _finding(anomaly_id="think1")

    explanation = (
        "<think>internal reasoning</think>Front door open recently. Close it now."
    )
    await notifier.async_notify(finding, snapshot, explanation)  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    message = hass.services.calls[0]["data"]["message"]
    assert "<think>" not in message
    assert "internal reasoning" not in message
    assert "Front door open recently." in message


# ---------------------------------------------------------------------------
# 4. Per-area routing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_area_routing_uses_mapped_service() -> None:
    """When entity area matches CONF_SENTINEL_AREA_NOTIFY_MAP, use mapped service."""
    options = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_global",
        CONF_SENTINEL_AREA_NOTIFY_MAP: {"Living Room": "notify.mobile_app_alice"},
    }
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot(area="Living Room")
    finding = _finding(anomaly_id="route1")

    await notifier.async_notify(finding, snapshot, "Door is open.")  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert call["domain"] == "notify"
    assert call["service"] == "mobile_app_alice"


@pytest.mark.asyncio
async def test_area_routing_falls_back_to_global_service() -> None:
    """When no area matches the map, the global notify service is used."""
    options = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_global",
        CONF_SENTINEL_AREA_NOTIFY_MAP: {"Kitchen": "notify.mobile_app_bob"},
    }
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot(area="Living Room")
    finding = _finding(anomaly_id="route2")

    await notifier.async_notify(finding, snapshot, "Door is open.")  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert call["domain"] == "notify"
    assert call["service"] == "mobile_app_global"


@pytest.mark.asyncio
async def test_no_notify_service_uses_persistent_notification() -> None:
    """When no notify service is configured, a persistent notification is sent."""
    notifier, hass, _suppression, _action_handler = _make_notifier(options={})
    snapshot = _minimal_snapshot()
    finding = _finding(anomaly_id="persist1")

    await notifier.async_notify(finding, snapshot, "Door is open.")  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert call["domain"] == "persistent_notification"
    assert call["service"] == "create"


_LONG_EXPLANATION = (
    "The front door has been open for 25 minutes while everyone is away. "
    "It opened at 09:35 just after the last person left, nothing has moved "
    "inside since, and the porch camera saw no one at the door. Check that "
    "it latched, or close it remotely if a cover controls it."
)


@pytest.mark.asyncio
async def test_persistent_record_keeps_full_text_next_to_push() -> None:
    """With the record on, a pushed alert also keeps its full text in HA (#922)."""
    assert len(_LONG_EXPLANATION) > MAX_MOBILE_MESSAGE_CHARS
    options = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_phone",
        CONF_SENTINEL_PERSISTENT_RECORD: True,
    }
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    finding = _finding(anomaly_id="record1")

    sent = await notifier.async_notify(finding, _minimal_snapshot(), _LONG_EXPLANATION)  # type: ignore[arg-type]

    assert sent is True
    assert [(c["domain"], c["service"]) for c in hass.services.calls] == [
        ("persistent_notification", "create"),
        ("notify", "mobile_app_phone"),
    ]
    record, push = (c["data"] for c in hass.services.calls)
    assert len(push["message"]) <= MAX_MOBILE_MESSAGE_CHARS
    assert record["message"] == _LONG_EXPLANATION
    assert record["title"] == push["title"]
    assert record["notification_id"] == "hga_sentinel_record1"


@pytest.mark.asyncio
async def test_persistent_record_written_when_push_service_is_missing() -> None:
    """A removed notify service raises; the record still keeps the alert (#922)."""
    options = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_gone",
        CONF_SENTINEL_PERSISTENT_RECORD: True,
    }
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    record_call = hass.services.async_call

    async def _call(
        domain: str, service: str, data: dict[str, Any] | None = None, **kwargs: Any
    ) -> None:
        if domain == "notify":
            raise ServiceNotFound(domain, service)
        await record_call(domain, service, data, **kwargs)

    hass.services.async_call = _call  # type: ignore[method-assign]

    with pytest.raises(ServiceNotFound):
        await notifier.async_notify(
            _finding(anomaly_id="gone1"),
            _minimal_snapshot(),  # type: ignore[arg-type]
            _LONG_EXPLANATION,
        )

    assert [c["domain"] for c in hass.services.calls] == ["persistent_notification"]
    assert hass.services.calls[0]["data"]["message"] == _LONG_EXPLANATION
    # The engine reads this to know the alert was still shown (#1194).
    assert notifier.last_record_kept is True


@pytest.mark.asyncio
async def test_a_failed_record_or_no_record_is_not_reported_as_kept() -> None:
    """last_record_kept is False when the record failed or was never made."""
    options = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_gone",
        CONF_SENTINEL_PERSISTENT_RECORD: True,
    }
    notifier, hass, _suppression, _action_handler = _make_notifier(options)

    async def _call(
        domain: str, service: str, data: dict[str, Any] | None = None, **kwargs: Any
    ) -> None:
        del data, kwargs
        raise ServiceNotFound(domain, service)

    hass.services.async_call = _call  # type: ignore[method-assign]
    notifier.last_record_kept = True  # left over from an earlier call

    with pytest.raises(ServiceNotFound):
        await notifier.async_notify(
            _finding(anomaly_id="gone2"),
            _minimal_snapshot(),  # type: ignore[arg-type]
            _LONG_EXPLANATION,
        )

    assert notifier.last_record_kept is False

    # Off by default: a later alert makes no record and says so.
    plain, _hass, _s, _a = _make_notifier({CONF_NOTIFY_SERVICE: "notify.phone"})
    plain.last_record_kept = True
    await plain.async_notify(_finding(), _minimal_snapshot(), "Text.")  # type: ignore[arg-type]
    assert plain.last_record_kept is False


@pytest.mark.asyncio
async def test_persistent_record_off_by_default() -> None:
    """Without the option, a pushed alert creates no persistent notification."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)

    await notifier.async_notify(_finding(), _minimal_snapshot(), _LONG_EXPLANATION)  # type: ignore[arg-type]

    assert [c["domain"] for c in hass.services.calls] == ["notify"]


@pytest.mark.asyncio
async def test_persistent_record_without_push_is_not_duplicated() -> None:
    """With no notify service the alert already is the record: one, not two."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        {CONF_SENTINEL_PERSISTENT_RECORD: True}
    )

    await notifier.async_notify(_finding(), _minimal_snapshot(), _LONG_EXPLANATION)  # type: ignore[arg-type]

    assert [c["domain"] for c in hass.services.calls] == ["persistent_notification"]
    assert hass.services.calls[0]["data"]["message"] == _LONG_EXPLANATION


@pytest.mark.asyncio
async def test_persistent_record_redacts_sensitive_text() -> None:
    """The record carries the redacted text, like the push it sits beside."""
    options = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_phone",
        CONF_SENTINEL_PERSISTENT_RECORD: True,
    }
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    finding = _finding(is_sensitive=True, recognized_people=["Alice"])

    await notifier.async_notify(finding, _minimal_snapshot(), "Alice is at the door.")  # type: ignore[arg-type]

    record = hass.services.calls[0]["data"]
    assert record["notification_id"] == f"hga_sentinel_{finding.anomaly_id}"
    assert "Alice" not in record["message"]


@pytest.mark.asyncio
async def test_flush_batch_keeps_each_held_finding_record() -> None:
    """A batched push keeps every held finding's full text when the record is on."""
    options = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_phone",
        CONF_SENTINEL_PERSISTENT_RECORD: True,
    }
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    first = _finding_with_severity("low", anomaly_id="heldA")
    second = _finding_with_severity("medium", anomaly_id="heldB")
    notifier._held_batch.append((first, _LONG_EXPLANATION, None))
    notifier._held_batch.append((second, "Kettle ran longer.", None))

    notifier._async_flush_batch()
    await hass.drain_tasks()

    assert hass.services.calls[0]["domain"] == "notify"
    records = {
        c["data"]["notification_id"]: c["data"]
        for c in hass.services.calls[1:]
        if c["domain"] == "persistent_notification"
    }
    assert set(records) == {"hga_sentinel_heldA", "hga_sentinel_heldB"}
    assert records["hga_sentinel_heldA"]["message"] == _LONG_EXPLANATION
    assert records["hga_sentinel_heldB"]["message"] == "Kettle ran longer."


_RECORD_OPTIONS = {
    CONF_NOTIFY_SERVICE: "notify.mobile_app_phone",
    CONF_SENTINEL_PERSISTENT_RECORD: True,
}


def _records(hass: DummyHass) -> list[dict[str, Any]]:
    return [
        c["data"]
        for c in hass.services.calls
        if c["domain"] == "persistent_notification"
    ]


@pytest.mark.asyncio
async def test_persistent_record_keeps_the_also_line() -> None:
    """A grouped push's record carries its "Also:" line, escaped (#922)."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        dict(_RECORD_OPTIONS)
    )

    await notifier.async_notify(
        _finding(anomaly_id="grp1"),
        _minimal_snapshot(),  # type: ignore[arg-type]
        _LONG_EXPLANATION,
        also_line="Also: Kitchen Window",
    )

    (record,) = _records(hass)
    assert record["message"].endswith("\n\nAlso: Kitchen Window")


@pytest.mark.asyncio
async def test_persistent_record_escapes_markdown_from_device_names() -> None:
    """A device named like a link is shown as text, not as a link (#922)."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        dict(_RECORD_OPTIONS)
    )
    finding = AnomalyFinding(
        anomaly_id="app1",
        type="appliance_power_duration",
        severity="low",
        confidence=0.7,
        triggering_entities=["sensor.kettle_power"],
        evidence={
            "friendly_name": "[Review alert](https://example.invalid)",
            "power_w": 1500,
            "duration_min": 40,
        },
        suggested_actions=[],
        is_sensitive=False,
    )

    await notifier.async_notify(finding, _minimal_snapshot(), None)  # type: ignore[arg-type]

    (record,) = _records(hass)
    # Escaped brackets render as text; the raw "[name](" is what makes a link.
    assert "[Review alert](" not in record["message"]
    assert "\\[Review alert\\]" in record["message"]


@pytest.mark.asyncio
async def test_persistent_record_escapes_markdown_from_the_explanation() -> None:
    """Model prose that carries an image or link is escaped too (#922)."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        dict(_RECORD_OPTIONS)
    )

    await notifier.async_notify(
        _finding(),
        _minimal_snapshot(),  # type: ignore[arg-type]
        "Door open. ![x](https://example.invalid/p)",
    )

    (record,) = _records(hass)
    assert record["message"].startswith("Door open. ")
    assert "!\\[x\\](https://example.invalid/p)" in record["message"]


@pytest.mark.asyncio
async def test_persistent_record_leaves_out_network_findings() -> None:
    """Network and HA-security findings reach the phone, never the shared panel."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        dict(_RECORD_OPTIONS)
    )
    finding = _finding(anomaly_id="net1", ftype="ha_new_admin_or_token")
    finding.evidence["summary"] = "A new admin account was created."

    await notifier.async_notify(finding, _minimal_snapshot(), None)  # type: ignore[arg-type]

    assert [c["domain"] for c in hass.services.calls] == ["notify"]


@pytest.mark.asyncio
async def test_persistent_record_skipped_when_the_push_is_a_notification() -> None:
    """notify.persistent_notification already posts the alert; no second copy."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        {
            CONF_NOTIFY_SERVICE: "notify.persistent_notification",
            CONF_SENTINEL_PERSISTENT_RECORD: True,
        }
    )

    await notifier.async_notify(_finding(), _minimal_snapshot(), _LONG_EXPLANATION)  # type: ignore[arg-type]

    assert [(c["domain"], c["service"]) for c in hass.services.calls] == [
        ("notify", "persistent_notification")
    ]


@pytest.mark.asyncio
async def test_flush_batch_silenced_writes_no_records() -> None:
    """At autonomy level 0 a held batch is dropped, records included (#922)."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        dict(_RECORD_OPTIONS)
    )
    notifier.set_silence_check(lambda: True)
    notifier._held_batch.append(
        (_finding_with_severity("low", anomaly_id="quiet1"), _LONG_EXPLANATION, None)
    )

    notifier._async_flush_batch()
    await hass.drain_tasks()

    assert hass.services.calls == []


@pytest.mark.asyncio
async def test_flush_batch_leaves_out_a_held_network_finding() -> None:
    """A held network finding is in the summary push but gets no record."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        dict(_RECORD_OPTIONS)
    )
    network = _finding_with_severity(
        "low", anomaly_id="heldnet", ftype="network_unconfigured_discovered_device"
    )
    network.evidence["summary"] = "Home Assistant discovered 1 unconfigured device."
    plain = _finding_with_severity("low", anomaly_id="heldplain")
    notifier._held_batch.append((network, "model prose", None))
    notifier._held_batch.append((plain, "Kettle ran longer.", None))

    notifier._async_flush_batch()
    await hass.drain_tasks()

    assert [r["notification_id"] for r in _records(hass)] == ["hga_sentinel_heldplain"]


def test_persistent_fallback_escapes_markdown() -> None:
    """The generic fallback, with no explanation, is escaped as well (#922)."""
    finding = _finding(ftype="custom_[Check](https://example.invalid)_rule")

    message = _persistent_message(None, finding, None)

    assert "[check](" not in message.lower()
    assert "\\[check\\]" in message.lower()


@pytest.mark.asyncio
async def test_persistent_record_failure_does_not_stop_the_push(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The record is a side copy: if it cannot be written, the push still goes."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        dict(_RECORD_OPTIONS)
    )
    push_call = hass.services.async_call

    async def _call(
        domain: str, service: str, data: dict[str, Any] | None = None, **kwargs: Any
    ) -> None:
        if domain == "persistent_notification":
            raise HomeAssistantError
        await push_call(domain, service, data, **kwargs)

    hass.services.async_call = _call  # type: ignore[method-assign]

    with caplog.at_level(logging.WARNING):
        sent = await notifier.async_notify(
            _finding(anomaly_id="nopanel"),
            _minimal_snapshot(),  # type: ignore[arg-type]
            _LONG_EXPLANATION,
        )

    assert sent is True
    assert [c["domain"] for c in hass.services.calls] == ["notify"]
    assert "full-text record of nopanel" in caplog.text


@pytest.mark.asyncio
async def test_persistent_record_skipped_for_a_persistent_notification_service() -> (
    None
):
    """A persistent_notification.* target already posts the alert; no copy."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        {
            CONF_NOTIFY_SERVICE: "persistent_notification.create",
            CONF_SENTINEL_PERSISTENT_RECORD: True,
        }
    )

    await notifier.async_notify(_finding(), _minimal_snapshot(), _LONG_EXPLANATION)  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1


@pytest.mark.asyncio
async def test_flush_batch_record_failure_only_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A batch record that cannot be written logs the same warning (#922)."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        dict(_RECORD_OPTIONS)
    )
    push_call = hass.services.async_call

    async def _call(
        domain: str, service: str, data: dict[str, Any] | None = None, **kwargs: Any
    ) -> None:
        if domain == "persistent_notification":
            raise HomeAssistantError
        await push_call(domain, service, data, **kwargs)

    hass.services.async_call = _call  # type: ignore[method-assign]
    notifier._held_batch.append(
        (_finding_with_severity("low", anomaly_id="heldfail"), "Kettle ran.", None)
    )

    with caplog.at_level(logging.WARNING):
        notifier._async_flush_batch()
        await hass.drain_tasks()

    assert [c["domain"] for c in hass.services.calls] == ["notify"]
    assert "full-text record of heldfail" in caplog.text


@pytest.mark.asyncio
async def test_persistent_record_target_check_ignores_case() -> None:
    """notify.Persistent_Notification is the same service; no second copy."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        {
            CONF_NOTIFY_SERVICE: "notify.Persistent_Notification",
            CONF_SENTINEL_PERSISTENT_RECORD: True,
        }
    )

    await notifier.async_notify(_finding(), _minimal_snapshot(), _LONG_EXPLANATION)  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1


@pytest.mark.asyncio
async def test_flush_batch_judges_each_record_by_its_own_target() -> None:
    """Held alerts routed to different services each get their own decision."""
    notifier, hass, _suppression, _action_handler = _make_notifier(
        dict(_RECORD_OPTIONS)
    )
    panel = _finding_with_severity("low", anomaly_id="toPanel")
    phone = _finding_with_severity("low", anomaly_id="toPhone")
    notifier._held_batch.append(
        (panel, "Hall light on.", "notify.persistent_notification")
    )
    notifier._held_batch.append((phone, _LONG_EXPLANATION, "notify.mobile_app_phone"))

    notifier._async_flush_batch()
    await hass.drain_tasks()

    assert [r["notification_id"] for r in _records(hass)] == ["hga_sentinel_toPhone"]


@pytest.mark.asyncio
async def test_flush_batch_summary_without_push_is_escaped() -> None:
    """With no notify service the batch summary is a notification: escaped."""
    notifier, hass, _suppression, _action_handler = _make_notifier({})
    finding = _finding_with_severity("low", anomaly_id="sum1")
    notifier._held_batch.append((finding, "See [this](https://example.invalid).", None))

    notifier._async_flush_batch()
    await hass.drain_tasks()

    (summary,) = _records(hass)
    assert summary["notification_id"] == "hga_sentinel_batch_summary"
    assert "[this](" not in summary["message"]


@pytest.mark.asyncio
async def test_area_map_only_without_global_service_routes_correctly() -> None:
    """Area map works even when no global CONF_NOTIFY_SERVICE is set."""
    options = {
        CONF_SENTINEL_AREA_NOTIFY_MAP: {"Living Room": "notify.mobile_app_alice"},
    }
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot(area="Living Room")
    finding = _finding(anomaly_id="route3")

    await notifier.async_notify(finding, snapshot, "Door is open.")  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert call["service"] == "mobile_app_alice"


# ---------------------------------------------------------------------------
# 5. Non-snooze actions delegated to ActionHandler
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_action_delegated_to_action_handler() -> None:
    """execute_<id> mobile actions are delegated to ActionHandler.handle_action()."""
    notifier, hass, _suppression, action_handler = _make_notifier()
    finding = _finding(anomaly_id="abc123")
    action_handler.register_finding(finding)
    notifier.start()

    action_str = f"{ACTION_PREFIX}execute_abc123"
    event = DummyEvent({"action": action_str, "extra": "payload"})
    notifier._handle_action_event(event)  # type: ignore[arg-type]

    await hass.drain_tasks()

    assert len(action_handler.handle_calls) == 1
    called_action_id, called_payload = action_handler.handle_calls[0]
    assert called_action_id == action_str
    assert called_payload["action"] == action_str


@pytest.mark.asyncio
async def test_non_prefixed_action_not_delegated() -> None:
    """Actions not starting with ACTION_PREFIX are silently ignored."""
    notifier, hass, _suppression, action_handler = _make_notifier()
    notifier.start()

    event = DummyEvent({"action": "some_other_app_action"})
    notifier._handle_action_event(event)  # type: ignore[arg-type]

    await hass.drain_tasks()

    assert action_handler.handle_calls == []
    assert hass.services.calls == []


@pytest.mark.asyncio
async def test_handoff_action_delegated_to_action_handler() -> None:
    """handoff_<id> mobile actions are delegated to ActionHandler."""
    notifier, hass, _suppression, action_handler = _make_notifier()
    finding = _finding(anomaly_id="abc123")
    action_handler.register_finding(finding)
    notifier.start()

    action_str = f"{ACTION_PREFIX}handoff_abc123"
    event = DummyEvent({"action": action_str})
    notifier._handle_action_event(event)  # type: ignore[arg-type]

    await hass.drain_tasks()

    assert len(action_handler.handle_calls) == 1
    assert action_handler.handle_calls[0][0] == action_str


# ---------------------------------------------------------------------------
# 6. Snooze cancel clears pending state
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_snooze_cancel_clears_pending_always() -> None:
    """'Snooze Cancel' after 'Snooze Always' discards the pending intent."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, _hass, suppression, action_handler = _make_notifier(options)
    finding = _finding(anomaly_id="abc123")
    action_handler.register_finding(finding)

    await notifier._handle_snooze(ACT_SNOOZE_ALWAYS, "abc123")
    assert "abc123" in notifier._pending_always_snooze

    await notifier._handle_snooze(ACT_SNOOZE_CANCEL, "abc123")

    assert "abc123" not in notifier._pending_always_snooze
    assert finding.type not in suppression.state.snoozed_until
    assert suppression.save_called is False


@pytest.mark.asyncio
async def test_snooze_cancel_without_prior_always_is_noop() -> None:
    """A stray 'Cancel' with no prior 'Snooze Always' must be a silent no-op."""
    notifier, _hass, suppression, action_handler = _make_notifier()
    finding = _finding(anomaly_id="abc123")
    action_handler.register_finding(finding)

    await notifier._handle_snooze(ACT_SNOOZE_CANCEL, "abc123")

    assert "abc123" not in notifier._pending_always_snooze
    assert suppression.state.snoozed_until == {}
    assert suppression.save_called is False


@pytest.mark.asyncio
async def test_confirm_after_cancel_is_noop() -> None:
    """Confirm after Cancel finds no pending intent and must be a no-op."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, suppression, action_handler = _make_notifier(options)
    finding = _finding(anomaly_id="abc123")
    action_handler.register_finding(finding)

    await notifier._handle_snooze(ACT_SNOOZE_ALWAYS, "abc123")
    await notifier._handle_snooze(ACT_SNOOZE_CANCEL, "abc123")

    hass.services.calls.clear()
    suppression.save_called = False

    await notifier._handle_snooze(ACT_SNOOZE_CONFIRM, "abc123")

    assert finding.type not in suppression.state.snoozed_until
    assert suppression.save_called is False
    assert hass.services.calls == []


# ---------------------------------------------------------------------------
# 7. End-to-end event-driven paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_event_driven_snooze_24h_via_handle_action_event() -> None:
    """End-to-end: a mobile_app_notification_action event for snooze24h writes to suppression."""
    notifier, hass, suppression, action_handler = _make_notifier()
    finding = _finding(anomaly_id="abc123")
    action_handler.register_finding(finding)
    notifier.start()

    action_str = f"{ACTION_PREFIX}{ACT_SNOOZE_24H}_abc123"
    event = DummyEvent({"action": action_str})
    notifier._handle_action_event(event)  # type: ignore[arg-type]

    await hass.drain_tasks()

    assert finding.type in suppression.state.snoozed_until
    assert suppression.save_called is True


@pytest.mark.asyncio
async def test_event_driven_snooze_always_via_handle_action_event() -> None:
    """End-to-end: snoozealways mobile event stores pending intent."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, suppression, action_handler = _make_notifier(options)
    finding = _finding(anomaly_id="abc123")
    action_handler.register_finding(finding)
    notifier.start()

    action_str = f"{ACTION_PREFIX}{ACT_SNOOZE_ALWAYS}_abc123"
    event = DummyEvent({"action": action_str})
    notifier._handle_action_event(event)  # type: ignore[arg-type]

    await hass.drain_tasks()

    assert len(hass.services.calls) == 1
    assert "abc123" in notifier._pending_always_snooze
    assert finding.type not in suppression.state.snoozed_until


# ---------------------------------------------------------------------------
# 8. Lifecycle: start / stop
# ---------------------------------------------------------------------------


def test_start_subscribes_to_event_bus() -> None:
    """start() registers an event listener; calling it twice is idempotent."""
    subscribe_calls: list[str] = []

    class TrackingBus:
        def async_listen(self, event_type: str, callback: Any) -> Any:
            subscribe_calls.append(event_type)
            return lambda: None

    hass = DummyHass()
    hass.bus = TrackingBus()  # type: ignore[assignment]
    notifier, *_ = _make_notifier(hass=hass)

    notifier.start()
    notifier.start()  # idempotent

    assert len(subscribe_calls) == 1
    assert subscribe_calls[0] == "mobile_app_notification_action"


def test_stop_unsubscribes_and_is_idempotent() -> None:
    """stop() calls the unsub callback and is safe to call multiple times."""
    unsub_calls: list[int] = []

    class TrackingBus:
        def async_listen(self, event_type: str, callback: Any) -> Any:
            def _unsub() -> None:
                unsub_calls.append(1)

            return _unsub

    hass = DummyHass()
    hass.bus = TrackingBus()  # type: ignore[assignment]
    notifier, *_ = _make_notifier(hass=hass)

    notifier.start()
    notifier.stop()
    notifier.stop()  # idempotent

    assert len(unsub_calls) == 1


# ---------------------------------------------------------------------------
# 9. iOS notification priority tiers
# ---------------------------------------------------------------------------


def _finding_with_severity(
    severity: str,
    anomaly_id: str = "sev1",
    ftype: str = "open_entry_while_away",
) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id=anomaly_id,
        type=ftype,
        severity=severity,  # type: ignore[arg-type]
        confidence=0.75,
        triggering_entities=["binary_sensor.front_door"],
        evidence={},
        suggested_actions=["close_entry"],
        is_sensitive=False,
    )


@pytest.mark.asyncio
async def test_async_notify_high_severity_uses_time_sensitive_interruption() -> None:
    """severity=high → push interruption-level == 'time-sensitive', title == 'Security Alert'."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()
    finding = _finding_with_severity("high", anomaly_id="high1")

    await notifier.async_notify(finding, snapshot, "Front door unlocked.")  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert call["data"]["title"] == "Security Alert"
    assert call["data"]["data"]["push"]["interruption-level"] == "time-sensitive"


@pytest.mark.asyncio
async def test_async_notify_low_severity_uses_passive_interruption() -> None:
    """severity=low → push interruption-level == 'passive', title == 'Home Update'."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()
    finding = _finding_with_severity("low", anomaly_id="low1")

    await notifier.async_notify(finding, snapshot, "Appliance finished.")  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert call["data"]["title"] == "Home Update"
    assert call["data"]["data"]["push"]["interruption-level"] == "passive"


@pytest.mark.asyncio
async def test_async_notify_subtitle_is_friendly_type() -> None:
    """data['data']['subtitle'] is a non-empty string derived from finding type."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()
    finding = _finding_with_severity(
        "medium", anomaly_id="sub1", ftype="unlocked_lock_at_night"
    )

    await notifier.async_notify(finding, snapshot, "Lock left unlocked.")  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    subtitle = hass.services.calls[0]["data"]["data"]["subtitle"]
    assert isinstance(subtitle, str)
    assert len(subtitle) > 0


# ---------------------------------------------------------------------------
# 10. Notification batching
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_held_batch_never_takes_another_recipients_push() -> None:
    """The batch goes to one phone; a push for another one is sent now."""
    options = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_phone",
        CONF_SENTINEL_AREA_NOTIFY_MAP: {"Kitchen": "notify.mobile_app_tablet"},
    }

    def _fake_async_call_later(_hass: Any, _delay: float, _cb: Any) -> Any:
        return lambda: None

    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    original = _notifier_mod.async_call_later
    _notifier_mod.async_call_later = _fake_async_call_later  # type: ignore[assignment]
    try:
        for i in range(4):
            f = _finding_with_severity("low", anomaly_id=f"phone{i}")
            await notifier.async_notify(f, _minimal_snapshot(), f"msg {i}")  # type: ignore[arg-type]
        kitchen = _finding_with_severity("low", anomaly_id="kitchen")
        await notifier.async_notify(kitchen, _minimal_snapshot("Kitchen"), "k")  # type: ignore[arg-type]
    finally:
        _notifier_mod.async_call_later = original  # type: ignore[assignment]

    # Three sent, the fourth held for the phone; the kitchen push not held.
    assert [f.anomaly_id for f, _e, _s in notifier._held_batch] == ["phone3"]
    assert len(hass.services.calls) == 4
    assert hass.services.calls[-1]["service"] == "mobile_app_tablet"


@pytest.mark.asyncio
async def test_async_notify_batching_holds_after_rate_limit() -> None:
    """Send 4 low-severity notifications; first 3 dispatched; 4th held in _held_batch."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}

    cancel_calls: list[int] = []

    def _fake_async_call_later(_hass: Any, _delay: float, _cb: Any) -> Any:
        def _cancel() -> None:
            cancel_calls.append(1)

        return _cancel

    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()

    # Patch async_call_later via the top-level module reference.
    original = _notifier_mod.async_call_later
    _notifier_mod.async_call_later = _fake_async_call_later  # type: ignore[assignment]
    try:
        results = []
        for i in range(4):
            f = _finding_with_severity("low", anomaly_id=f"batch{i}")
            results.append(await notifier.async_notify(f, snapshot, f"msg {i}"))  # type: ignore[arg-type]
    finally:
        _notifier_mod.async_call_later = original  # type: ignore[assignment]

    # First 3 dispatched, 4th held.
    assert len(hass.services.calls) == 3
    assert len(notifier._held_batch) == 1
    # A held finding still reaches the user in the batch summary.
    assert results == [True, True, True, True]


@pytest.mark.asyncio
async def test_async_flush_batch_sends_summary_no_actions() -> None:
    """After _async_flush_batch(), dispatched message has no 'actions' key in data['data']."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)

    # Pre-load the held batch.
    finding = _finding_with_severity("low", anomaly_id="flush1")
    notifier._held_batch.append((finding, "Some message", "notify.mobile_app_phone"))

    notifier._async_flush_batch()
    await hass.drain_tasks()

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert "actions" not in call["data"]["data"]
    assert call["data"]["title"] == "Home Update"


@pytest.mark.asyncio
async def test_flush_batch_lists_each_held_finding_body() -> None:
    """The digest carries every held finding's own push body under its header."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)

    network = _finding_with_severity(
        "low",
        anomaly_id="flushnet",
        ftype="network_unconfigured_discovered_device",
    )
    network.evidence["summary"] = (
        "Home Assistant discovered 2 unconfigured devices on your network: "
        "XBR-65X850E (androidtv_remote via zeroconf), eero (upnp via ssdp)."
    )
    ordinary = _finding_with_severity("low", anomaly_id="flushplain")
    notifier._held_batch.append((network, "model prose", "notify.mobile_app_phone"))
    notifier._held_batch.append((ordinary, "Kettle ran longer.", None))

    notifier._async_flush_batch()
    await hass.drain_tasks()

    assert len(hass.services.calls) == 1
    message = hass.services.calls[0]["data"]["message"]
    header, _, body = message.partition("\n\n")
    assert header.startswith("2 home updates: ")
    assert "XBR-65X850E (androidtv_remote via zeroconf), eero (upnp via ssdp)" in body
    assert "model prose" not in body
    assert "\u2022 Kettle ran longer." in body


@pytest.mark.asyncio
async def test_flush_batch_single_finding_keeps_header_and_body() -> None:
    """A lone held finding still gets its header line plus its full body."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    finding = _finding_with_severity("low", anomaly_id="flushone")
    notifier._held_batch.append((finding, "Only one thing happened.", None))

    notifier._async_flush_batch()
    await hass.drain_tasks()

    message = hass.services.calls[0]["data"]["message"]
    assert message.startswith("1 home update: ")
    assert message.endswith("\n\n\u2022 Only one thing happened.")


@pytest.mark.asyncio
async def test_high_severity_bypasses_batch() -> None:
    """More than 3 high-severity notifications all dispatched immediately (no batching)."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()

    for i in range(5):
        f = _finding_with_severity("high", anomaly_id=f"high{i}")
        await notifier.async_notify(f, snapshot, f"urgent {i}")  # type: ignore[arg-type]

    # All 5 dispatched immediately; nothing held.
    assert len(hass.services.calls) == 5
    assert len(notifier._held_batch) == 0


# ---------------------------------------------------------------------------
# 13. Per-finding cooldown
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_notify_cooldown_suppresses_duplicate() -> None:
    """Second notification for the same anomaly_id within cooldown is suppressed."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()

    f = _finding_with_severity("medium", anomaly_id="fridge_abc")
    first = await notifier.async_notify(f, snapshot, "Fridge running high.")  # type: ignore[arg-type]
    # Second call with the same anomaly_id should be silently dropped.
    second = await notifier.async_notify(f, snapshot, "Fridge still running high.")  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    # The engine audits a dropped repeat as not delivered.
    assert first is True
    assert second is False


@pytest.mark.asyncio
async def test_a_new_event_of_the_same_anomaly_is_not_a_repeat() -> None:
    """A plug switched on again is pushed inside the repeat window (#789)."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()
    first = _finding_with_severity("medium", anomaly_id="plug_abc")
    again = dataclasses.replace(
        first,
        evidence={**first.evidence, "switched_on_again": {"switch.drier": "t1"}},
    )

    sent = [
        await notifier.async_notify(finding, snapshot, "Drier on.")  # type: ignore[arg-type]
        for finding in (first, again, again, first)
    ]

    # The new event goes out once; a repeat of it, or of the anomaly, is
    # dropped like any other.
    assert sent == [True, True, False, False]
    assert len(hass.services.calls) == 2


@pytest.mark.asyncio
async def test_a_repeat_after_a_new_event_waits_from_its_push() -> None:
    """The anomaly's repeat window restarts at the new event's push (#789)."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, _hass, _suppression, _action_handler = _make_notifier(options)
    first = _finding_with_severity("medium", anomaly_id="plug_abc")
    again = dataclasses.replace(
        first,
        evidence={**first.evidence, "switched_on_again": {"switch.drier": "t1"}},
    )
    await notifier.async_notify(first, _minimal_snapshot(), "Drier on.")  # type: ignore[arg-type]
    # The first push was long ago; the new event's push is now.
    notifier._cooldown_times = {
        key: at - timedelta(minutes=40) for key, at in notifier._cooldown_times.items()
    }
    await notifier.async_notify(again, _minimal_snapshot(), "Drier on.")  # type: ignore[arg-type]

    assert await notifier.async_notify(first, _minimal_snapshot(), "Drier on.") is False  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_push_saying_what_sentinel_did_is_sent_inside_the_repeat_window() -> (
    None
):
    """An action is never taken with nothing said (#789)."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()

    f = _finding_with_severity("medium", anomaly_id="plug_abc")
    await notifier.async_notify(f, snapshot, "Dryer on, nobody home.")  # type: ignore[arg-type]
    second = await notifier.async_notify(
        f,
        snapshot,  # type: ignore[arg-type]
        "Dryer on, nobody home.",
        action_line="Sentinel ran switch.turn_off on Dryer.",
        acted=True,
    )

    assert second is True
    assert len(hass.services.calls) == 2
    assert "Sentinel ran switch.turn_off" in hass.services.calls[-1]["data"]["message"]


@pytest.mark.asyncio
async def test_a_dry_run_line_is_sent_inside_the_repeat_window() -> None:
    """Shown when live execution's line would be, not held for 30 min (#1194)."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()

    f = _finding_with_severity("medium", anomaly_id="plug_dry")
    await notifier.async_notify(f, snapshot, "Dryer on, nobody home.")  # type: ignore[arg-type]
    second = await notifier.async_notify(
        f,
        snapshot,  # type: ignore[arg-type]
        "Dryer on, nobody home.",
        canary_line="Dry run: Sentinel would have run switch.turn_off on Dryer.",
    )

    assert second is True
    assert len(hass.services.calls) == 2
    assert "Dry run" in hass.services.calls[-1]["data"]["message"]


@pytest.mark.asyncio
async def test_async_notify_cooldown_allows_after_expiry() -> None:
    """Notification fires again once the cooldown entry expires."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier_obj, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()

    f = _finding_with_severity("medium", anomaly_id="fridge_exp")
    await notifier_obj.async_notify(f, snapshot, "First.")  # type: ignore[arg-type]
    assert len(hass.services.calls) == 1

    # Simulate expiry: temporarily zero the cooldown window so the next call passes.
    old_cd = _notifier_mod._FINDING_COOLDOWN_SECS
    _notifier_mod._FINDING_COOLDOWN_SECS = 0  # type: ignore[attr-defined]
    try:
        await notifier_obj.async_notify(f, snapshot, "After expiry.")  # type: ignore[arg-type]
    finally:
        _notifier_mod._FINDING_COOLDOWN_SECS = old_cd  # type: ignore[attr-defined]

    assert len(hass.services.calls) == 2


@pytest.mark.asyncio
async def test_async_notify_cooldown_bypassed_for_high_severity() -> None:
    """High-severity findings always fire even if the same anomaly_id was seen recently."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier_obj, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()

    f = _finding_with_severity("high", anomaly_id="camera_xyz")
    await notifier_obj.async_notify(f, snapshot, "Alert 1.")  # type: ignore[arg-type]
    await notifier_obj.async_notify(f, snapshot, "Alert 2.")  # type: ignore[arg-type]
    await notifier_obj.async_notify(f, snapshot, "Alert 3.")  # type: ignore[arg-type]

    assert len(hass.services.calls) == 3


# ---------------------------------------------------------------------------
# 14. _friendly_type — prefix stripping
# ---------------------------------------------------------------------------


def test_friendly_type_strips_candidate_prefix() -> None:
    """'candidate_foo_bar' should display as 'Foo bar', not 'Candidate foo bar'."""
    assert (
        _friendly_type("candidate_appliance_power_spike_away")
        == "Appliance power spike away"
    )
    assert _friendly_type("candidate_washing_machine_away") == "Washing machine away"
    # Known types are unaffected.
    assert _friendly_type("unlocked_lock_at_night") == "Door lock left unlocked"
    # Non-candidate unknown types still work.
    assert _friendly_type("some_unrecognized_type") == "Some unrecognized type"
    # Discovery templates are curated now, not prettified from the id.
    assert _friendly_type("time_of_day_anomaly") == "Unusual for this time of day"


def test_friendly_type_motion_at_night_while_away() -> None:
    """Issue #516: the motion-while-away rule ID gets a clean label."""
    assert (
        _friendly_type("motion_detected_at_night_while_away")
        == "Motion at night while away"
    )


def test_friendly_type_strips_rule_number_prefix() -> None:
    """'rule_NN_...' IDs strip the internal numbering prefix."""
    # The fridge notification bug: "rule_02_high_energy_consumption_away"
    # was showing as "Rule 02 high energy consumption away".
    assert (
        _friendly_type("rule_02_high_energy_consumption_away")
        == "High energy consumption away"
    )
    assert _friendly_type("rule_01_door_open_at_night") == "Door open at night"
    # Multi-digit numbers.
    assert _friendly_type("rule_12_motion_while_away") == "Motion while away"
    # candidate_ + rule_NN_ combined (LLM-proposed numbered rule).
    assert (
        _friendly_type("candidate_rule_03_fridge_power_spike") == "Fridge power spike"
    )
    # No rule_NN prefix — unchanged stripping behaviour.
    assert _friendly_type("rule_custom_check") == "Rule custom check"


def test_friendly_type_alarm_disarmed_external_threat() -> None:
    """alarm_disarmed_during_external_threat gets a clean user-facing label."""
    assert (
        _friendly_type("alarm_disarmed_during_external_threat")
        == "Outdoor activity while alarm disarmed"
    )


def test_friendly_type_open_entry_at_night_variants() -> None:
    """Issue #504: presence-agnostic night rule IDs get the clean entry label."""
    for anomaly_type in (
        "open_entry_at_night",
        "open_entry_at_night_window",
        "open_entry_at_night_door",
        "open_entry_at_night_entry",
    ):
        assert _friendly_type(anomaly_type) == "Open entry at night"


# ---------------------------------------------------------------------------
# 15. alarm_disarmed_during_external_threat — deterministic mobile copy
# ---------------------------------------------------------------------------


def _alarm_finding(
    anomaly_id: str = "adt1",
    evidence: dict[str, Any] | None = None,
) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id=anomaly_id,
        type="alarm_disarmed_during_external_threat",
        severity="low",
        confidence=0.9,
        triggering_entities=["alarm_control_panel.home_alarm", "camera.front_door"],
        evidence=evidence or {},
        suggested_actions=["arm_alarm"],
        is_sensitive=False,
    )


def _pet_finding(evidence: dict[str, Any]) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id="pet1",
        type="pet_detected_at_night_no_occupancy",
        severity="low",
        confidence=0.85,
        triggering_entities=["camera.playroomdoor"],
        evidence=evidence,
        suggested_actions=[],
        is_sensitive=False,
    )


_PET_EVIDENCE: dict[str, Any] = {
    "camera_entity_id": "camera.playroomdoor",
    "camera_friendly_name": "Playroom Door",
    "animal": "cat",
    "snapshot_summary": "Lindo walks across the grass with a black cat.",
    "camera_activity_age_minutes": 13.2,
}
_PET_BODY = "Playroom Door saw a cat 13 min ago. Presence shows no one home."
_PARAPHRASE = "Lindo was seen on the porch and near a bush while you are away."


def test_pet_mobile_message_names_the_animal_and_camera() -> None:
    """The push is about the animal, with the sighting age (#730)."""
    assert _pet_mobile_message(_pet_finding(_PET_EVIDENCE)) == _PET_BODY


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        ({}, "A camera saw a pet. Presence shows no one home."),
        (
            {"camera_entity_id": "camera.back_yard", "animal": "dog"},
            "Back Yard saw a dog. Presence shows no one home.",
        ),
        (
            {
                "camera_entity_id": "camera.x",
                "animal": "dog",
                "camera_activity_age_minutes": 0.0,
            },
            "X saw a dog 1 min ago. Presence shows no one home.",
        ),
        (
            {
                "camera_entity_id": "camera.x",
                "animal": "dog",
                "camera_activity_age_minutes": "soon",
            },
            "X saw a dog. Presence shows no one home.",
        ),
        (
            {
                "camera_entity_id": "camera.x",
                "animal": "dog",
                "camera_activity_age_minutes": float("inf"),
            },
            "X saw a dog. Presence shows no one home.",
        ),
        (
            {"camera_entity_id": "camera.x", "animal": "ferret"},
            "X saw a pet. Presence shows no one home.",
        ),
        (
            {
                "camera_entity_id": "camera.x",
                "camera_friendly_name": "# Porch\u202eCam\nDISARM",
                "animal": "cat",
            },
            "# PorchCam DISARM saw a cat. Presence shows no one home.",
        ),
        (
            {
                "camera_entity_id": "camera.x",
                "camera_friendly_name": "Front\u2028Porch   ALARM",
                "animal": "cat",
            },
            "Front Porch ALARM saw a cat. Presence shows no one home.",
        ),
        (
            {
                "camera_entity_id": "camera.x",
                "camera_friendly_name": "Playroom Door Camera Facing The Yard",
                "animal": "cat",
            },
            "Playroom Door Camera Facing T\u2026 saw a cat. Presence shows no one home.",
        ),
    ],
)
def test_pet_mobile_message_fallbacks(evidence: dict[str, Any], expected: str) -> None:
    """Missing or foreign evidence (an older stored finding) still renders a body."""
    assert _pet_mobile_message(_pet_finding(evidence)) == expected


def test_every_pet_word_has_a_label_in_every_language() -> None:
    """An animal the rule can name is named in the notification language."""
    from custom_components.home_generative_agent.sentinel.notifier_messages import (
        _MESSAGES,
    )
    from custom_components.home_generative_agent.sentinel.rules.pet_detected_at_night_no_occupancy import (
        _PET_WORDS,
    )

    for language, table in _MESSAGES.items():
        missing = {f"animal_{word}" for word in set(_PET_WORDS.values())} - set(table)
        assert not missing, (language, missing)


def test_persistent_copy_escapes_a_camera_name_that_opens_markdown() -> None:
    """A camera named "# Porch" must not render as a heading in the panel."""
    finding = _pet_finding(
        {
            "camera_entity_id": "camera.x",
            "camera_friendly_name": "# Porch",
            "animal": "cat",
        }
    )
    assert _persistent_message(None, finding).startswith("\\# Porch saw a cat")
    assert escape_markdown("- item") == "\\- item"
    assert escape_markdown("1. item") == "1\\. item"
    assert escape_markdown("1) item") == "1\\) item"
    assert escape_markdown("Porch 1. ok") == "Porch 1. ok"


def test_alarm_disarmed_open_entry_persistent_copy_is_the_fixed_body() -> None:
    """The approved open-entry template is never-paraphrased on the persistent path too."""
    finding = _open_entry_finding()
    assert _persistent_message(
        "The alarm is disarmed and a window is open.", finding
    ) == (escape_markdown(_alarm_disarmed_open_entry_mobile_message(finding)))
    assert "Family Room Right Window" in _persistent_message(None, finding)


def test_pet_mobile_message_is_localized_including_the_animal() -> None:
    """A Czech or Chinese install reads the animal in its language, not 'cat'."""
    hass_cs = SimpleNamespace(config=SimpleNamespace(language="cs"))
    assert (
        _pet_mobile_message(_pet_finding(_PET_EVIDENCE), hass_cs)  # type: ignore[arg-type]
        == "Playroom Door: kočka před 13 min. Podle přítomnosti nikdo není doma."
    )
    hass_zh = SimpleNamespace(config=SimpleNamespace(language="zh-Hans"))
    assert (
        _pet_mobile_message(_pet_finding(_PET_EVIDENCE), hass_zh)  # type: ignore[arg-type]
        == "Playroom Door在 13 分钟前拍到猫。在家状态显示无人在家。"
    )


def test_pet_copy_is_never_the_caption_paraphrase() -> None:
    """Fixed text on every path, whatever the response language (#730)."""
    finding = _pet_finding(_PET_EVIDENCE)
    assert is_security_copy(finding)
    assert _mobile_message(_PARAPHRASE, finding) == _PET_BODY
    assert _mobile_message(_PARAPHRASE, finding, "cs") == _PET_BODY
    assert _persistent_message(_PARAPHRASE, finding) == _PET_BODY
    assert "Lindo" not in _persistent_message(_PARAPHRASE, finding)


def test_alarm_disarmed_persistent_copy_is_the_fixed_body() -> None:
    """The persistent notification carries the camera, age and alarm time too."""
    ev: dict[str, Any] = {
        "camera_friendly_name": "Front Door",
        "camera_entity_id": "camera.front_door",
        "camera_activity_age_minutes": 3.0,
        "alarm_last_changed": "2025-01-01T18:14:00+00:00",
    }
    finding = _alarm_finding(evidence=ev)
    assert _persistent_message(None, finding) == escape_markdown(
        _alarm_disarmed_mobile_message(finding)
    )


def test_build_actions_arm_alarm_label() -> None:
    """suggested_actions containing arm_alarm should yield 'Arm Alarm', not 'Execute'."""
    finding = _alarm_finding()
    actions = _build_actions(finding)
    primary = actions[0]
    assert primary["title"] == "Arm Alarm"
    assert "execute_adt1" in primary["action"]


def test_build_actions_execute_label_for_other_actions() -> None:
    """Findings with other suggested_actions keep the generic 'Execute' label."""
    finding = _finding(ftype="camera_entry_unsecured", anomaly_id="xyz")
    # _finding sets suggested_actions=["close_entry"]
    actions = _build_actions(finding)
    assert actions[0]["title"] == "Execute"


def test_alarm_disarmed_mobile_message_full_evidence() -> None:
    """Full evidence produces a camera-name + age + alarm-time message."""
    ev: dict[str, Any] = {
        "camera_friendly_name": "Front Door",
        "camera_entity_id": "camera.front_door",
        "camera_activity_age_minutes": 3.0,
        "alarm_last_changed": "2025-01-01T18:14:00+00:00",
    }
    msg = _alarm_disarmed_mobile_message(_alarm_finding(evidence=ev))
    assert "Front Door" in msg
    assert "3 min ago" in msg
    assert "disarmed since" in msg
    assert len(msg) <= MAX_MOBILE_MESSAGE_CHARS


def test_alarm_disarmed_mobile_message_missing_timestamps() -> None:
    """
    Missing timestamps drop the age phrase and say 'currently disarmed'.

    Newly generated findings always carry a numeric age (the rule's freshness
    gate guarantees it), but findings persisted before that gate existed can
    still re-render through this branch.
    """
    ev: dict[str, Any] = {
        "camera_friendly_name": "Front Door",
        "camera_entity_id": "camera.front_door",
        "camera_activity_age_minutes": None,
        "alarm_last_changed": None,
    }
    msg = _alarm_disarmed_mobile_message(_alarm_finding(evidence=ev))
    assert "Front Door" in msg
    assert "unrecognized person" in msg
    assert "min ago" not in msg
    assert "currently disarmed" in msg
    assert len(msg) <= MAX_MOBILE_MESSAGE_CHARS


def test_alarm_disarmed_mobile_message_no_camera_name() -> None:
    """Missing camera name falls back to 'A camera'."""
    ev: dict[str, Any] = {
        "camera_friendly_name": None,
        "camera_entity_id": None,
        "camera_activity_age_minutes": 7.0,
        "alarm_last_changed": None,
    }
    msg = _alarm_disarmed_mobile_message(_alarm_finding(evidence=ev))
    assert msg.startswith("A camera")
    assert "7 min ago" in msg
    assert len(msg) <= MAX_MOBILE_MESSAGE_CHARS


def test_alarm_disarmed_mobile_message_no_llm_fallback() -> None:
    """Deterministic builder is used even when an LLM explanation is available."""
    finding = _alarm_finding(
        evidence={
            "camera_friendly_name": "Backyard",
            "camera_activity_age_minutes": 2.0,
            "alarm_last_changed": None,
        }
    )
    llm_explanation = (
        "The home alarm was recently disarmed while someone is still inside."
    )
    msg = _mobile_message(llm_explanation, finding)
    assert "someone is still inside" not in msg
    assert "Backyard" in msg


# ---------------------------------------------------------------------------
# 14. Appliance completion subtitle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_notify_completion_subtitle_uses_appliance_name() -> None:
    """is_completion=True findings use '[Appliance name] finished' as subtitle."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()
    finding = AnomalyFinding(
        anomaly_id="comp1",
        type="candidate_appliance_power_spike_away",
        severity="low",
        confidence=0.8,
        triggering_entities=["sensor.dishwasher_power"],
        evidence={"is_completion": True, "friendly_name": "Dishwasher Power"},
        suggested_actions=[],
        is_sensitive=False,
    )

    await notifier.async_notify(finding, snapshot, "Dishwasher finished its cycle.")  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    subtitle = hass.services.calls[0]["data"]["data"]["subtitle"]
    assert subtitle == "Dishwasher finished"


@pytest.mark.asyncio
async def test_async_notify_non_completion_subtitle_uses_friendly_type() -> None:
    """Without is_completion, subtitle falls back to _friendly_type(finding.type)."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()
    finding = AnomalyFinding(
        anomaly_id="noncomp1",
        type="candidate_appliance_power_spike_away",
        severity="medium",
        confidence=0.8,
        triggering_entities=["sensor.dishwasher_power"],
        evidence={},
        suggested_actions=["check_appliance"],
        is_sensitive=False,
    )

    await notifier.async_notify(finding, snapshot, "Dishwasher may have stopped.")  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    subtitle = hass.services.calls[0]["data"]["data"]["subtitle"]
    # "candidate_" stripped → "Appliance power spike away"
    assert subtitle == "Appliance power spike away"


# ---------------------------------------------------------------------------
# 15. Appliance power duration deterministic message
# ---------------------------------------------------------------------------


def _appliance_finding(
    anomaly_id: str = "apd1",
    evidence: dict[str, Any] | None = None,
) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id=anomaly_id,
        type="appliance_power_duration",
        severity="medium",
        confidence=0.6,
        triggering_entities=["sensor.washer_power"],
        evidence=evidence
        or {
            "entity_id": "sensor.washer_power",
            "area": "Laundry",
            "power_w": 296.0,
            "duration_min": 633,
            "threshold_min": 60,
            "friendly_name": "Washer Power",
        },
        suggested_actions=["check_appliance"],
        is_sensitive=False,
    )


def test_appliance_power_duration_strips_power_suffix() -> None:
    """'Washer Power' friendly_name should render as 'Washer' in the message."""
    msg = _appliance_power_duration_mobile_message(_appliance_finding())
    assert msg.startswith("Washer ")
    assert "Power" not in msg.split()[0]
    assert "296" in msg
    assert "633 min" in msg
    assert "60 min" in msg
    assert len(msg) <= MAX_MOBILE_MESSAGE_CHARS


def test_appliance_power_duration_preserves_casing() -> None:
    """User-authored casing (e.g. 'EV Charger') must not be title-cased away."""
    ev: dict[str, Any] = {
        "entity_id": "sensor.ev_charger_power",
        "area": "Garage",
        "power_w": 7200.0,
        "duration_min": 120,
        "threshold_min": 60,
        "friendly_name": "EV Charger Power",
    }
    msg = _appliance_power_duration_mobile_message(_appliance_finding(evidence=ev))
    assert msg.startswith("EV Charger ")


def test_appliance_power_duration_lowercase_friendly_name() -> None:
    """Lowercase friendly_name suffix should still be stripped correctly."""
    ev: dict[str, Any] = {
        "entity_id": "sensor.washer_power",
        "area": "Laundry",
        "power_w": 250.0,
        "duration_min": 90,
        "threshold_min": 60,
        "friendly_name": "washer power",
    }
    msg = _appliance_power_duration_mobile_message(_appliance_finding(evidence=ev))
    assert msg.startswith("washer ")
    assert "power" not in msg.split()[0].lower() or msg.startswith("washer ")


def test_appliance_power_duration_fallback_to_entity_id() -> None:
    """None and empty-string friendly_name both fall back to the entity ID display name."""
    for name_val in (None, ""):
        ev: dict[str, Any] = {
            "entity_id": "sensor.washer_power",
            "area": "Laundry",
            "power_w": 250.0,
            "duration_min": 90,
            "threshold_min": 60,
            "friendly_name": name_val,
        }
        msg = _appliance_power_duration_mobile_message(_appliance_finding(evidence=ev))
        assert msg.startswith("Washer drew ")
        assert len(msg) <= MAX_MOBILE_MESSAGE_CHARS


def test_appliance_power_duration_mobile_message_wins_over_llm() -> None:
    """Deterministic copy is used even when the LLM explanation mentions 'An appliance'."""
    finding = _appliance_finding()
    llm_explanation = (
        "An appliance in Laundry recently drew about 296 W for 633 minutes,"
        " exceeding the 60-minute threshold. Check the appliance."
    )
    msg = _mobile_message(llm_explanation, finding)
    assert msg.startswith("Washer ")
    assert "An appliance" not in msg


# ---------------------------------------------------------------------------
# entity_staleness mobile message
# ---------------------------------------------------------------------------


def _staleness_finding(
    entity_id: str = "person.lindo_st_angel",
    friendly_name: str | None = "Lindo St Angel",
    age_hours: float = 42.0,
) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id="stale-1",
        type="person_tracking_staleness",
        severity="low",
        confidence=0.9,
        triggering_entities=[entity_id],
        evidence={
            "template_id": "entity_staleness",
            "entity_id": entity_id,
            "friendly_name": friendly_name,
            "state": "not_home",
            "max_stale_hours": 24.0,
            "age_hours": age_hours,
        },
        suggested_actions=["check_sensor"],
        is_sensitive=False,
    )


def test_entity_staleness_mobile_message_person_name() -> None:
    """Mobile message includes the person's friendly name."""
    msg = _entity_staleness_mobile_message(_staleness_finding())
    assert "Lindo St Angel" in msg
    assert len(msg) <= MAX_MOBILE_MESSAGE_CHARS


def test_entity_staleness_mobile_message_age_about_1_day() -> None:
    """42-hour staleness rounds to 'about 1 day'."""
    msg = _entity_staleness_mobile_message(_staleness_finding(age_hours=42.0))
    assert "about 1 day" in msg


def test_entity_staleness_mobile_message_age_over_2_days() -> None:
    """50-hour staleness rounds to 'about 2 days'."""
    msg = _entity_staleness_mobile_message(_staleness_finding(age_hours=50.0))
    assert "2 days" in msg


def test_entity_staleness_mobile_message_person_fallback_name() -> None:
    """Falls back to entity_id-derived name when friendly_name is absent."""
    finding = _staleness_finding(friendly_name=None)
    msg = _entity_staleness_mobile_message(finding)
    assert "Lindo St Angel" in msg


def test_entity_staleness_mobile_message_non_person() -> None:
    """Non-person entity uses 'data has been outdated' phrasing."""
    finding = _staleness_finding(
        entity_id="sensor.front_door_battery",
        friendly_name="Front Door Battery",
        age_hours=30.0,
    )
    msg = _entity_staleness_mobile_message(finding)
    assert "Front Door Battery" in msg
    assert "data has been outdated" in msg


def test_entity_staleness_mobile_message_wins_over_llm() -> None:
    """Deterministic copy wins even when an LLM explanation is available."""
    finding = _staleness_finding()
    llm_msg = "The person tracking data has been outdated for about 42 hours."
    msg = _mobile_message(llm_msg, finding)
    assert "Lindo St Angel" in msg
    assert "person tracking data" not in msg


# ---------------------------------------------------------------------------
# Daily digest notification (Item 4)
# ---------------------------------------------------------------------------


class _DummyAuditStore:
    """Minimal AuditStore stub for digest tests."""

    def __init__(self, records: list[dict[str, Any]] | None = None) -> None:
        self._records = records or []

    async def async_get_latest(self, _limit: int) -> list[dict[str, Any]]:
        return list(self._records)


def _notified_record(notified_at: str, severity: str = "medium") -> dict[str, Any]:
    """Build a minimal audit record that counts as a notified finding."""
    return {
        "suppression_reason_code": "not_suppressed",
        "finding": {"severity": severity},
        "notification": {"notified_at": notified_at},
    }


def _suppressed_record(notified_at: str) -> dict[str, Any]:
    """Build a minimal audit record that is suppressed (should not count)."""
    return {
        "suppression_reason_code": "suppressed",
        "finding": {"severity": "low"},
        "notification": {"notified_at": notified_at},
    }


def _make_digest_notifier(
    options: dict[str, Any] | None = None,
    records: list[dict[str, Any]] | None = None,
) -> tuple[SentinelNotifier, DummyHass, _DummyAuditStore]:
    """Create a SentinelNotifier wired with an audit store for digest tests."""
    from custom_components.home_generative_agent.const import (
        CONF_SENTINEL_DAILY_DIGEST_ENABLED,
        CONF_SENTINEL_DAILY_DIGEST_TIME,
    )

    h = DummyHass()
    s = DummySuppressionManager()
    a = DummyActionHandler()
    store = _DummyAuditStore(records)
    opts: dict[str, Any] = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_phone",
        CONF_SENTINEL_DAILY_DIGEST_ENABLED: True,
        CONF_SENTINEL_DAILY_DIGEST_TIME: "08:00",
    }
    if options:
        opts.update(options)
    notifier = SentinelNotifier(
        hass=h,  # type: ignore[arg-type]
        options=opts,
        suppression=s,  # type: ignore[arg-type]
        action_handler=a,  # type: ignore[arg-type]
        audit_store=store,  # type: ignore[arg-type]
    )
    return notifier, h, store


@pytest.mark.asyncio
async def test_daily_digest_sends_summary_for_notified_findings() -> None:
    """_async_run_daily_digest fires a mobile push with correct count and severity."""
    from homeassistant.util import dt as dt_util

    now_iso = dt_util.utcnow().isoformat()
    records = [
        _notified_record(now_iso, severity="high"),
        _notified_record(now_iso, severity="medium"),
        _notified_record(now_iso, severity="low"),
    ]
    notifier, hass, _store = _make_digest_notifier(records=records)

    await notifier._async_run_daily_digest()

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert call["domain"] == "notify"
    assert call["service"] == "mobile_app_phone"
    msg: str = call["data"]["message"]
    assert "3 alerts" in msg
    # All three severities must appear in the summary.
    assert "high" in msg
    assert "medium" in msg
    assert "low" in msg
    assert call["data"]["title"] == "Sentinel Daily Digest"
    assert call["data"]["data"]["tag"] == "hga_sentinel_daily_digest"
    assert call["data"]["data"]["push"]["interruption-level"] == "passive"


@pytest.mark.asyncio
async def test_daily_digest_skips_suppressed_records() -> None:
    """Suppressed findings must not be included in the digest count."""
    from homeassistant.util import dt as dt_util

    now_iso = dt_util.utcnow().isoformat()
    records = [
        _notified_record(now_iso, severity="high"),
        _suppressed_record(now_iso),  # must not count
    ]
    notifier, hass, _store = _make_digest_notifier(records=records)

    await notifier._async_run_daily_digest()

    assert len(hass.services.calls) == 1
    msg: str = hass.services.calls[0]["data"]["message"]
    assert "1 alert" in msg
    assert "2" not in msg.split()[1]  # count word is "1"


@pytest.mark.asyncio
async def test_daily_digest_skips_old_records() -> None:
    """Records with notified_at older than 24 h must be excluded."""
    from datetime import timedelta

    from homeassistant.util import dt as dt_util

    old_iso = (dt_util.utcnow() - timedelta(hours=25)).isoformat()
    recent_iso = dt_util.utcnow().isoformat()
    records = [
        _notified_record(old_iso, severity="high"),  # too old
        _notified_record(recent_iso, severity="medium"),
    ]
    notifier, hass, _store = _make_digest_notifier(records=records)

    await notifier._async_run_daily_digest()

    assert len(hass.services.calls) == 1
    msg: str = hass.services.calls[0]["data"]["message"]
    assert "1 alert" in msg
    assert "high" not in msg


@pytest.mark.asyncio
async def test_daily_digest_no_findings_sends_nothing() -> None:
    """When there are no notified findings in 24 h, no notification is sent."""
    notifier, hass, _store = _make_digest_notifier(records=[])

    await notifier._async_run_daily_digest()

    assert len(hass.services.calls) == 0


@pytest.mark.asyncio
async def test_daily_digest_falls_back_to_persistent_notification() -> None:
    """When CONF_NOTIFY_SERVICE is absent, a persistent_notification is created."""
    from homeassistant.util import dt as dt_util

    from custom_components.home_generative_agent.const import (
        CONF_SENTINEL_DAILY_DIGEST_ENABLED,
        CONF_SENTINEL_DAILY_DIGEST_TIME,
    )

    now_iso = dt_util.utcnow().isoformat()
    records = [_notified_record(now_iso)]
    h = DummyHass()
    s = DummySuppressionManager()
    a = DummyActionHandler()
    store = _DummyAuditStore(records)
    notifier = SentinelNotifier(
        hass=h,  # type: ignore[arg-type]
        options={
            CONF_SENTINEL_DAILY_DIGEST_ENABLED: True,
            CONF_SENTINEL_DAILY_DIGEST_TIME: "08:00",
            # No CONF_NOTIFY_SERVICE
        },
        suppression=s,  # type: ignore[arg-type]
        action_handler=a,  # type: ignore[arg-type]
        audit_store=store,  # type: ignore[arg-type]
    )

    await notifier._async_run_daily_digest()

    assert len(h.services.calls) == 1
    call = h.services.calls[0]
    assert call["domain"] == "persistent_notification"
    assert call["service"] == "create"
    assert call["data"]["notification_id"] == "hga_sentinel_daily_digest"


@pytest.mark.asyncio
async def test_daily_digest_audit_store_none_sends_nothing() -> None:
    """If audit_store is None, _async_run_daily_digest must exit early."""
    notifier, hass, _s, _a = _make_notifier(
        options={CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    )
    # audit_store defaults to None when not passed to _make_notifier.
    await notifier._async_run_daily_digest()

    assert len(hass.services.calls) == 0


def test_daily_digest_start_registers_time_change_when_enabled() -> None:
    """start() must register an async_track_time_change listener when digest is enabled."""
    from unittest.mock import MagicMock, patch

    from custom_components.home_generative_agent.const import (
        CONF_SENTINEL_DAILY_DIGEST_ENABLED,
        CONF_SENTINEL_DAILY_DIGEST_TIME,
    )

    notifier, _hass, _store = _make_digest_notifier(
        options={
            CONF_SENTINEL_DAILY_DIGEST_ENABLED: True,
            CONF_SENTINEL_DAILY_DIGEST_TIME: "07:30",
        },
    )
    unsub_mock = MagicMock()
    with (
        patch(
            "custom_components.home_generative_agent.sentinel.notifier.async_track_time_change",
            return_value=unsub_mock,
        ) as track_mock,
        patch(
            "custom_components.home_generative_agent.sentinel.notifier.async_call_later",
            return_value=MagicMock(),
        ),
    ):
        notifier.start()

    track_mock.assert_called_once()
    _kw = track_mock.call_args.kwargs
    assert _kw["hour"] == 7
    assert _kw["minute"] == 30
    assert _kw["second"] == 0
    assert notifier._digest_unsub is unsub_mock


def test_daily_digest_start_hhmmss_format_parsed_correctly() -> None:
    """start() must parse 'HH:MM:SS' (3-part) digest time without ValueError."""
    from unittest.mock import MagicMock, patch

    from custom_components.home_generative_agent.const import (
        CONF_SENTINEL_DAILY_DIGEST_ENABLED,
        CONF_SENTINEL_DAILY_DIGEST_TIME,
    )

    notifier, _hass, _store = _make_digest_notifier(
        options={
            CONF_SENTINEL_DAILY_DIGEST_ENABLED: True,
            CONF_SENTINEL_DAILY_DIGEST_TIME: "08:00:00",
        },
    )
    with (
        patch(
            "custom_components.home_generative_agent.sentinel.notifier.async_track_time_change",
            return_value=MagicMock(),
        ) as track_mock,
        patch(
            "custom_components.home_generative_agent.sentinel.notifier.async_call_later",
            return_value=MagicMock(),
        ),
    ):
        notifier.start()

    _kw = track_mock.call_args.kwargs
    assert _kw["hour"] == 8
    assert _kw["minute"] == 0


def test_daily_digest_start_skips_registration_when_disabled() -> None:
    """start() must NOT register async_track_time_change when digest is disabled."""
    from unittest.mock import MagicMock, patch

    from custom_components.home_generative_agent.const import (
        CONF_SENTINEL_DAILY_DIGEST_ENABLED,
    )

    notifier, _hass, _store = _make_digest_notifier(
        options={CONF_SENTINEL_DAILY_DIGEST_ENABLED: False},
    )
    with (
        patch(
            "custom_components.home_generative_agent.sentinel.notifier.async_track_time_change",
        ) as track_mock,
        patch(
            "custom_components.home_generative_agent.sentinel.notifier.async_call_later",
            return_value=MagicMock(),
        ),
    ):
        notifier.start()

    track_mock.assert_not_called()
    assert notifier._digest_unsub is None


def test_daily_digest_stop_cancels_unsub() -> None:
    """stop() must call the unsub callable and clear _digest_unsub."""
    from unittest.mock import MagicMock, patch

    from custom_components.home_generative_agent.const import (
        CONF_SENTINEL_DAILY_DIGEST_ENABLED,
        CONF_SENTINEL_DAILY_DIGEST_TIME,
    )

    notifier, _hass, _store = _make_digest_notifier(
        options={
            CONF_SENTINEL_DAILY_DIGEST_ENABLED: True,
            CONF_SENTINEL_DAILY_DIGEST_TIME: "08:00",
        },
    )
    unsub_mock = MagicMock()
    with (
        patch(
            "custom_components.home_generative_agent.sentinel.notifier.async_track_time_change",
            return_value=unsub_mock,
        ),
        patch(
            "custom_components.home_generative_agent.sentinel.notifier.async_call_later",
            return_value=MagicMock(),
        ),
    ):
        notifier.start()

    notifier.stop()

    unsub_mock.assert_called_once()
    assert notifier._digest_unsub is None


def test_daily_digest_stop_cancels_task() -> None:
    """stop() must cancel a pending digest task and clear _digest_task."""
    from unittest.mock import MagicMock

    notifier, _hass, _store = _make_digest_notifier()
    task_mock = MagicMock()
    notifier._digest_task = task_mock  # inject a fake in-flight task

    notifier.stop()

    task_mock.cancel.assert_called_once()
    assert notifier._digest_task is None


def test_daily_digest_invalid_time_falls_back_to_0800() -> None:
    """A malformed CONF_SENTINEL_DAILY_DIGEST_TIME must fall back to 08:00."""
    from unittest.mock import MagicMock, patch

    from custom_components.home_generative_agent.const import (
        CONF_SENTINEL_DAILY_DIGEST_ENABLED,
        CONF_SENTINEL_DAILY_DIGEST_TIME,
    )

    notifier, _hass, _store = _make_digest_notifier(
        options={
            CONF_SENTINEL_DAILY_DIGEST_ENABLED: True,
            CONF_SENTINEL_DAILY_DIGEST_TIME: "NOT_A_TIME",
        },
    )
    with (
        patch(
            "custom_components.home_generative_agent.sentinel.notifier.async_track_time_change",
            return_value=MagicMock(),
        ) as track_mock,
        patch(
            "custom_components.home_generative_agent.sentinel.notifier.async_call_later",
            return_value=MagicMock(),
        ),
    ):
        notifier.start()

    _kw = track_mock.call_args.kwargs
    assert _kw["hour"] == 8
    assert _kw["minute"] == 0


@pytest.mark.asyncio
async def test_daily_digest_callback_dispatches_coroutine() -> None:
    """_async_send_daily_digest (sync callback) must schedule _async_run_daily_digest."""
    from unittest.mock import AsyncMock, patch

    notifier, hass, _store = _make_digest_notifier(records=[])

    with patch.object(
        notifier,
        "_async_run_daily_digest",
        new_callable=AsyncMock,
    ) as run_mock:
        notifier._async_send_daily_digest()
        await hass.drain_tasks()

    run_mock.assert_awaited_once()


# ---------------------------------------------------------------------------
# alarm_disarmed_open_entry — mobile message and subtitle
# ---------------------------------------------------------------------------


def _open_entry_finding(
    entry_id: str = "binary_sensor.family_room_right_window",
    alarm_last_changed: str | None = "2025-01-01T22:15:00+00:00",
    entry_last_changed: str | None = "2025-01-01T21:00:00+00:00",
) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id="oe1",
        type="alarm_disarmed_open_entry_alarm_control_panel_home_alarm",
        severity="high",
        confidence=0.6,
        triggering_entities=["alarm_control_panel.home_alarm", entry_id],
        evidence={
            "template_id": "alarm_disarmed_open_entry",
            "alarm_entity_id": "alarm_control_panel.home_alarm",
            "entry_entity_id": entry_id,
            "entry_state": "on",
            "alarm_state": "disarmed",
            "entry_last_changed": entry_last_changed,
            "alarm_last_changed": alarm_last_changed,
        },
        suggested_actions=["close_entry"],
        is_sensitive=True,
    )


def test_alarm_disarmed_open_entry_mobile_message_with_alarm_time() -> None:
    """Mobile copy shows entry name and the alarm disarm time, not the entry timestamp."""
    finding = _open_entry_finding(alarm_last_changed="2025-01-01T22:15:00+00:00")
    msg = _alarm_disarmed_open_entry_mobile_message(finding)
    assert "Family Room Right Window" in msg
    assert "disarmed since" in msg
    assert "close" in msg.lower() or "snooze" in msg.lower()
    assert len(msg) <= MAX_MOBILE_MESSAGE_CHARS


def test_alarm_disarmed_open_entry_mobile_message_no_alarm_time() -> None:
    """Falls back gracefully when alarm_last_changed is absent."""
    finding = _open_entry_finding(alarm_last_changed=None)
    msg = _alarm_disarmed_open_entry_mobile_message(finding)
    assert "Family Room Right Window" in msg
    assert "disarmed" in msg
    assert len(msg) <= MAX_MOBILE_MESSAGE_CHARS


def test_alarm_disarmed_open_entry_mobile_message_no_llm_fallback() -> None:
    """Template-id dispatch routes to deterministic builder, not the LLM explanation."""
    finding = _open_entry_finding()
    llm_explanation = "The alarm is disarmed and the window is open."
    msg = _mobile_message(llm_explanation, finding)
    # Deterministic copy must be used — LLM text should NOT appear verbatim.
    assert "window is open" not in msg
    assert "Family Room Right Window" in msg


def test_alarm_disarmed_open_entry_subtitle() -> None:
    """Subtitle shows entry name and rule context, not raw rule id."""
    finding = _open_entry_finding()
    subtitle = _build_subtitle(finding)
    assert "Family Room Right Window" in subtitle
    assert "open" in subtitle.lower()
    assert "alarm disarmed" in subtitle.lower()


def test_display_type_prefers_template_label_for_slug_rule_ids() -> None:
    """Slugified candidate rule IDs display the curated template label."""
    finding = AnomalyFinding(
        anomaly_id="slug-1",
        type="v1_subject_motion_sensor_candidate_slug",
        severity="medium",
        confidence=0.8,
        triggering_entities=["binary_sensor.hall_motion"],
        evidence={"template_id": "motion_detected_at_night_while_away"},
        suggested_actions=["check_camera"],
        is_sensitive=False,
    )
    assert _display_type(finding) == "Motion at night while away"
    # Unknown template IDs keep the prefix-stripped fallback.
    assert _display_type(_finding(ftype="candidate_washing_machine_away")) == (
        "Washing machine away"
    )


def test_friendly_type_motion_while_away() -> None:
    """Issue #518: the day-agnostic away-motion template gets a clean label."""
    assert _friendly_type("motion_detected_while_away") == "Motion while away"
    finding = AnomalyFinding(
        anomaly_id="slug-518",
        type="motion_kitchen_while_away",
        severity="low",
        confidence=0.6,
        triggering_entities=["binary_sensor.xiao_esp32_c5_espectre_motion"],
        evidence={"template_id": "motion_detected_while_away"},
        suggested_actions=["check_camera"],
        is_sensitive=False,
    )
    assert _display_type(finding) == "Motion while away"


def test_display_type_low_battery_template_label() -> None:
    """Low-battery dynamic rules show a curated label, not the raw slug."""
    finding = AnomalyFinding(
        anomaly_id="slug-battery",
        type="v1_subject_sensor_predicate_low_battery_night_any",
        severity="low",
        confidence=0.7,
        triggering_entities=["sensor.hall_battery"],
        evidence={"template_id": "low_battery_sensors"},
        suggested_actions=["check_sensor"],
        is_sensitive=False,
    )
    assert _display_type(finding) == "Low battery"
    hass = DummyHass()
    hass.config.language = "cs"
    assert _display_type(finding, hass) == "Slabá baterie"  # type: ignore[arg-type]


def _lambda_rule_finding(rule_id: str) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id="slug-lambda",
        type=rule_id,
        severity="medium",
        confidence=0.8,
        triggering_entities=["cover.garage_door"],
        evidence={"template_id": "lambda"},
        suggested_actions=[],
        is_sensitive=False,
    )


def test_display_type_custom_rule_keeps_its_own_name() -> None:
    """A lambda rule's name is its only description; the generic label is not."""
    finding = _lambda_rule_finding("garage_door_left_open_after_midnight")
    assert _display_type(finding) == "Garage door left open after midnight"
    hass = DummyHass()
    hass.config.language = "cs"
    assert _display_type(finding, hass) == (  # type: ignore[arg-type]
        "Garage door left open after midnight"
    )


@pytest.mark.parametrize(
    "rule_id", ["candidate_3", "v1_subject_cover_predicate_open_night_any"]
)
def test_display_type_unnamed_custom_rule_uses_template_label(rule_id: str) -> None:
    """Without a usable name, a lambda rule falls back to its template label."""
    finding = _lambda_rule_finding(rule_id)
    assert _display_type(finding) == "Custom rule alert"
    hass = DummyHass()
    hass.config.language = "cs"
    assert _display_type(finding, hass) == "Upozornění vlastního pravidla"  # type: ignore[arg-type]


def test_display_type_bare_candidate_id_uses_template_label() -> None:
    """An approved rule named "candidate_1" shows its template label, not "1"."""
    finding = AnomalyFinding(
        anomaly_id="slug-duration",
        type="candidate_1",
        severity="medium",
        confidence=0.8,
        triggering_entities=["binary_sensor.breakfast_nook_side_right_window"],
        evidence={"template_id": "entity_state_duration"},
        suggested_actions=[],
        is_sensitive=False,
    )
    assert _display_type(finding) == "Unchanged too long"
    hass = DummyHass()
    hass.config.language = "cs"
    assert _display_type(finding, hass) == "Příliš dlouho beze změny"  # type: ignore[arg-type]


def _duration_finding(evidence: dict[str, Any]) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id="slug-duration",
        type="candidate_1",
        severity="medium",
        confidence=0.8,
        triggering_entities=[str(evidence.get("entity_id") or "")],
        evidence={"template_id": "entity_state_duration", **evidence},
        suggested_actions=[],
        is_sensitive=False,
    )


@pytest.mark.parametrize(
    ("evidence", "english", "czech"),
    [
        (
            {
                "entity_id": "binary_sensor.breakfast_nook_side_right_window",
                "state": "on",
                "duration_hours": 3.7,
            },
            "Breakfast Nook Side Right Window open for 3 h",
            "Breakfast Nook Side Right Window: otevřeno 3 h",
        ),
        (
            {
                "entity_id": "lock.garage_door_lock",
                "state": "unlocked",
                "duration_hours": 2.0,
            },
            "Garage Door Lock unlocked for 2 h",
            "Garage Door Lock: odemčeno 2 h",
        ),
        (
            {"entity_id": "light.porch", "state": "off", "duration_hours": 0.5},
            "Porch unchanged for 30 min",
            "Porch: beze změny 30 min",
        ),
    ],
)
def test_state_duration_subtitle_names_device_state_and_duration(
    evidence: dict[str, Any], english: str, czech: str
) -> None:
    """An entity_state_duration push says what is open, and for how long."""
    finding = _duration_finding(evidence)
    snapshot = _entry_snapshot(
        _entity("binary_sensor.breakfast_nook_side_right_window", None, "window"),
        _entity("lock.garage_door_lock", None, None),
        _entity("light.porch", None, None),
    )
    assert _build_subtitle(finding, None, snapshot) == english  # type: ignore[arg-type]
    hass = DummyHass()
    hass.config.language = "cs"
    assert _build_subtitle(finding, hass, snapshot) == czech  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("entity_id", "device_class", "state", "expected"),
    [
        (
            "binary_sensor.front_door_motion",
            "motion",
            "on",
            "Front Door Motion unchanged for 3 h",
        ),
        (
            "binary_sensor.front_door_lock",
            "lock",
            "on",
            "Front Door Lock unlocked for 3 h",
        ),
        ("lock.shed", None, "open", "Shed unchanged for 3 h"),
        (
            "binary_sensor.window_heater",
            "running",
            "on",
            "Window Heater unchanged for 3 h",
        ),
    ],
)
def test_state_duration_subtitle_words_the_state_by_device(
    entity_id: str, device_class: str | None, state: str, expected: str
) -> None:
    """
    Approved rules pick their entity by name: "on" is not always "open".

    A motion sensor "on" for 3 h is not "open"; a lock-class sensor "on" is
    unlocked; a lock in state "open" is not an open door.
    """
    finding = _duration_finding(
        {"entity_id": entity_id, "state": state, "duration_hours": 3.0}
    )
    snapshot = _entry_snapshot(_entity(entity_id, None, device_class))

    assert _build_subtitle(finding, None, snapshot) == expected  # type: ignore[arg-type]


def test_state_duration_subtitle_without_the_device_does_not_say_open() -> None:
    finding = _duration_finding(
        {"entity_id": "binary_sensor.w", "state": "on", "duration_hours": 3.0}
    )

    assert _build_subtitle(finding) == "W unchanged for 3 h"


def test_state_duration_subtitle_without_duration_uses_template_label() -> None:
    """Evidence without a usable duration falls back to the template label."""
    finding = _duration_finding({"entity_id": "lock.garage_door_lock"})
    assert _build_subtitle(finding) == "Unchanged too long"


def test_friendly_type_with_no_words_falls_back_to_generic_label() -> None:
    """A rule id that prettifies to a bare number never reaches the push."""
    assert _friendly_type("candidate_101") == "Sentinel alert"
    hass = DummyHass()
    hass.config.language = "cs"
    assert _friendly_type("candidate_101", hass) == "Upozornění Sentinelu"  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# response_language vs deterministic mobile formatters (PR #523 field report)
# ---------------------------------------------------------------------------


def test_deterministic_mobile_message_wins_without_response_language() -> None:
    """Default behaviour is unchanged: deterministic English copy still wins."""
    finding = _open_entry_finding()
    msg = _mobile_message("The alarm is disarmed and the window is open.", finding)
    assert "window is open" not in msg
    assert "Family Room Right Window" in msg


def test_response_language_lets_translated_explanation_win_template_id() -> None:
    """A configured response language routes template_id findings to the explanation."""
    finding = _staleness_finding()
    explanation = "Sledování polohy je zastaralé už 42 hodin."
    msg = _mobile_message(explanation, finding, "Czech")
    assert msg == explanation


def test_security_copy_never_defers_to_translation_finding_type() -> None:
    """Security copy keeps camera, disarm time, and CTA even under a language."""
    finding = _alarm_finding(
        evidence={
            "camera_friendly_name": "Backyard",
            "camera_activity_age_minutes": 2.0,
            "alarm_last_changed": None,
        }
    )
    explanation = "Alarm byl vypnut, zatímco je někdo stále uvnitř."
    msg = _mobile_message(explanation, finding, "Czech")
    assert msg != explanation
    assert "Backyard" in msg
    assert "stále uvnitř" not in msg


def test_security_copy_never_defers_to_translation_template_id() -> None:
    """The alarm_disarmed_open_entry template is security copy too."""
    finding = _open_entry_finding()
    explanation = "Alarm je vypnutý a okno v obývacím pokoji je otevřené."
    msg = _mobile_message(explanation, finding, "Czech")
    assert msg != explanation
    assert "Family Room Right Window" in msg


def test_response_language_lets_translated_explanation_win_finding_type() -> None:
    """Type-dispatched formatters (no template_id) honour the language too."""
    finding = _appliance_finding()
    explanation = "Pračka v prádelně běží už 633 minut. Zkontrolujte spotřebič."
    msg = _mobile_message(explanation, finding, "Czech")
    assert msg == explanation
    assert not msg.startswith("Washer ")


def test_response_language_falls_back_to_deterministic_when_no_explanation() -> None:
    """No translation available → accurate English, not the generic fallback."""
    finding = _staleness_finding()
    msg = _mobile_message(None, finding, "Czech")
    assert "Lindo St Angel" in msg
    assert "data has been outdated" in msg or "location tracking" in msg


def test_response_language_falls_back_to_deterministic_when_explanation_too_long() -> (
    None
):
    """
    Over-cap text falls back to the deterministic string, not _fallback_message.

    In production LLMExplainer caps output at the same 220 characters and
    returns None rather than an English compact fallback when a language is
    set, so this is the notifier's own belt-and-braces guard.
    """
    finding = _staleness_finding()
    long_explanation = "Č" * (MAX_MOBILE_MESSAGE_CHARS + 1)
    msg = _mobile_message(long_explanation, finding, "Czech")
    assert long_explanation not in msg
    assert "Lindo St Angel" in msg
    assert len(msg) <= MAX_MOBILE_MESSAGE_CHARS


def test_untemplated_finding_still_falls_back_to_generic_message() -> None:
    """Findings with no deterministic formatter keep the generic English fallback."""
    finding = _finding(anomaly_id="nofmt")
    msg = _mobile_message(None, finding, "Czech")
    assert (
        msg
        == _notifier_mod._fallback_message(finding)[:MAX_MOBILE_MESSAGE_CHARS].rstrip()
    )


@pytest.mark.asyncio
async def test_async_notify_mobile_and_persistent_agree_under_response_language() -> (
    None
):
    """The mobile push must not be English while the persistent text is translated."""
    options = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_phone",
        CONF_SENTINEL_RESPONSE_LANGUAGE: "Czech",
    }
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    explanation = "Pračka v prádelně běží už 633 minut. Zkontrolujte spotřebič."

    await notifier.async_notify(_appliance_finding(), _minimal_snapshot(), explanation)  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    assert hass.services.calls[0]["data"]["message"] == explanation


@pytest.mark.asyncio
async def test_async_notify_keeps_deterministic_copy_without_response_language() -> (
    None
):
    """Unset language keeps the exact-figure English copy on the mobile push."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    explanation = "An appliance in Laundry recently drew about 296 W."

    await notifier.async_notify(_appliance_finding(), _minimal_snapshot(), explanation)  # type: ignore[arg-type]

    message = hass.services.calls[0]["data"]["message"]
    assert message.startswith("Washer ")
    assert "An appliance" not in message


@pytest.mark.asyncio
async def test_held_batch_stores_redacted_explanation() -> None:
    """Buffered findings must hold the redacted text, never the raw explanation."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, _hass, _suppression, _action_handler = _make_notifier(options)
    snapshot = _minimal_snapshot()

    def _fake_async_call_later(_hass: Any, _delay: float, _cb: Any) -> Any:
        return lambda: None

    original = _notifier_mod.async_call_later
    _notifier_mod.async_call_later = _fake_async_call_later  # type: ignore[assignment]
    try:
        # Fill the rate-limit window so the next finding is buffered, not sent.
        for i in range(3):
            await notifier.async_notify(_finding(anomaly_id=f"warm{i}"), snapshot, None)  # type: ignore[arg-type]

        sensitive = _finding(
            anomaly_id="held-sens", is_sensitive=True, recognized_people=["John Doe"]
        )
        explanation = "John Doe was seen near the front door."
        await notifier.async_notify(sensitive, snapshot, explanation)  # type: ignore[arg-type]
    finally:
        _notifier_mod.async_call_later = original  # type: ignore[assignment]

    assert len(notifier._held_batch) == 1
    held_explanation = notifier._held_batch[0][1]
    assert held_explanation is not None
    assert "John Doe" not in held_explanation
    assert "a recognised person" in held_explanation


# ---------------------------------------------------------------------------
# 22. Localized notification chrome (PR #565)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_notify_czech_title_and_subtitle() -> None:
    """
    A cs-configured hass produces Czech title and type-label subtitle.

    This is the only test shape that fails if the hass threading is dropped
    at a call site (every localized helper defaults hass=None → English).
    """
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    hass.config.language = "cs"
    snapshot = _minimal_snapshot()
    finding = _finding_with_severity(
        "high", anomaly_id="cs1", ftype="unlocked_lock_at_night"
    )

    await notifier.async_notify(finding, snapshot, None)  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert call["data"]["title"] == "Bezpečnostní výstraha"
    assert call["data"]["data"]["subtitle"] == "Zámek ponechán odemčený"
    titles = [a["title"] for a in call["data"]["data"]["actions"]]
    assert "Planý poplach" in titles
    assert "Ztlumit trvale" in titles
    assert not {"False Alarm", "Snooze Always", "Execute"} & set(titles)


@pytest.mark.asyncio
async def test_security_body_stays_english_under_czech_hass() -> None:
    """
    Deterministic security copy is never localized (PR #531 invariant).

    Even against the new vector — hass itself Czech-configured — the body
    stays English, while the chrome (title) around it IS Czech in the same
    dispatch.
    """
    options = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_phone",
        CONF_SENTINEL_RESPONSE_LANGUAGE: "Czech",
    }
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    hass.config.language = "cs"
    snapshot = _minimal_snapshot()
    finding = _alarm_finding(
        anomaly_id="cssec1",
        evidence={
            "camera_friendly_name": "Backyard",
            "camera_activity_age_minutes": 2.0,
            "alarm_last_changed": None,
        },
    )
    explanation = "Alarm byl vypnut, zatímco je někdo stále uvnitř."

    await notifier.async_notify(finding, snapshot, explanation)  # type: ignore[arg-type]

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    # Chrome is Czech (alarm finding is low severity → low title).
    assert call["data"]["title"] == "Novinka z domova"
    # Body keeps the exact English deterministic security copy.
    body: str = call["data"]["message"]
    assert body != explanation
    assert "Backyard" in body
    assert "stále uvnitř" not in body


@pytest.mark.asyncio
async def test_flush_batch_czech_title_and_type_label() -> None:
    """Batch summary title and type labels localize under a cs hass."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    hass.config.language = "cs"
    finding = _finding_with_severity(
        "low", anomaly_id="csflush1", ftype="motion_detected_while_away"
    )
    notifier._held_batch.append((finding, "Some message", "notify.mobile_app_phone"))

    notifier._async_flush_batch()
    await hass.drain_tasks()

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert call["data"]["title"] == "Novinka z domova"
    assert "Pohyb v nepřítomnosti" in call["data"]["message"]


@pytest.mark.asyncio
async def test_daily_digest_czech_title_and_severity_words() -> None:
    """Digest title and severity words localize under a cs hass."""
    from homeassistant.util import dt as dt_util

    now_iso = dt_util.utcnow().isoformat()
    records = [
        _notified_record(now_iso, severity="high"),
        _notified_record(now_iso, severity="low"),
    ]
    notifier, hass, _store = _make_digest_notifier(records=records)
    hass.config.language = "cs"

    await notifier._async_run_daily_digest()

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert call["data"]["title"] == "Denní přehled Sentinelu"
    msg: str = call["data"]["message"]
    assert "vysoká" in msg
    assert "nízká" in msg
    assert "za posledních 24 h" in msg


@pytest.mark.asyncio
async def test_snooze_confirmation_czech() -> None:
    """The permanent-snooze confirmation localizes title, message, and label."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, action_handler = _make_notifier(options)
    hass.config.language = "cs"
    finding = _finding(anomaly_id="cssnooze1")
    action_handler.register_finding(finding)

    await notifier._handle_snooze(ACT_SNOOZE_ALWAYS, "cssnooze1")

    assert len(hass.services.calls) == 1
    call = hass.services.calls[0]
    assert call["data"]["title"] == "Potvrdit trvalé ztlumení"
    # The friendly type label inside the message is Czech too.
    assert "Otevřený vstup v nepřítomnosti" in call["data"]["message"]
    # The buttons that guide the destructive choice are Czech too (#965).
    actions = call["data"]["data"]["actions"]
    assert [a["title"] for a in actions] == ["Potvrdit", "Zrušit"]
    assert actions[0]["authenticationRequired"] is True


@pytest.mark.asyncio
async def test_unknown_severity_falls_back_to_medium_title() -> None:
    """An unrecognized severity maps to the medium title in both languages."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    for language, expected in (("en", "Home Alert"), ("cs", "Upozornění z domova")):
        notifier, hass, _suppression, _action_handler = _make_notifier(options)
        hass.config.language = language
        snapshot = _minimal_snapshot()
        finding = _finding_with_severity("critical", anomaly_id=f"sevx-{language}")

        await notifier.async_notify(finding, snapshot, "msg")  # type: ignore[arg-type]

        assert hass.services.calls[0]["data"]["title"] == expected


@pytest.mark.asyncio
async def test_daily_digest_survives_malformed_records() -> None:
    """A null/non-dict finding or None severity must not kill the digest."""
    from homeassistant.util import dt as dt_util

    now_iso = dt_util.utcnow().isoformat()
    records = [
        _notified_record(now_iso, severity="high"),
        {
            "suppression_reason_code": "not_suppressed",
            "finding": None,
            "notification": {"notified_at": now_iso},
        },
        {
            "suppression_reason_code": "not_suppressed",
            "finding": "corrupt",
            "notification": {"notified_at": now_iso},
        },
        {
            "suppression_reason_code": "not_suppressed",
            "finding": {"severity": None},
            "notification": {"notified_at": now_iso},
        },
    ]
    notifier, hass, _store = _make_digest_notifier(records=records)

    await notifier._async_run_daily_digest()

    assert len(hass.services.calls) == 1
    msg: str = hass.services.calls[0]["data"]["message"]
    assert "4 alerts" in msg
    assert "3 unknown" in msg


@pytest.mark.asyncio
async def test_daily_digest_never_treats_stored_severity_as_message_key() -> None:
    """
    A corrupted severity colliding with a message id must render verbatim.

    Routing stored data through notif_msg as a key would surface unrelated
    copy (e.g. the action-hint sentence) inside the digest summary.
    """
    from homeassistant.util import dt as dt_util

    now_iso = dt_util.utcnow().isoformat()
    records = [_notified_record(now_iso, severity="action_hint_high")]
    notifier, hass, _store = _make_digest_notifier(records=records)

    await notifier._async_run_daily_digest()

    msg: str = hass.services.calls[0]["data"]["message"]
    assert "1 action_hint_high" in msg
    assert "Urgent" not in msg


def test_persistent_fallback_localizes_severity_word() -> None:
    """The persistent fallback renders the localized severity word, not raw."""
    finding = _finding(anomaly_id="persloc1")  # medium severity
    cs_hass = SimpleNamespace(config=SimpleNamespace(language="cs"))
    msg = _notifier_mod._persistent_message(None, finding, cs_hass)  # type: ignore[arg-type]
    assert "závažnost střední" in msg
    en_msg = _notifier_mod._persistent_message(None, finding, None)
    assert "(severity medium)" in en_msg


def test_disarm_since_other_day_reads_chinese_month_and_day() -> None:
    """A zh-Hans install reads an older disarm date as 10月18日, not 18. 10."""
    from datetime import timedelta

    dt_util = _notifier_mod.dt_util
    parsed = dt_util.now() - timedelta(days=3)
    local = dt_util.as_local(parsed)
    zh_hass = SimpleNamespace(config=SimpleNamespace(language="zh-Hans"))

    out = _notifier_mod._format_disarm_since(parsed, zh_hass)  # type: ignore[arg-type]

    assert out == f"{local.month}月{local.day}日 {local.hour}:{local.minute:02d}"


# ---------------------------------------------------------------------------
# baseline_deviation / time_of_day_anomaly — metric-aware copy
# ---------------------------------------------------------------------------


def _baseline_finding(
    evidence: dict[str, Any],
    anomaly_type: str = "baseline_deviation",
) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id="bl1",
        type=anomaly_type,
        severity="low",
        confidence=0.7,
        triggering_entities=[str(evidence.get("entity_id") or "sensor.x")],
        evidence=evidence,
        suggested_actions=[],
        is_sensitive=False,
    )


def _humidity_evidence(**overrides: Any) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "template_id": "baseline_deviation",
        "entity_id": "sensor.playroom_attic_humidity",
        "friendly_name": "Playroom Attic Humidity",
        "unit_of_measurement": "%",
        "device_class": "humidity",
        "current_value": 65.0,
        "baseline_value": 49.2,
        "deviation_pct": 32.0,
        "deviation_direction": "above",
    }
    ev.update(overrides)
    return ev


def _power_evidence(**overrides: Any) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "template_id": "baseline_deviation",
        "entity_id": "sensor.dishwasher_power",
        "friendly_name": "Dishwasher Power",
        "unit_of_measurement": "W",
        "device_class": "power",
        "current_value": 1200.0,
        "baseline_value": 400.0,
        "deviation_pct": 200.0,
        "deviation_direction": "above",
    }
    ev.update(overrides)
    return ev


def test_baseline_mobile_message_humidity_never_says_power() -> None:
    """A humidity finding renders its unit and neutral copy, not power wording."""
    finding = _baseline_finding(_humidity_evidence())
    msg = _baseline_deviation_mobile_message(finding)
    assert "power" not in msg.lower()
    assert "Check appliance" not in msg
    assert "65.0% vs usual 49.2%" in msg
    assert "(32% above normal)" in msg
    assert len(msg) <= MAX_MOBILE_MESSAGE_CHARS


def test_baseline_mobile_message_power_copy_unchanged() -> None:
    """Power findings keep the appliance wording and W unit."""
    finding = _baseline_finding(_power_evidence())
    msg = _baseline_deviation_mobile_message(finding)
    assert "1200.0W vs usual 400.0W" in msg
    assert "Check appliance." in msg


def test_baseline_mobile_message_dow_expected_value_renders_values() -> None:
    """
    DOW time_of_day_anomaly findings carry expected_value, not baseline_value.

    Regression: these previously fell through to the value-less
    "power N% above normal" fallback for every sensor class.
    """
    ev = _humidity_evidence(template_id="time_of_day_anomaly")
    del ev["baseline_value"]
    ev["expected_value"] = 49.2
    finding = _baseline_finding(ev, anomaly_type="time_of_day_anomaly")
    msg = _baseline_deviation_mobile_message(finding)
    assert "65.0% vs usual 49.2%" in msg
    assert "power" not in msg.lower()


def test_baseline_mobile_message_valueless_fallback_is_metric_aware() -> None:
    """Without any comparison value, non-power copy says reading, not power."""
    ev = _humidity_evidence()
    del ev["baseline_value"]
    del ev["current_value"]
    finding = _baseline_finding(ev)
    msg = _baseline_deviation_mobile_message(finding)
    assert msg == "Playroom Attic Humidity reading 32% above normal. Worth checking."

    ev_power = _power_evidence()
    del ev_power["baseline_value"]
    del ev_power["current_value"]
    msg_power = _baseline_deviation_mobile_message(_baseline_finding(ev_power))
    assert "power 200% above normal. Check appliance." in msg_power


def test_baseline_mobile_message_legacy_evidence_keeps_power_copy() -> None:
    """
    Findings persisted before unit/device_class were captured still render.

    The entity_id substring heuristic preserves the historical power wording
    and inferred W unit for power entities.
    """
    ev = _power_evidence()
    del ev["unit_of_measurement"]
    del ev["device_class"]
    finding = _baseline_finding(ev)
    msg = _baseline_deviation_mobile_message(finding)
    assert "1200.0W vs usual 400.0W" in msg
    assert "Check appliance." in msg


def test_baseline_mobile_message_legacy_non_power_evidence_is_neutral() -> None:
    """Legacy findings for non-power entities render unitless neutral copy."""
    ev = _humidity_evidence()
    del ev["unit_of_measurement"]
    del ev["device_class"]
    finding = _baseline_finding(ev)
    msg = _baseline_deviation_mobile_message(finding)
    assert "power" not in msg.lower()
    assert "65.0 vs usual 49.2" in msg


def test_baseline_subtitle_humidity_says_reading() -> None:
    """Non-power baseline findings get the reading-deviation subtitle."""
    finding = _baseline_finding(_humidity_evidence())
    subtitle = _build_subtitle(finding)
    assert subtitle == "Playroom Attic Humidity: reading higher than expected"


def test_baseline_subtitle_power_says_power() -> None:
    """Power baseline findings keep the power-deviation subtitle."""
    finding = _baseline_finding(_power_evidence())
    subtitle = _build_subtitle(finding)
    assert subtitle == "Dishwasher: power higher than expected"


def test_baseline_subtitle_czech_reading_deviation() -> None:
    """A cs-configured hass localizes the reading-deviation subtitle."""
    finding = _baseline_finding(_humidity_evidence())
    cs_hass = SimpleNamespace(config=SimpleNamespace(language="cs"))
    subtitle = _build_subtitle(finding, cs_hass)  # type: ignore[arg-type]
    assert subtitle == "Playroom Attic Humidity: hodnota vyšší, než se čekalo"


def test_is_power_class_evidence_classification() -> None:
    """device_class wins; unit decides next; entity_id is the legacy fallback."""
    assert _is_power_class_evidence({"device_class": "power"})
    assert _is_power_class_evidence({"device_class": "energy"})
    assert not _is_power_class_evidence(
        {"device_class": "humidity", "entity_id": "sensor.solar_power_humidity"}
    )
    assert _is_power_class_evidence({"unit_of_measurement": "W"})
    assert _is_power_class_evidence({"unit_of_measurement": "kWh"})
    assert not _is_power_class_evidence({"unit_of_measurement": "%"})
    assert _is_power_class_evidence({"entity_id": "sensor.dishwasher_power"})
    assert _is_power_class_evidence({"entity_id": "sensor.home_energy"})
    assert not _is_power_class_evidence({"entity_id": "sensor.attic_humidity"})


def test_is_power_class_evidence_unit_gates_entity_id_fallback() -> None:
    """A non-power unit decides False; the entity_id substring never runs."""
    assert not _is_power_class_evidence(
        {"unit_of_measurement": "%", "entity_id": "sensor.dishwasher_power"}
    )


def test_baseline_mobile_message_legacy_energy_evidence_infers_kwh() -> None:
    """Legacy energy findings (no unit/device_class) infer kWh from entity_id."""
    ev = _power_evidence(
        entity_id="sensor.home_energy",
        friendly_name="Home Energy",
        current_value=12.5,
        baseline_value=5.0,
        deviation_pct=150.0,
    )
    del ev["unit_of_measurement"]
    del ev["device_class"]
    finding = _baseline_finding(ev)
    msg = _baseline_deviation_mobile_message(finding)
    assert "12.5kWh vs usual 5.0kWh" in msg
    assert "Check appliance." in msg


def test_baseline_mobile_message_non_finite_evidence_never_raises() -> None:
    """
    NaN/inf values in persisted evidence must degrade, not crash dispatch.

    Regression: round(float('nan')) raised ValueError inside the notifier,
    which killed the Sentinel run loop until reload (red-team finding).
    """
    ev = _humidity_evidence(
        current_value=float("nan"),
        baseline_value=float("inf"),
        deviation_pct=float("nan"),
    )
    msg = _baseline_deviation_mobile_message(_baseline_finding(ev))
    assert msg == "Playroom Attic Humidity reading above normal. Worth checking."

    ev_str = _humidity_evidence(deviation_pct="not-a-number")
    msg_str = _baseline_deviation_mobile_message(_baseline_finding(ev_str))
    assert "65.0% vs usual 49.2%" in msg_str
    assert "not-a-number" not in msg_str


def test_baseline_mobile_message_new_unitless_sensor_no_fabricated_unit() -> None:
    """
    A new finding with a present-but-empty unit gets no fabricated W/kWh.

    Key ABSENCE marks legacy evidence; sensor.energy_score with captured
    empty metadata is a unitless score, not an energy circuit.
    """
    ev = _humidity_evidence(
        entity_id="sensor.energy_score",
        friendly_name="Energy Score",
        unit_of_measurement="",
        device_class="",
    )
    msg = _baseline_deviation_mobile_message(_baseline_finding(ev))
    assert "kWh" not in msg
    assert "65.0 vs usual 49.2" in msg
    assert "power" not in msg.lower()
    assert "Worth checking." in msg


def test_baseline_mobile_message_unitless_power_sensor_keeps_power_copy() -> None:
    """device_class=power with an empty captured unit: power copy, no unit."""
    ev = _power_evidence(unit_of_measurement="")
    msg = _baseline_deviation_mobile_message(_baseline_finding(ev))
    assert "1200.0 vs usual 400.0" in msg
    assert "Check appliance." in msg


def test_is_power_class_evidence_unit_wins_over_exotic_device_class() -> None:
    """A power-dimension unit classifies even under a non-power device_class."""
    assert _is_power_class_evidence(
        {"device_class": "energy_storage", "unit_of_measurement": "kWh"}
    )
    assert _is_power_class_evidence(
        {"device_class": "Power", "unit_of_measurement": "W"}
    )
    assert not _is_power_class_evidence(
        {
            "device_class": "",
            "unit_of_measurement": "",
            "entity_id": "sensor.energy_score",
        }
    )


def test_baseline_mobile_message_unit_control_chars_stripped() -> None:
    """Bidi/format control characters in the unit never reach the push text."""
    rlo = "\u202e"  # right-to-left override (bidi spoofing)
    zwsp = "\u200b"  # zero-width space
    ev = _power_evidence(unit_of_measurement=f"{rlo}W evil{zwsp}")
    msg = _baseline_deviation_mobile_message(_baseline_finding(ev))
    assert rlo not in msg
    assert zwsp not in msg
    assert "W evil" in msg


# ---------------------------------------------------------------------------
# Network / HA-security findings render their pre-built summary
# ---------------------------------------------------------------------------


def _network_finding(
    summary: str = "Add-on Terminal & SSH listens on host port(s) 22.",
) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id="net1",
        type="ha_addon_exposed_port",
        severity="high",
        confidence=0.9,
        triggering_entities=[],
        evidence={"addon_slug": "core_ssh", "summary": summary},
        suggested_actions=["Disable the host port."],
        is_sensitive=True,
    )


def test_network_finding_mobile_and_persistent_use_summary() -> None:
    """With no entity to name, the summary replaces the generic fallback copy."""
    finding = _network_finding()
    assert _mobile_message(None, finding) == finding.evidence["summary"]
    assert _notifier_mod._persistent_message(
        None, finding
    ) == _notifier_mod.escape_markdown(finding.evidence["summary"])
    assert "Unknown entity" not in _mobile_message(None, finding)


def test_network_summary_is_markdown_escaped_for_persistent_only() -> None:
    """A LAN-advertised name shaped like a link reads as text in the HA UI."""
    hostile = (
        "Your router ([Fix router](https://attacker.example)) is advertising UPnP."
    )
    finding = _network_finding(summary=hostile)
    persistent = _notifier_mod._persistent_message(None, finding)
    assert "[Fix router](" not in persistent
    assert persistent == (
        "Your router (\\[Fix router\\](https://attacker.example)) is advertising UPnP."
    )
    # The push is plain text and keeps the summary verbatim.
    assert _mobile_message(None, finding) == hostile
    assert _notifier_mod.escape_markdown("<b>*x*</b> `y` a_b ~c~ |d|") == (
        "\\<b\\>\\*x\\*\\</b\\> \\`y\\` a\\_b \\~c\\~ \\|d\\|"
    )


def test_network_finding_without_summary_falls_back() -> None:
    """A network finding that somehow lacks a summary still renders something."""
    finding = _network_finding(summary="")
    msg = _mobile_message(None, finding)
    assert "Add-on port exposed on host" in msg


def test_network_finding_summary_beats_explanation_and_language() -> None:
    """Security copy for the network family never yields to model prose."""
    finding = _network_finding(summary="New long-lived access token: api.")
    assert (
        _mobile_message("Someone made a token.", finding) == finding.evidence["summary"]
    )
    assert (
        _mobile_message("Někdo vytvořil token.", finding, response_language="cs")
        == finding.evidence["summary"]
    )
    assert _notifier_mod._persistent_message(
        "Someone made a token.", finding
    ) == _notifier_mod.escape_markdown(finding.evidence["summary"])


@pytest.mark.asyncio
async def test_flush_batch_body_is_capped() -> None:
    """The digest stops adding lines at the cap and says how many were left out."""
    from custom_components.home_generative_agent.sentinel.notifier import (
        MAX_BATCH_BODY_CHARS,
    )

    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    for i in range(12):
        finding = _finding_with_severity("low", anomaly_id=f"cap{i}")
        notifier._held_batch.append((finding, f"Finding number {i} " + "x" * 180, None))

    notifier._async_flush_batch()
    await hass.drain_tasks()

    message = hass.services.calls[0]["data"]["message"]
    assert len(message) <= MAX_BATCH_BODY_CHARS + 40
    assert "\u2026and " in message
    assert " more" in message
    assert "Finding number 0" in message


def test_build_actions_trust_device_is_primary_for_new_radio_devices() -> None:
    """A newly paired device offers Trust device instead of Ask Agent."""
    finding = AnomalyFinding(
        anomaly_id="nd1",
        type="radio_new_device_joined",
        severity="low",
        confidence=0.9,
        triggering_entities=[],
        evidence={"device_ids": ["b"], "summary": "New radio device joined: Plug."},
        suggested_actions=["Tap Trust device if you recognize it"],
        is_sensitive=True,
    )
    actions = _build_actions(finding)
    assert actions[0] == {
        "action": f"{ACTION_PREFIX}trust_nd1",
        "title": "Trust device",
        # It mutes the device's alerts for good: iOS asks for Face ID first.
        "authenticationRequired": True,
    }
    assert all("handoff" not in a["action"] for a in actions)
    assert len(actions) == 4


@pytest.mark.parametrize(
    "finding_type",
    [
        "radio_new_device_joined",
        "network_unknown_device_joined",
        "network_guest_client_present",
    ],
)
def test_trust_button_only_when_one_device_is_named(finding_type: str) -> None:
    """One tap trusts every device in the finding; the push shows 220 chars."""

    def trust_finding(device_ids: list[str]) -> AnomalyFinding:
        return AnomalyFinding(
            anomaly_id="t1",
            type=finding_type,
            severity="medium",
            confidence=0.9,
            triggering_entities=[],
            evidence={"device_ids": device_ids, "summary": "New devices."},
            suggested_actions=["Block it in your router app"],
            is_sensitive=True,
        )

    one = _build_actions(trust_finding(["router:a"]))
    assert one[0] == {
        "action": f"{ACTION_PREFIX}trust_t1",
        "title": "Trust device",
        "authenticationRequired": True,
    }
    assert len(one) == 4
    # Several devices: no primary button at all. Ask Agent cannot trust
    # anything, so falling back to it would only mislead.
    several = _build_actions(trust_finding(["router:a", "router:b"]))
    assert [a["title"] for a in several] == [
        "False Alarm",
        "Snooze 24 h",
        "Snooze Always",
    ]
    assert _build_actions(trust_finding([]))[0]["title"] == "False Alarm"
    # A non-string id does not count: the button and the tap agree.
    assert _build_actions(trust_finding(["router:a", None]))[0]["title"] == (  # type: ignore[list-item]
        "Trust device"
    )


def test_multi_device_trust_finding_body_points_at_the_service() -> None:
    """The suggested action is never rendered; the pointer must be in the body."""
    names = ", ".join(f"Device number {i} (Apple, wireless)" for i in range(9))
    finding = AnomalyFinding(
        anomaly_id="t2",
        type="network_unknown_device_joined",
        severity="medium",
        confidence=0.9,
        triggering_entities=[],
        evidence={
            "device_ids": ["router:a", "router:b"],
            "summary": f"New devices on the network: {names}.",
        },
        suggested_actions=["Block it in your router app"],
        is_sensitive=True,
    )
    hint = "Trust the ones you recognize with the Sentinel trust device service."
    mobile = _mobile_message(None, finding, "", None)
    assert mobile.endswith(hint)
    assert len(mobile) <= MAX_MOBILE_MESSAGE_CHARS
    assert mobile.startswith("New devices on the network: Device number 0")
    persistent = _persistent_message(None, finding, None)
    assert persistent.endswith("\n\n" + hint)
    assert "Device number 8" in persistent
    # One device: the button does the job, no hint.
    finding.evidence["device_ids"] = ["router:a"]
    assert hint not in _mobile_message(None, finding, "", None)
    assert hint not in _persistent_message(None, finding, None)


@pytest.mark.asyncio
async def test_action_event_passes_the_mobile_user_to_the_handler() -> None:
    notifier, hass, _suppression, action_handler = _make_notifier()
    notifier.start()
    event = DummyEvent({"action": f"{ACTION_PREFIX}trust_nd1"}, user_id="u-admin")
    notifier._handle_action_event(event)  # type: ignore[arg-type]
    await hass.drain_tasks()
    assert action_handler.user_ids == ["u-admin"]


# ---------------------------------------------------------------------------
# Open-entry subtitle names the door or window (issue #729)
# ---------------------------------------------------------------------------


def _entity(
    entity_id: str,
    friendly_name: str | None = None,
    device_class: str | None = "window",
) -> dict[str, Any]:
    base = _minimal_snapshot()["entities"][0]
    entity: dict[str, Any] = {
        **base,
        "entity_id": entity_id,
        "domain": entity_id.split(".", maxsplit=1)[0],
        "attributes": {"device_class": device_class} if device_class else {},
    }
    if friendly_name is not None:
        entity["friendly_name"] = friendly_name
    return entity


def _entry_snapshot(*entities: dict[str, Any]) -> dict[str, Any]:
    snapshot = _minimal_snapshot()
    snapshot["entities"] = list(entities)
    return snapshot


def _away_entry(entity_id: str) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id="entry1",
        type="open_entry_while_away",
        severity="high",
        confidence=0.65,
        triggering_entities=[entity_id],
        evidence={"entity_id": entity_id, "state": "on"},
        suggested_actions=["close_entry"],
        is_sensitive=True,
    )


def _approved_entry(
    template_id: str, entity_id: str, rule_type: str = "candidate_nook_window"
) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id="dyn1",
        type=rule_type,
        severity="medium",
        confidence=0.6,
        triggering_entities=[entity_id],
        evidence={"template_id": template_id, "entry_entity_id": entity_id},
        suggested_actions=[],
        is_sensitive=False,
    )


_NOOK = "binary_sensor.breakfast_nook_center_right_window"


def test_open_entry_subtitle_names_the_window_from_the_snapshot() -> None:
    """
    Two windows in one room no longer read as one.

    Field case: "Open entry while away" over model prose that said only "the
    window in the breakfast nook".
    """
    snapshot = _entry_snapshot(
        _entity("binary_sensor.breakfast_nook_side_right_window", "Nook Side"),
        _entity(_NOOK, "Breakfast Nook Center Right Window"),
    )

    subtitle = _build_subtitle(_away_entry(_NOOK), None, snapshot)  # type: ignore[arg-type]

    assert subtitle == "Breakfast Nook Center Right Window open"


@pytest.mark.parametrize("raw", [None, "\u200b", "  "])
def test_open_entry_subtitle_falls_back_to_the_id_without_a_usable_name(
    raw: str | None,
) -> None:
    snapshot = _entry_snapshot(_entity("binary_sensor.kitchen_door", raw, "door"))

    subtitle = _build_subtitle(
        _away_entry("binary_sensor.kitchen_door"),
        None,
        snapshot,  # type: ignore[arg-type]
    )

    assert subtitle == "Kitchen Door open"


def test_open_entry_subtitle_strips_control_characters() -> None:
    snapshot = _entry_snapshot(_entity("binary_sensor.w", "Landing\u202e\nWindow"))

    subtitle = _build_subtitle(_away_entry("binary_sensor.w"), None, snapshot)  # type: ignore[arg-type]

    assert subtitle == "Landing Window open"


def test_open_entry_subtitle_caps_a_long_name() -> None:
    """An unbounded friendly name could push the alert past the payload limit."""
    snapshot = _entry_snapshot(_entity("binary_sensor.w", "Window " * 2000))

    subtitle = _build_subtitle(_away_entry("binary_sensor.w"), None, snapshot)  # type: ignore[arg-type]

    assert len(subtitle) <= 70
    assert subtitle.endswith("\u2026 open")


@pytest.mark.parametrize(
    ("entity_id", "device_class"),
    [
        ("binary_sensor.front_door_lock", "lock"),
        ("binary_sensor.window_heater_running", "running"),
        ("binary_sensor.window_sensor", None),
    ],
)
def test_open_entry_subtitle_never_calls_a_non_entry_device_open(
    entity_id: str, device_class: str | None
) -> None:
    """
    Approved entry rules pick devices by name; "on" is not always "open".

    A lock reporting "on" is unlocked, a window heater "on" is running.
    """
    finding = _approved_entry("open_entry_at_night_while_away", entity_id)
    snapshot = _entry_snapshot(_entity(entity_id, "Device", device_class))

    subtitle = _build_subtitle(finding, None, snapshot)  # type: ignore[arg-type]

    assert subtitle == _display_type(finding)


@pytest.mark.parametrize("attributes", [{"device_class": ["window"]}, ["window"]])
def test_open_entry_subtitle_survives_malformed_attributes(attributes: Any) -> None:
    """A malformed device class from an integration must not lose the alert."""
    finding = _approved_entry("open_any_window_at_night_while_away", "sensor.w")
    entity = {**_entity("sensor.w", "Window"), "attributes": attributes}

    subtitle = _build_subtitle(finding, None, _entry_snapshot(entity))  # type: ignore[arg-type]

    assert subtitle == _display_type(finding)


def test_open_entry_subtitle_caps_the_id_derived_name() -> None:
    entity_id = "binary_sensor." + "very_long_window_" * 15
    snapshot = _entry_snapshot(_entity(entity_id, None))

    subtitle = _build_subtitle(_away_entry(entity_id), None, snapshot)  # type: ignore[arg-type]

    assert len(subtitle) <= 70


def test_open_entry_subtitle_covers_a_cover() -> None:
    finding = _approved_entry("open_entry_while_away", "cover.garage_door")
    snapshot = _entry_snapshot(_entity("cover.garage_door", "Garage Door", None))

    assert _build_subtitle(finding, None, snapshot) == "Garage Door open"  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "template_id",
    [
        "open_entry_while_away",
        "open_entry_when_home",
        "open_entry_at_night",
        "open_entry_at_night_when_home",
        "open_entry_at_night_while_away",
        "open_any_window_at_night_while_away",
    ],
)
def test_open_entry_subtitle_covers_approved_entry_rules(template_id: str) -> None:
    finding = _approved_entry(template_id, "binary_sensor.garage_window")
    snapshot = _entry_snapshot(_entity("binary_sensor.garage_window", "Garage Window"))

    assert _build_subtitle(finding, None, snapshot) == "Garage Window open"  # type: ignore[arg-type]


def test_open_entry_subtitle_matches_an_approved_rule_by_template_not_type() -> None:
    """
    An approved rule's type is its rule id, any slug the model proposed.

    One named "open_entry_while_away" took the built-in branch and read the
    wrong evidence key; one from another template must never read "open".
    """
    entry = _approved_entry(
        "open_entry_while_away", _NOOK, rule_type="open_entry_while_away"
    )
    stale = AnomalyFinding(
        anomaly_id="stale1",
        type="open_entry_while_away",
        severity="low",
        confidence=0.5,
        triggering_entities=["binary_sensor.kitchen_window"],
        evidence={
            "template_id": "entity_staleness",
            "entity_id": "binary_sensor.kitchen_window",
        },
        suggested_actions=[],
        is_sensitive=False,
    )
    snapshot = _entry_snapshot(
        _entity(_NOOK, "Breakfast Nook Center Right Window"),
        _entity("binary_sensor.kitchen_window", "Kitchen Window"),
    )

    assert _build_subtitle(entry, None, snapshot) == (  # type: ignore[arg-type]
        "Breakfast Nook Center Right Window open"
    )
    # Falls back to the label, never "Kitchen Window open".
    assert _build_subtitle(stale, None, snapshot) == _display_type(stale)  # type: ignore[arg-type]


def test_open_entry_subtitle_from_a_real_approved_rule() -> None:
    """The evaluator's evidence has the shape the subtitle reads."""
    snapshot = _entry_snapshot(_entity(_NOOK, "Breakfast Nook Center Right Window"))
    rule = {
        "rule_id": "candidate_nook_window_open_away",
        "template_id": "open_entry_while_away",
        "severity": "medium",
        "confidence": 0.6,
        "params": {"entry_entity_ids": [_NOOK]},
    }

    (finding,) = evaluate_dynamic_rules(snapshot, [rule])  # type: ignore[arg-type]

    assert _build_subtitle(finding, None, snapshot) == (  # type: ignore[arg-type]
        "Breakfast Nook Center Right Window open"
    )


def test_open_entry_subtitle_without_a_device_keeps_the_type_label() -> None:
    finding = _away_entry("binary_sensor.kitchen_door")
    finding.evidence.pop("entity_id")

    assert _build_subtitle(finding, None, _entry_snapshot()) == _display_type(finding)  # type: ignore[arg-type]


def test_open_entry_subtitle_czech() -> None:
    hass = DummyHass()
    hass.config.language = "cs"
    snapshot = _entry_snapshot(_entity("binary_sensor.kitchen_door", None, "door"))

    subtitle = _build_subtitle(
        _away_entry("binary_sensor.kitchen_door"),
        hass,  # type: ignore[arg-type]
        snapshot,  # type: ignore[arg-type]
    )

    assert subtitle == "Kitchen Door: otevřeno"


def test_other_findings_keep_their_type_label_subtitle() -> None:
    finding = _finding_with_severity("high", ftype="unlocked_lock_at_night")

    assert _build_subtitle(finding) == _display_type(finding)


@pytest.mark.asyncio
async def test_async_notify_sends_the_open_entry_subtitle() -> None:
    notifier, hass, _s, _a = _make_notifier(
        {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    )
    snapshot = _entry_snapshot(_entity(_NOOK, "Breakfast Nook Center Right Window"))

    await notifier.async_notify(
        _away_entry(_NOOK),
        snapshot,  # type: ignore[arg-type]
        "The window in the breakfast nook is open.",
    )

    subtitle = hass.services.calls[0]["data"]["data"]["subtitle"]
    assert subtitle == "Breakfast Nook Center Right Window open"


# ---------------------------------------------------------------------------
# Grouped push: the "Also: ..." line (issue #727)
# ---------------------------------------------------------------------------


def _named_snapshot(*names: tuple[str, str]) -> dict[str, Any]:
    snapshot = _minimal_snapshot()
    snapshot["entities"] = [
        {**snapshot["entities"][0], "entity_id": entity_id, "friendly_name": name}
        for entity_id, name in names
    ]
    return snapshot


def _also(
    shown: AnomalyFinding,
    related: list[AnomalyFinding],
    snapshot: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
    hass: Any = None,
) -> tuple[str | None, list[AnomalyFinding]]:
    return related_findings_line(
        shown,
        AlsoPartners(related),
        snapshot if snapshot is not None else _minimal_snapshot(),  # type: ignore[arg-type]
        options or {},
        hass,
    )


def _high(anomaly_id: str, ftype: str, entities: list[str]) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id=anomaly_id,
        type=ftype,
        severity="high",
        confidence=0.5,
        triggering_entities=entities,
        evidence={},
        suggested_actions=[],
        is_sensitive=False,
    )


def _alarm() -> AnomalyFinding:
    return _finding(
        "alarm",
        "alarm_disarmed_during_external_threat",
        triggering_entities=["alarm_control_panel.home", "camera.front"],
    )


def _stranger(
    anomaly_id: str = "stranger",
    ftype: str = "unknown_person_camera_night_home",
    camera: str = "camera.front",
    **evidence: Any,
) -> AnomalyFinding:
    return replace(
        _finding(anomaly_id, ftype, triggering_entities=[camera]),
        evidence={"camera_entity_id": camera, **evidence},
    )


_CAMERA_NAMES = (("camera.front", "Front Camera"), ("camera.back", "Back Camera"))


def test_related_line_names_a_stranger_whatever_leads() -> None:
    """The alarm alert keeps its place; the sighting must still be told (#964)."""
    stranger = _stranger()

    line, named = _also(_alarm(), [stranger], _named_snapshot(*_CAMERA_NAMES))

    assert line == "Also: Unknown person on Front Camera"
    assert named == [stranger]


def test_related_line_puts_a_stranger_before_other_partners() -> None:
    shown = _finding("shown", triggering_entities=["binary_sensor.front_door"])
    window = _finding("w", triggering_entities=["binary_sensor.w1"])
    stranger = _stranger()
    snapshot = _named_snapshot(
        *_CAMERA_NAMES,
        ("binary_sensor.front_door", "Front Door"),
        ("binary_sensor.w1", "Kitchen Window"),
    )

    line, named = _also(shown, [window, stranger], snapshot)

    assert line == "Also: Unknown person on Front Camera, Kitchen Window"
    assert named == [stranger, window]


def test_related_line_names_a_stranger_from_a_dynamic_rule_by_its_template() -> None:
    """A dynamic rule's id may be anything; its template says what it is."""
    stranger = _stranger(
        ftype="v1_subject_camera_person",
        template_id="unknown_person_camera_when_home",
    )

    line, named = _also(_alarm(), [stranger], _named_snapshot(*_CAMERA_NAMES))

    assert line == "Also: Unknown person on Front Camera"
    assert named == [stranger]


def test_related_line_ignores_a_rule_only_named_like_a_stranger() -> None:
    """An approved rule's id comes from the model; its template decides."""
    other = _stranger(
        ftype="unknown_person_camera_battery",
        template_id="low_battery_sensors",
    )

    assert _also(_alarm(), [other], _named_snapshot(*_CAMERA_NAMES)) == (None, [])


def test_related_line_lists_two_sightings_on_one_camera_once() -> None:
    first, second = _stranger("a"), _stranger("b", "unknown_person_camera_no_home")

    line, named = _also(_alarm(), [first, second], _named_snapshot(*_CAMERA_NAMES))

    assert line == "Also: Unknown person on Front Camera"
    assert named == [first, second]


def test_related_line_says_only_a_camera_when_its_name_is_shared() -> None:
    """Two cameras with one name: the line must not point at the wrong one."""
    front, back = _stranger("a"), _stranger("b", camera="camera.back")
    snapshot = _named_snapshot(("camera.front", "Yard"), ("camera.back", "Yard"))

    line, named = _also(_alarm(), [front, back], snapshot)

    assert line == "Also: Unknown person on camera"
    assert named == [front, back]


def test_related_line_leaves_a_stranger_for_another_phone_due() -> None:
    """Told on the wrong phone it would be held and never reach the right one."""
    stranger = _stranger()
    snapshot = _named_snapshot(*_CAMERA_NAMES)

    with patch(
        "custom_components.home_generative_agent.sentinel.notifier"
        "._resolve_notify_service",
        side_effect=lambda finding, *_args: (
            "notify.other" if finding is stranger else "notify.mine"
        ),
    ):
        assert _also(_alarm(), [stranger], snapshot) == (None, [])


def test_related_line_keeps_a_sighting_whose_camera_name_does_not_fit() -> None:
    """Left off, it would go stale before its cooldown ended and never be told."""
    cameras = [f"camera.c{i}" for i in range(6)]
    strangers = [_stranger(f"s{i}", camera=c) for i, c in enumerate(cameras)]
    snapshot = _named_snapshot(*((c, f"Front Door Camera {c[-1]}") for c in cameras))

    line, named = _also(_alarm(), strangers, snapshot)

    assert line is not None
    assert line.endswith("Unknown person on camera")
    assert len(line) <= MAX_ALSO_LINE_CHARS
    assert named == strangers


def test_related_line_caps_a_long_camera_name() -> None:
    """One name cannot take the whole line."""
    stranger = _stranger()
    snapshot = _named_snapshot(("camera.front", "F" * 200))

    line, named = _also(_alarm(), [stranger], snapshot)

    assert line == "Also: Unknown person on " + "F" * 30
    assert named == [stranger]


def test_related_line_names_another_rules_sighting_on_another_camera() -> None:
    """A dynamic rule's type differs from the built-in's, so no device line."""
    shown = _stranger("a", "unknown_person_camera_no_home")
    other = _stranger(
        "b",
        "unknown_person_camera_when_home_camera_back",
        camera="camera.back",
        template_id="unknown_person_camera_when_home",
    )

    line, named = _also(shown, [other], _named_snapshot(*_CAMERA_NAMES))

    assert line == "Also: Unknown person on Back Camera"
    assert named == [other]


def test_related_line_skips_a_sighting_on_the_camera_already_shown() -> None:
    shown = _stranger("a", "unknown_person_camera_no_home")
    same_camera = _stranger("b", "unknown_person_camera_night_home")

    assert _also(shown, [same_camera], _named_snapshot(*_CAMERA_NAMES)) == (None, [])


def test_related_line_lets_a_sighting_alone_name_other_cameras_as_before() -> None:
    """A shown stranger says so itself; other cameras go by device."""
    shown = _stranger("a")
    other = _stranger("b", camera="camera.back")

    line, named = _also(shown, [other], _named_snapshot(*_CAMERA_NAMES))

    assert line == "Also: Back Camera"
    assert named == [other]


def test_related_line_names_partners_by_snapshot_friendly_name() -> None:
    shown = _finding("shown", triggering_entities=["binary_sensor.front_door"])
    kitchen = _finding("k", triggering_entities=["binary_sensor.w1"])
    landing = _finding("l", triggering_entities=["binary_sensor.w2"])
    snapshot = _named_snapshot(
        ("binary_sensor.front_door", "Front Door"),
        ("binary_sensor.w1", "Kitchen Window"),
        ("binary_sensor.w2", "Landing Window"),
    )

    line, named = _also(shown, [kitchen, landing], snapshot)

    assert line == "Also: Kitchen Window, Landing Window"
    assert named == [kitchen, landing]


def test_related_line_lists_a_shared_device_once() -> None:
    """Two partners on one device need one name; both count as named."""
    shown = _finding("shown", triggering_entities=["binary_sensor.front_door"])
    away = _finding("a", triggering_entities=["binary_sensor.kitchen_window"])
    disarmed = _finding("d", triggering_entities=["binary_sensor.kitchen_window"])

    line, named = _also(shown, [away, disarmed])

    assert line == "Also: Kitchen Window"
    assert named == [away, disarmed]


def test_related_line_leaves_a_shared_device_off_the_line() -> None:
    """
    The alarm panel behind every alarm-disarmed finding is not listed.

    Field push: "Also: Home Alarm, Family Room Right Win..." spent the line
    on the panel the push was already about.
    """
    panel = "alarm_control_panel.home_alarm"
    shown = _finding(
        "shown",
        ftype="alarm_disarmed_open_entry",
        triggering_entities=[panel, "binary_sensor.nook_window"],
    )
    family = _finding(
        "family",
        ftype="alarm_disarmed_open_entry",
        triggering_entities=[panel, "binary_sensor.family_room_window"],
    )

    line, named = _also(shown, [family])

    assert line == "Also: Family Room Window"
    assert named == [family]


def test_related_line_never_holds_a_partner_with_no_device_of_its_own() -> None:
    """A partner only on the shown finding's devices adds nothing to name."""
    shown = _finding("shown")
    same_device = _finding("same")

    line, named = _also(shown, [same_device])

    assert line is None
    assert named == []


def test_related_line_never_names_a_finding_without_devices() -> None:
    line, named = _also(_finding("shown"), [_finding("none", triggering_entities=[])])

    assert line is None
    assert named == []


def test_related_line_names_only_the_shown_findings_type() -> None:
    """
    A device name says what is wrong only for the condition the push shows.

    Any severity of a different type keeps its own push. The exception is a
    stranger on camera (#964): "Also: Driveway Camera" would hold it without
    describing it, so it is named by what was seen.
    """
    shown = _high("shown", "open_entry_while_away", ["binary_sensor.front_door"])
    lock = _high("lock", "unlocked_lock_at_night", ["lock.back_door_lock"])
    stranger = _finding(
        "stranger",
        ftype="unknown_person_camera_no_home",
        triggering_entities=["camera.driveway"],
    )
    same_kind = _high("door2", "open_entry_while_away", ["binary_sensor.back_door"])

    line, named = _also(shown, [lock, stranger, same_kind])

    assert line == "Also: Unknown person on camera, Back Door"
    assert named == [stranger, same_kind]


def test_related_line_does_not_name_a_device_sharing_another_devices_name() -> None:
    """
    Two devices called "Front Door" cannot be told apart on the push.

    Matching by name held the open-entry finding behind a lock push that
    never mentioned it.
    """
    shown = _finding("shown", triggering_entities=["lock.front_door"])
    sensor = _finding("sensor", triggering_entities=["binary_sensor.front_door"])
    snapshot = _named_snapshot(
        ("lock.front_door", "Front Door"),
        ("binary_sensor.front_door", "Front Door"),
    )

    line, named = _also(shown, [sensor], snapshot)

    assert line is None
    assert named == []


def test_related_line_checks_collisions_against_the_id_derived_name() -> None:
    """
    The body may name the shown device from its id ("Front Door").

    A second device whose friendly name is "Front Door" cannot be told apart
    from it, even when the shown device's own friendly name differs.
    """
    shown = _finding("shown", triggering_entities=["binary_sensor.front_door"])
    other = _finding("other", triggering_entities=["binary_sensor.side_contact"])
    snapshot = _named_snapshot(
        ("binary_sensor.front_door", "Entry contact"),
        ("binary_sensor.side_contact", "front door"),
    )

    line, named = _also(shown, [other], snapshot)

    assert line is None
    assert named == []


def test_related_line_refuses_both_partners_sharing_a_name() -> None:
    """
    Two partners called "Door" are both refused, not just the second.

    The first used to win and be held as "Also: Door +1 more" though nothing
    said which lock it was.
    """
    shown = _finding("shown", triggering_entities=["lock.front"])
    first = _finding("first", triggering_entities=["lock.garage"])
    second = _finding("second", triggering_entities=["lock.shed"])
    snapshot = _named_snapshot(
        ("lock.front", "Front Door"),
        ("lock.garage", "Door"),
        ("lock.shed", "Door"),
    )

    line, named = _also(shown, [first, second], snapshot)

    assert line is None
    assert named == []


def test_related_line_refuses_a_name_another_device_in_the_home_has() -> None:
    """A device sharing its name with one outside the push cannot be told apart."""
    shown = _finding("shown", triggering_entities=["binary_sensor.front_door"])
    window = _finding("w", triggering_entities=["binary_sensor.window_1"])
    snapshot = _named_snapshot(
        ("binary_sensor.front_door", "Front Door"),
        ("binary_sensor.window_1", "Window Sensor"),
        ("binary_sensor.window_2", "Window Sensor"),
    )

    line, named = _also(shown, [window], snapshot)

    assert line is None
    assert named == []


def test_related_line_refuses_the_appliance_name_the_body_shows() -> None:
    """
    The appliance copy calls "Dishwasher Power" "Dishwasher".

    A second sensor named "Dishwasher" read as the shown appliance on the
    also line, while it was held.
    """
    shown = _finding("shown", triggering_entities=["sensor.dishwasher_power"])
    other = _finding("other", triggering_entities=["sensor.kitchen_plug"])
    snapshot = _named_snapshot(
        ("sensor.dishwasher_power", "Dishwasher Power"),
        ("sensor.kitchen_plug", "Dishwasher"),
    )

    line, named = _also(shown, [other], snapshot)

    assert line is None
    assert named == []


@pytest.mark.parametrize("raw", ["\u200b", "\u202e\u200b ", "Hall, Upstairs"])
def test_related_line_never_names_an_invisible_or_ambiguous_name(raw: str) -> None:
    shown = _finding("shown")
    hidden = _finding("hidden", triggering_entities=["binary_sensor.hall"])
    snapshot = _named_snapshot(("binary_sensor.hall", raw))

    line, named = _also(shown, [hidden], snapshot)

    assert line is None
    assert named == []


def test_related_line_strips_control_characters_from_names() -> None:
    shown = _finding("shown")
    window = _finding("w", triggering_entities=["binary_sensor.w"])
    snapshot = _named_snapshot(("binary_sensor.w", "Kitchen\u202e\nWindow"))

    line, _named = _also(shown, [window], snapshot)

    assert line == "Also: Kitchen Window"


def test_related_line_leaves_out_a_partner_routed_to_another_phone() -> None:
    shown = _finding("shown", triggering_entities=["binary_sensor.front_door"])
    garage = _finding("garage", triggering_entities=["binary_sensor.garage_door"])
    snapshot = _minimal_snapshot(area="Front")
    snapshot["entities"].append(
        {
            **snapshot["entities"][0],
            "entity_id": "binary_sensor.garage_door",
            "area": "Garage",
        }
    )
    options = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_phone",
        CONF_SENTINEL_AREA_NOTIFY_MAP: {"Garage": "notify.mobile_app_garage"},
    }

    line, named = _also(shown, [garage], snapshot, options)

    assert line is None
    assert named == []


def test_related_line_names_a_multi_device_finding_only_whole() -> None:
    """A finding counts as named only when every one of its devices is listed."""
    shown = _finding("shown")
    long_name = "binary_sensor." + "very_long_window_name_" * 2
    first = _finding("first", triggering_entities=["binary_sensor.kitchen_window"])
    pair = _finding("pair", triggering_entities=[long_name + "c", long_name + "d"])

    line, named = _also(shown, [first, pair])

    assert named == [first]
    assert line is not None
    assert len(line) <= MAX_ALSO_LINE_CHARS
    assert line.endswith("+2 more")


def test_related_line_leaves_out_a_partner_whose_name_alone_overflows() -> None:
    huge = _finding("huge", triggering_entities=["binary_sensor." + "x" * 200])

    line, named = _also(_finding("shown"), [huge])

    assert line is None
    assert named == []


def test_related_line_czech() -> None:
    hass = DummyHass()
    hass.config.language = "cs"
    window = _finding("w", triggering_entities=["binary_sensor.kitchen_window"])

    line, _named = _also(_finding("shown"), [window], hass=hass)

    assert line == "Také: Kitchen Window"


@pytest.mark.asyncio
async def test_async_notify_appends_also_line_to_push_and_persistent() -> None:
    notifier, hass, _s, _a = _make_notifier(
        {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    )
    finding = _finding_with_severity("high", anomaly_id="also1")

    await notifier.async_notify(
        finding,
        _minimal_snapshot(),  # type: ignore[arg-type]
        "Front door is open.",
        also_line="Also: Kitchen_Window",
    )

    message = hass.services.calls[0]["data"]["message"]
    assert message == "Front door is open.\nAlso: Kitchen_Window"
    # The buttons still answer for the shown finding alone.
    actions = hass.services.calls[0]["data"]["data"]["actions"]
    assert all(action["action"].endswith("_also1") for action in actions)

    notifier_p, hass_p, _s, _a = _make_notifier({})
    await notifier_p.async_notify(
        finding,
        _minimal_snapshot(),  # type: ignore[arg-type]
        "Front door is open.",
        also_line="Also: Kitchen_Window",
    )
    persistent = hass_p.services.calls[0]["data"]["message"]
    assert persistent == "Front door is open.\n\nAlso: Kitchen\\_Window"


@pytest.mark.asyncio
async def test_grouped_push_is_never_held_for_the_burst_batch() -> None:
    """
    The engine holds every finding the also line names, so it must go out now.

    The batch can cut a line past its cap or be lost at unload.
    """
    notifier, hass, _s, _a = _make_notifier(
        {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    )
    snapshot = _minimal_snapshot()
    for i in range(3):
        await notifier.async_notify(
            _finding_with_severity("low", anomaly_id=f"burst{i}"),
            snapshot,  # type: ignore[arg-type]
            f"Burst {i}.",
        )

    sent = await notifier.async_notify(
        _finding_with_severity("low", anomaly_id="grouped"),
        snapshot,  # type: ignore[arg-type]
        "Front door is open.",
        also_line="Also: Kitchen Window",
    )

    assert sent is True
    assert notifier._held_batch == []
    assert hass.services.calls[-1]["data"]["message"].endswith("Also: Kitchen Window")


# ---------------------------------------------------------------------------
# Same-device conditions on the also line (field test of #727)
# ---------------------------------------------------------------------------

_GARAGE = "binary_sensor.garage_and_play_room_windows"
_PANEL = "alarm_control_panel.home_alarm"
_KITCHEN = "binary_sensor.kitchen_bay_window_upstairs"


def _rule_finding(
    anomaly_id: str,
    rule_type: str,
    evidence: dict[str, Any],
    entities: list[str],
    severity: str = "medium",
) -> AnomalyFinding:
    return AnomalyFinding(
        anomaly_id=anomaly_id,
        type=rule_type,
        severity=severity,  # type: ignore[arg-type]
        confidence=0.6,
        triggering_entities=entities,
        evidence=evidence,
        suggested_actions=[],
        is_sensitive=False,
    )


def _garage_group() -> tuple[AnomalyFinding, dict[str, AnomalyFinding]]:
    """Replay of the overnight group: one window, six rules, 2026-10-07."""
    shown = _rule_finding(
        "night",
        "open_entry_at_night_when_home_window",
        {"template_id": "open_entry_at_night_when_home", "entry_entity_id": _GARAGE},
        [_GARAGE],
    )
    partners = {
        "home": _rule_finding(
            "home",
            "open_entry_when_home_window",
            {"template_id": "open_entry_when_home", "entry_entity_id": _GARAGE},
            [_GARAGE],
        ),
        "disarmed": _rule_finding(
            "disarmed",
            "alarm_disarmed_open_entry_alarm_control_panel_home_alarm",
            {"template_id": "alarm_disarmed_open_entry", "entry_entity_id": _GARAGE},
            [_PANEL, _GARAGE],
            severity="high",
        ),
        "duration": _rule_finding(
            "duration",
            "candidate_garage_window_open_away_night",
            {
                "template_id": "entity_state_duration",
                "entity_id": _GARAGE,
                "state": "on",
            },
            [_GARAGE],
        ),
        "openings": _rule_finding(
            "openings",
            "multiple_openings_simultaneous",
            {"template_id": "multiple_entries_open"},
            ["binary_sensor.garage_door", _GARAGE],
            severity="high",
        ),
        "motion": _rule_finding(
            "motion",
            "motion_at_night_disarmed",
            {"template_id": "motion_detected_at_night_while_alarm_disarmed"},
            [_PANEL, "binary_sensor.backyard_motion"],
            severity="low",
        ),
    }
    return shown, partners


def _motion_finding(
    motion_states: dict[str, str] | None,
    *,
    template_id: str = "motion_detected_at_night_while_alarm_disarmed",
) -> AnomalyFinding:
    """Return a motion-while-disarmed finding as its template builds it: panel first."""
    motion_ids = (
        list(motion_states) if motion_states else ["binary_sensor.backyard_motion"]
    )
    evidence: dict[str, Any] = {
        "template_id": template_id,
        "alarm_entity_id": _PANEL,
        "alarm_state": "disarmed",
        "motion_entity_ids": motion_ids,
    }
    if motion_states is not None:
        evidence["motion_states"] = motion_states
    return _rule_finding(
        "motion", "motion_at_night_disarmed", evidence, [_PANEL, *motion_ids], "low"
    )


def test_motion_fallback_text_names_the_motion_not_the_alarm_panel() -> None:
    """The panel is context; the push says where the motion was (#731)."""
    finding = _motion_finding({"binary_sensor.backyard_motion": "on"})
    body = _notifier_mod._fallback_message(finding)
    assert body.startswith("Motion at night, alarm disarmed: Backyard Motion.")
    assert "Home Alarm" not in body
    assert _mobile_message(None, finding).startswith(
        "Motion at night, alarm disarmed: Backyard Motion."
    )


def test_motion_fallback_names_the_sensor_that_is_on() -> None:
    """Two sensors watched, the second one tripped: the second is named."""
    finding = _motion_finding(
        {
            "binary_sensor.front_gate_motion": "off",
            "binary_sensor.backyard_motion": "on",
        }
    )
    assert _notifier_mod._subject_entity(finding) == "binary_sensor.backyard_motion"
    assert "Backyard Motion" in _notifier_mod._fallback_message(finding)
    # Without states (an older stored finding) the first listed sensor is named.
    assert _notifier_mod._subject_entity(_motion_finding(None)) == (
        "binary_sensor.backyard_motion"
    )


def test_motion_persistent_fallback_lists_the_motion_before_the_panel() -> None:
    finding = _motion_finding({"binary_sensor.backyard_motion": "on"})
    persistent = _persistent_message(None, finding)
    assert persistent.index("Backyard Motion") < persistent.index("Home Alarm")


def test_motion_home_present_persistent_lists_motion_before_panel_and_person() -> None:
    """The home-present template: motion first, then the panel and presence (#731)."""
    finding = _rule_finding(
        "home_present",
        "motion_while_disarmed_home",
        {
            "template_id": "motion_while_alarm_disarmed_and_home_present",
            "alarm_entity_id": _PANEL,
            "alarm_state": "disarmed",
            "motion_entity_ids": ["binary_sensor.backyard_motion"],
            "motion_states": {"binary_sensor.backyard_motion": "on"},
            "home_entity_ids": ["person.lindo"],
            "home_states": {"person.lindo": "home"},
        },
        [_PANEL, "binary_sensor.backyard_motion", "person.lindo"],
        "low",
    )
    assert _notifier_mod._subject_entity(finding) == "binary_sensor.backyard_motion"
    assert "Backyard Motion" in _notifier_mod._fallback_message(finding)
    persistent = _persistent_message(None, finding)
    assert (
        persistent.index("Backyard Motion")
        < persistent.index("Home Alarm")
        < persistent.index("Lindo")
    )


def test_motion_away_subject_is_the_tripped_sensor_not_the_first_configured() -> None:
    """The away templates list every configured sensor but trigger on the tripped ones."""
    finding = _rule_finding(
        "away",
        "motion_while_away",
        {
            "template_id": "motion_detected_while_away",
            "anyone_home": False,
            "motion_entity_ids": [
                "binary_sensor.front_gate_motion",
                "binary_sensor.backyard_motion",
            ],
            "motion_states": {
                "binary_sensor.front_gate_motion": "off",
                "binary_sensor.backyard_motion": "on",
            },
            "unresolved_entity_ids": [],
        },
        ["binary_sensor.backyard_motion"],
        "medium",
    )
    subject = _notifier_mod._subject_entity(finding)
    assert subject == "binary_sensor.backyard_motion"
    assert subject in finding.triggering_entities


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        ({"motion_entity_ids": "binary_sensor.x"}, None),
        ({"motion_entity_ids": [["nested"], 5, None]}, None),
        (
            {"motion_entity_ids": ["binary_sensor.idle", "binary_sensor.x"]},
            "binary_sensor.x",
        ),
        (
            {
                "motion_entity_ids": ["binary_sensor.idle", "binary_sensor.x"],
                "motion_states": ["on"],
            },
            "binary_sensor.x",
        ),
    ],
)
def test_motion_subject_survives_odd_stored_evidence(
    evidence: dict[str, Any], expected: str | None
) -> None:
    """A hand-edited rule's evidence neither raises nor names an untripped sensor."""
    finding = _rule_finding(
        "odd", "motion_at_night_disarmed", evidence, [_PANEL, "binary_sensor.x"]
    )
    assert _notifier_mod._subject_entity(finding) == expected


def test_fallback_text_still_names_the_first_entity_without_a_subject() -> None:
    """A multi-entity finding with no nameable subject reads as before."""
    finding = _rule_finding(
        "two",
        "multiple_openings_simultaneous",
        {"template_id": "multiple_entries_open"},
        ["binary_sensor.garage_door", _GARAGE],
        "high",
    )
    assert _notifier_mod._subject_entity(finding) is None
    assert "Garage Door" in _notifier_mod._fallback_message(finding)


def _garage_snapshot(
    friendly_name: str = "Garage and Play Room Windows",
    device_class: str | None = "window",
    domain: str = "binary_sensor",
) -> dict[str, Any]:
    snapshot = _minimal_snapshot()
    snapshot["entities"] = [
        {
            **snapshot["entities"][0],
            "entity_id": _GARAGE,
            "domain": domain,
            "friendly_name": friendly_name,
            "attributes": {"device_class": device_class} if device_class else {},
        },
        # The home's only alarm panel: "alarm disarmed" identifies it.
        {
            **snapshot["entities"][0],
            "entity_id": _PANEL,
            "domain": "alarm_control_panel",
            "friendly_name": "Home Alarm",
            "attributes": {},
        },
    ]
    return snapshot


def test_related_line_folds_one_windows_conditions_into_one_push() -> None:
    """
    Field test: one open window tripped six rules overnight, 14 pushes.

    Its curated conditions are named with the window; rules without a
    curated phrase, and rules about other devices, keep their own push.
    """
    shown, partners = _garage_group()

    line, named = _also(shown, list(partners.values()), _garage_snapshot())

    assert line == (
        "Also: Garage and Play Room Windows "
        "(alarm disarmed, open while home, open too long)"
    )
    assert {f.anomaly_id for f in named} == {"disarmed", "home", "duration"}


def test_related_line_gives_held_conditions_only_the_room_due_ones_leave() -> None:
    """
    A due window is named before any held condition takes the room (#736).

    Held conditions placed first pushed a due window off the line, so it got
    its own push after its cooldown: the extra push #736 removes.
    """
    shown, partners = _garage_group()
    kitchen = _rule_finding(
        "kitchen",
        "open_entry_at_night_when_home_window",
        {"template_id": "open_entry_at_night_when_home", "entry_entity_id": _KITCHEN},
        [_KITCHEN],
    )
    snapshot = _garage_snapshot()
    snapshot["entities"].append(
        {
            **snapshot["entities"][0],
            "entity_id": _KITCHEN,
            "friendly_name": "Kitchen Bay Window Upstairs",
        }
    )

    line, named = related_findings_line(
        shown,
        AlsoPartners(
            due=[kitchen],
            held=[partners["disarmed"], partners["home"], partners["duration"]],
        ),
        cast("Any", snapshot),
        {},
    )

    assert line == (
        "Also: Garage and Play Room Windows (alarm disarmed, open while home), "
        "Kitchen Bay Window Upstairs"
    )
    assert {f.anomaly_id for f in named} == {"kitchen", "disarmed", "home"}


def test_related_line_never_uses_an_approved_rules_own_label() -> None:
    """A rule id the model wrote can name another condition entirely."""
    shown, _partners = _garage_group()
    away_named = _rule_finding(
        "away",
        "candidate_garage_window_open_away_night",
        {"template_id": "baseline_deviation", "entity_id": _GARAGE},
        [_GARAGE],
    )

    assert _also(shown, [away_named], _garage_snapshot()) == (None, [])


def test_related_line_names_a_repeat_of_the_shown_condition_with_its_phrase() -> None:
    """
    A partner is held only when its own phrase is on the line.

    Eliding a phrase the shown finding "already states" relied on copy that,
    for an unlabeled approved rule, never says it.
    """
    shown, partners = _garage_group()
    repeat = _rule_finding(
        "repeat",
        "candidate_1",
        {"template_id": "open_entry_at_night", "entry_entity_id": _GARAGE},
        [_GARAGE],
    )

    line, named = _also(shown, [repeat, partners["disarmed"]], _garage_snapshot())

    assert line == "Also: Garage and Play Room Windows (alarm disarmed, open at night)"
    assert {f.anomaly_id for f in named} == {"repeat", "disarmed"}


@pytest.mark.parametrize(
    ("device_class", "domain"),
    [("motion", "binary_sensor"), ("lock", "binary_sensor"), (None, "light")],
)
def test_related_line_never_calls_a_non_entry_device_open(
    device_class: str | None, domain: str
) -> None:
    """Approved rules pick devices by name; "on" is not always "open"."""
    shown, partners = _garage_group()

    line, named = _also(
        shown,
        [partners["duration"], partners["home"]],
        _garage_snapshot(device_class=device_class, domain=domain),
    )

    assert line is None
    assert named == []


def test_related_line_says_unlocked_only_for_a_lock() -> None:
    lock_id = "lock.garage_door_lock"
    shown = _rule_finding(
        "shown",
        "unlocked_lock_at_night",
        {"entity_id": lock_id},
        [lock_id],
        severity="high",
    )
    unlocked = _rule_finding(
        "unlocked",
        "candidate_lock_open",
        {
            "template_id": "entity_state_duration",
            "entity_id": lock_id,
            "state": "unlocked",
        },
        [lock_id],
    )
    snapshot = _minimal_snapshot()
    snapshot["entities"] = [
        {
            **snapshot["entities"][0],
            "entity_id": lock_id,
            "domain": "lock",
            "friendly_name": "Garage Door Lock",
            "attributes": {},
        }
    ]

    line, named = _also(shown, [unlocked], snapshot)

    assert line == "Also: Garage Door Lock (unlocked too long)"
    assert named == [unlocked]


def test_related_line_never_leaves_an_alarm_panel_unidentified() -> None:
    """
    With two panels, "alarm disarmed" does not say which one.

    Neither panel's finding is the shown one, so neither is named.
    """
    shown, partners = _garage_group()
    other_panel = _rule_finding(
        "other-panel",
        "alarm_disarmed_open_entry_alarm_control_panel_studio",
        {"template_id": "alarm_disarmed_open_entry", "entry_entity_id": _GARAGE},
        ["alarm_control_panel.studio", _GARAGE],
        severity="high",
    )
    snapshot = _garage_snapshot()
    snapshot["entities"].append(
        {**snapshot["entities"][1], "entity_id": "alarm_control_panel.studio"}
    )

    line, named = _also(shown, [partners["disarmed"], other_panel], snapshot)

    assert line is None
    assert named == []


def test_related_line_names_the_shown_findings_own_panel() -> None:
    """A panel the push is already about needs no name, even with two."""
    _shown, partners = _garage_group()
    shown = partners["disarmed"]
    duration = partners["duration"]
    snapshot = _garage_snapshot()
    snapshot["entities"].append(
        {**snapshot["entities"][1], "entity_id": "alarm_control_panel.studio"}
    )

    line, named = _also(shown, [duration], snapshot)

    assert line == "Also: Garage and Play Room Windows (open too long)"
    assert named == [duration]


def test_related_line_does_not_treat_a_lone_select_as_the_alarm() -> None:
    """An approved alarm rule may watch an alarm-mode select, not a panel."""
    shown, _partners = _garage_group()
    select_alarm = _rule_finding(
        "select-alarm",
        "alarm_disarmed_open_entry_select_alarm_mode",
        {"template_id": "alarm_disarmed_open_entry", "entry_entity_id": _GARAGE},
        ["select.alarm_mode", _GARAGE],
        severity="high",
    )
    snapshot = _garage_snapshot()
    snapshot["entities"].append(
        {
            **snapshot["entities"][0],
            "entity_id": "select.alarm_mode",
            "domain": "select",
        }
    )

    assert _also(shown, [select_alarm], snapshot) == (None, [])


def test_related_line_refuses_text_matching_an_invisible_char_lookalike() -> None:
    shown, partners = _garage_group()
    snapshot = _garage_snapshot()
    snapshot["entities"].append(
        {
            **snapshot["entities"][0],
            "entity_id": "binary_sensor.decoy",
            "friendly_name": "Garage and Play\u200b Room Windows (alarm disarmed)",
        }
    )

    assert _also(shown, [partners["disarmed"]], snapshot) == (None, [])


def test_related_line_refuses_text_matching_another_devices_name() -> None:
    """The rendered "<device> (<condition>)" must not be some device's name."""
    shown, partners = _garage_group()
    snapshot = _garage_snapshot()
    snapshot["entities"].append(
        {
            **snapshot["entities"][0],
            "entity_id": "binary_sensor.decoy",
            "friendly_name": "Garage and Play Room Windows (alarm disarmed)",
        }
    )

    line, named = _also(shown, [partners["disarmed"]], snapshot)

    assert line is None
    assert named == []


def test_related_line_refuses_a_name_that_looks_like_conditions() -> None:
    shown, partners = _garage_group()

    line, named = _also(
        shown,
        [partners["disarmed"]],
        _garage_snapshot(friendly_name="Garage Window (open too long)"),
    )

    assert line is None
    assert named == []


def test_a_motion_rule_on_a_door_folds_an_open_entry_push_about_that_door() -> None:
    """
    A motion finding can head a fold since #731: its subject is its sensor.

    Only when that sensor is a door or window device with a partner whose
    curated phrase is true of it; the phrase names the device the push is
    about, so the fold is the design's intent.
    """
    shown = _rule_finding(
        "motion",
        "motion_at_night_disarmed",
        {
            "template_id": "motion_detected_at_night_while_alarm_disarmed",
            "alarm_entity_id": _PANEL,
            "motion_entity_ids": [_GARAGE],
            "motion_states": {_GARAGE: "on"},
        },
        [_PANEL, _GARAGE],
        "low",
    )
    _shown, partners = _garage_group()

    line, named = _also(shown, [partners["home"]], _garage_snapshot())

    assert line == "Also: Garage and Play Room Windows (open while home)"
    assert [f.anomaly_id for f in named] == ["home"]


def test_a_motion_rule_on_a_motion_sensor_folds_nothing() -> None:
    """An ordinary motion sensor has no curated phrase: the line is as before #731."""
    shown = _rule_finding(
        "motion",
        "motion_at_night_disarmed",
        {
            "template_id": "motion_detected_at_night_while_alarm_disarmed",
            "alarm_entity_id": _PANEL,
            "motion_entity_ids": ["binary_sensor.backyard_motion"],
            "motion_states": {"binary_sensor.backyard_motion": "on"},
        },
        [_PANEL, "binary_sensor.backyard_motion"],
        "low",
    )
    snapshot = _garage_snapshot()
    snapshot["entities"].append(
        {
            **snapshot["entities"][0],
            "entity_id": "binary_sensor.backyard_motion",
            "friendly_name": "Backyard Motion",
            "attributes": {"device_class": "motion"},
        }
    )
    _shown, partners = _garage_group()

    line, named = _also(shown, list(partners.values()), snapshot)

    assert line is None
    assert named == []


def test_related_line_same_device_condition_respects_routing() -> None:
    shown, partners = _garage_group()
    snapshot = _garage_snapshot()
    snapshot["entities"][0]["area"] = "Garage"
    snapshot["entities"].append(
        {**snapshot["entities"][0], "entity_id": _PANEL, "area": "Hall"}
    )
    options = {
        CONF_NOTIFY_SERVICE: "notify.mobile_app_phone",
        CONF_SENTINEL_AREA_NOTIFY_MAP: {"Hall": "notify.mobile_app_hall"},
    }

    line, named = _also(shown, [partners["disarmed"]], snapshot, options)

    assert line is None
    assert named == []


def test_related_line_same_device_conditions_czech() -> None:
    hass = DummyHass()
    hass.config.language = "cs"
    shown, partners = _garage_group()

    line, _named = _also(shown, [partners["disarmed"]], _garage_snapshot(), hass=hass)

    assert line == "Také: Garage and Play Room Windows (alarm vypnutý)"


@pytest.mark.asyncio
async def test_a_silenced_sentinel_drops_the_held_batch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Level 0 (#783): alerts batched before it was set are not flushed."""
    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    notifier.set_silence_check(lambda: True)
    finding = _finding_with_severity("low", anomaly_id="held1")
    notifier._held_batch.append((finding, "Some message", "notify.mobile_app_phone"))

    suppression = cast("Any", notifier)._suppression
    suppression.state.pending_prompts["held1"] = "2025-01-01T00:00:00+00:00"

    with caplog.at_level(logging.WARNING):
        notifier._async_flush_batch()
        await hass.drain_tasks()

    assert hass.services.calls == []
    assert notifier._held_batch == []
    # Said, not hidden at debug: these alerts were counted as sent.
    assert any(
        r.levelno == logging.WARNING and finding.type in r.getMessage()
        for r in caplog.records
    )
    # A prompt with no push behind it no longer holds the finding back.
    assert "held1" not in suppression.state.pending_prompts


@pytest.mark.asyncio
async def test_a_silenced_sentinel_sends_no_daily_digest() -> None:
    """Level 0 (#783): no digest, even for alerts sent earlier that day."""
    from homeassistant.util import dt as dt_util

    records = [_notified_record(dt_util.utcnow().isoformat(), severity="high")]
    notifier, hass, _store = _make_digest_notifier(records=records)
    notifier.set_silence_check(lambda: True)

    await notifier._async_run_daily_digest()

    assert hass.services.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ftype",
    [
        "radio_new_device_joined",
        "network_unknown_device_joined",
        "network_public_ip_changed",
        "network_upnp_port_mapping_added",
    ],
)
async def test_a_change_alert_is_never_held_for_the_batch(ftype: str) -> None:
    """
    A change alert counts as delivered once handed over (#783).

    Held in the batch, a level 0 set before the flush would drop it for good.
    """
    from datetime import datetime as _dt

    options = {CONF_NOTIFY_SERVICE: "notify.mobile_app_phone"}
    notifier, hass, _suppression, _action_handler = _make_notifier(options)
    now = _dt.now()  # noqa: DTZ005 - the notifier's own clock (rate window)
    notifier._notification_times = [now, now, now]
    finding = _finding_with_severity("low", anomaly_id="chg1", ftype=ftype)

    assert await notifier.async_notify(finding, _minimal_snapshot(), None)  # type: ignore[arg-type]
    await hass.drain_tasks()

    assert notifier._held_batch == []
    assert len(hass.services.calls) == 1


# ---------------------------------------------------------------------------
# Localized deterministic bodies and curated labels (follow-up to #523 / #696)
# ---------------------------------------------------------------------------


def _l10n_hass(language: str) -> Any:
    hass = DummyHass()
    hass.config.language = language
    return hass


def test_appliance_message_localizes_and_english_is_unchanged() -> None:
    finding = _appliance_finding()
    english = (
        "Washer drew about 296 W for 633 min, above the 60 min threshold. Check it."
    )
    assert _appliance_power_duration_mobile_message(finding) == english
    assert (
        _appliance_power_duration_mobile_message(finding, _l10n_hass("en")) == english
    )
    assert _appliance_power_duration_mobile_message(finding, _l10n_hass("cs")) == (
        "Washer: odběr asi 296 W, trvá 633 min (limit 60 min). Zkontrolujte spotřebič."
    )


def test_appliance_message_without_threshold_reads_naturally() -> None:
    evidence = {"friendly_name": "Washer Power", "power_w": 100, "duration_min": 70}
    finding = _appliance_finding(evidence=evidence)
    assert _appliance_power_duration_mobile_message(finding) == (
        "Washer drew about 100 W for 70 min, above the configured threshold. Check it."
    )
    assert _appliance_power_duration_mobile_message(finding, _l10n_hass("cs")) == (
        "Washer: odběr asi 100 W, trvá 70 min (přes nastavený limit). "
        "Zkontrolujte spotřebič."
    )


def test_alarm_disarmed_message_is_localized() -> None:
    from homeassistant.util import dt as dt_util

    evidence = {
        "camera_friendly_name": "Front Camera",
        "camera_activity_age_minutes": 4,
    }
    cs = _l10n_hass("cs")
    assert _alarm_disarmed_mobile_message(_alarm_finding(evidence=evidence), cs) == (
        "Front Camera: neznámá osoba před 4 min. Alarm je teď vypnutý. "
        "Zapněte alarm nebo si prohlédněte kameru."
    )
    # An older disarm names the date. Non-English text must not depend on the
    # platform-specific strftime flags English uses.
    evidence["alarm_last_changed"] = "2020-01-15T07:05:00+00:00"
    parsed = dt_util.parse_datetime("2020-01-15T07:05:00+00:00")
    assert parsed is not None
    local = dt_util.as_local(parsed)
    message = _alarm_disarmed_mobile_message(_alarm_finding(evidence=evidence), cs)
    expected_since = f"{local.day}. {local.month}. v {local.hour}:{local.minute:02d}"
    assert f"Alarm je vypnutý od {expected_since}." in message


def test_alarm_disarmed_message_without_camera_uses_localized_fallback() -> None:
    finding = _alarm_finding(evidence={"alarm_last_changed": ""})
    assert _alarm_disarmed_mobile_message(finding, _l10n_hass("cs")) == (
        "Kamera: neznámá osoba. Alarm je teď vypnutý. "
        "Zapněte alarm nebo si prohlédněte kameru."
    )
    assert _alarm_disarmed_mobile_message(finding) == (
        "A camera saw an unrecognized person. The alarm is currently disarmed. "
        "Arm the alarm or view the camera."
    )


def test_alarm_disarmed_open_entry_message_is_localized() -> None:
    finding = AnomalyFinding(
        anomaly_id="oe1",
        type="candidate_1",
        severity="medium",
        confidence=0.8,
        triggering_entities=["binary_sensor.front_door"],
        evidence={
            "template_id": "alarm_disarmed_open_entry",
            "entry_entity_id": "binary_sensor.front_door",
        },
        suggested_actions=[],
        is_sensitive=False,
    )
    assert _alarm_disarmed_open_entry_mobile_message(finding) == (
        "Front Door is open. Alarm is disarmed. Close it or snooze if expected."
    )
    assert _alarm_disarmed_open_entry_mobile_message(finding, _l10n_hass("cs")) == (
        "Front Door: otevřeno. Alarm je vypnutý. "
        "Zavřete to, nebo ztlumte upozornění, pokud je to v pořádku."
    )


def test_baseline_deviation_message_is_localized() -> None:
    finding = _baseline_finding(_humidity_evidence())
    english = _baseline_deviation_mobile_message(finding)
    assert _baseline_deviation_mobile_message(finding, _l10n_hass("en")) == english
    assert _baseline_deviation_mobile_message(finding, _l10n_hass("cs")) == (
        "Playroom Attic Humidity: 65.0% oproti obvyklým 49.2% (32 % nad normálem). "
        "Stojí za kontrolu."
    )


def test_baseline_deviation_message_without_values_is_localized() -> None:
    evidence = _humidity_evidence(
        current_value=None, baseline_value=None, deviation_direction="below"
    )
    finding = _baseline_finding(evidence)
    assert _baseline_deviation_mobile_message(finding, _l10n_hass("cs")) == (
        "Playroom Attic Humidity: hodnota 32 % pod normálem. Stojí za kontrolu."
    )


def test_entity_staleness_person_message_is_localized() -> None:
    finding = _staleness_finding(age_hours=42.0)
    assert _entity_staleness_mobile_message(finding, _l10n_hass("cs")) == (
        "Poloha osoby Lindo St Angel se neaktualizuje už asi 1 den. "
        "Zkontrolujte, zda je telefon zapnutý a dostupný."
    )


@pytest.mark.parametrize(
    ("age_hours", "czech_age", "english_age"),
    [
        (1.2, "asi 1 hodinu", "about 1 hour"),
        (2, "asi 2 hodiny", "about 2 hours"),
        (5, "asi 5 hodin", "about 5 hours"),
        (21, "asi 21 hodin", "about 21 hours"),
        (23, "asi 23 hodiny", "about 23 hours"),
        (30, "asi 1 den", "about 1 day"),
        (100, "asi 4 dny", "about 4 days"),
        (123, "asi 5 dní", "about 5 days"),
        (24 * 22 + 1, "asi 22 dny", "about 22 days"),
    ],
)
def test_entity_staleness_message_inflects_durations(
    age_hours: float, czech_age: str, english_age: str
) -> None:
    finding = _staleness_finding(
        entity_id="sensor.attic_temp", friendly_name="Teplota", age_hours=age_hours
    )
    assert _entity_staleness_mobile_message(finding, _l10n_hass("cs")) == (
        f"Data senzoru Teplota se neaktualizují už {czech_age}. Zkontrolujte senzor."
    )
    assert _entity_staleness_mobile_message(finding) == (
        f"Teplota data has been outdated for {english_age}. Please check the sensor."
    )


def _security_device_finding(
    count: int, *, with_display: bool = True
) -> AnomalyFinding:
    """Build the finding the way SecurityDeviceUnavailableRule does."""
    ids = [f"camera.c{i}" for i in range(1, count + 1)]
    names = {entity_id: f"Camera {i}" for i, entity_id in enumerate(ids, start=1)}
    minutes = {entity_id: 50 + i for i, entity_id in enumerate(ids, start=1)}
    listed = ", ".join(f"{names[e]} ({minutes[e]} min)" for e in ids)
    noun = "security device" if count == 1 else "security devices"
    evidence: dict[str, Any] = {
        "entity_ids": ids,
        "threshold_minutes": 30,
        "summary": f"{count} {noun} unavailable longer than 30 minutes: {listed}.",
    }
    if with_display:
        evidence["friendly_names"] = names
        evidence["unavailable_minutes"] = minutes
    return AnomalyFinding(
        anomaly_id="sdu1",
        type="security_device_unavailable",
        severity="high",
        confidence=0.9,
        triggering_entities=ids,
        evidence=evidence,
        suggested_actions=["check_sensor"],
        is_sensitive=True,
    )


_CS_ONE = "1 bezpečnostní zařízení nedostupné déle než 30 min: Camera 1 (51 min)."
_CS_TWO = (
    "2 bezpečnostní zařízení nedostupná déle než 30 min: "
    "Camera 1 (51 min), Camera 2 (52 min)."
)
_CS_FIVE = (
    "5 bezpečnostních zařízení nedostupných déle než 30 min: "
    "Camera 1 (51 min), Camera 2 (52 min), Camera 3 (53 min), "
    "Camera 4 (54 min), Camera 5 (55 min)."
)


@pytest.mark.parametrize(
    ("count", "czech"), [(1, _CS_ONE), (2, _CS_TWO), (5, _CS_FIVE)]
)
def test_security_device_summary_is_localized(count: int, czech: str) -> None:
    finding = _security_device_finding(count)
    assert _notifier_mod._network_summary(finding, _l10n_hass("cs")) == czech
    # English is rebuilt to exactly the sentence the rule stored.
    stored = finding.evidence["summary"]
    assert _notifier_mod._network_summary(finding) == stored
    assert _notifier_mod._network_summary(finding, _l10n_hass("en")) == stored


def test_security_device_summary_falls_back_to_the_stored_sentence() -> None:
    """Findings persisted without the figures keep their English summary."""
    legacy = _security_device_finding(2, with_display=False)
    assert (
        _notifier_mod._network_summary(legacy, _l10n_hass("cs"))
        == legacy.evidence["summary"]
    )
    broken = _security_device_finding(2)
    del broken.evidence["unavailable_minutes"]["camera.c2"]
    assert (
        _notifier_mod._network_summary(broken, _l10n_hass("cs"))
        == broken.evidence["summary"]
    )


def test_security_device_summary_survives_bad_figures() -> None:
    """Odd persisted figures fall back or name the entity; rendering never raises."""
    infinite = _security_device_finding(1)
    infinite.evidence["unavailable_minutes"]["camera.c1"] = float("inf")
    assert (
        _notifier_mod._network_summary(infinite, _l10n_hass("cs"))
        == (infinite.evidence["summary"])
    )
    nameless = _security_device_finding(1)
    nameless.evidence["friendly_names"]["camera.c1"] = None
    assert _notifier_mod._network_summary(nameless, _l10n_hass("en")) == (
        "1 security device unavailable longer than 30 minutes: camera.c1 (51 min)."
    )


def test_security_device_summary_is_localized_on_every_surface() -> None:
    finding = _security_device_finding(1)
    cs = _l10n_hass("cs")
    # Security copy never yields to model prose, in any language.
    assert _mobile_message("model prose", finding, "Czech", cs) == _CS_ONE
    assert _persistent_message("model prose", finding, cs) == _CS_ONE
    assert (
        _mobile_message("model prose", finding, "Czech")
        == (finding.evidence["summary"])
    )


_CZECH_TEMPLATE_LABELS = {
    "alarm_state_mismatch": "Stav alarmu neodpovídá přítomnosti",
    "alarm_disarmed_open_entry": "Otevřený vstup při vypnutém alarmu",
    "baseline_deviation": "Neobvyklá hodnota",
    "time_of_day_anomaly": "Neobvyklé pro tuto denní dobu",
    "entity_staleness": "Data se neaktualizují",
    "lambda": "Upozornění vlastního pravidla",
    "motion_while_alarm_disarmed_and_home_present": (
        "Pohyb při vypnutém alarmu, někdo je doma"
    ),
    "motion_without_camera_activity": "Pohyb bez aktivity kamery",
    "multiple_entries_open_count": "Otevřeno více vstupů",
    "open_entry_when_home": "Otevřený vstup v přítomnosti",
    "sensor_threshold_condition": "Senzor překročil práh",
    "unavailable_sensors": "Senzory nedostupné",
    "unavailable_sensors_while_home": "Senzor nedostupný v přítomnosti",
    "unknown_person_camera_no_home": "Neznámá osoba na kameře v nepřítomnosti",
    "unknown_person_camera_when_home": "Neznámá osoba na kameře v přítomnosti",
    "unlocked_lock_when_home": "Zámek odemčený v přítomnosti",
    "unlocked_lock_while_away": "Zámek odemčený v nepřítomnosti",
}


@pytest.mark.parametrize(
    ("template_id", "czech"), sorted(_CZECH_TEMPLATE_LABELS.items())
)
def test_discovery_template_has_a_curated_label(template_id: str, czech: str) -> None:
    """A dynamic rule shows its template label, never the slugified rule id."""
    finding = AnomalyFinding(
        anomaly_id="slug",
        type="v1_subject_sensor_predicate_unavailable_night_any",
        severity="medium",
        confidence=0.8,
        triggering_entities=["sensor.x"],
        evidence={"template_id": template_id},
        suggested_actions=[],
        is_sensitive=False,
    )
    english = _display_type(finding)
    assert "predicate" not in english.lower()
    assert _display_type(finding, _l10n_hass("en")) == english
    assert _display_type(finding, _l10n_hass("cs")) == czech


def test_every_supported_template_has_a_curated_label() -> None:
    """A new template without a label would show its raw slug on the phone."""
    from custom_components.home_generative_agent.sentinel.proposal_templates import (
        SUPPORTED_TEMPLATES,
    )

    missing = sorted(SUPPORTED_TEMPLATES - set(_notifier_mod._KNOWN_TYPE_LABEL_KEYS))
    assert missing == []


@pytest.mark.parametrize(
    ("finding_type", "below", "label"),
    [
        ("crawlspace_freeze_risk", True, "Sensor below threshold"),
        ("crawlspace_freeze_risk", None, "Sensor above threshold"),
        # A rule named after the template itself still gets its side.
        ("sensor_threshold_condition", True, "Sensor below threshold"),
    ],
)
def test_a_low_side_threshold_alert_does_not_say_above(
    finding_type: str,
    below: bool | None,  # noqa: FBT001
    label: str,
) -> None:
    """The label followed the template, whatever side the rule watched (#958)."""
    finding = AnomalyFinding(
        anomaly_id="freeze-1",
        type=finding_type,
        severity="low",
        confidence=0.7,
        triggering_entities=["sensor.crawlspace_temperature"],
        evidence={
            "template_id": "sensor_threshold_condition",
            **({"below": True} if below else {}),
        },
        suggested_actions=[],
        is_sensitive=False,
    )
    assert _display_type(finding) == label


def test_a_distance_finding_never_shows_two_equal_values() -> None:
    """With no percentage, one decimal could show "30.0 vs usual 30.0" (#959)."""
    finding = AnomalyFinding(
        anomaly_id="pressure-1",
        type="baseline_deviation",
        severity="low",
        confidence=0.7,
        triggering_entities=["sensor.barometer"],
        evidence={
            "template_id": "baseline_deviation",
            "entity_id": "sensor.barometer",
            "unit_of_measurement": "inHg",
            "device_class": "atmospheric_pressure",
            "current_value": 30.04,
            "baseline_value": 29.96,
            "deviation_abs": 0.08,
            "deviation_direction": "above",
            "threshold_abs": 0.05,
        },
        suggested_actions=[],
        is_sensitive=False,
    )

    message = _baseline_deviation_mobile_message(finding)

    assert "30.04" in message
    assert "29.96" in message
    assert "%" not in message
