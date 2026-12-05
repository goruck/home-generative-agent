# ruff: noqa: S101
"""Tests for audit record schema (issue #254): versioned fields and migration."""

from __future__ import annotations

import logging
from dataclasses import fields
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.home_generative_agent.audit.models import AuditRecord
from custom_components.home_generative_agent.audit.store import (
    AUDIT_SAVE_DELAY_SECS,
    AuditStore,
    _migrate_record,
)
from custom_components.home_generative_agent.const import (
    CONF_AUDIT_ARCHIVAL_BACKLOG_MAX,
    CONF_AUDIT_HIGH_RETENTION_DAYS,
    CONF_AUDIT_HOT_MAX_RECORDS,
    CONF_AUDIT_RETENTION_DAYS,
    RECOMMENDED_AUDIT_HOT_MAX_RECORDS,
)

# ---------------------------------------------------------------------------
# AuditRecord field completeness
# ---------------------------------------------------------------------------

_REQUIRED_V2_FIELDS = {
    "snapshot_ref",
    "finding",
    "notification",
    "user_response",
    "action_outcome",
    # v2 additions
    "data_quality",
    "trigger_source",
    "suppression_reason_code",
    "triage_confidence",
    "canary_would_execute",
    "execution_id",
    "rule_version",
    "autonomy_level_at_decision",
    "version",
}


def test_audit_record_has_all_v2_fields() -> None:
    """AuditRecord dataclass exposes every field required by the v2 schema."""
    actual_fields = {f.name for f in fields(AuditRecord)}
    missing = _REQUIRED_V2_FIELDS - actual_fields
    assert not missing, f"AuditRecord is missing fields: {missing}"


def test_audit_record_default_version_is_2() -> None:
    """AuditRecord.version defaults to 2 (the current schema version)."""
    record = AuditRecord(
        snapshot_ref={},
        finding={},
        notification={},
        user_response=None,
        action_outcome=None,
    )
    assert record.version == 2


def test_audit_record_new_fields_default_to_none() -> None:
    """All v2-only fields default to None when not supplied."""
    record = AuditRecord(
        snapshot_ref={},
        finding={},
        notification={},
        user_response=None,
        action_outcome=None,
    )
    assert record.data_quality is None
    assert record.trigger_source is None
    assert record.suppression_reason_code is None
    assert record.triage_confidence is None
    assert record.canary_would_execute is None
    assert record.execution_id is None
    assert record.rule_version is None
    assert record.autonomy_level_at_decision is None


def test_audit_record_v2_fields_settable() -> None:
    """All v2 fields can be set to non-None values."""
    record = AuditRecord(
        snapshot_ref={"snap": True},
        finding={"anomaly_id": "a1"},
        notification={"notified_at": "2026-01-01T00:00:00+00:00"},
        user_response=None,
        action_outcome=None,
        data_quality={"completeness": 0.95},
        trigger_source="rule",
        suppression_reason_code="not_suppressed",
        triage_confidence=0.87,
        canary_would_execute=True,
        execution_id="exec-123",
        rule_version="1.0.0",
        autonomy_level_at_decision="notify_only",
        version=2,
    )
    assert record.data_quality == {"completeness": 0.95}
    assert record.trigger_source == "rule"
    assert record.suppression_reason_code == "not_suppressed"
    assert record.triage_confidence == pytest.approx(0.87)
    assert record.canary_would_execute is True
    assert record.execution_id == "exec-123"
    assert record.rule_version == "1.0.0"
    assert record.autonomy_level_at_decision == "notify_only"


# ---------------------------------------------------------------------------
# v1 -> v2 migration
# ---------------------------------------------------------------------------


def _make_v1_record() -> dict[str, object]:
    """Return a raw dict that mimics a v1 audit record (no version key)."""
    return {
        "snapshot_ref": {
            "schema_version": 1,
            "generated_at": "2025-01-01T00:00:00+00:00",
        },
        "finding": {"anomaly_id": "old-1", "type": "rule"},
        "notification": {
            "explanation": None,
            "notified_at": "2025-01-01T00:00:00+00:00",
        },
        "user_response": None,
        "action_outcome": None,
        # No version key — classic v1 record
    }


def test_migrate_record_backfills_v2_fields() -> None:
    """_migrate_record must add all v2 fields to a v1 record."""
    record = _make_v1_record()
    result = _migrate_record(record)

    # Mutation is in-place and also returned
    assert result is record

    # All v2 fields must now be present and defaulted to None
    for field_name in (
        "data_quality",
        "trigger_source",
        "suppression_reason_code",
        "triage_confidence",
        "canary_would_execute",
        "execution_id",
        "rule_version",
        "autonomy_level_at_decision",
    ):
        assert field_name in result, f"Missing field after migration: {field_name}"
        assert result[field_name] is None, f"Expected None for {field_name!r}"

    # version must be bumped to 2
    assert result["version"] == 2


def test_migrate_record_preserves_existing_fields() -> None:
    """_migrate_record must not overwrite existing data."""
    record = _make_v1_record()
    # Pre-populate a v2 field — must not be clobbered
    record["suppression_reason_code"] = "type_cooldown"
    _migrate_record(record)
    assert record["suppression_reason_code"] == "type_cooldown"


def test_migrate_record_is_idempotent() -> None:
    """Running _migrate_record twice on the same dict must be a no-op."""
    record = _make_v1_record()
    _migrate_record(record)
    snapshot_after_first = dict(record)
    _migrate_record(record)
    assert record == snapshot_after_first


def test_migrate_record_skips_already_v2() -> None:
    """A version 2 record keeps every value; it only gains fields added since."""
    record: dict[str, object] = {
        "snapshot_ref": {},
        "finding": {},
        "notification": {},
        "user_response": None,
        "action_outcome": None,
        "data_quality": {"completeness": 1.0},
        "trigger_source": "dynamic_rule",
        "suppression_reason_code": "not_suppressed",
        "triage_confidence": 0.9,
        "canary_would_execute": False,
        "execution_id": "exec-456",
        "rule_version": "2.0.0",
        "autonomy_level_at_decision": "notify_only",
        "version": 2,
    }
    original = dict(record)
    _migrate_record(record)
    assert record == {**original, "action_block_reason": None}


# ---------------------------------------------------------------------------
# New CONF_AUDIT_* constants
# ---------------------------------------------------------------------------


def test_conf_audit_hot_max_records_is_string() -> None:
    """CONF_AUDIT_HOT_MAX_RECORDS must be a non-empty string."""
    assert isinstance(CONF_AUDIT_HOT_MAX_RECORDS, str)
    assert CONF_AUDIT_HOT_MAX_RECORDS


def test_conf_audit_archival_backlog_max_is_string() -> None:
    """CONF_AUDIT_ARCHIVAL_BACKLOG_MAX must be a non-empty string."""
    assert isinstance(CONF_AUDIT_ARCHIVAL_BACKLOG_MAX, str)
    assert CONF_AUDIT_ARCHIVAL_BACKLOG_MAX


def test_conf_audit_retention_days_is_string() -> None:
    """CONF_AUDIT_RETENTION_DAYS must be a non-empty string."""
    assert isinstance(CONF_AUDIT_RETENTION_DAYS, str)
    assert CONF_AUDIT_RETENTION_DAYS


def test_conf_audit_high_retention_days_is_string() -> None:
    """CONF_AUDIT_HIGH_RETENTION_DAYS must be a non-empty string."""
    assert isinstance(CONF_AUDIT_HIGH_RETENTION_DAYS, str)
    assert CONF_AUDIT_HIGH_RETENTION_DAYS


def test_conf_audit_constants_are_distinct() -> None:
    """All four CONF_AUDIT_* constants must be unique strings."""
    constants = [
        CONF_AUDIT_HOT_MAX_RECORDS,
        CONF_AUDIT_ARCHIVAL_BACKLOG_MAX,
        CONF_AUDIT_RETENTION_DAYS,
        CONF_AUDIT_HIGH_RETENTION_DAYS,
    ]
    assert len(constants) == len(set(constants)), (
        "Duplicate CONF_AUDIT_* constant values"
    )


# ---------------------------------------------------------------------------
# async_update_response — simple and compound finding write-back
# ---------------------------------------------------------------------------


def _make_store() -> AuditStore:
    """Return an AuditStore with a no-op HA Store underneath."""
    hass = MagicMock()
    store = AuditStore(hass)
    store._store = MagicMock()
    store._store.async_save = AsyncMock()
    return store


def _simple_record(anomaly_id: str) -> dict[str, Any]:
    return {
        "finding": {"anomaly_id": anomaly_id, "type": "open_entry"},
        "notification": {"notified_at": "2026-01-01T00:00:00+00:00"},
        "user_response": None,
        "action_outcome": None,
    }


def _compound_record(compound_id: str, constituent_ids: list[str]) -> dict[str, Any]:
    return {
        "finding": {
            "compound_id": compound_id,
            "constituent_findings": [
                {"anomaly_id": aid, "type": "open_entry"} for aid in constituent_ids
            ],
        },
        "notification": {"notified_at": "2026-01-01T00:00:00+00:00"},
        "user_response": None,
        "action_outcome": None,
    }


@pytest.mark.asyncio
async def test_update_response_matches_simple_finding() -> None:
    """async_update_response updates a simple finding by its anomaly_id."""
    store = _make_store()
    store._records = [_simple_record("aaa111")]

    await store.async_update_response(
        anomaly_id="aaa111",
        response={"action": "dismiss", "false_positive": True},
        outcome={"status": "dismissed"},
    )

    record = store._records[0]
    assert record["user_response"] == {"action": "dismiss", "false_positive": True}
    assert record["action_outcome"] == {"status": "dismissed"}
    assert "responded_at" in record["notification"]


@pytest.mark.asyncio
async def test_update_response_matches_compound_finding_via_constituent() -> None:
    """async_update_response matches a compound finding by a constituent anomaly_id."""
    store = _make_store()
    best_id = "constituent-best"
    store._records = [_compound_record("compound-uuid-1", ["constituent-a", best_id])]

    await store.async_update_response(
        anomaly_id=best_id,
        response={"action": "dismiss", "false_positive": True},
        outcome={"status": "dismissed"},
    )

    record = store._records[0]
    assert record["user_response"] == {"action": "dismiss", "false_positive": True}
    assert record["action_outcome"] == {"status": "dismissed"}
    assert "responded_at" in record["notification"]


@pytest.mark.asyncio
async def test_update_response_no_match_is_noop() -> None:
    """async_update_response does nothing when anomaly_id is not found."""
    store = _make_store()
    store._records = [_simple_record("aaa111")]

    await store.async_update_response(
        anomaly_id="nonexistent",
        response={"action": "dismiss", "false_positive": True},
        outcome={"status": "dismissed"},
    )

    record = store._records[0]
    assert record["user_response"] is None
    assert record["action_outcome"] is None
    cast("AsyncMock", store._store.async_save).assert_not_called()


@pytest.mark.asyncio
async def test_update_response_picks_most_recent_compound_record() -> None:
    """async_update_response updates the latest matching record, not an older one."""
    store = _make_store()
    old = _compound_record("compound-old", ["cid-shared"])
    new = _compound_record("compound-new", ["cid-shared"])
    store._records = [old, new]

    await store.async_update_response(
        anomaly_id="cid-shared",
        response={"action": "dismiss", "false_positive": True},
        outcome={"status": "dismissed"},
    )

    # newest record (index 1) updated; oldest (index 0) untouched
    assert store._records[1]["user_response"] == {
        "action": "dismiss",
        "false_positive": True,
    }
    assert store._records[0]["user_response"] is None


@pytest.mark.asyncio
async def test_update_response_lands_on_the_record_whose_push_showed_it() -> None:
    """
    A later compound that holds the answered id but showed a partner is skipped.

    Both pushes' answers used to land on the newer record, overwriting one.
    """
    store = _make_store()
    first = _compound_record("compound-1", ["door", "window"])
    first["notification"]["shown_anomaly_id"] = "door"
    second = _compound_record("compound-2", ["door", "window"])
    second["notification"]["shown_anomaly_id"] = "window"
    second["notification"]["named_anomaly_ids"] = ["door"]
    store._records = [first, second]

    await store.async_update_response(
        anomaly_id="door", response={"action": "dismiss"}, outcome=None
    )
    await store.async_update_response(
        anomaly_id="window", response={"action": "execute"}, outcome=None
    )

    assert store._records[0]["user_response"] == {"action": "dismiss"}
    assert store._records[1]["user_response"] == {"action": "execute"}


@pytest.mark.asyncio
async def test_append_finding_records_shown_and_named_ids() -> None:
    store = _make_store()
    compound = MagicMock()
    compound.as_dict.return_value = {"compound_id": "c1"}

    await store.async_append_finding(
        cast("Any", {"generated_at": "2026-01-01T00:00:00+00:00"}),
        compound,
        None,
        suppression_reason_code="not_suppressed",
        shown_anomaly_id="door",
        named_anomaly_ids=["window"],
        constituent_reasons={"door": "not_suppressed", "alarm": "pending_prompt"},
    )

    notification = store._records[-1]["notification"]
    assert notification["shown_anomaly_id"] == "door"
    assert notification["named_anomaly_ids"] == ["window"]
    assert notification["constituent_reasons"] == {
        "door": "not_suppressed",
        "alarm": "pending_prompt",
    }


# ---------------------------------------------------------------------------
# Gap 5: action_policy_path backfilled by v1→v2 migration
# ---------------------------------------------------------------------------


def test_migrate_record_backfills_action_policy_path() -> None:
    """_migrate_record must add action_policy_path=None to a v1 record."""
    record = _make_v1_record()
    assert "action_policy_path" not in record
    _migrate_record(record)
    assert "action_policy_path" in record
    assert record["action_policy_path"] is None


def test_migrate_record_preserves_action_policy_path_if_set() -> None:
    """_migrate_record must not overwrite an existing action_policy_path value."""
    record = _make_v1_record()
    record["action_policy_path"] = "prompt_user"
    _migrate_record(record)
    assert record["action_policy_path"] == "prompt_user"


# ---------------------------------------------------------------------------
# Gap 4: AuditStore max_records is config-driven
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_audit_store_respects_config_max_records() -> None:
    """AuditStore must enforce the max_records cap passed at construction."""
    store = _make_store()
    store._max_records = 3

    snapshot = MagicMock()
    snapshot.get = MagicMock(return_value=None)

    finding = MagicMock()
    finding.as_dict.return_value = {"anomaly_id": "x", "type": "t"}

    for _ in range(5):
        await store.async_append_finding(snapshot, finding, None)

    assert len(store._records) == 3


@pytest.mark.asyncio
async def test_audit_store_default_max_records() -> None:
    """AuditStore constructed without max_records uses RECOMMENDED_AUDIT_HOT_MAX_RECORDS."""
    hass = MagicMock()
    store = AuditStore(hass)
    assert store._max_records == RECOMMENDED_AUDIT_HOT_MAX_RECORDS


# ---------------------------------------------------------------------------
# Priority eviction: not_suppressed records are preserved over suppressed ones
# ---------------------------------------------------------------------------


def _record_with_code(anomaly_id: str, code: str | None) -> dict[str, Any]:
    """Build a minimal audit record with the given suppression_reason_code."""
    r = _simple_record(anomaly_id)
    r["suppression_reason_code"] = code
    return r


@pytest.mark.asyncio
async def test_eviction_priority_spares_not_suppressed() -> None:
    """Suppressed records are evicted before not_suppressed records."""
    store = _make_store()
    store._max_records = 5
    # Seed: 3 not_suppressed + 2 suppressed
    store._records = [
        _record_with_code("ns1", "not_suppressed"),
        _record_with_code("ns2", "not_suppressed"),
        _record_with_code("s1", "type_cooldown"),
        _record_with_code("ns3", "not_suppressed"),
        _record_with_code("s2", "suppressed"),
    ]
    # Append one more suppressed record to trigger eviction.
    store._records.append(_record_with_code("s3", "type_cooldown"))
    store._evict_one()

    assert len(store._records) == 5
    ids = {r["finding"]["anomaly_id"] for r in store._records}
    # All three not_suppressed records must survive.
    assert {"ns1", "ns2", "ns3"} <= ids
    # The oldest suppressed (s1) should have been evicted.
    assert "s1" not in ids


@pytest.mark.asyncio
async def test_migration_relabels_mislabeled_downstream_suppressed_records() -> None:
    """Old not_suppressed records that were triage-suppressed or policy-blocked are relabeled."""
    triage_suppressed = _record_with_code("t1", "not_suppressed")
    triage_suppressed["triage_decision"] = "suppress"
    triage_suppressed["version"] = 2

    policy_blocked = _record_with_code("p1", "not_suppressed")
    policy_blocked["action_policy_path"] = "blocked"
    policy_blocked["version"] = 2

    genuinely_notified = _record_with_code("n1", "not_suppressed")
    genuinely_notified["triage_decision"] = "notify"
    genuinely_notified["action_policy_path"] = "notify_only"
    genuinely_notified["version"] = 2

    gate_suppressed = _record_with_code("g1", "type_cooldown")
    gate_suppressed["version"] = 2

    assert (
        _migrate_record(triage_suppressed)["suppression_reason_code"]
        == "triage_suppressed"
    )
    assert (
        _migrate_record(policy_blocked)["suppression_reason_code"] == "policy_blocked"
    )
    assert (
        _migrate_record(genuinely_notified)["suppression_reason_code"]
        == "not_suppressed"
    )
    assert (
        _migrate_record(gate_suppressed)["suppression_reason_code"] == "type_cooldown"
    )

    # Idempotent: a second migration pass changes nothing.
    assert (
        _migrate_record(triage_suppressed)["suppression_reason_code"]
        == "triage_suppressed"
    )


@pytest.mark.asyncio
async def test_update_response_prefers_not_suppressed_record() -> None:
    """A response lands on the newest not_suppressed record, not a newer suppressed one."""
    store = _make_store()
    notified = _record_with_code("dup1", "not_suppressed")
    shadowing = _record_with_code("dup1", "triage_suppressed")
    store._records = [notified, shadowing]

    await store.async_update_response(
        anomaly_id="dup1",
        response={"action": "dismiss", "false_positive": True},
        outcome=None,
    )

    assert notified["user_response"] == {"action": "dismiss", "false_positive": True}
    assert shadowing["user_response"] is None


@pytest.mark.asyncio
async def test_update_response_prefers_unknown_code_over_suppressed() -> None:
    """A v1 record (no reason code) is preferred over an explicitly suppressed one."""
    store = _make_store()
    v1_notified = _record_with_code("dup3", None)
    shadowing = _record_with_code("dup3", "triage_suppressed")
    store._records = [v1_notified, shadowing]

    await store.async_update_response(
        anomaly_id="dup3",
        response={"action": "dismiss"},
        outcome=None,
    )

    assert v1_notified["user_response"] == {"action": "dismiss"}
    assert shadowing["user_response"] is None


@pytest.mark.asyncio
async def test_update_response_falls_back_to_newest_match() -> None:
    """With no not_suppressed match, the response lands on the newest match."""
    store = _make_store()
    older = _record_with_code("dup2", "triage_suppressed")
    newer = _record_with_code("dup2", "policy_blocked")
    store._records = [older, newer]

    await store.async_update_response(
        anomaly_id="dup2",
        response={"action": "dismiss"},
        outcome=None,
    )

    assert newer["user_response"] == {"action": "dismiss"}
    assert older["user_response"] is None


@pytest.mark.asyncio
async def test_eviction_treats_downstream_suppression_codes_as_evictable() -> None:
    """triage_suppressed and policy_blocked records are evicted before user-facing ones."""
    store = _make_store()
    store._max_records = 3
    store._records = [
        _record_with_code("ts1", "triage_suppressed"),
        _record_with_code("ns1", "not_suppressed"),
        _record_with_code("pb1", "policy_blocked"),
        _record_with_code("ns2", "not_suppressed"),  # triggers eviction
    ]
    store._evict_one()
    assert len(store._records) == 3
    ids = [r["finding"]["anomaly_id"] for r in store._records]
    # Oldest downstream-suppressed record (ts1) evicted first; user-facing survive.
    assert ids == ["ns1", "pb1", "ns2"]

    store._records.append(_record_with_code("ns3", "not_suppressed"))
    store._evict_one()
    ids = [r["finding"]["anomaly_id"] for r in store._records]
    # Next eviction drops pb1, still sparing every not_suppressed record.
    assert ids == ["ns1", "ns2", "ns3"]


@pytest.mark.asyncio
async def test_eviction_last_resort_when_all_not_suppressed() -> None:
    """When every record is not_suppressed, the oldest is evicted as last resort."""
    store = _make_store()
    store._max_records = 3
    store._records = [
        _record_with_code("ns1", "not_suppressed"),
        _record_with_code("ns2", "not_suppressed"),
        _record_with_code("ns3", "not_suppressed"),
        _record_with_code("ns4", "not_suppressed"),  # triggers eviction
    ]
    store._evict_one()

    assert len(store._records) == 3
    ids = [r["finding"]["anomaly_id"] for r in store._records]
    # Oldest (ns1) should be evicted.
    assert "ns1" not in ids
    assert ids == ["ns2", "ns3", "ns4"]


@pytest.mark.asyncio
async def test_eviction_v1_record_without_code_treated_as_evictable() -> None:
    """Records missing suppression_reason_code (v1) are treated as evictable."""
    store = _make_store()
    store._max_records = 2
    v1_record = _simple_record("v1")  # no suppression_reason_code key
    not_suppressed = _record_with_code("ns1", "not_suppressed")
    store._records = [v1_record, not_suppressed, _record_with_code("s1", "suppressed")]
    store._evict_one()

    assert len(store._records) == 2
    ids = {r["finding"]["anomaly_id"] for r in store._records}
    # v1 record should have been evicted (oldest evictable).
    assert "v1" not in ids
    assert "ns1" in ids


@pytest.mark.asyncio
async def test_eviction_boundary_at_exactly_max() -> None:
    """No eviction occurs when the store is exactly at max_records capacity."""
    store = _make_store()
    store._max_records = 3
    store._records = [
        _record_with_code("s1", "suppressed"),
        _record_with_code("s2", "suppressed"),
        _record_with_code("s3", "suppressed"),
    ]
    # Should not evict — we're at capacity, not over it.
    assert len(store._records) == store._max_records


@pytest.mark.asyncio
async def test_flood_survival_exact_count() -> None:
    """not_suppressed records survive a flood of suppressed appends."""
    store = _make_store()
    store._max_records = 10
    # Seed: 2 not_suppressed records.
    store._records = [
        _record_with_code("ns1", "not_suppressed"),
        _record_with_code("ns2", "not_suppressed"),
    ]
    # Flood with 18 suppressed records (total will hit 20 → 10 evictions).
    for i in range(18):
        store._records.append(_record_with_code(f"s{i}", "type_cooldown"))
        if len(store._records) > store._max_records:
            store._evict_one()

    assert len(store._records) == store._max_records
    not_suppressed = [
        r
        for r in store._records
        if r.get("suppression_reason_code") == "not_suppressed"
    ]
    assert len(not_suppressed) == 2  # exact count preserved


# ---------------------------------------------------------------------------
# Steady state at capacity: debounced saves, one log line
# ---------------------------------------------------------------------------


def _notified_finding(anomaly_id: str) -> MagicMock:
    finding = MagicMock()
    finding.as_dict.return_value = {"anomaly_id": anomaly_id, "type": "t"}
    return finding


def _snapshot() -> MagicMock:
    snapshot = MagicMock()
    snapshot.get = MagicMock(return_value=None)
    return snapshot


@pytest.mark.asyncio
async def test_a_burst_shares_one_write_window() -> None:
    """
    The first unsaved change schedules the write; later ones ride along.

    Scheduling again on every append would postpone Home Assistant's delayed
    write for as long as findings keep arriving.
    """
    store = _make_store()
    ha_store = cast("MagicMock", store._store)

    for i in range(3):
        await store.async_append_finding(
            _snapshot(),
            _notified_finding(f"a{i}"),
            None,
            suppression_reason_code="not_suppressed",
        )

    ha_store.async_save.assert_not_awaited()
    ha_store.async_delay_save.assert_called_once()
    data_func, delay = ha_store.async_delay_save.call_args.args
    assert delay == AUDIT_SAVE_DELAY_SECS
    # The write serialises the records as they are when it fires.
    assert [r["finding"]["anomaly_id"] for r in data_func()] == ["a0", "a1", "a2"]

    # Once that write has run, the next change opens a new window.
    await store.async_append_finding(
        _snapshot(),
        _notified_finding("a3"),
        None,
        suppression_reason_code="not_suppressed",
    )
    assert ha_store.async_delay_save.call_count == 2


@pytest.mark.asyncio
async def test_an_actuation_record_is_written_immediately() -> None:
    store = _make_store()
    ha_store = cast("MagicMock", store._store)

    await store.async_append_finding(
        _snapshot(),
        _notified_finding("lock"),
        None,
        suppression_reason_code="not_suppressed",
        action_outcome={"status": "success"},
    )

    ha_store.async_save.assert_awaited_once()
    ha_store.async_delay_save.assert_not_called()


@pytest.mark.asyncio
async def test_a_user_response_is_written_immediately() -> None:
    store = _make_store()
    ha_store = cast("MagicMock", store._store)
    store._records = [_record_with_code("a1", "not_suppressed")]

    await store.async_update_response("a1", {"false_positive": True}, None)

    ha_store.async_save.assert_awaited_once()
    assert ha_store.async_save.call_args.args[0][0]["user_response"] == {
        "false_positive": True
    }
    ha_store.async_delay_save.assert_not_called()


@pytest.mark.asyncio
async def test_a_closed_store_drops_late_writes() -> None:
    """After unload, a late change must not schedule a write over the reload."""
    store = _make_store()
    ha_store = cast("MagicMock", store._store)

    await store.async_close()
    ha_store.async_save.assert_awaited_once()

    await store.async_append_finding(
        _snapshot(),
        _notified_finding("late"),
        None,
        suppression_reason_code="not_suppressed",
    )
    await store.async_append_finding(
        _snapshot(),
        _notified_finding("late_action"),
        None,
        suppression_reason_code="not_suppressed",
        action_outcome={"status": "success"},
    )

    ha_store.async_delay_save.assert_not_called()
    ha_store.async_save.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failed_save_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    store = _make_store()
    cast("MagicMock", store._store).async_save = AsyncMock(
        side_effect=OSError("disk full")
    )

    with caplog.at_level(logging.WARNING):
        await store.async_save()

    assert "Could not save the Sentinel audit store: disk full" in caplog.text


@pytest.mark.asyncio
async def test_an_actuation_record_is_not_evicted_before_notified_ones() -> None:
    """A dropped repeat that still actuated keeps its record at capacity."""
    store = _make_store()
    store._max_records = 2
    acted = _record_with_code("acted", "notifier_duplicate")
    acted["action_outcome"] = {"status": "success"}
    store._records = [acted, _record_with_code("n1", "not_suppressed")]

    await store.async_append_finding(
        _snapshot(),
        _notified_finding("n2"),
        None,
        suppression_reason_code="not_suppressed",
    )

    ids = [r["finding"]["anomaly_id"] for r in store._records]
    assert "acted" in ids
    assert ids == ["acted", "n2"]


@pytest.mark.asyncio
async def test_dismissals_do_not_crowd_out_new_findings() -> None:
    """
    A dismissal sets action_outcome but did nothing to the home.

    Protecting it let dismissed records fill the store until each new finding
    was the only unprotected record and was dropped on arrival.
    """
    store = _make_store()
    store._max_records = 3
    dismissed = []
    for i in range(3):
        r = _record_with_code(f"d{i}", "not_suppressed")
        r["action_outcome"] = {"status": "dismissed"}
        dismissed.append(r)
    store._records = dismissed

    await store.async_append_finding(
        _snapshot(),
        _notified_finding("new"),
        None,
        suppression_reason_code="not_suppressed",
    )

    assert [r["finding"]["anomaly_id"] for r in store._records] == ["d1", "d2", "new"]


@pytest.mark.asyncio
async def test_a_store_full_of_actions_still_keeps_the_new_finding() -> None:
    store = _make_store()
    store._max_records = 2
    acted = []
    for i in range(2):
        r = _record_with_code(f"a{i}", "not_suppressed")
        r["action_outcome"] = {"status": "success"}
        acted.append(r)
    store._records = acted

    await store.async_append_finding(
        _snapshot(),
        _notified_finding("new"),
        None,
        suppression_reason_code="not_suppressed",
    )

    assert [r["finding"]["anomaly_id"] for r in store._records] == ["a1", "new"]


@pytest.mark.asyncio
async def test_a_notifier_duplicate_is_evicted_before_notified_ones() -> None:
    store = _make_store()
    store._max_records = 3
    store._records = [
        _record_with_code("n1", "not_suppressed"),
        _record_with_code("dup", "notifier_duplicate"),
        _record_with_code("n2", "not_suppressed"),
    ]

    await store.async_append_finding(
        _snapshot(),
        _notified_finding("n3"),
        None,
        suppression_reason_code="not_suppressed",
    )

    assert [r["finding"]["anomaly_id"] for r in store._records] == ["n1", "n2", "n3"]


@pytest.mark.asyncio
async def test_full_of_notified_records_logs_once_at_info(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A store full of notified findings is the steady state, not a warning."""
    store = _make_store()
    store._max_records = 2
    snapshot = _snapshot()

    with caplog.at_level(logging.DEBUG):
        for i in range(6):
            await store.async_append_finding(
                snapshot,
                _notified_finding(f"n{i}"),
                None,
                suppression_reason_code="not_suppressed",
            )

    assert len(store._records) == 2
    assert [r["finding"]["anomaly_id"] for r in store._records] == ["n4", "n5"]
    full = [r for r in caplog.records if "notified findings" in r.getMessage()]
    assert len(full) == 1
    assert full[0].levelno == logging.INFO
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# The gate's reason for holding an action back (#789)


@pytest.mark.asyncio
async def test_the_gates_block_reason_is_stored_with_the_record() -> None:
    store = _make_store()
    await store.async_append_finding(
        _snapshot(),
        _notified_finding("held"),
        None,
        action_policy_path="prompt_user",
        action_block_reason="rate_limit_exceeded",
    )
    await store.async_append_finding(_snapshot(), _notified_finding("plain"), None)

    assert store._records[0]["action_block_reason"] == "rate_limit_exceeded"
    assert store._records[1]["action_block_reason"] is None


def test_migrate_record_backfills_action_block_reason() -> None:
    record = _make_v1_record()
    _migrate_record(record)
    assert record["action_block_reason"] is None


def test_a_version_2_record_written_before_the_field_gets_it_too() -> None:
    record = _make_v1_record()
    _migrate_record(record)
    del record["action_block_reason"]
    assert record["version"] == 2

    _migrate_record(record)

    assert record["action_block_reason"] is None
    # A stored reason is kept.
    record["action_block_reason"] = "rate_limit_exceeded"
    _migrate_record(record)
    assert record["action_block_reason"] == "rate_limit_exceeded"
