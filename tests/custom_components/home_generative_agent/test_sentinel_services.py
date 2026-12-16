# ruff: noqa: S101, FBT001, FBT002, PLR0913
"""Tests for Sentinel service handlers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.core import Context

import custom_components.home_generative_agent as hga_component
from custom_components.home_generative_agent.const import CONF_NOTIFY_SERVICE
from custom_components.home_generative_agent.sentinel.discovery_store import (
    DiscoveryStore,
)
from custom_components.home_generative_agent.sentinel.dynamic_rules import (
    evaluate_dynamic_rule,
)
from custom_components.home_generative_agent.sentinel.proposal_store import (
    ProposalStore,
)
from custom_components.home_generative_agent.snapshot.builder import (
    async_build_full_state_snapshot,
)

_hga_component = cast("Any", hga_component)


class DummyRuleRegistry:
    """Minimal dynamic rule registry stand-in for service tests."""

    def __init__(
        self,
        *,
        rules: list[dict[str, Any]] | None = None,
        add_result: bool = True,
    ) -> None:
        self._rules = list(rules or [])
        self._add_result = add_result
        self.added_rules: list[dict[str, Any]] = []

    def list_rules(self, include_disabled: bool = False) -> list[dict[str, Any]]:
        _ = include_disabled
        return list(self._rules)

    def find_rule(self, rule_id: str) -> dict[str, Any] | None:
        for rule in self._rules:
            if rule.get("rule_id") == rule_id:
                return rule
        return None

    async def async_add_rule(self, rule_spec: dict[str, Any]) -> bool:
        self.added_rules.append(rule_spec)
        if self._add_result:
            self._rules.append(rule_spec)
        return self._add_result

    async def async_replace_rule(self, rule_spec: dict[str, Any]) -> bool:
        for idx, rule in enumerate(self._rules):
            if rule.get("rule_id") == rule_spec.get("rule_id"):
                self._rules[idx] = rule_spec
                return True
        return False

    async def async_set_rule_enabled(self, rule_id: str, *, enabled: bool) -> bool:
        _ = (rule_id, enabled)
        return True

    async def async_patch_rule_params(
        self, rule_id: str, params_patch: dict[str, Any]
    ) -> bool:
        _ = (rule_id, params_patch)
        return True


def _make_entry(
    *,
    discovery_store: DiscoveryStore | None = None,
    discovery_engine: Any = None,
    proposal_store: ProposalStore | None = None,
    rule_registry: Any = None,
    sentinel: Any = None,
    options: dict[str, Any] | None = None,
) -> Any:
    runtime_data = SimpleNamespace(
        options=options or {},
        audit_store=None,
        discovery_store=discovery_store,
        discovery_engine=discovery_engine,
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=sentinel,
        person_gallery=None,
        face_api_url="http://face-api",
    )
    return SimpleNamespace(entry_id="entry1", runtime_data=runtime_data)


@pytest.mark.asyncio
async def test_trigger_sentinel_discovery_service_runs_engine() -> None:
    discovery_engine = SimpleNamespace(
        async_run_now=AsyncMock(return_value=True), last_outcome="timeout"
    )
    entry = _make_entry(discovery_engine=discovery_engine)
    response = await _hga_component._trigger_sentinel_discovery(entry)

    assert response == {"status": "ok", "outcome": "timeout"}
    discovery_engine.async_run_now.assert_awaited_once()


@pytest.mark.asyncio
async def test_promote_discovery_candidate_notification_is_richer(hass) -> None:
    discovery_store = DiscoveryStore(hass, max_records=10)
    await discovery_store.async_append(
        {
            "schema_version": 1,
            "generated_at": "2026-01-01T00:00:00+00:00",
            "model": "test",
            "candidates": [
                {
                    "candidate_id": "c_lock",
                    "title": "Garage lock unlocked while home",
                    "summary": "Detect lock left unlocked with someone present.",
                    "pattern": "lock unlocked while home",
                    "suggested_type": "security",
                    "confidence_hint": 0.8,
                    "evidence_paths": [
                        "entities[entity_id=lock.garage_door_lock].state",
                        "derived.anyone_home",
                    ],
                }
            ],
        }
    )
    proposal_store = ProposalStore(hass)
    notifications: list[dict[str, Any]] = []

    async def _capture_notify(call) -> None:
        notifications.append(dict(call.data))

    hass.services.async_register("notify", "mobile_app_test", _capture_notify)
    entry = _make_entry(
        discovery_store=discovery_store,
        proposal_store=proposal_store,
        rule_registry=DummyRuleRegistry(),
        options={CONF_NOTIFY_SERVICE: "notify.mobile_app_test"},
    )
    response = await _hga_component._promote_discovery_candidate(
        hass,
        entry,
        candidate_id="c_lock",
    )

    assert response == {"status": "ok", "candidate_id": "c_lock"}
    assert notifications
    assert notifications[0]["data"]["template_id"] == "unlocked_lock_when_home"
    assert notifications[0]["data"]["severity"] == "medium"
    assert notifications[0]["data"]["confidence"] == 0.8
    assert notifications[0]["data"]["service_hint"] == "approve_rule_proposal"


@pytest.mark.asyncio
async def test_approve_rule_proposal_returns_normalization_reason(hass) -> None:
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(
        {
            "candidate_id": "bad_lock",
            "candidate": {
                "candidate_id": "bad_lock",
                "title": "Front lock unlocked while home",
                "summary": "Detect unlocked lock with someone present.",
                "pattern": "lock unlocked while home",
                "suggested_type": "security",
                "confidence_hint": 0.8,
                "evidence_paths": ["derived.anyone_home"],
            },
            "notes": "",
            "status": "draft",
        }
    )
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=DummyRuleRegistry(),
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        candidate_id="bad_lock",
    )

    assert response["status"] == "unsupported"
    assert response["reason_code"] == "missing_required_entities"


@pytest.mark.asyncio
async def test_approve_rule_proposal_returns_builtin_vehicle_rule_coverage(
    hass,
) -> None:
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(
        {
            "candidate_id": "vehicle_parked_frontgate_home",
            "candidate": {
                "candidate_id": "vehicle_parked_frontgate_home",
                "title": "Vehicle Parked Near Front Gate While Home",
                "summary": "A vehicle is parked near the front gate while residents are home.",
                "pattern": "camera.frontgate vehicle while home",
                "suggested_type": "security",
                "confidence_hint": 0.8,
                "evidence_paths": [
                    "camera_activity[camera_entity_id=camera.frontgate].snapshot_summary",
                    "derived.anyone_home",
                ],
            },
            "notes": "",
            "status": "draft",
        }
    )
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=DummyRuleRegistry(),
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )

    response = await _hga_component._approve_rule_proposal(
        entry,
        candidate_id="vehicle_parked_frontgate_home",
    )

    assert response["status"] == "covered_by_existing_rule"
    assert response["rule_id"] == "vehicle_detected_near_camera_home"
    assert response["overlapping_entity_ids"] == ["camera.frontgate"]


@pytest.mark.asyncio
async def test_approve_rule_proposal_returns_builtin_vehicle_rule_coverage_no_domain_prefix(
    hass,
) -> None:
    """LLM-generated evidence paths without 'camera.' prefix still match the static rule."""
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(
        {
            "candidate_id": "vehicle_parked_frontgate_home",
            "candidate": {
                "candidate_id": "vehicle_parked_frontgate_home",
                "title": "Vehicle Parked Near Front Gate While Home",
                "summary": "A vehicle is parked near the front gate while residents are home.",
                "pattern": "camera.frontgate vehicle while home",
                "suggested_type": "security",
                "confidence_hint": 0.8,
                "evidence_paths": [
                    "camera_activity[camera_entity_id=frontgate].snapshot_summary",
                    "derived.anyone_home",
                ],
            },
            "notes": "",
            "status": "draft",
        }
    )
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=DummyRuleRegistry(),
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )

    response = await _hga_component._approve_rule_proposal(
        entry,
        candidate_id="vehicle_parked_frontgate_home",
    )

    assert response["status"] == "covered_by_existing_rule"
    assert response["rule_id"] == "vehicle_detected_near_camera_home"


@pytest.mark.asyncio
async def test_approve_rule_proposal_returns_builtin_camera_snapshot_coverage(
    hass,
) -> None:
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(
        {
            "candidate_id": "camera_backgarage_missing_snapshot_night_home",
            "candidate": {
                "candidate_id": "camera_backgarage_missing_snapshot_night_home",
                "title": "Camera backgarage missing snapshot summary at night while home present",
                "summary": "The backgarage camera has no snapshot summary recorded during nighttime while someone is home.",
                "pattern": "camera.backgarage missing snapshot at night while home",
                "suggested_type": "availability",
                "confidence_hint": 0.8,
                "evidence_paths": [
                    "camera_activity[camera_entity_id=camera.backgarage].snapshot_summary",
                    "derived.is_night",
                    "derived.anyone_home",
                ],
            },
            "notes": "",
            "status": "draft",
        }
    )
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=DummyRuleRegistry(),
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )

    response = await _hga_component._approve_rule_proposal(
        entry,
        candidate_id="camera_backgarage_missing_snapshot_night_home",
    )

    assert response["status"] == "covered_by_existing_rule"
    assert response["rule_id"] == "camera_missing_snapshot_night_home"
    assert response["overlapping_entity_ids"] == ["camera.backgarage"]


@pytest.mark.asyncio
async def test_approve_rule_proposal_returns_overlap_when_already_active(hass) -> None:
    proposal_store = ProposalStore(hass)
    candidate = {
        "candidate_id": "covered_lock",
        "title": "Garage lock unlocked while home",
        "summary": "Detect lock left unlocked with someone present.",
        "pattern": "lock unlocked while home",
        "suggested_type": "security",
        "confidence_hint": 0.8,
        "evidence_paths": [
            "entities[entity_id=lock.garage_door_lock].state",
            "derived.anyone_home",
        ],
    }
    await proposal_store.async_append(
        {
            "candidate_id": "covered_lock",
            "candidate": candidate,
            "notes": "",
            "status": "draft",
        }
    )
    registry = DummyRuleRegistry(
        rules=[
            {
                "rule_id": "unlocked_lock_when_home_lock_garage_door_lock",
                "template_id": "unlocked_lock_when_home",
                "params": {"lock_entity_id": "lock.garage_door_lock"},
                "severity": "medium",
                "confidence": 0.8,
                "is_sensitive": True,
                "suggested_actions": ["lock.lock", "lock_entity"],
            }
        ]
    )
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        candidate_id="covered_lock",
    )

    assert response["status"] == "covered_by_existing_rule"
    assert response["rule_id"] == "unlocked_lock_when_home_lock_garage_door_lock"
    assert response["overlapping_entity_ids"] == ["lock.garage_door_lock"]


@pytest.mark.asyncio
async def test_preview_rule_proposal_returns_current_trigger_state(hass) -> None:
    hass.states.async_set("person.alex", "home")
    hass.states.async_set("lock.garage_door_lock", "unlocked")

    proposal_store = ProposalStore(hass)
    candidate = {
        "candidate_id": "c_lock",
        "title": "Garage lock unlocked while home",
        "summary": "Detect lock left unlocked with someone present.",
        "pattern": "lock unlocked while home",
        "suggested_type": "security",
        "confidence_hint": 0.8,
        "evidence_paths": [
            "entities[entity_id=lock.garage_door_lock].state",
            "derived.anyone_home",
        ],
    }
    await proposal_store.async_append(
        {
            "candidate_id": "c_lock",
            "candidate": candidate,
            "notes": "",
            "status": "draft",
        }
    )
    registry = DummyRuleRegistry()
    entry = _make_entry(proposal_store=proposal_store, rule_registry=registry)

    response = await _hga_component._preview_rule_proposal(
        hass,
        entry,
        candidate_id="c_lock",
    )

    snapshot = await async_build_full_state_snapshot(hass)
    expected_findings = evaluate_dynamic_rule(
        snapshot,
        {
            "rule_id": "unlocked_lock_when_home_lock_garage_door_lock",
            "template_id": "unlocked_lock_when_home",
            "params": {"lock_entity_id": "lock.garage_door_lock"},
            "severity": "medium",
            "confidence": 0.8,
            "is_sensitive": True,
            "suggested_actions": ["lock.lock", "lock_entity"],
        },
    )

    def _drop_timestamps(findings: list) -> list:
        return [{k: v for k, v in f.items() if k != "detected_at"} for f in findings]

    assert response["status"] == "ok"
    assert response["would_trigger"] is True
    assert response["matching_entity_ids"] == ["lock.garage_door_lock"]
    assert _drop_timestamps(response["findings"]) == _drop_timestamps(
        [finding.as_dict() for finding in expected_findings]
    )
    assert registry.added_rules == []


@pytest.mark.asyncio
async def test_preview_rule_proposal_returns_unsupported_reason(hass) -> None:
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(
        {
            "candidate_id": "bad_lock",
            "candidate": {
                "candidate_id": "bad_lock",
                "title": "Front lock unlocked while home",
                "summary": "Detect unlocked lock with someone present.",
                "pattern": "lock unlocked while home",
                "suggested_type": "security",
                "confidence_hint": 0.8,
                "evidence_paths": ["derived.anyone_home"],
            },
            "notes": "",
            "status": "draft",
        }
    )
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=DummyRuleRegistry(),
    )

    response = await _hga_component._preview_rule_proposal(
        hass,
        entry,
        candidate_id="bad_lock",
    )

    assert response["status"] == "unsupported"
    assert response["reason_code"] == "missing_required_entities"


@pytest.mark.asyncio
async def test_approve_rule_proposal_triggers_immediate_activation(hass) -> None:
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(
        {
            "candidate_id": "c_lock",
            "candidate": {
                "candidate_id": "c_lock",
                "title": "Garage lock unlocked while home",
                "summary": "Detect lock left unlocked with someone present.",
                "pattern": "lock unlocked while home",
                "suggested_type": "security",
                "confidence_hint": 0.8,
                "evidence_paths": [
                    "entities[entity_id=lock.garage_door_lock].state",
                    "derived.anyone_home",
                ],
            },
            "notes": "",
            "status": "draft",
        }
    )
    sentinel = SimpleNamespace(async_run_now=AsyncMock(return_value=True))
    registry = DummyRuleRegistry()
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=registry,
        sentinel=sentinel,
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        candidate_id="c_lock",
    )

    assert response["status"] == "ok"
    assert registry.added_rules
    sentinel.async_run_now.assert_awaited_once()


# ---------------------------------------------------------------------------
# covered builtin rule detection — generic camera entity extraction
# ---------------------------------------------------------------------------


def test_covered_builtin_vehicle_generic_camera() -> None:
    """Vehicle candidate with any camera entity in evidence_paths matches static rule."""
    candidate = {
        "candidate_id": "vehicle_near_driveway",
        "title": "Vehicle detected near driveway camera",
        "summary": "A vehicle was detected near the driveway while someone is home.",
        "pattern": "camera.driveway vehicle while home",
        "suggested_type": "security",
        "confidence_hint": 0.7,
        "evidence_paths": [
            "camera_activity[camera_entity_id=camera.driveway].snapshot_summary",
            "derived.anyone_home",
        ],
    }
    result = _hga_component._covered_builtin_rule_for_candidate(candidate)
    assert result is not None
    rule_id, entity_ids = result
    assert rule_id == "vehicle_detected_near_camera_home"
    assert entity_ids == ["camera.driveway"]


def test_covered_builtin_vehicle_no_camera_in_paths_returns_none() -> None:
    """Vehicle candidate with no camera entity in evidence_paths returns None."""
    candidate = {
        "candidate_id": "vehicle_no_camera",
        "title": "Vehicle detected while home",
        "summary": "A vehicle was detected while someone is home.",
        "pattern": "vehicle while home",
        "suggested_type": "security",
        "confidence_hint": 0.7,
        "evidence_paths": [
            "derived.anyone_home",
        ],
    }
    result = _hga_component._covered_builtin_rule_for_candidate(candidate)
    assert result is None


def test_covered_builtin_snapshot_generic_camera() -> None:
    """Camera-snapshot candidate with any camera entity matches static rule."""
    candidate = {
        "candidate_id": "camera_garage_missing_snapshot",
        "title": "Camera garage missing snapshot summary at night while home present",
        "summary": "The garage camera has no snapshot summary recorded during nighttime while someone is home.",
        "pattern": "camera.garage missing snapshot at night while home",
        "suggested_type": "reliability",
        "confidence_hint": 0.8,
        "evidence_paths": [
            "camera_activity[camera_entity_id=camera.garage].snapshot_summary",
            "derived.anyone_home",
        ],
    }
    result = _hga_component._covered_builtin_rule_for_candidate(candidate)
    assert result is not None
    rule_id, entity_ids = result
    assert rule_id == "camera_missing_snapshot_night_home"
    assert entity_ids == ["camera.garage"]


def test_covered_builtin_snapshot_no_camera_in_paths_returns_none() -> None:
    """Camera-snapshot candidate with no camera entity in paths returns None."""
    candidate = {
        "candidate_id": "snapshot_no_camera",
        "title": "Missing snapshot summary at night while home present",
        "summary": "No snapshot summary recorded during nighttime while someone is home.",
        "pattern": "missing snapshot at night while home",
        "suggested_type": "reliability",
        "confidence_hint": 0.8,
        "evidence_paths": [
            "derived.anyone_home",
            "derived.is_night",
        ],
    }
    result = _hga_component._covered_builtin_rule_for_candidate(candidate)
    assert result is None


def _prose_motion_proposal_record(entity_id: str) -> dict[str, Any]:
    return {
        "candidate_id": "motion_kitchen_while_away",
        "candidate": {
            "candidate_id": "motion_kitchen_while_away",
            "title": "Unexpected Kitchen Motion While Away",
            "summary": (
                f"Detects motion in the Kitchen area ({entity_id}) when no one is home."
            ),
            "pattern": "state_change",
            "confidence_hint": 0.6,
            "evidence_paths": ["entities[31].state", "derived.anyone_home"],
        },
        "notes": "",
        "status": "draft",
    }


@pytest.mark.asyncio
async def test_approve_rule_proposal_rejects_hallucinated_prose_entity(hass) -> None:
    """
    A prose-derived motion ID that resolves to no entity blocks approval.

    Registering it would create a rule whose evaluator fails closed forever
    while its semantic key suppresses re-proposals — a silent, permanent
    monitoring gap (issue #518 red-team + Codex reviews).
    """
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(
        _prose_motion_proposal_record("binary_sensor.hallucinated_motion")
    )
    rule_registry = DummyRuleRegistry()
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="motion_kitchen_while_away",
    )

    assert response["status"] == "unsupported"
    assert response["reason_code"] == "entities_unresolved"
    assert response["details"]["unresolved_entity_ids"] == [
        "binary_sensor.hallucinated_motion"
    ]
    assert rule_registry.added_rules == []


@pytest.mark.asyncio
async def test_approve_rule_proposal_accepts_existing_prose_entity(hass) -> None:
    """The exact issue #518 candidate approves when its sensor exists."""
    hass.states.async_set("binary_sensor.xiao_esp32_c5_espectre_motion", "off")
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(
        _prose_motion_proposal_record("binary_sensor.xiao_esp32_c5_espectre_motion")
    )
    rule_registry = DummyRuleRegistry()
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="motion_kitchen_while_away",
    )

    assert response["status"] == "ok"
    assert rule_registry.added_rules
    assert rule_registry.added_rules[0]["params"]["motion_entity_ids"] == [
        "binary_sensor.xiao_esp32_c5_espectre_motion"
    ]


@pytest.mark.asyncio
async def test_approve_rule_proposal_drops_unresolved_prose_entities(hass) -> None:
    """Mixed resolved/hallucinated prose IDs approve with only the real ones."""
    hass.states.async_set("binary_sensor.kitchen_motion", "off")
    record = _prose_motion_proposal_record("binary_sensor.kitchen_motion")
    record["candidate"]["summary"] = (
        "Detects motion via binary_sensor.kitchen_motion and "
        "binary_sensor.hallucinated_motion when no one is home."
    )
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(record)
    rule_registry = DummyRuleRegistry()
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="motion_kitchen_while_away",
    )

    assert response["status"] == "ok"
    assert rule_registry.added_rules
    assert rule_registry.added_rules[0]["params"]["motion_entity_ids"] == [
        "binary_sensor.kitchen_motion"
    ]


@pytest.mark.asyncio
async def test_approve_rule_proposal_cover_requires_template_match(hass) -> None:
    """
    A key-based cover with different template semantics does not stand.

    A motion-with-camera-evidence candidate keys as motion but normalizes
    to motion_without_camera_activity; a plain motion rule must not swallow
    it as already-active (issue #518 verification review P1).
    """
    hass.states.async_set("binary_sensor.kitchen_motion", "off")
    hass.states.async_set("camera.kitchen", "idle")
    record = {
        "candidate_id": "kitchen_motion_no_camera",
        "candidate": {
            "candidate_id": "kitchen_motion_no_camera",
            "title": "Motion without camera activity while away",
            "summary": (
                "Motion on binary_sensor.kitchen_motion with no camera "
                "activity when no one is home."
            ),
            "pattern": "state_change",
            "confidence_hint": 0.6,
            "evidence_paths": [
                "entities[entity_id=binary_sensor.kitchen_motion].state",
                "camera_activity[entity_id=camera.kitchen]",
                "derived.anyone_home",
            ],
        },
        "notes": "",
        "status": "draft",
    }
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(record)
    rule_registry = DummyRuleRegistry(
        rules=[
            {
                "rule_id": "motion_kitchen_while_away",
                "template_id": "motion_detected_while_away",
                "params": {"motion_entity_ids": ["binary_sensor.kitchen_motion"]},
                "enabled": True,
            }
        ]
    )
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="kitchen_motion_no_camera",
    )

    assert response["status"] == "ok"
    assert rule_registry.added_rules
    assert (
        rule_registry.added_rules[0]["template_id"] == "motion_without_camera_activity"
    )


@pytest.mark.asyncio
async def test_approve_rule_proposal_rechecks_cover_after_dropping_ids(hass) -> None:
    """
    Dropping a hallucinated ID re-checks coverage with the reduced set.

    Without the re-check a second overlapping rule registers under a
    different ID — duplicate findings and notifications (issue #518
    verification review).
    """
    hass.states.async_set("binary_sensor.kitchen_motion", "off")
    record = _prose_motion_proposal_record("binary_sensor.kitchen_motion")
    record["candidate"]["summary"] = (
        "Detects motion via binary_sensor.kitchen_motion and "
        "binary_sensor.hallucinated_motion when no one is home."
    )
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(record)
    rule_registry = DummyRuleRegistry(
        rules=[
            {
                "rule_id": "existing_kitchen_motion_away",
                "template_id": "motion_detected_while_away",
                "params": {"motion_entity_ids": ["binary_sensor.kitchen_motion"]},
                "enabled": True,
            }
        ]
    )
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="motion_kitchen_while_away",
    )

    assert response["status"] == "covered_by_existing_rule"
    assert response["rule_id"] == "existing_kitchen_motion_away"
    assert response["overlapping_entity_ids"] == ["binary_sensor.kitchen_motion"]
    assert rule_registry.added_rules == []


@pytest.mark.asyncio
async def test_approve_rule_proposal_unsupported_not_reported_covered(hass) -> None:
    """
    An unsupported candidate is never reported covered by a coarse key match.

    A stale-sensor candidate keys exactly like an active away-motion rule,
    but that rule cannot detect the dead sensor the user described — the
    honest answer is unsupported (issue #518 verification round 3).
    """
    record = {
        "candidate_id": "kitchen_motion_stale",
        "candidate": {
            "candidate_id": "kitchen_motion_stale",
            "title": "Kitchen motion sensor stale while away",
            "summary": (
                "binary_sensor.kitchen_motion has not updated for days "
                "when no one is home."
            ),
            "pattern": "state_change",
            "confidence_hint": 0.6,
            "evidence_paths": [
                "entities[entity_id=binary_sensor.kitchen_motion].state",
                "derived.anyone_home",
            ],
        },
        "notes": "",
        "status": "draft",
    }
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(record)
    rule_registry = DummyRuleRegistry(
        rules=[
            {
                "rule_id": "motion_kitchen_while_away",
                "template_id": "motion_detected_while_away",
                "params": {"motion_entity_ids": ["binary_sensor.kitchen_motion"]},
                "enabled": True,
            }
        ]
    )
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="kitchen_motion_stale",
    )

    assert response["status"] == "unsupported"
    assert rule_registry.added_rules == []


@pytest.mark.asyncio
async def test_approve_rule_proposal_superset_rule_covers_reduced_set(hass) -> None:
    """
    A same-template any-of rule covering a superset of the reduced set counts.

    An existing [kitchen, hall] rule already alerts on kitchen motion, so a
    candidate reduced to [kitchen] must not register a duplicate
    (issue #518 verification round 3).
    """
    hass.states.async_set("binary_sensor.kitchen_motion", "off")
    record = _prose_motion_proposal_record("binary_sensor.kitchen_motion")
    record["candidate"]["summary"] = (
        "Detects motion via binary_sensor.kitchen_motion and "
        "binary_sensor.hallucinated_motion when no one is home."
    )
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(record)
    rule_registry = DummyRuleRegistry(
        rules=[
            {
                "rule_id": "all_interior_motion_away",
                "template_id": "motion_detected_while_away",
                "params": {
                    "motion_entity_ids": [
                        "binary_sensor.kitchen_motion",
                        "binary_sensor.hall_motion",
                    ]
                },
                "enabled": True,
            }
        ]
    )
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="motion_kitchen_while_away",
    )

    assert response["status"] == "covered_by_existing_rule"
    assert response["rule_id"] == "all_interior_motion_away"
    assert response["overlapping_entity_ids"] == ["binary_sensor.kitchen_motion"]
    assert rule_registry.added_rules == []


@pytest.mark.asyncio
async def test_approve_rule_proposal_superset_covers_fully_resolved_set(hass) -> None:
    """
    The superset check also runs when every candidate ID resolves.

    A kitchen-only candidate against an existing [kitchen, hall] any-of
    rule must not register a duplicate (verification round 4).
    """
    hass.states.async_set("binary_sensor.kitchen_motion", "off")
    record = _prose_motion_proposal_record("binary_sensor.kitchen_motion")
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(record)
    rule_registry = DummyRuleRegistry(
        rules=[
            {
                "rule_id": "all_interior_motion_away",
                "template_id": "motion_detected_while_away",
                "params": {
                    "motion_entity_ids": [
                        "binary_sensor.kitchen_motion",
                        "binary_sensor.hall_motion",
                    ]
                },
                "enabled": True,
            }
        ]
    )
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="motion_kitchen_while_away",
    )

    assert response["status"] == "covered_by_existing_rule"
    assert response["rule_id"] == "all_interior_motion_away"
    assert rule_registry.added_rules == []


@pytest.mark.asyncio
async def test_approve_rule_proposal_all_of_template_not_superset_covered(hass) -> None:
    """
    All-of templates never cover subsets.

    A [kitchen, hall] alarm-motion rule fires only when BOTH are active,
    so it does not monitor kitchen-only events (verification round 5).
    """
    hass.states.async_set("binary_sensor.kitchen_motion", "off")
    hass.states.async_set("alarm_control_panel.home_alarm", "disarmed")
    record = {
        "candidate_id": "kitchen_motion_alarm_disarmed",
        "candidate": {
            "candidate_id": "kitchen_motion_alarm_disarmed",
            "title": "Kitchen motion at night while alarm disarmed",
            "summary": (
                "Motion on binary_sensor.kitchen_motion at night while the "
                "alarm is disarmed."
            ),
            "pattern": "state_change",
            "confidence_hint": 0.7,
            "evidence_paths": [
                "entities[entity_id=alarm_control_panel.home_alarm].state",
                "entities[entity_id=binary_sensor.kitchen_motion].state",
                "derived.is_night",
            ],
        },
        "notes": "",
        "status": "draft",
    }
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(record)
    rule_registry = DummyRuleRegistry(
        rules=[
            {
                "rule_id": "all_motion_alarm_disarmed",
                "template_id": "motion_detected_at_night_while_alarm_disarmed",
                "params": {
                    "alarm_entity_id": "alarm_control_panel.home_alarm",
                    "motion_entity_ids": [
                        "binary_sensor.kitchen_motion",
                        "binary_sensor.hall_motion",
                    ],
                    "required_entity_ids": [],
                },
                "enabled": True,
            }
        ]
    )
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="kitchen_motion_alarm_disarmed",
    )

    # The superset shortcut must not fire for the all-of template; whatever
    # the final status, it must not be a superset-based cover by the
    # two-sensor rule.
    assert (
        not (
            response["status"] == "covered_by_existing_rule"
            and response.get("rule_id") == "all_motion_alarm_disarmed"
            and response.get("overlapping_entity_ids")
            == ["binary_sensor.kitchen_motion"]
        )
        or rule_registry.added_rules == []
    )
    # Precise expectation: candidate registers its own rule.
    assert response["status"] == "ok"
    assert rule_registry.added_rules


def _locale_battery_proposal_record(entity_id: str) -> dict[str, Any]:
    return {
        "candidate_id": "zamek_vrata_baterie_low_battery",
        "candidate": {
            "candidate_id": "zamek_vrata_baterie_low_battery",
            "title": "Nízká baterie zámku dveří",
            "summary": (
                f"Baterie senzoru {entity_id} klesla pod nastavenou "
                "hranici kritické kapacity."
            ),
            "pattern": "threshold_breach",
            "confidence_hint": 0.7,
            "evidence_paths": [f"entities[{entity_id}].state"],
        },
        "notes": "",
        "status": "draft",
    }


@pytest.mark.asyncio
async def test_approve_rule_proposal_rejects_unresolved_battery_sensor(hass) -> None:
    """
    A fallback-promoted battery sensor that resolves to no entity blocks approval.

    The issue #522 locale fallback promotes an unnamed sensor.* evidence ID
    on text signals alone; a hallucinated ID would register a
    low_battery_sensors rule whose all-of numeric evaluator silently never
    fires while its semantic key suppresses re-proposals — the same
    permanent-monitoring-gap class the #518 motion validation closes.
    """
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(
        _locale_battery_proposal_record("sensor.zamek_vrata_bateria_typo")
    )
    rule_registry = DummyRuleRegistry()
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="zamek_vrata_baterie_low_battery",
    )

    assert response["status"] == "unsupported"
    assert response["reason_code"] == "entities_unresolved"
    assert response["details"]["unresolved_entity_ids"] == [
        "sensor.zamek_vrata_bateria_typo"
    ]
    assert rule_registry.added_rules == []


@pytest.mark.asyncio
async def test_approve_rule_proposal_rejects_non_battery_sensor(hass) -> None:
    """
    An existing but non-battery sensor blocks approval with a distinct reason.

    The English-only kind-token filter cannot classify a locale temperature
    sensor; registering it would false-fire the percent-threshold evaluator
    every cycle (21 °C <= 40). The live state carries the discriminating
    attributes, so approval is the authoritative gate (issue #522 red-team
    review).
    """
    hass.states.async_set(
        "sensor.zamek_vrata_baterie",
        "21.5",
        {"device_class": "temperature", "unit_of_measurement": "°C"},
    )
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(
        _locale_battery_proposal_record("sensor.zamek_vrata_baterie")
    )
    rule_registry = DummyRuleRegistry()
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="zamek_vrata_baterie_low_battery",
    )

    assert response["status"] == "unsupported"
    assert response["reason_code"] == "not_battery_sensor"
    assert rule_registry.added_rules == []


@pytest.mark.asyncio
async def test_approve_rule_proposal_rejects_percent_sensor_of_other_class(
    hass,
) -> None:
    """A humidity sensor's % unit does not make it battery-plausible."""
    hass.states.async_set(
        "sensor.chodba_vlhkost",
        "45",
        {"device_class": "humidity", "unit_of_measurement": "%"},
    )
    record = _locale_battery_proposal_record("sensor.chodba_vlhkost")
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(record)
    rule_registry = DummyRuleRegistry()
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="zamek_vrata_baterie_low_battery",
    )

    assert response["status"] == "unsupported"
    assert response["reason_code"] == "not_battery_sensor"
    assert rule_registry.added_rules == []


@pytest.mark.asyncio
async def test_approve_rule_proposal_accepts_existing_battery_sensor(hass) -> None:
    """The exact issue #522 candidate approves when its sensor is battery-like."""
    hass.states.async_set(
        "sensor.zamek_vrata_baterie",
        "74",
        {"device_class": "battery", "unit_of_measurement": "%"},
    )
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(
        _locale_battery_proposal_record("sensor.zamek_vrata_baterie")
    )
    rule_registry = DummyRuleRegistry()
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="zamek_vrata_baterie_low_battery",
    )

    assert response["status"] == "ok"
    assert rule_registry.added_rules
    rule = rule_registry.added_rules[0]
    assert rule["template_id"] == "low_battery_sensors"
    assert rule["params"]["sensor_entity_ids"] == ["sensor.zamek_vrata_baterie"]


@pytest.mark.asyncio
async def test_approve_rule_proposal_rejects_battery_id_with_voltage_class(
    hass,
) -> None:
    """
    A battery-named ID with contradicting metadata is not battery-like.

    sensor.front_door_battery_voltage (device_class voltage, unit V, state
    3.1) would permanently satisfy the percent evaluator; the ID token must
    not override declared metadata (issue #522 Codex verification round).
    """
    hass.states.async_set(
        "sensor.front_door_battery_voltage",
        "3.1",
        {"device_class": "voltage", "unit_of_measurement": "V"},
    )
    record = _locale_battery_proposal_record("sensor.front_door_battery_voltage")
    record["candidate"]["title"] = "Front door battery voltage low"
    record["candidate"]["summary"] = (
        "The battery of sensor.front_door_battery_voltage is low."
    )
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(record)
    rule_registry = DummyRuleRegistry()
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="zamek_vrata_baterie_low_battery",
    )

    assert response["status"] == "unsupported"
    assert response["reason_code"] == "not_battery_sensor"
    assert rule_registry.added_rules == []


@pytest.mark.asyncio
async def test_approve_rule_proposal_resolves_domainless_battery_id(hass) -> None:
    """
    Legacy domainless battery IDs resolve like the evaluator does.

    A draft storing "battery_level" without a domain registers against
    sensor.battery_level at runtime, so approval must try the same
    sensor/binary_sensor qualification instead of refusing a
    previously-supported candidate (issue #522 Codex verification round).
    """
    hass.states.async_set(
        "sensor.battery_level",
        "55",
        {"device_class": "battery", "unit_of_measurement": "%"},
    )
    record = {
        "candidate_id": "hall_battery_low",
        "candidate": {
            "candidate_id": "hall_battery_low",
            "title": "Hall sensor battery low",
            "summary": "The hall battery level sensor is below 40%.",
            "pattern": "threshold_breach",
            "confidence_hint": 0.6,
            "evidence_paths": ["entities[entity_id=battery_level].state"],
        },
        "notes": "",
        "status": "draft",
    }
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(record)
    rule_registry = DummyRuleRegistry()
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=rule_registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry,
        hass=hass,
        candidate_id="hall_battery_low",
    )

    assert response["status"] == "ok"
    assert rule_registry.added_rules
    assert rule_registry.added_rules[0]["params"]["sensor_entity_ids"] == [
        "battery_level"
    ]


@pytest.mark.asyncio
async def test_require_admin_refuses_anonymous_and_non_admin_callers() -> None:
    """The gate shared by the autonomy-level and inventory-reset services."""
    from homeassistant.core import Context, ServiceCall  # noqa: PLC0415
    from homeassistant.exceptions import HomeAssistantError  # noqa: PLC0415

    hass = SimpleNamespace(auth=SimpleNamespace())
    admin = SimpleNamespace(id="a1", name="Admin", is_admin=True)
    member = SimpleNamespace(id="m1", name="Member", is_admin=False)
    users = {"a1": admin, "m1": member}

    async def _get_user(user_id: str) -> Any:
        return users.get(user_id)

    hass.auth.async_get_user = _get_user

    def _call(user_id: str | None) -> ServiceCall:
        return ServiceCall(
            cast("Any", hass),
            "home_generative_agent",
            "sentinel_reset_auth_inventory",
            {},
            context=Context(user_id=user_id),
        )

    require = _hga_component._async_require_admin
    assert await require(cast("Any", hass), _call("a1"), "svc") is admin
    with pytest.raises(HomeAssistantError, match="authenticated"):
        await require(cast("Any", hass), _call(None), "svc")
    with pytest.raises(HomeAssistantError, match="admin"):
        await require(cast("Any", hass), _call("m1"), "svc")
    with pytest.raises(HomeAssistantError, match="admin"):
        await require(cast("Any", hass), _call("ghost"), "svc")


# ---------------------------------------------------------------------------
# Device inventory services
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_network_inventory_services(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Get is open; trust, untrust, and reset require an admin and act."""
    from datetime import UTC, datetime  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    from custom_components.home_generative_agent.sentinel.network_inventory import (  # noqa: PLC0415
        NetworkInventory,
    )

    inventory = NetworkInventory(hass)
    device = {
        "device_id": "dev-a",
        "protocol": "zigbee",
        "platform": "zha",
        "name": "Plug",
        "is_security_device": False,
        "manufacturer": None,
        "model": None,
    }
    now = datetime(2026, 9, 13, tzinfo=UTC)
    await inventory.async_commit([device], now)  # type: ignore[list-item]
    entry = MagicMock()
    entry.runtime_data = SimpleNamespace(network_inventory=inventory)
    handlers: dict[str, Any] = {}

    def _register(_domain: str, service: str, handler: Any, **_kw: Any) -> None:
        handlers[service] = handler

    services = MagicMock()
    services.async_register = _register
    fake_hass = SimpleNamespace(services=services)
    admin_calls: list[str] = []

    async def _require_admin(_hass: Any, _call: Any, service: str) -> Any:
        admin_calls.append(service)
        return SimpleNamespace(name="Owner", id="u1")

    monkeypatch.setattr(_hga_component, "_async_require_admin", _require_admin)
    _hga_component._register_network_inventory_services(cast("Any", fake_hass), entry)
    assert set(handlers) == {
        "sentinel_get_network_inventory",
        "sentinel_trust_network_device",
        "sentinel_untrust_network_device",
        "sentinel_reset_network_inventory",
    }

    def _call(data: dict[str, Any]) -> Any:
        return SimpleNamespace(data=data, context=Context(user_id="u1"))

    got = await handlers["sentinel_get_network_inventory"](_call({}))
    assert got["status"] == "ok"
    assert got["devices"][0]["key"] == "zigbee:dev-a"
    assert admin_calls == []

    untrusted = await handlers["sentinel_untrust_network_device"](
        _call({"device_id": ["dev-a"]})
    )
    assert untrusted == {"status": "ok", "changed": ["zigbee:dev-a"]}
    trusted = await handlers["sentinel_trust_network_device"](
        _call({"device_id": ["dev-a"]})
    )
    assert trusted == {"status": "ok", "changed": ["zigbee:dev-a"]}
    reset = await handlers["sentinel_reset_network_inventory"](_call({}))
    assert reset["status"] == "ok"
    assert reset["cleared"]["device_count"] == 1
    assert inventory.summary()["device_count"] == 0
    assert admin_calls == [
        "sentinel_untrust_network_device",
        "sentinel_trust_network_device",
        "sentinel_reset_network_inventory",
    ]

    entry.runtime_data = SimpleNamespace(network_inventory=None)
    assert (await handlers["sentinel_get_network_inventory"](_call({})))[
        "status"
    ] == "unavailable"


def _freeze_proposal_record() -> dict[str, Any]:
    return {
        "candidate_id": "crawlspace_freeze_risk",
        "candidate": {
            "candidate_id": "crawlspace_freeze_risk",
            "title": "Crawlspace Freeze Risk",
            "summary": "Crawlspace temperature drops below 3.",
            "pattern": "sensor.crawlspace_temperature state",
            "suggested_type": "environment",
            "confidence_hint": 0.7,
            "evidence_paths": [
                "entities[entity_id=sensor.crawlspace_temperature].state"
            ],
        },
        "notes": "",
        "status": "approved",
    }


@pytest.mark.asyncio
async def test_approving_again_replaces_a_rule_of_another_kind(hass) -> None:
    """
    The old unusual-value rule was called a cover (#958 review).

    A "drops below 3" proposal approved before #958 registered a
    baseline_deviation rule under the id the proposal still maps to.
    """
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(_freeze_proposal_record())
    old_rule = {
        "rule_id": "crawlspace_freeze_risk",
        "template_id": "baseline_deviation",
        "params": {"entity_id": "sensor.crawlspace_temperature"},
        "enabled": False,
    }
    registry = DummyRuleRegistry(rules=[old_rule])
    sentinel = SimpleNamespace(async_run_now=AsyncMock(return_value=True))
    entry = _make_entry(
        proposal_store=proposal_store, rule_registry=registry, sentinel=sentinel
    )
    # The user had silenced the old rule; the new one must not inherit it.
    snoozed = {"crawlspace_freeze_risk": {"until": "permanent"}, "other": {}}
    entry.runtime_data.suppression = SimpleNamespace(
        state=SimpleNamespace(snoozed_until=snoozed),
        async_save=AsyncMock(return_value=True),
    )

    response = await _hga_component._approve_rule_proposal(
        entry, candidate_id="crawlspace_freeze_risk"
    )

    assert response["status"] == "ok"
    assert response["replaced_template_id"] == "baseline_deviation"
    rules = registry.list_rules()
    assert [rule["template_id"] for rule in rules] == ["sensor_threshold_condition"]
    assert rules[0]["rule_id"] == "crawlspace_freeze_risk"
    assert rules[0]["params"]["below"] is True
    assert rules[0]["params"]["threshold"] == 3.0
    assert rules[0].get("enabled", True) is True
    assert snoozed == {"other": {}}
    entry.runtime_data.suppression.async_save.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_shared_rule_id_alone_does_not_replace_a_rule(hass) -> None:
    """Two model-written slugs can collide; the unrelated rule stands."""
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(_freeze_proposal_record())
    unrelated = {
        "rule_id": "crawlspace_freeze_risk",
        "template_id": "baseline_deviation",
        "params": {"entity_id": "sensor.garage_temperature"},
        "enabled": False,
    }
    registry = DummyRuleRegistry(rules=[unrelated])
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )

    response = await _hga_component._approve_rule_proposal(
        entry, candidate_id="crawlspace_freeze_risk"
    )

    assert response["status"] == "covered_by_existing_rule"
    assert registry.list_rules() == [unrelated]


@pytest.mark.asyncio
async def test_approving_again_keeps_a_rule_of_the_same_kind(hass) -> None:
    """Only a rule of another kind is replaced; the same kind is a cover."""
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(_freeze_proposal_record())
    current_rule = {
        "rule_id": "crawlspace_freeze_risk",
        "template_id": "sensor_threshold_condition",
        "params": {
            "sensor_entity_id": "sensor.crawlspace_temperature",
            "threshold": 5.0,
            "below": True,
        },
        "enabled": True,
    }
    registry = DummyRuleRegistry(rules=[current_rule])
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )

    response = await _hga_component._approve_rule_proposal(
        entry, candidate_id="crawlspace_freeze_risk"
    )

    assert response["status"] == "covered_by_existing_rule"
    assert registry.list_rules() == [current_rule]


@pytest.mark.asyncio
async def test_a_threshold_rule_gives_way_to_the_statistical_reading(hass) -> None:
    """The other direction: "above 2 standard deviations" was threshold 2."""
    proposal_store = ProposalStore(hass)
    record = _freeze_proposal_record()
    record["candidate"]["summary"] = (
        "Crawlspace temperature rises above 2 standard deviations from its mean."
    )
    await proposal_store.async_append(record)
    old_rule = {
        "rule_id": "crawlspace_freeze_risk",
        "template_id": "sensor_threshold_condition",
        "params": {
            "sensor_entity_id": "sensor.crawlspace_temperature",
            "threshold": 2.0,
        },
    }
    registry = DummyRuleRegistry(rules=[old_rule])
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )

    response = await _hga_component._approve_rule_proposal(
        entry, candidate_id="crawlspace_freeze_risk"
    )

    assert response["status"] == "ok"
    assert response["replaced_template_id"] == "sensor_threshold_condition"
    assert [rule["template_id"] for rule in registry.list_rules()] == [
        "baseline_deviation"
    ]


def _statistical_record() -> dict[str, Any]:
    record = _freeze_proposal_record()
    record["candidate"]["summary"] = "Crawlspace temperature is unusual."
    return record


def _time_of_day_record() -> dict[str, Any]:
    record = _freeze_proposal_record()
    record["candidate"]["summary"] = (
        "Crawlspace temperature is unusual for the time of day."
    )
    return record


async def _approve_numeric(
    hass: Any, record: dict[str, Any]
) -> tuple[dict[str, Any], DummyRuleRegistry, ProposalStore]:
    proposal_store = ProposalStore(hass)
    # A draft: the helper's record is one approved before.
    await proposal_store.async_append({**record, "status": "draft"})
    registry = DummyRuleRegistry()
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry, hass=hass, candidate_id="crawlspace_freeze_risk"
    )
    return response, registry, proposal_store


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make_record", "template_id"),
    [
        (_freeze_proposal_record, "sensor_threshold_condition"),
        (_statistical_record, "baseline_deviation"),
        (_time_of_day_record, "time_of_day_anomaly"),
    ],
)
async def test_approval_refuses_a_numeric_rule_on_a_sensor_that_does_not_exist(
    hass, make_record, template_id
) -> None:
    """A made-up sensor ID registered a rule that never fires (#1198)."""
    response, registry, proposal_store = await _approve_numeric(hass, make_record())

    assert response["status"] == "unsupported"
    assert response["reason_code"] == "entities_unresolved"
    assert response["details"] == {
        "unresolved_entity_ids": ["sensor.crawlspace_temperature"]
    }
    assert registry.added_rules == []
    stored = proposal_store.find_by_candidate_id("crawlspace_freeze_risk")
    assert stored is not None
    assert stored["status"] == "unsupported"
    assert stored["normalization_reason"] == "entities_unresolved"

    # The same proposal approves once the sensor is there.
    hass.states.async_set(
        "sensor.crawlspace_temperature", "4.5", {"device_class": "temperature"}
    )
    response, registry, _ = await _approve_numeric(hass, make_record())
    assert response["status"] == "ok"
    assert [rule["template_id"] for rule in registry.added_rules] == [template_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "attributes"),
    [
        ("frozen", {}),
        ("2026-12-14T08:00:00+00:00", {"device_class": "timestamp"}),
        ("unknown", {"device_class": "enum", "options": ["ok", "frozen"]}),
        ("unavailable", {"device_class": "timestamp"}),
    ],
)
@pytest.mark.parametrize(
    "make_record", [_freeze_proposal_record, _statistical_record, _time_of_day_record]
)
async def test_approval_refuses_a_numeric_rule_on_a_sensor_with_no_number(
    hass, make_record, state, attributes
) -> None:
    """The evaluators skip a state they cannot read as a number."""
    hass.states.async_set("sensor.crawlspace_temperature", state, attributes)

    response, registry, proposal_store = await _approve_numeric(hass, make_record())

    assert response["status"] == "unsupported"
    assert response["reason_code"] == "not_numeric_sensor"
    assert registry.added_rules == []
    stored = proposal_store.find_by_candidate_id("crawlspace_freeze_risk")
    assert stored is not None
    assert stored["normalization_reason"] == "not_numeric_sensor"
    assert stored["unresolved_entity_ids"] == ["sensor.crawlspace_temperature"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "attributes"),
    [
        ("unavailable", {"unit_of_measurement": "°C"}),
        ("unknown", {}),
        ("0", {}),
        ("-12.5", {"unit_of_measurement": "°C"}),
        # A real sensor reports this for a moment.
        ("nan", {"device_class": "temperature"}),
        # The evaluators read a number whatever the class says.
        ("3", {"device_class": "enum", "options": ["3", "4"]}),
        # Metadata an integration got wrong must not break approval.
        ("3", {"device_class": ["power"]}),
        ("unknown", {"device_class": ["power"]}),
    ],
)
async def test_approval_accepts_a_numeric_rule_on_an_offline_or_numeric_sensor(
    hass, state, attributes
) -> None:
    """A sensor that is only offline at approval is still a real target."""
    hass.states.async_set("sensor.crawlspace_temperature", state, attributes)

    response, registry, _ = await _approve_numeric(hass, _freeze_proposal_record())

    assert response["status"] == "ok"
    assert len(registry.added_rules) == 1


def _camera_proposal_record(camera_path: str) -> dict[str, Any]:
    candidate = {
        "candidate_id": "frontporch_camera_stranger_activity_home",
        "title": "Unknown person on front porch camera while home",
        "summary": "Front porch camera saw an unrecognized person while someone is home.",
        "pattern": "unknown person while home",
        "suggested_type": "security",
        "confidence_hint": 0.7,
        "evidence_paths": ["derived.anyone_home", camera_path],
    }
    return {
        "candidate_id": candidate["candidate_id"],
        "candidate": candidate,
        "notes": "",
        "status": "draft",
    }


async def _approve_camera(
    hass: Any, record: dict[str, Any]
) -> tuple[dict[str, Any], DummyRuleRegistry, ProposalStore]:
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(record)
    registry = DummyRuleRegistry()
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )
    response = await _hga_component._approve_rule_proposal(
        entry, hass=hass, candidate_id=record["candidate_id"]
    )
    return response, registry, proposal_store


@pytest.mark.asyncio
async def test_approval_refuses_a_camera_rule_on_a_camera_that_does_not_exist(
    hass,
) -> None:
    """A rule on a made-up camera never fires (#1220)."""
    record = _camera_proposal_record(
        "entities[entity_ids contains camera.frontporch].recognized_people"
    )
    response, registry, proposal_store = await _approve_camera(hass, record)

    assert response["status"] == "unsupported"
    assert response["reason_code"] == "entities_unresolved"
    assert response["details"] == {"unresolved_entity_ids": ["camera.frontporch"]}
    assert registry.added_rules == []
    stored = proposal_store.find_by_candidate_id(record["candidate_id"])
    assert stored is not None
    assert stored["status"] == "unsupported"
    assert stored["normalization_reason"] == "entities_unresolved"

    # The same proposal approves once the camera is there, even offline.
    hass.states.async_set("camera.frontporch", "unavailable")
    response, registry, _ = await _approve_camera(hass, record)
    assert response["status"] == "ok"
    assert [rule["params"] for rule in registry.added_rules] == [
        {"camera_entity_id": "camera.frontporch"}
    ]


@pytest.mark.asyncio
async def test_approval_of_an_any_camera_rule_checks_no_camera(hass) -> None:
    """A rule for any camera names none, so there is nothing to look up."""
    response, registry, _ = await _approve_camera(
        hass, _camera_proposal_record("derived.is_night")
    )

    assert response["status"] == "ok"
    assert [rule["params"] for rule in registry.added_rules] == [
        {"camera_selector": "any"}
    ]


@pytest.mark.asyncio
async def test_numeric_sensor_check_leaves_other_templates_alone(hass) -> None:
    """Only the three templates that read one number are checked."""
    normalized = SimpleNamespace(
        template_id="entity_staleness", params={"entity_id": "sensor.gone"}
    )
    assert (
        await _hga_component._validate_numeric_sensor_params(
            hass=hass,
            proposal_store=SimpleNamespace(async_update_status=AsyncMock()),
            candidate_id="c",
            notes="",
            normalized=normalized,
        )
        is None
    )


@pytest.mark.asyncio
async def test_a_refused_reapproval_keeps_the_approved_record(hass) -> None:
    """
    The old rule is still registered, so its record stays approved.

    A record turned "unsupported" is removed after 30 days, and with it the
    history of the rule it produced.
    """
    proposal_store = ProposalStore(hass)
    await proposal_store.async_append(_freeze_proposal_record())
    old_rule = {
        "rule_id": "crawlspace_freeze_risk",
        "template_id": "baseline_deviation",
        "params": {"entity_id": "sensor.crawlspace_temperature"},
    }
    registry = DummyRuleRegistry(rules=[old_rule])
    entry = _make_entry(
        proposal_store=proposal_store,
        rule_registry=registry,
        sentinel=SimpleNamespace(async_run_now=AsyncMock(return_value=True)),
    )

    response = await _hga_component._approve_rule_proposal(
        entry, hass=hass, candidate_id="crawlspace_freeze_risk"
    )

    assert response["status"] == "unsupported"
    assert response["reason_code"] == "entities_unresolved"
    assert registry.list_rules() == [old_rule]
    stored = proposal_store.find_by_candidate_id("crawlspace_freeze_risk")
    assert stored is not None
    assert stored["status"] == "approved"
    assert "normalization_reason" not in stored
