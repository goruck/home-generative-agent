# ruff: noqa: S101
"""Tests for per-rule entity exclusions and appliance threshold options (#462)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

import pytest

from custom_components.home_generative_agent.const import (
    CONF_SENTINEL_APPLIANCE_DURATION_MIN,
    CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W,
    CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS,
)
from custom_components.home_generative_agent.core.stop_latch import StopLatch
from custom_components.home_generative_agent.sentinel.engine import (
    SentinelEngine,
    _parse_rule_entity_exclusions,
)
from custom_components.home_generative_agent.sentinel.rules.appliance_power_duration import (
    AppliancePowerDurationRule,
)
from custom_components.home_generative_agent.sentinel.suppression import (
    SuppressionManager,
    SuppressionState,
)
from custom_components.home_generative_agent.snapshot.schema import (
    FullStateSnapshot,
    validate_snapshot,
)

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

    async def async_notify(self, finding, snapshot, explanation) -> None:  # type: ignore[no-untyped-def]
        self.calls.append({"finding": finding, "snapshot": snapshot})


class DummyAudit:
    """Audit store stub."""

    def close(self) -> None:
        """Refuse later sends or writes; nothing to refuse here."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def async_append_finding(  # type: ignore[no-untyped-def]
        self, snapshot, finding, explanation, **kwargs: Any
    ) -> None:
        self.calls.append({"finding": finding, "snapshot": snapshot})


def _open_door_snapshot() -> FullStateSnapshot:
    """Snapshot with an open front door while everyone is away."""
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


def _make_engine(options: dict[str, object]) -> SentinelEngine:
    return SentinelEngine(
        hass=cast("HomeAssistant", object()),
        options={
            "sentinel_cooldown_minutes": 0,
            "sentinel_entity_cooldown_minutes": 0,
            "sentinel_interval_seconds": 60,
            "explain_enabled": False,
            **options,
        },
        suppression=DummySuppression(),
        notifier=cast("SentinelNotifier", DummyNotifier()),
        audit_store=cast("AuditStore", DummyAudit()),
        explainer=None,
    )


def _patch_snapshot(
    monkeypatch: pytest.MonkeyPatch, snapshot: FullStateSnapshot
) -> None:
    async def _fake_build(_hass: HomeAssistant, **_kwargs: Any) -> FullStateSnapshot:
        return snapshot

    monkeypatch.setattr(
        "custom_components.home_generative_agent.sentinel.engine.async_build_full_state_snapshot",
        _fake_build,
    )


# --------------------------------------------------------------------------- #
# _parse_rule_entity_exclusions
# --------------------------------------------------------------------------- #


def test_parse_exclusions_normalizes_valid_map() -> None:
    """Valid map is normalized to compiled sets, whitespace stripped."""
    parsed = _parse_rule_entity_exclusions(
        {
            "appliance_power_duration": ["sensor.ac_power", " sensor.other "],
            "*": ["sensor.test_bench"],
        }
    )
    assert set(parsed) == {"appliance_power_duration", "*"}
    assert parsed["appliance_power_duration"].exact == frozenset(
        {"sensor.ac_power", "sensor.other"}
    )
    assert parsed["appliance_power_duration"].patterns == ()
    assert parsed["*"].exact == frozenset({"sensor.test_bench"})


@pytest.mark.parametrize(
    "value",
    [
        None,
        "not a dict",
        ["sensor.ac_power"],
        42,
    ],
)
def test_parse_exclusions_non_dict_returns_empty(value: object) -> None:
    """Non-dict option values yield no exclusions rather than raising."""
    assert _parse_rule_entity_exclusions(value) == {}


def test_parse_exclusions_drops_malformed_entries() -> None:
    """Malformed keys/values are dropped; valid entries survive."""
    parsed = _parse_rule_entity_exclusions(
        {
            "": ["sensor.ac_power"],  # empty rule type
            42: ["sensor.ac_power"],  # non-string rule type
            "rule_a": "sensor.not_a_list",  # non-list value
            "rule_b": [42, "", "  ", "sensor.kept"],  # mixed list
            "rule_c": ["", 1],  # nothing valid left
        }
    )
    assert set(parsed) == {"rule_b"}
    assert parsed["rule_b"].exact == frozenset({"sensor.kept"})


def test_parse_exclusions_compiles_glob_patterns() -> None:
    """Glob entries are compiled into patterns, exact IDs into the set."""
    parsed = _parse_rule_entity_exclusions(
        {"camera_entry_unsecured": ["camera.map_*", "camera.?_shot", "camera.fixed"]}
    )
    compiled = parsed["camera_entry_unsecured"]
    assert compiled.exact == frozenset({"camera.fixed"})
    assert len(compiled.patterns) == 2
    assert compiled.matches("camera.map_alice_google")
    assert compiled.matches("camera.a_shot")
    assert compiled.matches("camera.fixed")
    assert not compiled.matches("camera.driveway")


def test_parse_exclusions_drops_dotless_and_overlong_entries() -> None:
    """A bare "*" (or any dot-less/overlong entry) is rejected, not match-all."""
    parsed = _parse_rule_entity_exclusions(
        {
            "camera_entry_unsecured": ["*", "nodots", "x" * 300, "camera.kept"],
            "*": ["*"],  # would silently disable ALL monitoring if honored
        }
    )
    assert set(parsed) == {"camera_entry_unsecured"}
    compiled = parsed["camera_entry_unsecured"]
    assert compiled.exact == frozenset({"camera.kept"})
    assert compiled.patterns == ()


@pytest.mark.parametrize(
    "entry",
    [
        "*.*",
        "?*.*",
        "*.?*",
        "*..*",
        "[*].*",
        # Character-class syntax reads as "has literals" to naive checks but
        # can still match every entity ID — the whole [...] grammar is
        # rejected (PR #483 review, P1).
        "[!.]*.*",
        "[a-z]*.*",
        "camera.[abc]",
        # Uppercase never matches a real entity ID; reject instead of a
        # silent no-op.
        "camera.Map_*",
    ],
)
def test_parse_exclusions_drops_match_all_globs(entry: str) -> None:
    """Match-all spellings, character classes, and bad charsets are rejected."""
    parsed = _parse_rule_entity_exclusions({"*": [entry]})
    assert parsed == {}


# --------------------------------------------------------------------------- #
# _ExclusionSet matching
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("entry", "entity_id", "expected"),
    [
        ("camera.map_home", "camera.map_home", True),
        ("camera.map_*", "camera.map_home", True),
        ("camera.map_*", "camera.map_alice_google", True),
        ("camera.map_*", "camera.driveway", False),
        # "*" in a pattern matches across dots — whole-domain exclusion works.
        ("person.*", "person.alice", True),
        # Matching is case-sensitive like entity IDs themselves.
        ("camera.map_*", "camera.Map_home", False),
    ],
)
def test_exclusion_entry_matching(
    entry: str,
    entity_id: str,
    expected: bool,  # noqa: FBT001
) -> None:
    """Exact IDs and fnmatch-style globs both match; others do not."""
    parsed = _parse_rule_entity_exclusions({"some_type": [entry]})
    assert parsed["some_type"].matches(entity_id) is expected


# --------------------------------------------------------------------------- #
# Engine exclusion filtering
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_engine_drops_finding_for_excluded_entity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finding whose triggering entity is excluded for its type is dropped."""
    _patch_snapshot(monkeypatch, _open_door_snapshot())
    engine = _make_engine(
        {
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {
                "open_entry_while_away": ["binary_sensor.front_door"]
            }
        }
    )

    await engine._run_once()

    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    audit_store = cast("DummyAudit", cast("Any", engine)._audit_store)
    assert notifier.calls == []
    assert audit_store.calls == []


@pytest.mark.asyncio
async def test_engine_wildcard_exclusion_applies_to_all_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The "*" key excludes the entity from every rule."""
    _patch_snapshot(monkeypatch, _open_door_snapshot())
    engine = _make_engine(
        {CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {"*": ["binary_sensor.front_door"]}}
    )

    await engine._run_once()

    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    assert notifier.calls == []


def _camera_entry_snapshot() -> FullStateSnapshot:
    """Camera with recent activity beside an unlocked lock in the same area."""
    return validate_snapshot(
        {
            "schema_version": 1,
            "generated_at": "2025-01-01T00:05:00+00:00",
            "entities": [
                {
                    "entity_id": "lock.panel_phantom",
                    "domain": "lock",
                    "state": "unlocked",
                    "friendly_name": "Panel Phantom",
                    "area": "Front",
                    "attributes": {},
                    "last_changed": "2025-01-01T00:00:00+00:00",
                    "last_updated": "2025-01-01T00:00:00+00:00",
                }
            ],
            "camera_activity": [
                {
                    "camera_entity_id": "camera.front",
                    "area": "Front",
                    "last_activity": "2025-01-01T00:04:00+00:00",
                    "motion_entities": [],
                    "vmd_entities": [],
                    "snapshot_summary": None,
                    "recognized_people": [],
                    "latest_path": None,
                }
            ],
            "derived": {
                "now": "2025-01-01T00:05:00+00:00",
                "timezone": "UTC",
                "is_night": False,
                "anyone_home": False,
                "people_home": [],
                "people_away": [],
                "last_motion_by_area": {},
            },
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("type_key", ["*", "camera_entry_unsecured"])
async def test_engine_wires_exclusions_into_camera_entry_rule(
    monkeypatch: pytest.MonkeyPatch, type_key: str
) -> None:
    """
    The engine passes its exclusion predicate into CameraEntryUnsecuredRule.

    ``camera_entry_unsecured`` names only the camera in
    ``triggering_entities`` and carries the unsecured lock/door in
    ``evidence``, so ``_filter_excluded_findings`` cannot suppress it and the
    rule has to check exclusions itself.  That only works if the engine
    actually injects ``is_entity_excluded``; without this test, dropping that
    one keyword argument leaves the whole suite green.  Parametrized over
    both key spellings so the rule_id the rule passes is pinned too.
    """
    _patch_snapshot(monkeypatch, _camera_entry_snapshot())
    engine = _make_engine({})
    await engine._run_once()
    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    assert notifier.calls, "positive control: the finding must fire unexcluded"

    _patch_snapshot(monkeypatch, _camera_entry_snapshot())
    engine = _make_engine(
        {CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {type_key: ["lock.panel_phantom"]}}
    )
    await engine._run_once()
    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    assert notifier.calls == []


@pytest.mark.asyncio
async def test_engine_drops_finding_for_glob_excluded_entity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A glob exclusion entry drops findings for every matching entity."""
    _patch_snapshot(monkeypatch, _open_door_snapshot())
    engine = _make_engine(
        {
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {
                "open_entry_while_away": ["binary_sensor.front_*"]
            }
        }
    )

    await engine._run_once()

    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    assert notifier.calls == []


@pytest.mark.asyncio
async def test_engine_keeps_findings_for_other_entities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exclusions for unrelated entities or types leave findings untouched."""
    _patch_snapshot(monkeypatch, _open_door_snapshot())
    engine = _make_engine(
        {
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {
                "open_entry_while_away": ["binary_sensor.back_door"],
                "appliance_power_duration": ["binary_sensor.front_door"],
            }
        }
    )

    await engine._run_once()

    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    assert notifier.calls


@pytest.mark.asyncio
async def test_engine_no_exclusions_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no exclusion option at all, behavior is unchanged."""
    _patch_snapshot(monkeypatch, _open_door_snapshot())
    engine = _make_engine({})

    await engine._run_once()

    notifier = cast("DummyNotifier", cast("Any", engine)._notifier)
    assert notifier.calls


# --------------------------------------------------------------------------- #
# Appliance threshold wiring
# --------------------------------------------------------------------------- #


def test_engine_wires_appliance_thresholds_from_options() -> None:
    """Configured thresholds reach the AppliancePowerDurationRule instance."""
    engine = _make_engine(
        {
            CONF_SENTINEL_APPLIANCE_POWER_THRESHOLD_W: 500,
            CONF_SENTINEL_APPLIANCE_DURATION_MIN: 180,
        }
    )
    rule = next(
        r
        for r in cast("Any", engine)._rules
        if isinstance(r, AppliancePowerDurationRule)
    )
    assert rule._power_threshold_w == 500.0
    assert rule._duration_min == 180


def test_engine_appliance_thresholds_default_when_unset() -> None:
    """Without options the rule keeps its recommended defaults."""
    engine = _make_engine({})
    rule = next(
        r
        for r in cast("Any", engine)._rules
        if isinstance(r, AppliancePowerDurationRule)
    )
    assert rule._power_threshold_w == 100.0
    assert rule._duration_min == 60


# --------------------------------------------------------------------------- #
# Event-driven trigger exclusions (#481)
# --------------------------------------------------------------------------- #


def _state_change_event(entity_id: str, device_class: str | None = None) -> Any:
    """Build a minimal state-change event for _on_state_changed."""
    state = MagicMock()
    state.entity_id = entity_id
    state.attributes = (
        {"device_class": device_class} if device_class is not None else {}
    )
    event = MagicMock()
    event.data = {"entity_id": entity_id, "new_state": state}
    return event


def test_trigger_excluded_entity_not_enqueued() -> None:
    """An entity excluded for its mapped anomaly type never enqueues."""
    engine = _make_engine(
        {
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {
                "camera_entry_unsecured": ["camera.map_home"]
            }
        }
    )

    engine._on_state_changed(_state_change_event("camera.map_home"))
    assert engine._trigger_scheduler.queue_depth == 0
    assert engine._excluded_trigger_count == 1

    engine._on_state_changed(_state_change_event("camera.driveway"))
    assert engine._trigger_scheduler.queue_depth == 1
    assert engine._excluded_trigger_count == 1


@pytest.mark.parametrize(
    ("device_class", "anomaly_type"),
    [
        ("door", "open_entry_while_away"),
        ("occupancy", "unknown_person_camera_no_home"),
    ],
)
def test_trigger_device_class_excluded_entity_not_enqueued(
    device_class: str, anomaly_type: str
) -> None:
    """Exclusions also suppress binary_sensor device-class mapped triggers."""
    engine = _make_engine(
        {CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {anomaly_type: ["binary_sensor.a"]}}
    )

    engine._on_state_changed(_state_change_event("binary_sensor.a", device_class))
    assert engine._trigger_scheduler.queue_depth == 0

    engine._on_state_changed(_state_change_event("binary_sensor.b", device_class))
    assert engine._trigger_scheduler.queue_depth == 1


def test_trigger_glob_excluded_entity_not_enqueued() -> None:
    """Glob exclusion entries suppress triggers for all matching entities."""
    engine = _make_engine(
        {
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {
                "camera_entry_unsecured": ["camera.map_*"]
            }
        }
    )

    engine._on_state_changed(_state_change_event("camera.map_alice_google"))
    engine._on_state_changed(_state_change_event("camera.map_bob_mapbox"))
    assert engine._trigger_scheduler.queue_depth == 0

    engine._on_state_changed(_state_change_event("camera.driveway"))
    assert engine._trigger_scheduler.queue_depth == 1


def test_trigger_wildcard_exclusion_suppresses_all_types() -> None:
    """The "*" type key suppresses event triggers for the listed entities."""
    engine = _make_engine({CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {"*": ["person.bob"]}})

    engine._on_state_changed(_state_change_event("person.bob"))
    assert engine._trigger_scheduler.queue_depth == 0

    engine._on_state_changed(_state_change_event("person.alice"))
    assert engine._trigger_scheduler.queue_depth == 1


def test_trigger_exclusion_for_other_type_still_enqueues() -> None:
    """An exclusion for an unrelated anomaly type does not suppress triggers."""
    engine = _make_engine(
        {
            CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {
                "appliance_power_duration": ["camera.map_home"]
            }
        }
    )

    engine._on_state_changed(_state_change_event("camera.map_home"))
    assert engine._trigger_scheduler.queue_depth == 1


@pytest.mark.asyncio
async def test_timed_run_exposes_triggers_excluded_stat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed run publishes the suppression counter in run_stats."""
    _patch_snapshot(monkeypatch, _open_door_snapshot())
    monkeypatch.setattr(
        "custom_components.home_generative_agent.sentinel.engine.async_dispatcher_send",
        lambda *_args, **_kwargs: None,
    )
    engine = _make_engine(
        {CONF_SENTINEL_RULE_ENTITY_EXCLUSIONS: {"*": ["camera.map_*"]}}
    )

    engine._on_state_changed(_state_change_event("camera.map_home"))
    await engine._timed_run()

    assert engine.run_stats["triggers_excluded"] == 1


# --------------------------------------------------------------------------- #
# Dead dynamic rules are reported by the engine (#960)
# --------------------------------------------------------------------------- #


class _ListRegistry:
    """A rule registry that serves whatever the test puts in ``rules``."""

    def __init__(self) -> None:
        self.rules: list[dict[str, Any]] = []

    def list_rules(self, *, include_disabled: bool = False) -> list[dict[str, Any]]:
        return list(self.rules)


@pytest.mark.asyncio
async def test_engine_reports_a_dead_dynamic_rule_once_and_forgets_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    The engine owns the record of dead rules it has logged (#960).

    A rule listing a sensor with no state is logged once across runs. When no
    rule is left the record is dropped, so the rule is logged again if it
    comes back still broken.
    """
    _patch_snapshot(monkeypatch, _open_door_snapshot())
    engine = _make_engine({})
    registry = _ListRegistry()
    engine._rule_registry = cast("Any", registry)
    dead_rule = {
        "rule_id": "dead_rule_engine",
        "template_id": "unavailable_sensors",
        "params": {"sensor_entity_ids": ["sensor.gone_after_repair"]},
        "severity": "low",
        "confidence": 0.8,
        "is_sensitive": False,
        "suggested_actions": ["check_sensor"],
    }

    def warnings() -> int:
        return sum(
            "dead_rule_engine" in record.getMessage()
            and "cannot fire" in record.getMessage()
            for record in caplog.records
        )

    with caplog.at_level("WARNING"):
        registry.rules = [dead_rule]
        await engine._run_once()
        await engine._run_once()
        assert warnings() == 1

        registry.rules = []
        await engine._run_once()
        assert engine._rule_sensor_logs.unresolved == {}

        registry.rules = [dead_rule]
        await engine._run_once()
        assert warnings() == 2


@pytest.mark.asyncio
async def test_engine_hands_each_run_s_dead_rules_to_the_repairs_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every run reports its dead rules, and an empty result when none is left."""
    _patch_snapshot(monkeypatch, _open_door_snapshot())
    seen: list[tuple[str, dict[str, tuple[str, ...]]]] = []
    monkeypatch.setattr(
        "custom_components.home_generative_agent.sentinel.engine."
        "async_sync_rule_cannot_fire_issue",
        lambda _hass, entry_id, unresolved: seen.append((entry_id, dict(unresolved))),
    )
    engine = _make_engine({})
    engine._entry_id = "entry1"
    registry = _ListRegistry()
    engine._rule_registry = cast("Any", registry)
    registry.rules = [
        {
            "rule_id": "dead_rule_engine",
            "template_id": "unavailable_sensors",
            "params": {"sensor_entity_ids": ["sensor.gone_after_repair"]},
            "severity": "low",
            "confidence": 0.8,
            "is_sensitive": False,
            "suggested_actions": ["check_sensor"],
        }
    ]

    await engine._run_once()
    registry.rules = []
    await engine._run_once()

    assert seen == [
        ("entry1", {"dead_rule_engine": ("sensor.gone_after_repair",)}),
        ("entry1", {}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry_id", "options"),
    [(None, {}), ("entry1", {"sentinel_enabled": False})],
)
async def test_engine_without_an_entry_or_switched_off_raises_no_repairs_issue(
    monkeypatch: pytest.MonkeyPatch, entry_id: str | None, options: dict[str, object]
) -> None:
    """Approving a proposal runs once with Sentinel off; no run would clear it."""
    _patch_snapshot(monkeypatch, _open_door_snapshot())
    seen: list[Any] = []
    monkeypatch.setattr(
        "custom_components.home_generative_agent.sentinel.engine."
        "async_sync_rule_cannot_fire_issue",
        lambda *args: seen.append(args),
    )
    engine = _make_engine(options)
    engine._entry_id = entry_id
    await engine._run_once()
    assert seen == []


@pytest.mark.asyncio
async def test_engine_reports_an_unreadable_battery_sensor_once_and_forgets_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    The engine owns the record of unreadable battery sensors it logged (#1082).

    A low-battery rule listing an entity whose state is not a level ("on") is
    logged once across runs, and again after the rule leaves and comes back.
    """
    _patch_snapshot(monkeypatch, _open_door_snapshot())
    engine = _make_engine({})
    registry = _ListRegistry()
    engine._rule_registry = cast("Any", registry)
    rule = {
        "rule_id": "battery_rule_engine",
        "template_id": "low_battery_sensors",
        "params": {"sensor_entity_ids": ["binary_sensor.front_door"]},
        "severity": "low",
        "confidence": 0.8,
        "is_sensitive": False,
        "suggested_actions": ["check_sensor"],
    }

    def warnings() -> int:
        return sum(
            "battery_rule_engine" in record.getMessage()
            and "#1082" in record.getMessage()
            for record in caplog.records
        )

    with caplog.at_level("WARNING"):
        registry.rules = [rule]
        await engine._run_once()
        await engine._run_once()
        assert warnings() == 1

        registry.rules = []
        await engine._run_once()
        assert engine._rule_sensor_logs.unreadable == {}

        registry.rules = [rule]
        await engine._run_once()
        assert warnings() == 2
