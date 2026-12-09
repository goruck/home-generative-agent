# ruff: noqa: S101
"""Tests for sentinel_set_autonomy_level service and engine autonomy-level logic."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock, patch

import pytest
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.const import (
    CONF_SENTINEL_AUTONOMY_LEVEL,
    CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH,
    CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT,
    CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE,
    CONF_SENTINEL_RUNTIME_OVERRIDE_TTL_MINUTES,
    RECOMMENDED_SENTINEL_AUTONOMY_LEVEL,
)
from custom_components.home_generative_agent.core.stop_latch import StopLatch
from custom_components.home_generative_agent.core.utils import hash_pin
from custom_components.home_generative_agent.sentinel import engine as engine_module
from custom_components.home_generative_agent.sentinel.engine import (
    _AUTONOMY_OVERRIDES,
    SentinelEngine,
)
from custom_components.home_generative_agent.sentinel.suppression import (
    SuppressionManager,
    SuppressionState,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    from homeassistant.core import HomeAssistant

    from custom_components.home_generative_agent.audit.store import AuditStore
    from custom_components.home_generative_agent.sentinel.notifier import (
        SentinelNotifier,
    )

# Saves nothing: a stop of automatic actions is saved through a task (#789).
_HASS = SimpleNamespace(async_create_task=lambda coro: coro.close())


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class DummySuppression(SuppressionManager):
    """Minimal suppression manager stub."""

    def __init__(self) -> None:  # type: ignore[override]
        self._latch = StopLatch("Sentinel")
        self._state = SuppressionState()
        self._read_only = False

    @property
    def state(self) -> SuppressionState:  # type: ignore[override]
        return self._state

    async def async_save(self) -> None:  # type: ignore[override]
        return None


class DummyNotifier:
    """Minimal notification dispatcher stub."""

    def stop(self) -> None:
        """Unsubscribe; nothing to unsubscribe here."""

    def set_silence_check(self, check: object) -> None:
        """Accept the engine's level-0 check; unused by this stub."""
        del check

    async def async_notify(self, finding: Any, snapshot: Any, explanation: Any) -> None:
        pass


class DummyAudit:
    """Minimal audit store stub."""

    def close(self) -> None:
        """Refuse later sends or writes; nothing to refuse here."""

    async def async_append_finding(
        self, snapshot: Any, finding: Any, explanation: Any, **kwargs: Any
    ) -> None:
        pass


def _make_engine(options: dict[str, object] | None = None) -> SentinelEngine:
    """Construct a SentinelEngine with optional options and stub dependencies."""
    return SentinelEngine(
        hass=cast("HomeAssistant", _HASS),
        options=options or {},
        suppression=DummySuppression(),
        notifier=cast("SentinelNotifier", DummyNotifier()),
        audit_store=cast("AuditStore", DummyAudit()),
        explainer=None,
        entry_id="test-entry-1",
    )


# ---------------------------------------------------------------------------
# Helper: clear the module-level overrides dict between tests
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_overrides() -> Generator[None]:
    """Ensure _AUTONOMY_OVERRIDES is clean before every test."""
    _AUTONOMY_OVERRIDES.clear()
    engine_module._OVERRIDE_BASES.clear()
    yield
    _AUTONOMY_OVERRIDES.clear()
    engine_module._OVERRIDE_BASES.clear()


# ---------------------------------------------------------------------------
# Tests: get_autonomy_level falls back to config default
# ---------------------------------------------------------------------------


def test_get_autonomy_level_returns_config_default_when_no_override() -> None:
    """get_autonomy_level returns the config-supplied value when no override exists."""
    engine = _make_engine(options={CONF_SENTINEL_AUTONOMY_LEVEL: 2})
    assert engine.get_autonomy_level("test-entry-1") == 2


def test_get_autonomy_level_returns_recommended_default_when_no_config() -> None:
    """get_autonomy_level returns the recommended default when options is empty."""
    engine = _make_engine(options={})
    assert (
        engine.get_autonomy_level("test-entry-1") == RECOMMENDED_SENTINEL_AUTONOMY_LEVEL
    )


# ---------------------------------------------------------------------------
# Tests: set_autonomy_level persists the override
# ---------------------------------------------------------------------------


def test_set_autonomy_level_stores_override() -> None:
    """set_autonomy_level sets the in-memory override for the given entry."""
    engine = _make_engine()
    engine.set_autonomy_level("test-entry-1", 3)
    assert engine.get_autonomy_level("test-entry-1") == 3


def test_set_autonomy_level_level_decrease_never_requires_pin() -> None:
    """A level decrease must succeed even when require_pin is True."""
    engine = _make_engine(
        options={
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: True,
            CONF_SENTINEL_AUTONOMY_LEVEL: 3,
        }
    )
    # Pre-set the override to level 3 so current level is 3.
    engine.set_autonomy_level("test-entry-1", 3)
    # Decrease to 1 - should NOT raise.
    engine.set_autonomy_level("test-entry-1", 1)
    assert engine.get_autonomy_level("test-entry-1") == 1


def test_set_autonomy_level_increase_blocked_without_pin() -> None:
    """Level increase is blocked when require_pin is True and no PIN is provided."""
    pin_hash, pin_salt = hash_pin("1234")
    engine = _make_engine(
        options={
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: True,
            CONF_SENTINEL_AUTONOMY_LEVEL: 0,
            CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH: pin_hash,
            CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT: pin_salt,
        }
    )
    with pytest.raises(HomeAssistantError, match="PIN is required"):
        engine.set_autonomy_level("test-entry-1", 2)


def test_set_autonomy_level_increase_allowed_with_pin() -> None:
    """Level increase is allowed when require_pin is True and a PIN is provided."""
    pin_hash, pin_salt = hash_pin("1234")
    engine = _make_engine(
        options={
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: True,
            CONF_SENTINEL_AUTONOMY_LEVEL: 0,
            CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH: pin_hash,
            CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT: pin_salt,
        }
    )
    engine.set_autonomy_level("test-entry-1", 2, pin="1234")
    assert engine.get_autonomy_level("test-entry-1") == 2


def test_set_autonomy_level_increase_rejects_wrong_pin() -> None:
    """Wrong PIN blocks the autonomy level increase."""
    pin_hash, pin_salt = hash_pin("1234")
    engine = _make_engine(
        options={
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: True,
            CONF_SENTINEL_AUTONOMY_LEVEL: 0,
            CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH: pin_hash,
            CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT: pin_salt,
        }
    )
    with pytest.raises(HomeAssistantError, match="Invalid PIN"):
        engine.set_autonomy_level("test-entry-1", 2, pin="9999")


def test_set_autonomy_level_increase_allowed_when_pin_not_required() -> None:
    """Level increase is allowed without a PIN when require_pin is False."""
    engine = _make_engine(
        options={
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: False,
            CONF_SENTINEL_AUTONOMY_LEVEL: 0,
        }
    )
    engine.set_autonomy_level("test-entry-1", 3)
    assert engine.get_autonomy_level("test-entry-1") == 3


# ---------------------------------------------------------------------------
# Tests: TTL expiry reverts to config default
# ---------------------------------------------------------------------------


def test_ttl_expiry_reverts_to_config_default() -> None:
    """When the TTL has expired the override is discarded and the config default is used."""
    engine = _make_engine(
        options={
            CONF_SENTINEL_RUNTIME_OVERRIDE_TTL_MINUTES: 30,
            CONF_SENTINEL_AUTONOMY_LEVEL: 1,
        }
    )
    engine.set_autonomy_level("test-entry-1", 3)
    assert engine.get_autonomy_level("test-entry-1") == 3

    # Simulate the clock advancing beyond the TTL.
    future = dt_util.utcnow() + timedelta(minutes=31)
    with patch.object(engine_module.dt_util, "utcnow", return_value=future):
        level = engine.get_autonomy_level("test-entry-1")

    assert level == 1  # config default
    # Override entry should have been cleaned up.
    assert "test-entry-1" not in _AUTONOMY_OVERRIDES


def test_override_within_ttl_is_not_discarded() -> None:
    """Within the TTL window the override is still returned."""
    engine = _make_engine(
        options={
            CONF_SENTINEL_RUNTIME_OVERRIDE_TTL_MINUTES: 60,
            CONF_SENTINEL_AUTONOMY_LEVEL: 1,
        }
    )
    engine.set_autonomy_level("test-entry-1", 2)

    near_expiry = dt_util.utcnow() + timedelta(minutes=59)
    with patch.object(engine_module.dt_util, "utcnow", return_value=near_expiry):
        level = engine.get_autonomy_level("test-entry-1")

    assert level == 2  # override still active


# ---------------------------------------------------------------------------
# Tests: multiple entry_ids are isolated
# ---------------------------------------------------------------------------


def test_override_is_scoped_to_entry_id() -> None:
    """Overrides for different entry_ids do not interfere with each other."""
    engine_a = _make_engine(options={CONF_SENTINEL_AUTONOMY_LEVEL: 1})
    engine_b = _make_engine(options={CONF_SENTINEL_AUTONOMY_LEVEL: 0})

    engine_a.set_autonomy_level("entry-a", 3)
    # entry-b should still report the config default (0).
    assert engine_b.get_autonomy_level("entry-b") == 0
    assert engine_a.get_autonomy_level("entry-a") == 3


def test_an_override_ends_when_the_configured_level_changes() -> None:
    """An override is relative to the level it was set over (#783)."""
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3})
    engine_module._AUTONOMY_OVERRIDES["test-entry-1"] = (
        3,
        dt_util.utcnow() + timedelta(days=30),
    )
    engine_module._OVERRIDE_BASES["test-entry-1"] = 3
    assert engine.get_autonomy_level("test-entry-1") == 3
    lowered = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1})
    assert lowered.get_autonomy_level("test-entry-1") == 1
    assert "test-entry-1" not in _AUTONOMY_OVERRIDES


# ---------------------------------------------------------------------------
# Override bookkeeping through the real paths (#783 review)
# ---------------------------------------------------------------------------


def test_an_override_from_the_service_ends_when_the_setting_is_lowered() -> None:
    """The level an override was set over is recorded by the service path."""
    _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3}).set_autonomy_level(
        "test-entry-1", 3
    )
    lowered = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1})
    assert lowered.get_autonomy_level("test-entry-1") == 1
    assert "test-entry-1" not in _AUTONOMY_OVERRIDES


def test_a_mute_from_the_service_ends_when_the_setting_is_raised() -> None:
    _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1}).set_autonomy_level(
        "test-entry-1", 0
    )
    raised = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2})
    assert raised.get_autonomy_level("test-entry-1") == 2


def test_the_status_shows_an_override_and_when_it_ends() -> None:
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1})
    engine.set_autonomy_level("test-entry-1", 0)
    expires = _AUTONOMY_OVERRIDES["test-entry-1"][1]
    assert engine.autonomy_status() == {
        "autonomy_level": 0,
        "autonomy_override_expires": expires.isoformat(),
        "automatic_actions_stopped": False,
        "automatic_actions_allowed": False,
    }


def test_actions_are_not_allowed_at_level_zero_over_a_raised_level() -> None:
    """A level 2 set by service then lowered stops actions with no saved stop."""
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1})
    engine.set_autonomy_level("test-entry-1", 2)
    assert engine.autonomy_status()["automatic_actions_allowed"] is True
    engine.set_autonomy_level("test-entry-1", 0)
    status = engine.autonomy_status()
    # No saved stop: the configured level 1 cannot act once the override ends.
    assert status["automatic_actions_stopped"] is False
    assert status["automatic_actions_allowed"] is False


def test_actions_are_not_allowed_while_stopped_at_the_configured_level() -> None:
    """A saved stop keeps actions off after the lowered level ends."""
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2})
    assert engine.autonomy_status()["automatic_actions_allowed"] is True
    engine.set_autonomy_level("test-entry-1", 0)
    _AUTONOMY_OVERRIDES.pop("test-entry-1")
    status = engine.autonomy_status()
    assert status["autonomy_level"] == 2
    assert status["automatic_actions_stopped"] is True
    assert status["automatic_actions_allowed"] is False


def test_actions_are_not_allowed_while_the_saved_state_is_read_only() -> None:
    """Sentinel runs as level 0 then, whatever the level says."""
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2})
    cast("Any", engine._suppression)._read_only = True

    assert engine.autonomy_status()["automatic_actions_allowed"] is False


def test_an_engine_without_an_entry_has_no_status() -> None:
    engine = SentinelEngine(
        hass=cast("HomeAssistant", _HASS),
        options={},
        suppression=DummySuppression(),
        notifier=cast("SentinelNotifier", DummyNotifier()),
        audit_store=cast("AuditStore", DummyAudit()),
        explainer=None,
    )
    assert engine.autonomy_status() == {
        "autonomy_level": None,
        "autonomy_override_expires": None,
        "automatic_actions_stopped": False,
        "automatic_actions_allowed": False,
    }


@pytest.mark.asyncio
async def test_a_reload_clears_the_record_of_a_raised_override() -> None:
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1})
    engine.set_autonomy_level("test-entry-1", 3)
    await engine.stop()
    assert "test-entry-1" not in _AUTONOMY_OVERRIDES
    assert "test-entry-1" not in engine_module._OVERRIDE_BASES


def test_setting_level_zero_is_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1})
    with caplog.at_level("INFO"):
        engine.set_autonomy_level("test-entry-1", 0)
    assert [r.levelname for r in caplog.records if "level set to 0" in r.message] == [
        "WARNING"
    ]


@pytest.mark.parametrize(
    ("stored", "minutes"),
    [(0, 60), (-5, 60), ("5", 5), (5.0, 5), (99_999_999_999, 43200), ("x", 60)],
)
def test_the_engine_bounds_the_override_duration(stored: object, minutes: int) -> None:
    """The engine reads the duration as the form does (1 minute to 30 days)."""
    engine = _make_engine(
        {
            CONF_SENTINEL_AUTONOMY_LEVEL: 1,
            CONF_SENTINEL_RUNTIME_OVERRIDE_TTL_MINUTES: stored,
        }
    )
    before = dt_util.utcnow()
    engine.set_autonomy_level("test-entry-1", 0)
    expires = _AUTONOMY_OVERRIDES["test-entry-1"][1]
    assert abs((expires - before) - timedelta(minutes=minutes)) < timedelta(seconds=5)


@pytest.mark.parametrize(("stored", "level"), [(0.0, 0), ("2", 2), (2.5, 1), (7, 1)])
def test_the_engine_reads_a_legacy_level_as_the_form_does(
    stored: object, level: int
) -> None:
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: stored})
    assert engine.get_autonomy_level("test-entry-1") == level


def test_a_stopped_engine_leaves_the_new_engines_override_alone() -> None:
    """During a reload the old engine must not drop the new one's override."""
    old = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1})
    old._stopped = True
    new = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2})
    new.set_autonomy_level("test-entry-1", 0)
    assert old.get_autonomy_level("test-entry-1") == 1
    assert "test-entry-1" in _AUTONOMY_OVERRIDES
    assert new.get_autonomy_level("test-entry-1") == 0


def test_a_level_zero_kept_through_a_reload_is_logged_at_start(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A service-set 0 survives a reload; the new engine says so (#783)."""
    _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1}).set_autonomy_level(
        "test-entry-1", 0
    )
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1})
    cast("Any", engine)._hass = MagicMock()
    with caplog.at_level("WARNING"):
        engine.start()
    assert any("level 0" in r.getMessage() for r in caplog.records)


def test_no_start_warning_above_level_zero(caplog: pytest.LogCaptureFixture) -> None:
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1})
    cast("Any", engine)._hass = MagicMock()
    with caplog.at_level("WARNING"):
        engine.start()
    assert not [r for r in caplog.records if "level 0" in r.getMessage()]


def test_the_status_shows_no_expiry_for_an_override_that_no_longer_applies() -> None:
    """A stopped engine keeps a stale override; its expiry is not shown."""
    _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2}).set_autonomy_level(
        "test-entry-1", 0
    )
    old = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1})
    old._stopped = True
    assert old.autonomy_status() == {
        "autonomy_level": 1,
        "autonomy_override_expires": None,
        "automatic_actions_stopped": False,
        "automatic_actions_allowed": False,
    }


def test_the_real_notifier_is_told_when_sentinel_is_silent() -> None:
    """The engine wires its level-0 check into the notifier it is given."""
    from custom_components.home_generative_agent.sentinel.notifier import (  # noqa: PLC0415
        SentinelNotifier as RealNotifier,
    )

    notifier = RealNotifier(
        hass=cast("HomeAssistant", MagicMock()),
        options={},
        suppression=cast("Any", MagicMock()),
        action_handler=cast("Any", MagicMock()),
    )
    SentinelEngine(
        hass=cast("HomeAssistant", _HASS),
        options={CONF_SENTINEL_AUTONOMY_LEVEL: 0},
        suppression=DummySuppression(),
        notifier=notifier,
        audit_store=cast("AuditStore", DummyAudit()),
        explainer=None,
        entry_id="test-entry-1",
    )
    assert cast("Any", notifier)._silenced() is True


async def test_a_lowered_level_stops_the_actions_still_to_run() -> None:
    """The level is read again before each call, not once per finding (#789)."""
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2})
    cast("Any", engine)._suppression._read_only = False
    assert cast("Any", engine)._action_refused("auto-execute action") is False
    engine.set_autonomy_level("test-entry-1", 1)
    assert cast("Any", engine)._action_refused("auto-execute action") is True
    # A lowered level is not a stop: the run goes on and the finding is sent.
    assert cast("Any", engine)._stopping("auto-execute action") is False


async def test_state_that_cannot_be_saved_stops_the_actions_still_to_run() -> None:
    """Read-only suppression state runs Sentinel as at level 0."""
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2})
    cast("Any", engine)._suppression._read_only = True
    assert cast("Any", engine)._action_refused("auto-execute action") is True


# ---------------------------------------------------------------------------
# The stop of automatic actions outlives the lowered level (#789)
# ---------------------------------------------------------------------------


def _stopped(engine: SentinelEngine) -> bool:
    return engine.autonomy_status()["automatic_actions_stopped"]


def test_lowering_the_level_stops_actions_past_the_overrides_duration() -> None:
    """Alerts come back when the lowered level ends; actions do not."""
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3})
    engine.set_autonomy_level("test-entry-1", 0)
    assert _stopped(engine)

    future = dt_util.utcnow() + timedelta(days=2)
    with patch.object(engine_module.dt_util, "utcnow", return_value=future):
        assert engine.get_autonomy_level("test-entry-1") == 3
        assert _stopped(engine)
        assert cast("Any", engine)._execution_service.is_stopped()


def test_the_stop_is_saved_and_holds_for_the_next_engine() -> None:
    """A restart builds a new engine on the saved state."""
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2})
    engine.set_autonomy_level("test-entry-1", 1)
    saved = cast("Any", engine)._suppression.state.as_dict()
    _AUTONOMY_OVERRIDES.clear()
    engine_module._OVERRIDE_BASES.clear()

    restarted = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2})
    cast("Any", restarted)._suppression._state = SuppressionState.from_dict(saved)

    assert restarted.get_autonomy_level("test-entry-1") == 2
    assert _stopped(restarted)


def test_setting_a_level_that_acts_resumes_actions() -> None:
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3})
    engine.set_autonomy_level("test-entry-1", 0)
    engine.set_autonomy_level("test-entry-1", 1)
    assert _stopped(engine)

    engine.set_autonomy_level("test-entry-1", 2)

    assert not _stopped(engine)
    assert cast("Any", engine)._suppression.state.actions_stopped == {}


def test_a_lowered_level_under_a_setting_that_never_acts_stops_nothing() -> None:
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 1})
    engine.set_autonomy_level("test-entry-1", 0)
    assert not _stopped(engine)


def test_the_stop_ends_when_the_configured_level_changes() -> None:
    """Setting the level in the options says what Sentinel may do."""
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3})
    engine.set_autonomy_level("test-entry-1", 0)
    saved = cast("Any", engine)._suppression.state

    reloaded = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2})
    cast("Any", reloaded)._suppression._state = saved
    assert not _stopped(reloaded)

    same = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3})
    cast("Any", same)._suppression._state = saved
    assert _stopped(same)


def test_resuming_actions_needs_the_pin_when_increases_do() -> None:
    """The level in force is the configured one by then; the stop still holds."""
    pin_hash, pin_salt = hash_pin("1234")
    engine = _make_engine(
        {
            CONF_SENTINEL_REQUIRE_PIN_FOR_LEVEL_INCREASE: True,
            CONF_SENTINEL_AUTONOMY_LEVEL: 3,
            CONF_SENTINEL_LEVEL_INCREASE_PIN_HASH: pin_hash,
            CONF_SENTINEL_LEVEL_INCREASE_PIN_SALT: pin_salt,
        }
    )
    engine.set_autonomy_level("test-entry-1", 0)

    with pytest.raises(HomeAssistantError, match="PIN is required"):
        engine.set_autonomy_level("test-entry-1", 3)
    assert _stopped(engine)

    engine.set_autonomy_level("test-entry-1", 3, pin="1234")
    assert not _stopped(engine)


def test_stopping_actions_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2})
    engine.set_autonomy_level("test-entry-1", 1)
    assert "automatic actions stopped" in caplog.text


def _with_state(engine: SentinelEngine, state: SuppressionState) -> SentinelEngine:
    cast("Any", engine)._suppression._state = state
    return engine


def test_a_record_from_another_configured_level_does_not_block_a_new_stop() -> None:
    """Review of #789 step 5: the new stop was dropped, with nothing logged."""
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3})
    engine.set_autonomy_level("test-entry-1", 0)
    state = cast("Any", engine)._suppression.state
    _AUTONOMY_OVERRIDES.clear()
    engine_module._OVERRIDE_BASES.clear()

    # The configured level is changed, which lifts the stop; the record stays
    # when the engine was not started in between.
    lowered = _with_state(_make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2}), state)
    assert not _stopped(lowered)
    lowered.set_autonomy_level("test-entry-1", 0)

    assert _stopped(lowered)
    assert state.actions_stopped["base"] == 2


def test_a_second_stop_keeps_the_first_ones_time() -> None:
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3})
    engine.set_autonomy_level("test-entry-1", 0)
    first = dict(cast("Any", engine)._suppression.state.actions_stopped)

    engine.set_autonomy_level("test-entry-1", 1)

    assert cast("Any", engine)._suppression.state.actions_stopped == first


def test_a_level_that_acts_with_no_stop_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3})
    engine.set_autonomy_level("test-entry-1", 2)
    assert "automatic actions" not in caplog.text
    assert not cast("Any", engine)._stop_unsaved

    engine.set_autonomy_level("test-entry-1", 0)
    engine.set_autonomy_level("test-entry-1", 3)
    assert "automatic actions resumed" in caplog.text


def test_start_drops_a_record_from_another_configured_level() -> None:
    """Left there, it would be in force again if the level were set back."""
    state = SuppressionState(actions_stopped={"at": "x", "base": 3})
    engine = _with_state(_make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2}), state)

    cast("Any", engine)._settle_stop_at_start()

    assert state.actions_stopped == {}
    back = _with_state(_make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3}), state)
    assert not _stopped(back)


def test_start_keeps_a_stop_in_force() -> None:
    state = SuppressionState(actions_stopped={"at": "x", "base": 3})
    engine = _with_state(_make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3}), state)
    cast("Any", engine)._settle_stop_at_start()
    assert state.actions_stopped == {"at": "x", "base": 3}


@pytest.mark.parametrize(("level", "stops"), [(3, True), (2, True), (1, False)])
def test_an_unreadable_saved_state_stops_actions_at_start(
    level: int,
    stops: bool,  # noqa: FBT001
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stop may have been lost with the file, and the next save replaces it."""
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: level})
    cast("Any", engine)._suppression._load_failed = True

    cast("Any", engine)._settle_stop_at_start()

    assert _stopped(engine) is stops
    assert ("could not be read" in caplog.text) is stops


@pytest.mark.parametrize("base", ["3", None, True, 2.0])
def test_a_stop_whose_level_cannot_be_read_is_in_force(base: object) -> None:
    state = SuppressionState.from_dict({"actions_stopped": {"at": "x", "base": base}})
    engine = _with_state(_make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 2}), state)
    assert _stopped(engine)


@pytest.mark.parametrize("stored", ["yes", ["a"], None, 3])
def test_a_stored_stop_that_is_no_mapping_reads_as_none(stored: object) -> None:
    assert SuppressionState.from_dict({"actions_stopped": stored}).actions_stopped == {}
    assert SuppressionState.from_dict({}).actions_stopped == {}


async def test_a_stop_that_cannot_be_saved_is_reported_and_tried_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3})
    results = [False, True]
    saves: list[bool] = []

    async def _save() -> bool:
        saves.append(results[len(saves)])
        return saves[-1]

    cast("Any", engine)._suppression.async_save = _save
    # Nothing to save before a stop.
    assert await engine.async_save_stop() is True
    assert saves == []

    engine.set_autonomy_level("test-entry-1", 0)
    assert await engine.async_save_stop() is False
    assert "could not save" in caplog.text
    # Stopping again changes nothing, and still retries the save.
    engine.set_autonomy_level("test-entry-1", 0)
    assert await engine.async_save_stop() is True
    assert await engine.async_save_stop() is True
    assert saves == [False, True]


def test_a_removed_entry_is_forgotten() -> None:
    engine = _make_engine({CONF_SENTINEL_AUTONOMY_LEVEL: 3})
    engine.set_autonomy_level("test-entry-1", 1)
    assert "test-entry-1" in engine_module._EXECUTION_STATES

    engine_module.forget_entry("test-entry-1")

    assert "test-entry-1" not in _AUTONOMY_OVERRIDES
    assert "test-entry-1" not in engine_module._OVERRIDE_BASES
    assert "test-entry-1" not in engine_module._EXECUTION_STATES


def test_the_counts_are_shared_by_the_engines_of_one_entry() -> None:
    """An options save builds a new engine; the hour does not start again."""
    first = cast("Any", _make_engine())._execution_service._states
    second = cast("Any", _make_engine())._execution_service._states
    assert first is second

    def _no_entry() -> Any:
        return SentinelEngine(
            hass=cast("HomeAssistant", _HASS),
            options={},
            suppression=DummySuppression(),
            notifier=cast("SentinelNotifier", DummyNotifier()),
            audit_store=cast("AuditStore", DummyAudit()),
            explainer=None,
        )

    assert _no_entry()._execution_service._states is not first
    assert engine_module._EXECUTION_STATES.keys() == {"test-entry-1"}
