# ruff: noqa: S101
"""
Tests for the no-database guard (#615) and the pgvector setup error (#756).

An entry with no Database subentry loads on in-memory storage. That must be
visible (a log warning and a repair issue), and the two face-enrollment
paths must say what is missing instead of dereferencing a ``None`` gallery.
A configured database that cannot use pgvector must fail setup with a
message naming the fix, not the raw PostgreSQL error.
"""

from __future__ import annotations

import logging
from types import MappingProxyType
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.config_entries import (
    SIGNAL_CONFIG_ENTRY_CHANGED,
    ConfigEntryChange,
    ConfigEntryDisabler,
    ConfigEntryState,
    ConfigSubentry,
    ConfigSubentryData,
)
from homeassistant.const import CONF_HOST, CONF_PASSWORD, CONF_PORT, CONF_USERNAME
from homeassistant.core import Context, CoreState
from homeassistant.exceptions import (
    ConfigEntryError,
    ConfigEntryNotReady,
    HomeAssistantError,
)
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers import translation
from homeassistant.helpers.dispatcher import async_dispatcher_send
from psycopg import OperationalError
from psycopg import errors as pg_errors
from psycopg_pool import PoolClosed, PoolTimeout
from pytest_homeassistant.common import MockConfigEntry, MockUser

import custom_components.home_generative_agent as hga_component
from custom_components.home_generative_agent.const import (
    CONF_DB_NAME,
    DOMAIN,
    ENROLL_ADMIN_ONLY_MESSAGE,
    RECOMMENDED_DB_HOST,
    RECOMMENDED_DB_NAME,
    RECOMMENDED_DB_PASSWORD,
    RECOMMENDED_DB_PORT,
    RECOMMENDED_DB_USERNAME,
    SUBENTRY_TYPE_DATABASE,
    SUBENTRY_TYPE_FEATURE,
    SUBENTRY_TYPE_MODEL_PROVIDER,
    SUBENTRY_TYPE_SENTINEL,
)
from custom_components.home_generative_agent.core import face_guard, pipeline_guard
from custom_components.home_generative_agent.core.database_guard import (
    DATABASE_FILE_MISSING,
    DATABASE_INVALID_SETTINGS,
    DATABASE_UNREACHABLE,
    ISSUE_DATABASE_NOT_CONFIGURED,
    PGVECTOR_NOT_AVAILABLE,
    PGVECTOR_NOT_PERMITTED,
    _issue_id,
    async_check_database_reachable,
    async_clear_database_issue,
    async_ensure_pgvector,
    async_sync_database_issue,
    database_retry_error,
    database_unreachable,
    is_connection_failure,
    is_setup_retryable,
)
from custom_components.home_generative_agent.core.db_utils import build_postgres_uri
from custom_components.home_generative_agent.core.face_api import FaceServiceError

from .test_deferred_start_listener import _UnreachablePool
from .test_fallback_setup import _fallback_setup_data, _patch_setup_dependencies

# A libpq key/value DSN for a port nothing listens on. It carries a password
# so the tests can show the message never echoes it.
_DOWN_DSN = "host=127.0.0.1 port=1 dbname=ha_db user=ha_user password=s3cret"


def _issue(hass: Any, entry_id: str) -> ir.IssueEntry | None:
    return ir.async_get(hass).async_get_issue(DOMAIN, _issue_id(entry_id))


def _prepare_entry(hass: Any, monkeypatch: pytest.MonkeyPatch) -> MockConfigEntry:
    """Create the entry and patch the fallback harness (no database URI)."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    _patch_setup_dependencies(hass, monkeypatch, _fallback_setup_data())
    return entry


async def _setup_without_database(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> MockConfigEntry:
    """Set up through the fallback harness, which resolves no database URI."""
    entry = _prepare_entry(hass, monkeypatch)
    result = await cast("Any", hga_component).async_setup_entry(hass, entry)
    assert result is True
    assert entry.runtime_data.person_gallery is None
    return entry


class _ReachablePool(_UnreachablePool):
    """A pool whose one connection answers the two setup queries."""

    def connection(self) -> Any:
        cursor = MagicMock()
        cursor.execute = _async_none
        cursor.fetchone = _async_row
        cursor.__aenter__ = _async_self
        cursor.__aexit__ = _async_none
        conn = MagicMock()
        conn.cursor = MagicMock(return_value=cursor)
        conn.__aenter__ = _async_self
        conn.__aexit__ = _async_none
        return conn


async def _async_none(*_args: Any, **_kwargs: Any) -> None:
    return None


async def _async_self(self: Any, *_args: Any, **_kwargs: Any) -> Any:
    return self


async def _async_row(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
    return {
        "db": "ha_db",
        "usr": "ha_user",
        "host": "127.0.0.1",
        "port": 5432,
        "schemas": ["public"],
        "search_path": "public",
        "total": 0,
    }


def _patch_configured_database(monkeypatch: pytest.MonkeyPatch, pool_cls: type) -> None:
    """Undo the harness default of "no database" so the DB branch is taken."""
    monkeypatch.setattr(
        hga_component, "build_database_uri_from_entry", lambda _e: "postgresql://x/y"
    )
    monkeypatch.setattr(hga_component, "AsyncConnectionPool", pool_cls)
    # The real langgraph stores spawn background batch tasks; stub them.
    monkeypatch.setattr(hga_component, "AsyncPostgresStore", MagicMock())
    monkeypatch.setattr(hga_component, "AsyncPostgresSaver", MagicMock())
    monkeypatch.setattr(hga_component, "async_ensure_pgvector", _async_none)
    monkeypatch.setattr(hga_component, "_bootstrap_vectors_once", _async_none)
    monkeypatch.setattr(hga_component, "migrate_person_gallery", _async_none)
    monkeypatch.setattr(hga_component, "PersonGalleryDAO", MagicMock())


# ---------------------------------------------------------------------------
# setup raises / clears the issue
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_setup_without_database_warns_and_raises_repair_issue(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The silent fallback branch must log at WARNING and surface an issue."""
    entry = await _setup_without_database(hass, monkeypatch)

    records = [r for r in caplog.records if "No database is configured" in r.message]
    assert records
    assert records[0].levelno == logging.WARNING
    assert "Run + Setup" in records[0].message
    issue = _issue(hass, entry.entry_id)
    assert issue is not None
    assert issue.severity == ir.IssueSeverity.WARNING
    assert issue.translation_key == ISSUE_DATABASE_NOT_CONFIGURED
    assert issue.is_persistent is False


@pytest.mark.asyncio
async def test_fresh_entry_without_a_provider_gets_no_repair_issue(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    A just-added entry has neither a provider nor a database.

    That is onboarding (README steps 5-6), not misconfiguration: a repair
    issue seconds after "Add Integration" would train users to ignore it.
    The log line stays, at INFO.
    """
    caplog.set_level(logging.INFO)
    entry = _prepare_entry(hass, monkeypatch)
    monkeypatch.setattr(
        hga_component, "resolve_model_provider_configs", lambda *_args: {}
    )

    result = await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert result is True
    assert _issue(hass, entry.entry_id) is None
    records = [r for r in caplog.records if "No database is configured" in r.message]
    assert records
    assert records[0].levelno == logging.INFO


@pytest.mark.asyncio
async def test_setup_with_a_database_clears_a_stale_issue(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Adding the database and reloading drops the issue via the real wiring."""
    entry = _prepare_entry(hass, monkeypatch)
    async_sync_database_issue(hass, entry.entry_id, database_missing=True)
    _patch_configured_database(monkeypatch, _ReachablePool)
    monkeypatch.setattr(hga_component, "_bootstrap_db_once", _async_none)

    result = await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert result is True
    assert entry.runtime_data.person_gallery is not None
    assert _issue(hass, entry.entry_id) is None
    assert "No database is configured" not in caplog.text


@pytest.mark.asyncio
async def test_unreachable_database_still_clears_the_not_configured_issue(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    "Configured" is a property of the entry, not of the connection.

    The #615 user follows the repair text, adds the Database subentry while
    the add-on is still down, and reloads: setup fails. The issue must not
    survive that and keep claiming the subentry does not exist.
    """
    hass.set_state(CoreState.not_running)
    entry = _prepare_entry(hass, monkeypatch)
    async_sync_database_issue(hass, entry.entry_id, database_missing=True)
    _patch_configured_database(monkeypatch, _UnreachablePool)

    async def _unreachable(*_args: Any, **_kwargs: Any) -> None:
        raise PoolTimeout

    monkeypatch.setattr(hga_component, "_bootstrap_db_once", _unreachable)

    with pytest.raises(ConfigEntryNotReady):
        await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert _issue(hass, entry.entry_id) is None


# ---------------------------------------------------------------------------
# unreachable database retries setup (#748)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_preflight_reports_the_servers_reason() -> None:
    """A refused connection becomes a retry that carries libpq's summary."""
    with pytest.raises(ConfigEntryNotReady) as exc_info:
        await async_check_database_reachable(_DOWN_DSN)

    err = exc_info.value
    assert err.translation_key == DATABASE_UNREACHABLE
    detail = (err.translation_placeholders or {})["error"]
    assert "127.0.0.1" in detail
    assert "s3cret" not in detail


@pytest.mark.asyncio
@pytest.mark.usefixtures("enable_custom_integrations")
async def test_home_assistant_retries_an_entry_whose_database_is_down(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through HA's own setup: SETUP_RETRY with the reason, not SETUP_ERROR."""
    entry = _prepare_entry(hass, monkeypatch)
    _patch_configured_database(monkeypatch, _ReachablePool)
    monkeypatch.setattr(
        hga_component,
        "build_database_uri_from_entry",
        lambda _e: _DOWN_DSN,
    )
    # The real preflight, against a port nothing listens on.
    monkeypatch.setattr(
        hga_component, "async_check_database_reachable", async_check_database_reachable
    )

    # ConfigEntry.async_setup is where HA turns the exception into a state and
    # a scheduled retry; the manager's wrapper would first set up the
    # conversation and recorder dependencies, which the test env lacks.
    # Component setup loads the integration's translations and marks it loaded
    # before any entry is set up (homeassistant/setup.py); the card's reason is
    # rendered from them.
    await translation.async_load_integrations(hass, {DOMAIN})
    hass.config.components.add(DOMAIN)
    async with entry.setup_lock:
        await entry.async_setup(hass)

    assert entry.state is ConfigEntryState.SETUP_RETRY
    assert entry.reason is not None
    assert entry.reason.startswith("Cannot reach the PostgreSQL database yet:")
    assert "127.0.0.1" in entry.reason
    assert "s3cret" not in entry.reason


def test_connection_failures_are_told_from_bugs() -> None:
    """Only a failure to reach the server is retried."""
    assert is_connection_failure(OperationalError("down"))
    assert is_connection_failure(PoolTimeout("timeout"))
    assert not is_connection_failure(RuntimeError("bug"))
    assert not is_connection_failure(pg_errors.UndefinedTable("no table"))


@pytest.mark.parametrize(
    "err",
    [
        pg_errors.ConnectionFailure("lost"),  # 08006
        pg_errors.AdminShutdown("terminating connection"),  # 57P01
        pg_errors.CannotConnectNow("the database system is starting up"),
        pg_errors.TooManyConnections("too many clients"),  # 53300
    ],
)
def test_server_connection_errors_are_retried(err: Exception) -> None:
    """A server that drops or refuses the connection is retried."""
    assert is_connection_failure(err)


@pytest.mark.parametrize(
    "err",
    [
        # An hnsw index over pgvector's 2000-dimension limit.
        pg_errors.ProgramLimitExceeded("column cannot have more than 2000"),
        pg_errors.DiskFull("could not extend file"),
        pg_errors.QueryCanceled("statement timeout"),
        pg_errors.LockNotAvailable("could not obtain lock"),
    ],
)
def test_server_side_operational_errors_are_not_retried(err: Exception) -> None:
    """
    An OperationalError the server raised about the work is permanent.

    Retrying it would loop every 10 minutes behind a "cannot reach" message.
    """
    assert not is_connection_failure(err)


def test_missing_server_file_is_retried_but_is_not_a_connection_failure() -> None:
    """Pgvector's library removed by a server upgrade is retried (#1071)."""
    err = pg_errors.UndefinedFile('could not access file "$libdir/vector"')
    assert is_setup_retryable(err)
    assert not is_connection_failure(err)
    assert database_retry_error(err).translation_key == DATABASE_FILE_MISSING


def test_setup_retry_keeps_the_unreachable_message_for_connection_failures() -> None:
    """A connection failure still says the database cannot be reached."""
    err = OperationalError("connection refused")
    assert is_setup_retryable(err)
    assert database_retry_error(err).translation_key == DATABASE_UNREACHABLE


@pytest.mark.parametrize(
    "err",
    [
        pg_errors.ProgramLimitExceeded("column cannot have more than 2000"),
        pg_errors.UndefinedTable("no table"),
        # A server data file, not a library: damage a retry cannot fix.
        pg_errors.UndefinedFile('could not open file "base/16384/2619"'),
        RuntimeError("bug"),
    ],
)
def test_other_errors_are_not_setup_retryable(err: Exception) -> None:
    """Only connection failures and a missing server file are retried."""
    assert not is_setup_retryable(err)


@pytest.mark.asyncio
async def test_settings_libpq_rejects_fail_setup_with_their_reason() -> None:
    """An unknown connection option cannot be fixed by a retry."""
    with pytest.raises(ConfigEntryError) as exc_info:
        await async_check_database_reachable(f"{_DOWN_DSN} not_an_option=1")

    err = exc_info.value
    assert err.translation_key == DATABASE_INVALID_SETTINGS
    detail = (err.translation_placeholders or {})["error"]
    assert "not_an_option" in detail
    assert "s3cret" not in detail


@pytest.mark.parametrize("password", ["p@ssw0rd", "a/b?c#d:e%f g"])
def test_database_uri_keeps_special_characters_in_the_password(
    password: str,
) -> None:
    """The password is read back whole by libpq, not as part of the host."""
    from psycopg.conninfo import conninfo_to_dict  # noqa: PLC0415

    uri = build_postgres_uri(
        {
            "username": "ha@user",
            "password": password,
            "host": "127.0.0.1",
            "port": 1,
            "db_name": "ha_db",
        }
    )

    parsed = conninfo_to_dict(uri)
    assert parsed["password"] == password
    assert parsed["user"] == "ha@user"
    assert parsed["host"] == "127.0.0.1"


@pytest.mark.asyncio
async def test_unreachable_reason_never_echoes_a_password_with_an_at_sign() -> None:
    """Unencoded, 'p@ssw0rd' made libpq report host 'ssw0rd@127.0.0.1'."""
    uri = build_postgres_uri(
        {
            "username": "ha_user",
            "password": "p@ssw0rd",
            "host": "127.0.0.1",
            "port": 1,
            "db_name": "ha_db",
        }
    )

    with pytest.raises(ConfigEntryNotReady) as exc_info:
        await async_check_database_reachable(uri)

    detail = (exc_info.value.translation_placeholders or {})["error"]
    assert "127.0.0.1" in detail
    assert "ssw0rd" not in detail


def test_unreachable_message_keeps_only_the_first_line() -> None:
    """The card shows the libpq summary line, not its hints."""
    err = database_unreachable(
        OperationalError('connection to server at "db", port 5432 failed\n\tIs it up?')
    )
    assert err.translation_placeholders == {
        "error": 'connection to server at "db", port 5432 failed'
    }


# ---------------------------------------------------------------------------
# a Database subentry deleted from the UI reloads the entry (#870)
# ---------------------------------------------------------------------------


_DB_DATA = {
    CONF_USERNAME: RECOMMENDED_DB_USERNAME,
    CONF_PASSWORD: RECOMMENDED_DB_PASSWORD,
    CONF_HOST: RECOMMENDED_DB_HOST,
    CONF_PORT: RECOMMENDED_DB_PORT,
    CONF_DB_NAME: RECOMMENDED_DB_NAME,
}


async def _setup_with_database_subentry(
    hass: Any, monkeypatch: pytest.MonkeyPatch, *, bootstrap: Any = _async_none
) -> tuple[MockConfigEntry, MagicMock]:
    """Set up an entry that has a Database subentry; return it and its reloads."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={},
        subentries_data=[
            ConfigSubentryData(
                data=_DB_DATA,
                subentry_type=SUBENTRY_TYPE_DATABASE,
                title="Database",
                unique_id=None,
            )
        ],
    )
    entry.add_to_hass(hass)
    # The domain setup HA runs before any entry: it registers the watcher.
    # No http server in this fixture; the cards are not what is under test.
    monkeypatch.setattr(hga_component, "_async_register_http", AsyncMock())
    assert await hga_component.async_setup(hass, {}) is True
    _patch_setup_dependencies(hass, monkeypatch, _fallback_setup_data())
    _patch_configured_database(monkeypatch, _ReachablePool)
    monkeypatch.setattr(hga_component, "_bootstrap_db_once", bootstrap)
    # The caption backfill (#706) runs on the mock pool once setup is done.
    monkeypatch.setattr(hga_component, "async_backfill_caption_cameras", _async_none)
    # The states HA puts the entry in around a setup it runs itself.
    entry.mock_state(hass, ConfigEntryState.SETUP_IN_PROGRESS)
    assert await cast("Any", hga_component).async_setup_entry(hass, entry) is True
    reloads = MagicMock()
    monkeypatch.setattr(hass.config_entries, "async_schedule_reload", reloads)
    entry.mock_state(hass, ConfigEntryState.LOADED)
    return entry, reloads


def _database_subentry_id(entry: MockConfigEntry) -> str:
    return next(
        s.subentry_id
        for s in entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_DATABASE
    )


@pytest.mark.asyncio
async def test_deleting_the_database_subentry_reloads_the_entry(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A UI deletion must not leave the entry on the old database (#870)."""
    entry, reloads = await _setup_with_database_subentry(hass, monkeypatch)

    hass.config_entries.async_remove_subentry(entry, _database_subentry_id(entry))
    await hass.async_block_till_done()

    reloads.assert_called_once_with(entry.entry_id)


@pytest.mark.asyncio
async def test_a_wizard_database_write_is_left_to_the_wizards_own_reload(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A database update (the wizard's write) is left to the wizard's own reload."""
    entry, reloads = await _setup_with_database_subentry(hass, monkeypatch)
    subentry = entry.subentries[_database_subentry_id(entry)]

    hass.config_entries.async_update_subentry(
        entry, subentry, data={**_DB_DATA, CONF_HOST: "db.lan"}
    )
    await hass.async_block_till_done()

    reloads.assert_not_called()


def _signal_state_change(hass: Any, entry: MockConfigEntry) -> None:
    """Send what HA sends on every state change, e.g. when an unload starts."""
    async_dispatcher_send(
        hass, SIGNAL_CONFIG_ENTRY_CHANGED, ConfigEntryChange.UPDATED, entry
    )


@pytest.mark.asyncio
async def test_a_database_deletion_reloads_once_through_the_unload(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reload's own state changes must not schedule a second reload."""
    entry, reloads = await _setup_with_database_subentry(hass, monkeypatch)

    hass.config_entries.async_remove_subentry(entry, _database_subentry_id(entry))
    _signal_state_change(hass, entry)
    await hass.async_block_till_done()

    reloads.assert_called_once_with(entry.entry_id)


@pytest.mark.asyncio
async def test_a_database_deleted_during_setup_still_reloads(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleted after setup connected, before the listener existed (#870)."""
    deleted: list[str] = []

    async def _delete_mid_setup(*_args: Any, **_kwargs: Any) -> None:
        entry = hass.config_entries.async_entries(DOMAIN)[0]
        subentry_id = _database_subentry_id(entry)
        hass.config_entries.async_remove_subentry(entry, subentry_id)
        deleted.append(subentry_id)

    entry, reloads = await _setup_with_database_subentry(
        hass, monkeypatch, bootstrap=_delete_mid_setup
    )
    assert deleted
    # Reloaded on the change to LOADED, which the helper made; no second
    # reload for the state changes of the reload itself.
    reloads.assert_called_once_with(entry.entry_id)
    _signal_state_change(hass, entry)
    await hass.async_block_till_done()

    reloads.assert_called_once_with(entry.entry_id)


# ---------------------------------------------------------------------------
# a Database subentry deleted while the entry is down on it reloads it (#883)
# ---------------------------------------------------------------------------


async def _fail_setup_on_the_database(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    *,
    state: ConfigEntryState = ConfigEntryState.SETUP_RETRY,
    while_connecting: Any = _async_none,
) -> tuple[MockConfigEntry, MagicMock]:
    """Set up an entry whose database is down; leave it in `state`."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={},
        subentries_data=[
            ConfigSubentryData(
                data=_DB_DATA,
                subentry_type=SUBENTRY_TYPE_DATABASE,
                title="Database",
                unique_id=None,
            )
        ],
    )
    entry.add_to_hass(hass)
    # No http server in this fixture; the cards are not what is under test.
    monkeypatch.setattr(hga_component, "_async_register_http", AsyncMock())
    assert await hga_component.async_setup(hass, {}) is True
    _patch_setup_dependencies(hass, monkeypatch, _fallback_setup_data())
    _patch_configured_database(monkeypatch, _UnreachablePool)

    async def _unreachable(*_args: Any, **_kwargs: Any) -> None:
        await while_connecting()
        raise ConfigEntryNotReady

    monkeypatch.setattr(hga_component, "async_check_database_reachable", _unreachable)
    # What HA does around a setup it runs, by hand: this calls it directly.
    entry.mock_state(hass, ConfigEntryState.SETUP_IN_PROGRESS)
    with pytest.raises(ConfigEntryNotReady):
        await cast("Any", hga_component).async_setup_entry(hass, entry)
    reloads = MagicMock()
    monkeypatch.setattr(hass.config_entries, "async_schedule_reload", reloads)
    entry.mock_state(hass, state)
    return entry, reloads


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state", [ConfigEntryState.SETUP_RETRY, ConfigEntryState.SETUP_ERROR]
)
async def test_deleting_the_database_of_an_entry_that_is_down_reloads_it(
    hass: Any, monkeypatch: pytest.MonkeyPatch, state: ConfigEntryState
) -> None:
    """Retrying or failed on the database: the deletion reloads it at once (#883)."""
    entry, reloads = await _fail_setup_on_the_database(hass, monkeypatch, state=state)

    hass.config_entries.async_remove_subentry(entry, _database_subentry_id(entry))
    await hass.async_block_till_done()

    reloads.assert_called_once_with(entry.entry_id)


@pytest.mark.asyncio
async def test_a_down_entrys_database_deletion_reloads_once(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reload's own state changes, and a second failed setup, add no reload."""
    entry, reloads = await _fail_setup_on_the_database(hass, monkeypatch)
    # A retry attempt changes nothing about the deletion.
    entry.mock_state(hass, ConfigEntryState.SETUP_IN_PROGRESS)
    with pytest.raises(ConfigEntryNotReady):
        await cast("Any", hga_component).async_setup_entry(hass, entry)
    entry.mock_state(hass, ConfigEntryState.SETUP_RETRY)

    hass.config_entries.async_remove_subentry(entry, _database_subentry_id(entry))
    _signal_state_change(hass, entry)
    entry.mock_state(hass, ConfigEntryState.SETUP_ERROR)
    _signal_state_change(hass, entry)
    await hass.async_block_till_done()

    reloads.assert_called_once_with(entry.entry_id)


@pytest.mark.asyncio
async def test_a_down_entry_is_not_reloaded_for_other_changes(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A state change or an edit of the database settings is not a deletion."""
    entry, reloads = await _fail_setup_on_the_database(hass, monkeypatch)
    subentry = entry.subentries[_database_subentry_id(entry)]

    _signal_state_change(hass, entry)
    hass.config_entries.async_update_subentry(
        entry, subentry, data={**_DB_DATA, CONF_HOST: "db.lan"}
    )
    await hass.async_block_till_done()

    reloads.assert_not_called()


@pytest.mark.asyncio
async def test_a_database_deleted_during_a_retry_attempt_reloads_when_it_fails(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleted while the retry waits on its connect: reloaded as it fails (#883)."""

    async def _delete_while_connecting() -> None:
        entry = hass.config_entries.async_entries(DOMAIN)[0]
        hass.config_entries.async_remove_subentry(entry, _database_subentry_id(entry))

    entry, reloads = await _fail_setup_on_the_database(
        hass, monkeypatch, while_connecting=_delete_while_connecting
    )
    await hass.async_block_till_done()

    # Once, on the change to SETUP_RETRY that the helper made.
    reloads.assert_called_once_with(entry.entry_id)
    _signal_state_change(hass, entry)
    await hass.async_block_till_done()
    reloads.assert_called_once_with(entry.entry_id)


@pytest.mark.asyncio
async def test_a_database_added_back_during_the_attempt_is_left_to_the_wizard(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleted and re-added (the wizard) while a setup runs: the wizard reloads."""

    async def _replace_while_connecting() -> None:
        entry = hass.config_entries.async_entries(DOMAIN)[0]
        hass.config_entries.async_remove_subentry(entry, _database_subentry_id(entry))
        hass.config_entries.async_add_subentry(
            entry,
            ConfigSubentry(
                data=MappingProxyType(_DB_DATA),
                subentry_type=SUBENTRY_TYPE_DATABASE,
                title="Database",
                unique_id=None,
            ),
        )

    entry, reloads = await _fail_setup_on_the_database(
        hass, monkeypatch, while_connecting=_replace_while_connecting
    )
    _signal_state_change(hass, entry)
    await hass.async_block_till_done()

    reloads.assert_not_called()


@pytest.mark.asyncio
async def test_a_database_deleted_from_an_unloaded_entry_schedules_nothing(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not loaded and not retrying: the next setup reads the entry as it is."""
    entry, reloads = await _fail_setup_on_the_database(
        hass, monkeypatch, state=ConfigEntryState.NOT_LOADED
    )

    hass.config_entries.async_remove_subentry(entry, _database_subentry_id(entry))
    await hass.async_block_till_done()

    reloads.assert_not_called()


@pytest.mark.asyncio
async def test_deleting_one_entrys_database_leaves_another_down_entry_alone(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The watcher is per domain; the reload is per entry."""
    first, reloads = await _fail_setup_on_the_database(hass, monkeypatch)
    second = MockConfigEntry(
        domain=DOMAIN,
        data={},
        subentries_data=[
            ConfigSubentryData(
                data=_DB_DATA,
                subentry_type=SUBENTRY_TYPE_DATABASE,
                title="Database",
                unique_id=None,
            )
        ],
    )
    second.add_to_hass(hass)
    second.mock_state(hass, ConfigEntryState.SETUP_RETRY)

    hass.config_entries.async_remove_subentry(second, _database_subentry_id(second))
    await hass.async_block_till_done()

    reloads.assert_called_once_with(second.entry_id)
    assert first.entry_id not in [c.args[0] for c in reloads.call_args_list]


def _add_model_provider(hass: Any, entry: MockConfigEntry) -> str:
    """Add a Model Provider subentry the way its flow saves one; return its id."""
    subentry = ConfigSubentry(
        data=MappingProxyType({"provider_type": "ollama"}),
        subentry_type=SUBENTRY_TYPE_MODEL_PROVIDER,
        title="Primary Ollama",
        unique_id=None,
    )
    hass.config_entries.async_add_subentry(entry, subentry)
    return subentry.subentry_id


@pytest.mark.asyncio
async def test_deleting_a_model_provider_reloads_the_entry(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deleted provider's client, model and key must not stay in use (#1115)."""
    entry, reloads = await _setup_with_database_subentry(hass, monkeypatch)
    provider_id = _add_model_provider(hass, entry)
    await hass.async_block_till_done()
    # Adding one is left to the provider flow's own reload.
    reloads.assert_not_called()

    hass.config_entries.async_remove_subentry(entry, provider_id)
    _signal_state_change(hass, entry)  # The reload's unload starting.
    await hass.async_block_till_done()

    reloads.assert_called_once_with(entry.entry_id)


@pytest.mark.asyncio
async def test_a_model_provider_edit_is_left_to_the_flows_own_reload(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reconfiguring a provider keeps its id; the flow reloads, not the watcher."""
    entry, reloads = await _setup_with_database_subentry(hass, monkeypatch)
    provider_id = _add_model_provider(hass, entry)
    await hass.async_block_till_done()

    hass.config_entries.async_update_subentry(
        entry, entry.subentries[provider_id], data={"provider_type": "openai"}
    )
    await hass.async_block_till_done()

    reloads.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state", [ConfigEntryState.SETUP_RETRY, ConfigEntryState.SETUP_ERROR]
)
async def test_deleting_a_model_provider_of_a_down_entry_reloads_it(
    hass: Any, monkeypatch: pytest.MonkeyPatch, state: ConfigEntryState
) -> None:
    """A retrying or failed entry sets up again now, without the provider."""
    entry, reloads = await _fail_setup_on_the_database(hass, monkeypatch, state=state)
    provider_id = _add_model_provider(hass, entry)
    await hass.async_block_till_done()

    hass.config_entries.async_remove_subentry(entry, provider_id)
    await hass.async_block_till_done()

    reloads.assert_called_once_with(entry.entry_id)


@pytest.mark.asyncio
async def test_a_model_provider_deleted_from_an_unloaded_entry_schedules_nothing(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not loaded and not retrying: the next setup reads the entry as it is."""
    entry, reloads = await _fail_setup_on_the_database(
        hass, monkeypatch, state=ConfigEntryState.NOT_LOADED
    )
    provider_id = _add_model_provider(hass, entry)
    await hass.async_block_till_done()

    hass.config_entries.async_remove_subentry(entry, provider_id)
    await hass.async_block_till_done()

    reloads.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", [1, 2])
async def test_model_providers_deleted_during_a_setup_attempt_reload_once(
    hass: Any, monkeypatch: pytest.MonkeyPatch, deleted: int
) -> None:
    """
    Deleted while an attempt runs: one reload when it ends, however many.

    The attempt read the providers before the deletion, so it must not be the
    setup that stands (#1115).
    """

    async def _delete_while_connecting() -> None:
        entry = hass.config_entries.async_entries(DOMAIN)[0]
        provider_ids = [_add_model_provider(hass, entry) for _ in range(deleted)]
        for provider_id in provider_ids:
            hass.config_entries.async_remove_subentry(entry, provider_id)

    entry, reloads = await _fail_setup_on_the_database(
        hass, monkeypatch, while_connecting=_delete_while_connecting
    )
    _signal_state_change(hass, entry)
    await hass.async_block_till_done()

    reloads.assert_called_once_with(entry.entry_id)


@pytest.mark.asyncio
async def test_a_provider_replaced_during_a_setup_attempt_is_left_to_the_flow(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleted, then another added (its flow reloads) during an attempt: no reload."""

    async def _replace_while_connecting() -> None:
        entry = hass.config_entries.async_entries(DOMAIN)[0]
        old_id = _add_model_provider(hass, entry)
        hass.config_entries.async_remove_subentry(entry, old_id)
        _add_model_provider(hass, entry)

    entry, reloads = await _fail_setup_on_the_database(
        hass, monkeypatch, while_connecting=_replace_while_connecting
    )
    _signal_state_change(hass, entry)
    await hass.async_block_till_done()

    reloads.assert_not_called()


@pytest.mark.asyncio
async def test_deleting_a_feature_is_not_watched(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only Database and Model Provider deletions reload through the watcher."""
    entry, reloads = await _setup_with_database_subentry(hass, monkeypatch)
    feature = ConfigSubentry(
        data=MappingProxyType({"feature_type": "conversation"}),
        subentry_type=SUBENTRY_TYPE_FEATURE,
        title="Conversation",
        unique_id=None,
    )
    hass.config_entries.async_add_subentry(entry, feature)
    await hass.async_block_till_done()

    hass.config_entries.async_remove_subentry(entry, feature.subentry_id)
    await hass.async_block_till_done()

    reloads.assert_not_called()


@pytest.mark.asyncio
async def test_a_sentinel_change_reloads_once_through_the_unload(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same for a Sentinel change: its diff from setup lasts until the reload."""
    entry, reloads = await _setup_with_database_subentry(hass, monkeypatch)

    hass.config_entries.async_add_subentry(
        entry,
        ConfigSubentry(
            data=MappingProxyType({}),
            subentry_type=SUBENTRY_TYPE_SENTINEL,
            title="Sentinel",
            unique_id=None,
        ),
    )
    _signal_state_change(hass, entry)
    await hass.async_block_till_done()

    reloads.assert_called_once_with(entry.entry_id)


# ---------------------------------------------------------------------------
# unload / removal
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unload_drops_the_issue(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disabled or reloading entry is not "running without a database"."""
    entry = await _setup_without_database(hass, monkeypatch)
    assert _issue(hass, entry.entry_id) is not None

    result = await cast("Any", hga_component).async_unload_entry(hass, entry)

    assert result is True
    assert _issue(hass, entry.entry_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("disabled_by", "kept"), [(None, True), (ConfigEntryDisabler.USER, False)]
)
async def test_unload_keeps_the_face_notice_unless_disabled(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    disabled_by: ConfigEntryDisabler | None,
    kept: bool,  # noqa: FBT001
) -> None:
    """
    A reload keeps the unknown-person notice, so a dismissal survives (#810).

    Every Sentinel config save reloads the entry; deleting the notice on
    unload also deleted the user's dismissal, so it came back on every save.
    A disabled entry runs no rules, so its notice still goes.
    """
    entry = await _setup_without_database(hass, monkeypatch)
    issue_id = face_guard._issue_id(entry.entry_id)
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key=face_guard.TRANSLATION_KEY_NO_FACE,
        translation_placeholders={"rules": "- unknown_person_camera_no_home"},
    )
    object.__setattr__(entry, "disabled_by", disabled_by)

    assert await cast("Any", hga_component).async_unload_entry(hass, entry) is True

    issue = ir.async_get(hass).async_get_issue(DOMAIN, issue_id)
    assert (issue is not None) is kept


@pytest.mark.asyncio
@pytest.mark.usefixtures("enable_custom_integrations")
async def test_removing_the_entry_through_ha_clears_both_issues(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Removal goes through Home Assistant's dispatch, not a direct call.

    ``ConfigEntry.async_remove`` finds the hook by name on the integration
    module; a rename would pass a direct-call test and clear nothing in
    production. Custom integrations must be enabled for that lookup, or HA
    swallows ``IntegrationNotFound`` and never reaches the hook. The sibling
    PIN issue shares the per-entry id scheme and was previously left behind
    on removal.
    """
    entry = await _setup_without_database(hass, monkeypatch)
    pin_issue_id = pipeline_guard._issue_id(entry.entry_id)
    ir.async_create_issue(
        hass,
        DOMAIN,
        pin_issue_id,
        is_fixable=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key=pipeline_guard.ISSUE_PIN_BYPASSED,
        translation_placeholders={"pipelines": "Kitchen"},
    )
    assert _issue(hass, entry.entry_id) is not None

    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()

    assert _issue(hass, entry.entry_id) is None
    assert ir.async_get(hass).async_get_issue(DOMAIN, pin_issue_id) is None


@pytest.mark.asyncio
async def test_sync_database_issue_is_idempotent(hass: Any) -> None:
    """Raise twice, clear twice: no error, no duplicate."""
    async_sync_database_issue(hass, "entry-a", database_missing=True)
    async_sync_database_issue(hass, "entry-a", database_missing=True)
    assert _issue(hass, "entry-a") is not None

    async_sync_database_issue(hass, "entry-a", database_missing=False)
    assert _issue(hass, "entry-a") is None
    async_sync_database_issue(hass, "entry-a", database_missing=False)
    assert _issue(hass, "entry-a") is None


@pytest.mark.asyncio
async def test_issue_is_per_entry(hass: Any) -> None:
    """Two entries do not clobber each other's issue."""
    async_sync_database_issue(hass, "entry-a", database_missing=True)
    async_sync_database_issue(hass, "entry-b", database_missing=True)

    async_clear_database_issue(hass, "entry-a")
    assert _issue(hass, "entry-a") is None
    assert _issue(hass, "entry-b") is not None


# ---------------------------------------------------------------------------
# enroll_person service
# ---------------------------------------------------------------------------


@pytest.fixture
def admin_context(hass_admin_user: MockUser) -> Context:
    """Return a call context from an admin: enroll_person is admin-only."""
    return Context(user_id=hass_admin_user.id)


@pytest.mark.asyncio
async def test_enroll_person_service_refuses_before_reading_any_media(
    hass: Any, monkeypatch: pytest.MonkeyPatch, admin_context: Context
) -> None:
    """
    A clear error, not AttributeError on None — and no I/O first.

    An entry with no gallery must not read a caller-chosen file or fetch a
    media source on behalf of a call that cannot succeed.
    """
    await _setup_without_database(hass, monkeypatch)

    async def _must_not_read(*_args: Any, **_kwargs: Any) -> bytes:
        msg = "media was read before the gallery check"
        raise AssertionError(msg)

    monkeypatch.setattr(hga_component, "_read_enroll_image_bytes", _must_not_read)

    with pytest.raises(HomeAssistantError, match="configured database"):
        await hass.services.async_call(
            DOMAIN,
            "enroll_person",
            {"name": "Alice", "file_path": "/media/faces/alice.jpg"},
            blocking=True,
            context=admin_context,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["non_admin", "unknown_user"])
async def test_enroll_person_service_is_admin_only(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    hass_read_only_user: MockUser,
    caller: str,
) -> None:
    """
    Only an admin may enroll a face: recognition trusts every enrolled face.

    Refused before the gallery is touched or any media is read, so a
    non-admin caller cannot add a face under a resident's name.
    """
    entry = await _setup_without_database(hass, monkeypatch)
    entry.runtime_data.person_gallery = cast(
        "Any", _FailingGallery(AssertionError("the gallery was used"))
    )

    async def _must_not_read(*_args: Any, **_kwargs: Any) -> bytes:
        msg = "media was read before the admin check"
        raise AssertionError(msg)

    monkeypatch.setattr(hga_component, "_read_enroll_image_bytes", _must_not_read)
    assert not hass_read_only_user.is_admin
    user_id = hass_read_only_user.id if caller == "non_admin" else "no-such-user"

    with pytest.raises(HomeAssistantError) as info:
        await hass.services.async_call(
            DOMAIN,
            "enroll_person",
            {"name": "Alice", "file_path": "/media/faces/alice.jpg"},
            blocking=True,
            context=Context(user_id=user_id),
        )
    assert str(info.value) == ENROLL_ADMIN_ONLY_MESSAGE


@pytest.mark.asyncio
async def test_enroll_person_service_lets_a_call_with_no_user_through(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    An automation started by a trigger (no user) can still enroll.

    As with Home Assistant's own admin services: only an admin can write an
    automation, so a call with no user is not a non-admin's.
    """
    message = "the gallery was reached"
    with pytest.raises(HomeAssistantError, match=message):
        await _enroll_with(
            hass,
            monkeypatch,
            _FailingGallery(HomeAssistantError(message)),
            Context(),
        )


class _FailingGallery:
    """A gallery whose enrollment raises ``error``."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    async def enroll_from_image(self, *_args: Any) -> bool:
        raise self.error


async def _enroll_with(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    gallery: _FailingGallery,
    context: Context,
) -> None:
    entry = await _setup_without_database(hass, monkeypatch)
    entry.runtime_data.person_gallery = cast("Any", gallery)

    async def _bytes(*_args: Any, **_kwargs: Any) -> bytes:
        return b"img"

    monkeypatch.setattr(hga_component, "_read_enroll_image_bytes", _bytes)
    await hass.services.async_call(
        DOMAIN,
        "enroll_person",
        {"name": "Alice", "file_path": "/media/faces/alice.jpg"},
        blocking=True,
        context=context,
    )


@pytest.mark.asyncio
async def test_enroll_person_service_names_a_face_service_failure(
    hass: Any, monkeypatch: pytest.MonkeyPatch, admin_context: Context
) -> None:
    """A down face service is a clear service error, not a traceback (#906)."""
    message = (
        "Could not reach the face service at http://face-api:8000: "
        "ConnectError: Connection refused"
    )
    with pytest.raises(HomeAssistantError) as info:
        await _enroll_with(
            hass,
            monkeypatch,
            _FailingGallery(FaceServiceError(message)),
            admin_context,
        )
    assert str(info.value) == message


@pytest.mark.asyncio
async def test_enroll_person_service_names_a_database_failure(
    hass: Any, monkeypatch: pytest.MonkeyPatch, admin_context: Context
) -> None:
    """A database error saving the face is named, by type only (#906)."""
    with pytest.raises(HomeAssistantError) as info:
        await _enroll_with(
            hass,
            monkeypatch,
            _FailingGallery(OperationalError("connection to user=hga failed")),
            admin_context,
        )
    assert str(info.value) == (
        "Could not save the face of Alice to the database (OperationalError)"
    )


@pytest.mark.asyncio
async def test_enroll_person_service_reports_a_closed_pool_as_a_reload(
    hass: Any, monkeypatch: pytest.MonkeyPatch, admin_context: Context
) -> None:
    """A reload closing the pool is not a database failure."""
    with pytest.raises(HomeAssistantError, match="may be reloading"):
        await _enroll_with(
            hass,
            monkeypatch,
            _FailingGallery(PoolClosed("the pool is closed")),
            admin_context,
        )


# ---------------------------------------------------------------------------
# pgvector check before the schema setup (#756)
# ---------------------------------------------------------------------------


class _PgvectorPool:
    """A pool whose one cursor answers the pgvector state query."""

    def __init__(
        self, *, enabled: bool, available: bool, create_error: Exception | None
    ) -> None:
        self.row = {
            "database": "ha_db",
            "username": "ha_user",
            "enabled": enabled,
            "available": available,
        }
        self.create_error = create_error
        self.statements: list[str] = []

    def connection(self) -> Any:
        pool = self

        async def _execute(sql: str, *_args: Any) -> None:
            pool.statements.append(" ".join(sql.split()))
            if sql.startswith("CREATE EXTENSION") and pool.create_error:
                raise pool.create_error

        async def _fetchone() -> dict[str, Any]:
            return pool.row

        cursor = MagicMock()
        cursor.execute = _execute
        cursor.fetchone = _fetchone
        cursor.__aenter__ = _async_self
        cursor.__aexit__ = _async_none
        conn = MagicMock()
        conn.cursor = MagicMock(return_value=cursor)
        conn.__aenter__ = _async_self
        conn.__aexit__ = _async_none
        return conn


def _created_extension(pool: _PgvectorPool) -> bool:
    return "CREATE EXTENSION IF NOT EXISTS vector" in pool.statements


@pytest.mark.asyncio
async def test_enabled_pgvector_passes_without_creating_it() -> None:
    """The usual case: one read-only query, nothing else."""
    pool = _PgvectorPool(enabled=True, available=True, create_error=None)

    await async_ensure_pgvector(cast("Any", pool))

    assert len(pool.statements) == 1
    assert not _created_extension(pool)


@pytest.mark.asyncio
async def test_available_pgvector_is_enabled_when_the_user_may() -> None:
    """
    Enabled up front, embeddings or not.

    langgraph's store enables it only with an embedding model configured, and
    the person gallery's VECTOR column needs it either way.
    """
    pool = _PgvectorPool(enabled=False, available=True, create_error=None)

    await async_ensure_pgvector(cast("Any", pool))

    assert _created_extension(pool)


@pytest.mark.asyncio
async def test_pgvector_the_user_may_not_enable_names_the_fix() -> None:
    """The #756 case: pgvector on the server, not enabled here, no superuser."""
    denied = pg_errors.InsufficientPrivilege(
        'permission denied to create extension "vector"'
    )
    pool = _PgvectorPool(enabled=False, available=True, create_error=denied)

    with pytest.raises(ConfigEntryError) as excinfo:
        await async_ensure_pgvector(cast("Any", pool))

    assert excinfo.value.translation_domain == DOMAIN
    assert excinfo.value.translation_key == PGVECTOR_NOT_PERMITTED
    assert excinfo.value.translation_placeholders == {
        "database": "ha_db",
        "user": "ha_user",
    }
    assert excinfo.value.__cause__ is denied


@pytest.mark.asyncio
async def test_server_without_pgvector_names_the_fix() -> None:
    """No pgvector on the server: say so, and do not try to create it."""
    pool = _PgvectorPool(enabled=False, available=False, create_error=None)

    with pytest.raises(ConfigEntryError) as excinfo:
        await async_ensure_pgvector(cast("Any", pool))

    assert excinfo.value.translation_key == PGVECTOR_NOT_AVAILABLE
    assert excinfo.value.translation_placeholders == {
        "database": "ha_db",
        "user": "ha_user",
    }
    assert not _created_extension(pool)


@pytest.mark.asyncio
async def test_other_errors_creating_pgvector_propagate() -> None:
    """Only a permission error has the superuser fix; others stay generic."""
    pool = _PgvectorPool(
        enabled=False,
        available=True,
        create_error=pg_errors.UndefinedFile("could not load library"),
    )

    with pytest.raises(pg_errors.UndefinedFile):
        await async_ensure_pgvector(cast("Any", pool))


class _TrackedPool(_ReachablePool):
    """A reachable pool that remembers every instance setup builds."""

    instances: list[_TrackedPool] = []  # noqa: RUF012

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        _TrackedPool.instances.append(self)


@pytest.mark.asyncio
async def test_pgvector_failure_fails_setup_before_the_schema(
    hass: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Setup raises the translated error, closes the pool, touches no schema.

    The check runs before the bootstrap and the gallery migration, so neither
    can fail first with a bare error (the gallery's VECTOR column fails with
    `type "vector" does not exist` when no embedding model is configured).
    """
    entry = _prepare_entry(hass, monkeypatch)
    _TrackedPool.instances = []
    _patch_configured_database(monkeypatch, _TrackedPool)
    error = ConfigEntryError(
        translation_domain=DOMAIN,
        translation_key=PGVECTOR_NOT_PERMITTED,
        translation_placeholders={"database": "ha_db", "user": "ha_user"},
    )

    async def _ensure(*_args: Any) -> None:
        raise error

    schema_steps: list[str] = []

    async def _step(*_args: Any, **_kwargs: Any) -> None:
        schema_steps.append("ran")

    monkeypatch.setattr(hga_component, "async_ensure_pgvector", _ensure)
    monkeypatch.setattr(hga_component, "_bootstrap_db_once", _step)
    monkeypatch.setattr(hga_component, "_bootstrap_vectors_once", _step)
    monkeypatch.setattr(hga_component, "migrate_person_gallery", _step)

    with pytest.raises(ConfigEntryError) as excinfo:
        await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert excinfo.value is error
    assert schema_steps == []
    assert [pool.close_calls for pool in _TrackedPool.instances] == [1]


@pytest.mark.asyncio
async def test_other_schema_errors_keep_the_generic_failure(
    hass: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Anything that is not pgvector still logs and returns False, as before."""
    entry = _prepare_entry(hass, monkeypatch)
    _TrackedPool.instances = []
    _patch_configured_database(monkeypatch, _TrackedPool)

    denied = pg_errors.InsufficientPrivilege("permission denied for table store")

    async def _bootstrap(*_args: Any, **_kwargs: Any) -> None:
        raise denied

    monkeypatch.setattr(hga_component, "_bootstrap_db_once", _bootstrap)

    result = await cast("Any", hga_component).async_setup_entry(hass, entry)

    assert result is False
    assert "Postgresql setup failed" in caplog.text
    assert [pool.close_calls for pool in _TrackedPool.instances] == [1]
