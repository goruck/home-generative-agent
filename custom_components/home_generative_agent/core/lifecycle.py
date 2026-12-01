"""Config-entry lifecycle helpers shared by the integration and its platforms."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.config_entries import (
    SIGNAL_CONFIG_ENTRY_CHANGED,
    ConfigEntryChange,
    ConfigEntryState,
)
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED
from homeassistant.core import callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.event import async_track_state_added_domain

from ..const import (  # noqa: TID252
    DOMAIN,
    SUBENTRY_TYPE_DATABASE,
    SUBENTRY_TYPE_MODEL_PROVIDER,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import Event, EventStateChangedData, HomeAssistant

# An entry that is not running because of its database: waiting to retry on
# one it cannot reach, or failed on settings it cannot use. A change to the
# database settings (#748) or their deletion (#883) reloads it at once, since
# it has no update listener and its next retry can be 10 minutes away.
DATABASE_DOWN_STATES = (ConfigEntryState.SETUP_RETRY, ConfigEntryState.SETUP_ERROR)

# The states a Database or Model Provider subentry deletion reloads from: a
# running entry, which would otherwise keep the old pool and memory store
# (#870) or the deleted provider's client and key (#1115) until some later
# restart, and one that is down (#883).
_RELOAD_ON_DELETION_STATES = (ConfigEntryState.LOADED, *DATABASE_DOWN_STATES)
# Subentries whose deletion reloads the entry (see async_watch_subentry_deletion).
_RELOAD_ON_DELETION_TYPES = (SUBENTRY_TYPE_DATABASE, SUBENTRY_TYPE_MODEL_PROVIDER)


@callback
def defer_start_until_hass_started(
    hass: HomeAssistant,
    entry: ConfigEntry,
    start: Callable[[], None],
) -> None:
    """
    Run ``start`` when HA finishes starting, cancelling it if the entry unloads.

    Background engines constructed during ``async_setup_entry`` cannot start
    before Home Assistant has finished starting, so their start is deferred to
    ``EVENT_HOMEASSISTANT_STARTED``. Three details make that safe, and all
    three were regressions at some point:

    * ``@callback`` is load-bearing, not decoration. Without it ``HassJob``
      infers ``Executor`` for a plain sync function and dispatches the body to
      a worker THREAD, while ``_OneTimeListener`` has already unsubscribed on
      the loop thread. That leaves a window where the listener is gone but
      ``fired`` is still False — unload (loop thread) then calls the stale
      remover anyway and logs the very "Unable to remove unknown job listener"
      error the guard exists to prevent. Worse, ``start`` would be queued from
      that thread and could land after ``async_unload_entry`` has already
      stopped the engine and HA has deleted ``entry.runtime_data``.
    * The listener is cancelled on unload. If the entry reloads before HA
      finishes starting, a leaked listener would start the ORPHANED engine
      alongside its replacement — duplicate evaluation, notifications, and
      writes, from an instance holding stale options.
    * ``async_listen_once`` self-unsubscribes once it fires, so calling the
      remove function again on unload would log that same spurious error.
      Only call it if the event has not fired yet.

    The cancel is necessary but NOT sufficient: ``async_unload_entry`` stops
    each engine and then awaits several more times before HA runs the
    on-unload callbacks, so ``EVENT_HOMEASSISTANT_STARTED`` landing in one of
    those windows starts the engine and correctly leaves the cancel with
    nothing to do. Each engine closes that window with a one-way ``_stopped``
    latch checked in its own ``start()``, which is the one place downstream of
    every ordering. Platform callers without a latch must carry their own
    equivalent guard inside ``start`` (e.g. refusing when the entry is no
    longer loaded).
    """
    fired = False

    @callback
    def _run_start(_event: object) -> None:
        nonlocal fired
        fired = True
        start()

    remove_listener = hass.bus.async_listen_once(
        EVENT_HOMEASSISTANT_STARTED, _run_start
    )

    @callback
    def _cancel_listener() -> None:
        if not fired:
            remove_listener()

    entry.async_on_unload(_cancel_listener)


# A platform set up while HA is still starting gets cameras while its entry is
# still in SETUP_IN_PROGRESS, so that state may add entities too.
_CAMERA_ADD_STATES = (ConfigEntryState.LOADED, ConfigEntryState.SETUP_IN_PROGRESS)


@callback
def async_track_cameras(
    hass: HomeAssistant,
    entry: ConfigEntry,
    add_cameras: Callable[[list[str]], None],
) -> None:
    """
    Call ``add_cameras`` with today's cameras, then with each camera added later.

    The image and sensor platforms make one entity per camera. Looking only
    once, at setup or when HA finished starting, left an entry with no
    entities for a camera that appeared later: one set up after HA had started
    (a first install, a reload while the camera integration was down) waited
    for a start event that had already fired (#972). Each camera is passed
    once per platform setup, however often its integration reloads.

    The listener is removed on unload. ``async_unload_entry`` awaits several
    times before HA runs the on-unload callbacks, so a camera added in that
    window is refused by the entry-state check instead: adding entities to a
    platform that has begun unloading strands them on a dead entry.
    """
    known: set[str] = set()

    @callback
    def _add(entity_ids: list[str]) -> None:
        new = [entity_id for entity_id in entity_ids if entity_id not in known]
        if new:
            known.update(new)
            add_cameras(new)

    _add([state.entity_id for state in hass.states.async_all("camera")])

    @callback
    def _on_camera_added(event: Event[EventStateChangedData]) -> None:
        if entry.state in _CAMERA_ADD_STATES:
            _add([event.data["entity_id"]])

    entry.async_on_unload(
        async_track_state_added_domain(hass, "camera", _on_camera_added)
    )


def _watched_subentry_ids(entry: ConfigEntry) -> frozenset[str]:
    """Return the ids of the entry's Database and Model Provider subentries."""
    return frozenset(
        subentry.subentry_id
        for subentry in entry.subentries.values()
        if subentry.subentry_type in _RELOAD_ON_DELETION_TYPES
    )


@callback
def async_watch_subentry_deletion(hass: HomeAssistant) -> None:
    """
    Reload an entry when a Database or Model Provider subentry is deleted.

    Home Assistant reloads nothing when a subentry is removed, while the flows
    that add or change these subentries schedule their own reload (which HA
    does not deduplicate). So a deletion is the one change to react to, and
    this watches for it across every entry of the domain for the whole run,
    registered from `async_setup`:

    * A loaded entry would keep the old pool and memory store (#870), or the
      deleted provider's client, model and API key in every feature that ran
      on it (#1115), until some later restart.
    * An entry in setup retry ("Cannot reach the PostgreSQL database yet")
      or setup error came up without the change only at its next retry, up
      to 10 minutes later, or not before a restart. That is the state a user
      is most likely in when they delete the database (#883).
    * A deletion while a setup attempt is in flight (a retry waiting on its
      connect, say) is kept until that attempt ends: the attempt read the
      subentries before the deletion, so whether it loads or fails, the entry
      reloads then. It is dropped if the entry ends up unloaded, or a watched
      subentry is added meanwhile (its flow reloads).

    The same signal is sent for every state change, including those of the
    reload this schedules, so only the change that removes a subentry counts:
    each entry's watched subentries at its last change are remembered.
    """
    last_seen: dict[str, frozenset[str]] = {
        entry.entry_id: _watched_subentry_ids(entry)
        for entry in hass.config_entries.async_entries(DOMAIN)
    }
    pending: set[str] = set()  # Deleted during a setup attempt still running.

    @callback
    def _on_entry_changed(change_type: ConfigEntryChange, entry: ConfigEntry) -> None:
        if entry.domain != DOMAIN:
            return
        entry_id = entry.entry_id
        if change_type == ConfigEntryChange.REMOVED:
            last_seen.pop(entry_id, None)
            pending.discard(entry_id)
            return
        current = _watched_subentry_ids(entry)
        previous = last_seen.get(entry_id)
        last_seen[entry_id] = current
        if change_type != ConfigEntryChange.UPDATED:
            return
        removed_now = previous is not None and bool(previous - current)
        if not removed_now and entry_id not in pending:
            return
        if not removed_now and previous is not None and current - previous:
            pending.discard(entry_id)  # Added meanwhile: its flow reloads.
            return
        if entry.state is ConfigEntryState.SETUP_IN_PROGRESS:
            pending.add(entry_id)
            return
        pending.discard(entry_id)
        if entry.state in _RELOAD_ON_DELETION_STATES:
            hass.config_entries.async_schedule_reload(entry_id)
        # Otherwise not loaded: the next setup reads the entry as it is now.

    async_dispatcher_connect(hass, SIGNAL_CONFIG_ENTRY_CHANGED, _on_entry_changed)
