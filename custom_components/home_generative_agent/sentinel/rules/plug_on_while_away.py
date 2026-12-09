"""Rule: plugs on the user's list are still on after everyone left."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING

from homeassistant.const import STATE_ON, STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.const import (
    RECOMMENDED_SENTINEL_AWAY_PLUG_DELAY_MIN as DEFAULT_DELAY_MIN,
)
from custom_components.home_generative_agent.sentinel.models import (
    SWITCHED_ON_AGAIN_EVIDENCE_KEY,
    AnomalyFinding,
    FindingAction,
    build_anomaly_id,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from datetime import datetime

    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
        SnapshotEntity,
    )

LOGGER = logging.getLogger(__name__)

# The most alerts a plug gets on one trip for being switched on again: a
# device's own timer (a thermostat cycling a heater) switches it the way a
# person does, and must not alert all trip (#789).
MAX_REALERTS_PER_TRIP = 2

_PLUG_DOMAIN = "switch"
_HOME = "home"
_NOT_KNOWN = frozenset({STATE_UNAVAILABLE, STATE_UNKNOWN})


class PlugOnWhileAwayRule:
    """
    Report listed plugs that are on once everyone has been away a while.

    The first rule whose finding names its own action: ``switch.turn_off`` on
    those plugs (#789). Sentinel runs it by itself only when automatic actions
    are on and every guardrail passes; otherwise the finding is an alert.

    One finding per area per run names every listed plug in that area that
    is on, so the plugs of a room are one alert (and one action), and each
    area's alert reaches the recipient the per-area notify map names for it.
    The engine's suppression holds this type by each plug's own cooldown, not
    the type cooldown, so several areas are not spaced 30 minutes apart.

    Nothing off the list is reported, an empty list (the default) turns
    the rule off, and entries that are not ``switch`` entities are ignored. A
    plug the user excluded for this rule is left out of the finding, not the
    whole finding dropped.

    A trip starts when every person is known to be away from home and ends
    when someone is home. The snapshot's ``people_home`` says who is home, so
    a person in a zone inside the home zone ("Garden") is home (#1140). A
    person who is ``unknown`` or ``unavailable`` pauses the trip: nothing is
    reported meanwhile, and the trip goes on once they are known to be away
    again, so a tracker blip does not start a new trip and a new alert. A
    home with no person entities is never known to be empty.

    The trip's start is the latest change among the person entities when the
    rule first sees the home empty: the last one to leave. After a Home
    Assistant restart that is the restart time, so the time away is a lower
    bound; the alert says "at least". A plug switched on after everyone left
    is reported like one left on: the home has been empty that long. A plug
    the user turned back on with the alert's Undo button is the exception: it
    is left alone until the trip ends (kept in memory, so a restart during
    the trip forgets it).

    A plug the dry run of automatic actions reported is not reported again
    on the same trip while the dry run is in force, as a plug Sentinel had
    really turned off could not be. It is reported again once its state has
    changed and it is on again (turned off and on, or lost and found), or on
    the next trip. Kept in memory too.

    A plug switched from off to on again after an alert about it went out
    on this trip is a new event: the finding names it with that change of
    state, so suppression lets it past the alert's pending prompt and the
    notifier and triage do not take it for a repeat. Only a switch from off,
    seen on the state event, that the engine cannot trace to an automation
    or script: a plug that drops off the network and comes back, or one
    still on through a restart, is the same event. A device's own timer
    looks like a person, so a plug gets at most MAX_REALERTS_PER_TRIP such
    alerts a trip. An alert that went out, or triage's judgement of the
    plugs, ends the event. Kept in memory too.
    """

    rule_id = "plug_on_while_away"
    requires: frozenset[str] = frozenset()
    cooldown_minutes = 0

    def __init__(
        self,
        plugs: Iterable[object] = (),
        delay_min: int = DEFAULT_DELAY_MIN,
        is_entity_excluded: Callable[[str, str], bool] | None = None,
        dry_run_in_force: Callable[[], bool] | None = None,
    ) -> None:
        """Keep the user's plug list and how long the home must be empty."""
        self.plugs: frozenset[str] = frozenset(
            plug.lower()
            for plug in plugs
            if isinstance(plug, str) and plug.lower().startswith(f"{_PLUG_DOMAIN}.")
        )
        self._delay = timedelta(minutes=max(0, delay_min))
        self._is_entity_excluded = is_entity_excluded
        self._dry_run_in_force = dry_run_in_force
        # When the current trip started, or None between trips.
        self._away_since: datetime | None = None
        # The latest time someone was seen home, from the engine's state
        # events: a return between two snapshots still ends the trip.
        self._home_seen_at: datetime | None = None
        # Who was seen home since the last trip started: the people whose
        # leaving starts the next one.
        self._seen_home: set[str] = set()
        # Plugs the user turned back on with Undo, left alone until the trip
        # ends: turning them off again would undo the user's own answer.
        self._left_on: set[str] = set()
        # Plugs the dry run said it would have turned off this trip, each with
        # the last change of state it was reported at: live execution would
        # have left them off, so they are not reported again until their
        # state has changed, or the trip ends.
        self._dry_run_reported: dict[str, str | None] = {}
        # Each plug's last change of state in the snapshot of the last run:
        # what a finding of that run was built from.
        self._seen_changed: dict[str, str | None] = {}
        # Each plug's last change of state when an alert about it last went
        # out this trip, and each plug's last switch from off to on: a plug
        # switched on again since its alert is a new event (#789).
        self._alerted_changed: dict[str, str | None] = {}
        self._switched_on: dict[str, datetime] = {}
        # How many alerts about each plug this trip were for a switch: at
        # most MAX_REALERTS_PER_TRIP, as a switch from a device's own timer
        # looks like a person's.
        self._realerts: dict[str, int] = {}
        self._seen_switched: set[str] = set()
        # The snapshot time of the last run, for the engine's wake-up.
        self.evaluated_at: datetime | None = None
        self._warned_no_people = False
        self._warned_untracked: set[str] = set()

    def note_home(self, at: datetime, entity_id: str | None = None) -> None:
        """
        Record that someone was home at *at*, ending a trip that began before.

        The engine calls this on the state event, so a person who comes home
        and leaves again between two runs, which no snapshot shows, still ends
        the trip: the next one starts when they left, and its wait with it.
        """
        # Never ahead of the clock: a time in the future would hold off every
        # snapshot until the clock caught up, with nothing said.
        at = min(dt_util.as_utc(at), dt_util.utcnow())
        if entity_id is not None:
            self._seen_home.add(entity_id)
        if self._home_seen_at is None or at > self._home_seen_at:
            self._home_seen_at = at
        if self._away_since is not None and self._away_since <= at:
            self._end_trip()

    def leave_on(self, entity_ids: Iterable[str]) -> None:
        """
        Leave these plugs alone until the trip ends (the user's Undo).

        Kept between trips too: after a reload the rule knows of no trip
        until its first run, and that run either starts the trip, with the
        plugs still left alone, or sees someone home and clears them.
        """
        self._left_on.update(entity_id.lower() for entity_id in entity_ids)

    def is_left_on(self, entity_id: str) -> bool:
        """Return True for a plug the user turned back on this trip."""
        return entity_id.lower() in self._left_on

    def note_dry_run(self, entity_ids: Iterable[str], away_since: str | None) -> None:
        """
        Record that the dry run reported these plugs on the trip *away_since*.

        Nothing is kept for a trip that has ended since the finding was built:
        the next trip reports the plug again.
        """
        started = self._away_since
        if started is not None and started.isoformat() == away_since:
            for entity_id in entity_ids:
                plug = entity_id.lower()
                if plug in self._seen_changed:
                    self._dry_run_reported[plug] = self._seen_changed[plug]

    def note_alerted(self, entity_ids: Iterable[str], away_since: str | None) -> None:
        """
        Record that an alert about these plugs went out on the trip *away_since*.

        With each plug's last change of state the finding was built from, so
        a later switch from off to on is told apart from the state alerted.
        """
        started = self._away_since
        if started is not None and started.isoformat() == away_since:
            for entity_id in entity_ids:
                plug = entity_id.lower()
                if plug in self._seen_changed:
                    if plug in self._seen_switched:
                        self._realerts[plug] = self._realerts.get(plug, 0) + 1
                    self._alerted_changed[plug] = self._seen_changed[plug]

    def forget_switch(self, entity_id: str) -> None:
        """Drop a plug's last switch: turned off, or on by an automation."""
        self._switched_on.pop(entity_id.lower(), None)

    def note_switched_on(self, entity_id: str, changed: datetime) -> None:
        """Record that a listed plug was switched from off to on at *changed*."""
        plug = entity_id.lower()
        if plug in self.plugs:
            self._switched_on[plug] = dt_util.as_utc(changed)

    def _switched_on_again(self, entity: SnapshotEntity) -> datetime | None:
        """
        Return when a plug was switched from off to on since its last alert.

        Later than the change of state the alert was built from, whatever
        came after: a plug that drops off the network and comes back after
        the switch is still switched on again. None when it was not.
        """
        plug = entity["entity_id"]
        switched = self._switched_on.get(plug)
        if (
            switched is None
            or plug not in self._alerted_changed
            or self._realerts.get(plug, 0) >= MAX_REALERTS_PER_TRIP
        ):
            return None
        changed = entity["last_changed"]
        current = dt_util.parse_datetime(changed) if changed else None
        if current is None or current.tzinfo is None:
            return None
        if switched > dt_util.as_utc(current):
            # Switched after this snapshot was taken: the next run sees it.
            return None
        alerted = self._alerted_changed[plug]
        parsed = dt_util.parse_datetime(alerted) if alerted else None
        if parsed is not None and parsed.tzinfo is not None:
            if switched <= dt_util.as_utc(parsed):
                return None
        elif alerted == entity["last_changed"]:
            # An alerted change that cannot be read: only a plug whose last
            # change is not the one alerted.
            return None
        return switched

    def _end_trip(self) -> None:
        self._away_since = None
        self._left_on.clear()
        self._dry_run_reported.clear()
        self._alerted_changed.clear()
        self._switched_on.clear()
        self._realerts.clear()
        self._seen_switched = set()

    @property
    def trip_start(self) -> datetime | None:
        """Return when the current trip started, or None between trips."""
        return self._away_since

    def due_at(self) -> datetime | None:
        """Return when the current trip reaches the delay, or None between trips."""
        if not self.plugs or self._away_since is None:
            return None
        return self._away_since + self._delay

    def evaluate(self, snapshot: FullStateSnapshot) -> list[AnomalyFinding]:
        """Return one finding for the listed plugs still on while away."""
        if not self.plugs:
            return []
        now = dt_util.as_utc(
            dt_util.parse_datetime(snapshot["derived"]["now"]) or dt_util.utcnow()
        )
        self.evaluated_at = now
        self._seen_changed = {
            entity["entity_id"]: entity["last_changed"]
            for entity in snapshot["entities"]
            if entity["entity_id"] in self.plugs
        }
        # The plugs this run's findings name as switched on again.
        self._seen_switched = set()
        if not self._known_empty(snapshot, now) or self._away_since is None:
            return []
        away = now - self._away_since
        if away < self._delay:
            return []

        # Read once per run: a raised level that runs out between two plugs
        # must not split one room's alert.
        in_force = self._dry_run_in_force is None or self._dry_run_in_force()
        on = sorted(
            (
                entity
                for entity in snapshot["entities"]
                if entity["entity_id"] in self.plugs
                and entity["state"] == STATE_ON
                and entity["entity_id"] not in self._left_on
                and not (in_force and self._dry_run_holds(entity))
                and not self._excluded(entity["entity_id"])
            ),
            key=lambda entity: entity["entity_id"],
        )
        by_area: dict[str | None, list[SnapshotEntity]] = {}
        for entity in on:
            by_area.setdefault(entity["area"] or None, []).append(entity)
        return [self._finding(group, away) for group in by_area.values()]

    def _known_empty(self, snapshot: FullStateSnapshot, now: datetime) -> bool:
        """
        Return True when everyone is known to be away, keeping the trip.

        Someone home, or no person entities at all, ends the trip. A person
        who is unknown or unavailable pauses it: False, the start kept.
        """
        people = [e for e in snapshot["entities"] if e["domain"] == "person"]
        if not people and not self._warned_no_people:
            self._warned_no_people = True
            LOGGER.warning(
                "Sentinel's plug rule watches %d plug(s) but the home has no "
                "person entities, so it can never tell that everyone is away.",
                len(self.plugs),
            )
        self._warn_untracked(people)
        states = {person["state"] for person in people}
        home = set(snapshot["derived"]["people_home"])
        if (
            not people
            or _HOME in states
            or any(person["entity_id"] in home for person in people)
        ):
            self._end_trip()
            self._seen_home.update(
                person["entity_id"]
                for person in people
                if person["state"] == _HOME or person["entity_id"] in home
            )
            if people and (self._home_seen_at is None or now > self._home_seen_at):
                # Someone can stop being home with no change of state (a
                # zone that reaches past the home zone), so the trip is
                # never dated before the last run that saw them home.
                self._home_seen_at = now
            return False
        if states & _NOT_KNOWN:
            return False
        home_seen = self._home_seen_at
        if home_seen is not None and now <= home_seen:
            # Taken before someone was seen home: it shows a trip that ended.
            return False
        if self._away_since is None:
            # The last to leave is among those seen home, when that is known:
            # someone already away who moves between zones dates nothing.
            leavers = [p for p in people if p["entity_id"] in self._seen_home]
            changed = _changes(leavers or people)
            start = min(now, max(changed, default=now))
            if home_seen is not None and (
                len(changed) < len(leavers or people) or min(changed) <= home_seen
            ):
                # Someone's state has not changed since they were last seen
                # home, so they left with no change of state, some time before
                # now: counted from now, the time away stays a lower bound.
                start = now
            self._away_since = start
            self._seen_home.clear()
        return True

    def _warn_untracked(self, people: list[SnapshotEntity]) -> None:
        """
        Say once that a person with no tracker keeps the rule from firing.

        Home Assistant holds such a person unknown for good, which pauses
        every trip: the rule would otherwise do nothing, with nothing logged.
        """
        for person in people:
            entity_id = person["entity_id"]
            if (
                person["state"] in _NOT_KNOWN
                and person["attributes"].get("device_trackers") == []
                and entity_id not in self._warned_untracked
            ):
                self._warned_untracked.add(entity_id)
                LOGGER.warning(
                    "Sentinel's plug rule cannot tell that everyone is away while "
                    "%s has no device tracker: give it one, or remove it.",
                    entity_id,
                )

    def _dry_run_holds(self, entity: SnapshotEntity) -> bool:
        """
        Return True for a plug the dry run reported and that has not changed.

        Read from the plug's own last change, not from state events: a plug
        off and on again between two runs has changed whichever run sees it.
        The caller applies it only while the dry run is in force: with the
        level lowered, or automatic actions stopped, the plug is a standing
        alert like any other.
        """
        entity_id = entity["entity_id"]
        return (
            entity_id in self._dry_run_reported
            and self._dry_run_reported[entity_id] == entity["last_changed"]
        )

    def _excluded(self, entity_id: str) -> bool:
        return bool(
            self._is_entity_excluded
            and self._is_entity_excluded(entity_id, self.rule_id)
        )

    def _finding(self, on: list[SnapshotEntity], away: timedelta) -> AnomalyFinding:
        entity_ids = [entity["entity_id"] for entity in on]
        away_since = self._away_since or dt_util.utcnow()
        areas = sorted({entity["area"] for entity in on if entity["area"]})
        evidence = {
            "entity_ids": entity_ids,
            # Not in the anomaly id: a renamed area is the same anomaly.
            "areas": areas,
            **({"area": areas[0]} if len(areas) == 1 else {}),
            "friendly_names": [
                entity["friendly_name"] or entity["entity_id"] for entity in on
            ],
            "away_min": int(away.total_seconds() / 60),
            "threshold_min": int(self._delay.total_seconds() / 60),
            "away_since": away_since.isoformat(),
        }
        switched = {
            entity["entity_id"]: at.isoformat()
            for entity in on
            if (at := self._switched_on_again(entity)) is not None
        }
        self._seen_switched.update(switched)
        if switched:
            # Not in the anomaly id: the same plugs on the same trip are the
            # same anomaly, and this is a new event of it (#789).
            evidence[SWITCHED_ON_AGAIN_EVIDENCE_KEY] = switched
        return AnomalyFinding(
            # One anomaly per set of plugs per trip: the minutes away change
            # every run, and a renamed area or plug is the same anomaly.
            anomaly_id=build_anomaly_id(
                self.rule_id,
                entity_ids,
                {"entity_ids": entity_ids, "away_since": evidence["away_since"]},
            ),
            type=self.rule_id,
            severity="medium",
            confidence=0.9,
            triggering_entities=entity_ids,
            evidence=evidence,
            suggested_actions=["turn_off_plug"],
            is_sensitive=False,
            actions=(FindingAction("switch.turn_off", tuple(entity_ids)),),
            standing_condition=True,
        )


def _changes(people: list[SnapshotEntity]) -> list[datetime]:
    """Return when each of these person entities last changed, where it parses."""
    return [
        dt_util.as_utc(parsed)
        for person in people
        if (parsed := dt_util.parse_datetime(person["last_changed"] or "")) is not None
    ]
