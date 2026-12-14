"""
Extend critical-action rules to the entities their ids miss (#773, #794).

A rule's ``entity_match`` is matched against the entity ids a call targets.
Three kinds of entity act like a matching one without carrying the word in
their own id:

* **An entity whose device class is the word.** A cover whose device class is
  ``garage`` but whose id is ``cover.msg100_abc`` opens a garage door. The
  device class must equal the word, so a rule for ``door`` does not reach
  device class ``garage``. The class the user set ("Show as") and the
  integration's own both count: a garage opener shown as a blind is held.
* **An entity named with the word.** A cover with no device class, id
  ``cover.shelly1_abc`` and name "Garage Door", which "open the garage door"
  finds by its name. The word, or its plural, must have no letter next to it
  in the friendly name, the registry or integration name, an alias, or the
  device's name: "Driveway Gates" and "Gate1" match ``gate``, "Indoor Blinds"
  does not match ``door``. A cover its integration classes as a window
  covering is not matched by name ("French Door Blinds"); a user's "Show as"
  does not turn the name match off. A word written like an id
  (``garage_door``) matches "Garage Door". Compound words ("GarageDoor")
  and names in other languages are not read; device class or a rule naming
  the id covers those.
* **A group holding a matching entity.** Opening ``cover.all_covers``, or a
  call on an old-style ``group.*``, acts on every member, the garage door
  included. Groups of groups are followed to any depth. A member matches by
  the ways above, or by the word anywhere in its id, as a direct call on it
  is matched (``cover.backdoor``, and so ``cover.outdoor_awning`` too). A member
  Home Assistant has not set up or registered yet could be anything, so its
  groups are held. A copy made for an old-style ``group.*`` keeps the rule's
  domain, so it holds ``cover.open_cover`` aimed at the group. A call in the
  ``group`` or ``homeassistant`` domain on it is not matched here: in an
  automation it is held as an unresolved target (``automation_pin``), and
  Home Assistant refuses HassTurnOn on it (the group domain has no turn_on).

A fourth way to the same door is the switch under it (#794). A ``switch_as_x``
cover, valve or lock is a switch wrapped as one: opening it or unlocking it
switches the relay. So a rule that holds such a cover or valve, or unlocking
such a lock, also holds calls on the relay, on any group holding it, on the
members of a switch group it wraps, and on any other wrapper of any of those
(a second cover, a light). An entity in the relay's domain that is not set up
or whose members cannot be read is held too, as ``reach`` holds one. For a
cover or valve every call on the relay is held: a momentary relay moves the
door whichever way it is switched, and the wrapper's invert option says
nothing of the wiring. For a lock only the unlocking direction (on, or off
when inverted) and ``toggle`` are held.
The relay is read from the wrapper's config entry, whether or not the wrapper
is enabled: disabling it does not disconnect the relay.

A template cover or lock is the same kind of wrapper when its actions drive
other entities (#780): a template garage cover whose ``open_cover`` switches
``switch.garage_relay``. Every entity its actions target (a cover's every
movement, a lock's unlocking and opening), read as ``template_actions``
reads a call's targets, is held for every call, like the relay under a
switch_as_x cover; a script or template entity among them is followed into
its own actions for the relay-like entities it drives. That can hold more
than the relay: a garage cover whose open action also turns on the garage
light holds the light too. Only a loaded template entity is read; templated
targets are not followed, though the template entity itself stays held.

A rule for alarm panels without a code (``CRITICAL_RULE_PANEL_WITHOUT_CODE``,
#1055) is replaced by one copy per panel a call can disarm without knowing its
code (``panels_without_code``); with no such panel it holds nothing.

``expand_critical_rules`` adds, for each such entity, a copy of the rule that
matches that entity id exactly (``CRITICAL_RULE_EXACT_ENTITY``). Every screen
downstream (the tool-call gate, intents, scripts, scenes, ``add_automation``)
matches on entity ids through ``rule_entity_matches``, so each one holds the
call without knowing why the entity counts, and ``cover.a`` being a garage
door does not hold ``cover.awning``.

Every check counts entities that are not loaded or not available, because an
automation the agent writes runs later. An entity only in the entity registry
is read from it. One not set up yet (no state, or the placeholder Home
Assistant restores at startup) in the rule's domain is held unless its
integration classes it as a window covering, since it could be a group whose
members cannot be seen yet; a disabled one is not, since it cannot run. An
entity that cannot be read is held the same way and logged, so one bad entity
does not fail every call.

A group's members are read from its state (``entity_id``, or
``group_entities`` for MQTT and ZHA groups, which Home Assistant writes even
while the group is unavailable), else from the group helper's config entry. A
group helper whose members cannot be read is held. Membership and device
class are read when the check runs: a member added to a group after an
automation is written is not checked again.

The security audit reads the same index through ``audit_reach`` (#793): the
entities the index knows to be sensitive that their snapshot state does not
show, the groups holding a sensitive entity, and the groups it could not read
in full. It reports where the PIN gates, so it follows only the groups whose
member list Home Assistant wrote itself (a group helper, or a ZHA or MQTT
group publishing ``group_entities``) in the member's domain: a voice
assistant drives an old-style ``group.*`` through ``homeassistant.turn_on``,
which skips covers and locks, and an ``entity_id`` attribute on anything else
is a reference. It also follows the relay a sensitive cover or lock is driven
through (#898), with a walk of its own (``_audit_relay_reach``): the PIN's
``relay_reach`` holds every reference and every unknown entity, which here
would report a status light whose attributes name the relay as opening the
garage. A template's side effects (a light it also turns on) are not relays.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from homeassistant.const import (
    ATTR_DEVICE_CLASS,
    ATTR_ENTITY_ID,
    ATTR_FRIENDLY_NAME,
    ATTR_RESTORED,
    CONF_ENTITIES,
    STATE_UNAVAILABLE,
)
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er

from .helpers import (
    CRITICAL_RULE_EXACT_ENTITY,
    CRITICAL_RULE_PANEL_WITHOUT_CODE,
    CRITICAL_RULE_REGISTRY_ID,
)
from .template_actions import (
    RELAY_DOMAINS,
    action_scripts,
    driven_entities,
    template_entities,
)

LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping

    from homeassistant.core import HomeAssistant, State

# MQTT and ZHA group entities list their members here. It is a capability
# attribute, which Home Assistant writes even while the entity is unavailable.
_ATTR_GROUP_ENTITIES = "group_entities"
# The integration whose entities are group helpers (cover, light, ... groups).
_GROUP_PLATFORM = "group"
# Who is reading the index: the PIN gate logs an unreadable entity with its
# traceback (it is held); the audit reads every cycle, so it logs once.
_PIN_PURPOSE = "Critical Action PIN"
_AUDIT_PURPOSE = "Security audit"
_LOGGED_UNREADABLE: set[tuple[str, str, str]] = set()
# Scenes and scripts list the entities they set in `entity_id` too, but they
# are opened and screened by `indirect_pin`, not followed as groups here.
_NOT_GROUP_DOMAINS = ("script.", "scene.")
# Characters a name or a rule's word may use between words.
_SEPARATORS = re.compile(r"[_\-]+")
# The integration that wraps a switch as a cover, lock and so on, and the
# option keys of its config entry. Read as strings: importing the component
# would make it a dependency.
_SWITCH_AS_X = "switch_as_x"
_WRAPPED_ENTITY = "entity_id"
_WRAPPED_INVERT = "invert"
# The services that open a cover or valve or unlock a lock, per domain: a rule
# holding one of these holds the relay under a wrapper of that domain.
_OPENING_SERVICES: dict[str, frozenset[str]] = {
    "cover": frozenset({"open_cover", "open", "toggle", "set_cover_position"}),
    "valve": frozenset({"open_valve", "open", "toggle", "set_valve_position"}),
    "lock": frozenset({"unlock", "open", "toggle"}),
}
# Wrapper domains whose relay is held both ways (see the module docstring),
# and the services that move such a wrapper either way.
_EVERY_RELAY_CALL = frozenset({"cover", "valve"})
_MOVING_SERVICES: dict[str, frozenset[str]] = {
    "cover": _OPENING_SERVICES["cover"]
    | frozenset({"close_cover", "close", "stop_cover"}),
    "valve": _OPENING_SERVICES["valve"]
    | frozenset({"close_valve", "close", "stop_valve"}),
}


def read_switch_wrappers(
    hass: HomeAssistant, problems: list[str] | None = None
) -> dict[str, tuple[str, bool]]:
    """
    Return every switch_as_x wrapper -> (the switch it wraps, inverted).

    Disabled wrappers count: the relay still works. An entry that cannot be
    read is skipped: logged for the PIN, or added to ``problems`` when the
    caller (the security audit) reports it itself.
    """
    config_entries = getattr(hass, "config_entries", None)
    entries = config_entries.async_entries(_SWITCH_AS_X) if config_entries else []
    if not entries:
        return {}
    registry = er.async_get(hass)
    wrapped: dict[str, tuple[str, bool]] = {}
    for config_entry in entries:
        try:
            switch_id = er.async_resolve_entity_id(
                registry, str(config_entry.options.get(_WRAPPED_ENTITY) or "")
            )
            invert = bool(config_entry.options.get(_WRAPPED_INVERT))
            wrappers = [
                entry.entity_id
                for entry in er.async_entries_for_config_entry(
                    registry, config_entry.entry_id
                )
            ]
        except Exception as err:
            # One bad entry must not fail every guarded call in the house.
            # Nothing here raises for a well-formed entry (an unknown id
            # resolves to None), so this is not a way past the gate.
            if problems is not None:
                problems.append(
                    f"switch_as_x entry {config_entry.entry_id} ({type(err).__name__})"
                )
                continue
            LOGGER.exception(
                "Critical Action PIN: could not read switch_as_x entry %s",
                config_entry.entry_id,
            )
            continue
        if not switch_id:
            continue
        for wrapper in wrappers:
            wrapped[wrapper.lower()] = (switch_id.lower(), invert)
    return wrapped


# The action scripts of a template entity that move it the guarded way: every
# movement of a cover, the unlocking ones of a lock.
_TEMPLATE_DRIVING_ACTIONS: dict[str, frozenset[str] | None] = {
    "cover": None,
    "lock": frozenset({"unlock", "open"}),
}


def read_template_drives(
    hass: HomeAssistant, problems: list[str] | None = None
) -> dict[str, set[str]]:
    """
    Return every template cover or lock -> the entities its actions drive.

    See the module docstring. An entity whose actions cannot be read is
    skipped, the template entity itself still held by the rules: logged for
    the PIN, or added to ``problems`` when the caller (the security audit)
    reports it itself.
    """
    drives: dict[str, set[str]] = {}
    for domain, keys in _TEMPLATE_DRIVING_ACTIONS.items():
        for entity in template_entities(hass, domain):
            entity_id = str(getattr(entity, "entity_id", "") or "").lower()
            if not entity_id:
                continue
            if problems is not None and not isinstance(
                getattr(entity, "_action_scripts", None), dict
            ):
                problems.append(f"the actions of {entity_id}")
                continue
            scripts = action_scripts(entity, entity_id)
            if scripts is None:
                continue
            inner: list[str] | None = [] if problems is not None else None
            try:
                driven = driven_entities(
                    hass,
                    [
                        getattr(script, "sequence", None)
                        for key, script in scripts.items()
                        if keys is None or key in keys
                    ],
                    inner,
                )
            except Exception as err:
                if problems is not None:
                    problems.append(
                        f"the actions of {entity_id} ({type(err).__name__})"
                    )
                    continue
                LOGGER.exception(
                    "Critical Action PIN: could not read the actions of %s", entity_id
                )
                continue
            if inner and problems is not None:
                problems.append(
                    f"the actions of {entity_id} ({'; '.join(sorted(set(inner)))})"
                )
            driven.discard(entity_id)
            if driven:
                drives[entity_id] = driven
    return drives


# Cover device classes that say the cover is a window covering. Its name is
# not read for the word: "French Door Blinds" is not a door. `shutter` is not
# here, since roller garage doors are often classed so.
_WINDOW_COVERINGS = frozenset({"awning", "blind", "curtain", "shade", "window"})


def _text_list(value: object) -> list[str]:
    """Return the strings in a list attribute, lowercased, or none."""
    if not isinstance(value, (list, tuple, set)):
        return []
    items = cast("Iterable[object]", value)
    return [item.lower() for item in items if isinstance(item, str)]


def _plain(text: str) -> str:
    """Return text lowercased with `_` and `-` read as spaces."""
    return _SEPARATORS.sub(" ", text.lower())


class _EntityIndex:
    """Every entity's names, device classes and group membership, read once."""

    def __init__(
        self,
        hass: HomeAssistant,
        wrapped: dict[str, tuple[str, bool]] | None = None,
        drives: dict[str, set[str]] | None = None,
        *,
        purpose: str = _PIN_PURPOSE,
    ) -> None:
        self._hass = hass
        self._purpose = purpose
        registry = er.async_get(hass)
        self._devices = dr.async_get(hass)
        # Every class an entity has been given: the one HA reports, the one
        # the user set ("Show as") and the integration's own. A garage opener
        # shown as a blind is still a garage opener. Keyed by every entity the
        # index knows, so its keys are also the "known" set.
        self.classes: dict[str, set[str]] = {}
        self.names: dict[str, list[str]] = {}
        self.members: dict[str, list[str]] = {}
        self.unreadable_groups: set[str] = set()
        self.unknown: set[str] = set()
        # Entities whose read raised: held by the PIN, named by the audit.
        self.unreadable: set[str] = set()
        # Registry entries disabled by the user or an integration: held by
        # the PIN (an automation may run after one is enabled), skipped by
        # the audit (no assistant can reach one).
        self.disabled: set[str] = set()
        # Groups whose member list Home Assistant wrote itself: a group helper
        # (platform ``group``), or an integration group (ZHA, MQTT) publishing
        # ``group_entities``, which MQTT blocks from a device's own JSON
        # attributes. An old-style ``group.*`` is here too, since its platform
        # name is its domain: the audit keeps it out by requiring the member's
        # own domain (`_audit_holders`).
        self.ha_groups: set[str] = set()
        for state in hass.states.async_all():
            entity_id = state.entity_id.lower()
            self._read(entity_id, registry.async_get(entity_id), state)
        for entry in registry.entities.values():
            if entry.entity_id not in self.classes:
                self._read(entry.entity_id, entry, None)
        # Member -> the groups holding it, so a match climbs to every group
        # holding it in one pass, however deep the nesting.
        self.holders: dict[str, set[str]] = {}
        for group_id, group_members in self.members.items():
            for member in group_members:
                self.holders.setdefault(member, set()).add(group_id)
        # A switch_as_x cover, valve or lock -> (the switch it wraps, inverted),
        # and each wrapped switch -> its wrappers.
        self.wrapped = read_switch_wrappers(hass) if wrapped is None else wrapped
        self._relay_switches: dict[tuple[str, bool], set[str]] = {}
        self.wrappers_of: dict[str, set[str]] = {}
        for wrapper, (switch_id, _invert) in self.wrapped.items():
            self.wrappers_of.setdefault(switch_id, set()).add(wrapper)
        # A template cover or lock -> the entities its actions drive (#780).
        self.drives = read_template_drives(hass) if drives is None else drives
        for wrapper, driven in self.drives.items():
            for entity_id in driven:
                self.wrappers_of.setdefault(entity_id, set()).add(wrapper)

    def climb(self, entity_ids: Iterable[str]) -> set[str]:
        """Return ``entity_ids`` and every group holding one, however deep."""
        found = set(entity_ids)
        pending = list(found)
        while pending:
            for group_id in self.holders.get(pending.pop(), ()):
                if group_id not in found:
                    found.add(group_id)
                    pending.append(group_id)
        return found

    def relay_reach(
        self, switch_id: str, wrapper: str, *, fail_closed: bool = True
    ) -> tuple[set[str], set[str]]:
        """
        Return what reaches the relay under ``wrapper``: switches, other wrappers.

        The relay and the members of a switch group it is; every group holding
        any of them; and, with ``fail_closed``, any entity in the relay's
        domain that is not set up or whose members cannot be read, as
        ``reach`` holds one. Then every other switch_as_x wrapper of any of
        those, and the groups holding one, plus (with ``fail_closed``) any
        entity in such a wrapper's domain that is not set up or unreadable:
        a light group that is offline could hold a light wrapper of the
        relay (#804). Not ``wrapper`` itself, nor a group holding only it:
        closing "All Covers" is not a call on the relay.
        """
        key = (switch_id, fail_closed)
        switches = self._relay_switches.get(key)
        if switches is None:
            domain = switch_id.split(".", 1)[0]
            switches = self.climb(self.descend(switch_id))
            if fail_closed:
                switches |= {
                    entity_id
                    for entity_id in self.unknown | self.unreadable_groups
                    if entity_id.split(".", 1)[0] == domain
                }
            self._relay_switches[key] = switches
        others = {
            other
            for held in switches
            for other in self.wrappers_of.get(held, ())
            if other != wrapper
        }
        if fail_closed:
            wrapper_domains = {other.split(".", 1)[0] for other in others}
            others |= {
                entity_id
                for entity_id in self.unknown | self.unreadable_groups
                if entity_id.split(".", 1)[0] in wrapper_domains
                and entity_id != wrapper
            }
        return set(switches), self.climb(others)

    def descend(self, entity_id: str) -> set[str]:
        """Return ``entity_id`` and every member of it, if it is a group."""
        found = {entity_id}
        pending = [entity_id]
        while pending:
            for member in self.members.get(pending.pop(), ()):
                if member not in found:
                    found.add(member)
                    pending.append(member)
        return found

    def _read(
        self, entity_id: str, entry: er.RegistryEntry | None, state: State | None
    ) -> None:
        """Add one entity; one that cannot be read is held, not the whole call."""
        # Read before anything that can raise: the audit must skip a disabled
        # entity even when the rest of it cannot be read.
        if entry is not None and entry.disabled:
            self.disabled.add(entity_id)
        try:
            self._add(entity_id, entry, state)
        except Exception as err:  # noqa: BLE001 - one bad entity must not fail the read
            self._log_unreadable(entity_id, err)
            self.classes.setdefault(entity_id, set())
            self.names.setdefault(entity_id, [])
            self.unknown.add(entity_id)
            self.unreadable.add(entity_id)

    def _log_unreadable(self, entity_id: str, err: Exception) -> None:
        """Log an unreadable entity: a traceback for the PIN, once for the audit."""
        if self._purpose == _PIN_PURPOSE:
            # Without this, one bad entity fails every guarded call in the
            # house. It is held instead: it could be anything.
            LOGGER.error(
                "Critical Action PIN: could not read %s; it is held",
                entity_id,
                exc_info=err,
            )
            return
        # The audit builds the index every cycle, so a persistently broken
        # entity would otherwise log a traceback every few minutes.
        key = (self._purpose, entity_id, type(err).__name__)
        if key in _LOGGED_UNREADABLE:
            return
        _LOGGED_UNREADABLE.add(key)
        LOGGER.warning(
            "%s: could not read %s (%s: %s); its class, name and members are unknown",
            self._purpose,
            entity_id,
            type(err).__name__,
            err,
        )

    def _add(
        self, entity_id: str, entry: er.RegistryEntry | None, state: State | None
    ) -> None:
        attributes: Mapping[str, Any] = state.attributes if state is not None else {}
        reported = attributes.get(ATTR_DEVICE_CLASS)
        given: list[object] = [reported]
        if entry is not None:
            given += [entry.device_class, entry.original_device_class]
        self.classes[entity_id] = {c.lower() for c in given if isinstance(c, str)}
        # The integration's own class, not the user's "Show as" or YAML
        # `customize`: only it can say the entity is a window covering, so a
        # garage door relay shown as a blind keeps its name match. With no
        # registry entry it is read from the loaded entity; unknown, the name
        # is read.
        own = (
            entry.original_device_class
            if entry is not None
            else getattr(self._loaded_entity(entity_id), "device_class", None)
        )
        window_covering = isinstance(own, str) and own.lower() in _WINDOW_COVERINGS
        names: list[object] = [attributes.get(ATTR_FRIENDLY_NAME)]
        if entry is not None:
            names += [entry.name, entry.original_name, *entry.aliases]
            if entry.device_id and (device := self._devices.async_get(entry.device_id)):
                # An entity named by its device ("Garage Door") has no name
                # of its own in the registry.
                names += [device.name_by_user, device.name]
        self.names[entity_id] = (
            []
            if window_covering
            else [_plain(name) for name in names if isinstance(name, str)]
        )
        not_loaded = state is None or bool(attributes.get(ATTR_RESTORED))
        if (
            not_loaded
            and not window_covering
            and not (entry is not None and entry.disabled)
        ):
            # Not loaded (no state, or the placeholder Home Assistant restores
            # at startup), so its members cannot be seen: unless its
            # integration says it is a window covering, it could be a group
            # (an MQTT group classed shutter, say). A disabled entity cannot
            # run, so it is not held.
            self.unknown.add(entity_id)
        if entity_id.startswith(_NOT_GROUP_DOMAINS):
            return
        listed = _text_list(attributes.get(ATTR_ENTITY_ID))
        published = _text_list(attributes.get(_ATTR_GROUP_ENTITIES))
        members = listed or published
        is_helper = self._platform(entity_id, entry) == _GROUP_PLATFORM
        if is_helper or published:
            self.ha_groups.add(entity_id)
        if not members and is_helper:
            # An unavailable group helper writes no member list.
            members, complete = self._helper_members(entity_id, entry)
            if not members or not complete:
                # A member it names by an id the registry does not know
                # could be the relay (#804): fail closed.
                self.unreadable_groups.add(entity_id)
        if members:
            self.members[entity_id] = members

    def _platform(self, entity_id: str, entry: er.RegistryEntry | None) -> str | None:
        """Return the integration of an entity, registered or only loaded."""
        if entry is not None:
            return entry.platform
        entity = self._loaded_entity(entity_id)
        platform = getattr(getattr(entity, "platform", None), "platform_name", None)
        return platform if isinstance(platform, str) else None

    def _loaded_entity(self, entity_id: str) -> object | None:
        """Return the entity object of a loaded entity with no registry entry."""
        # A YAML entity with no unique id has no registry entry. Its domain's
        # EntityComponent is stored in `hass.data` under the domain (the
        # component's DATA_COMPONENT key equals it) and holds the entity.
        component = self._hass.data.get(entity_id.split(".", 1)[0])
        get_entity = getattr(component, "get_entity", None)
        return get_entity(entity_id) if callable(get_entity) else None

    def _helper_members(
        self, entity_id: str, entry: er.RegistryEntry | None
    ) -> tuple[list[str], bool]:
        """
        Return the members a group helper lists, and whether all are known.

        From its config entry, which may list a member by its registry id,
        resolved to its entity id: unresolved, a hidden relay listed that way
        was not seen as a member, and an area call reaching the group skipped
        it (#804). A YAML group has no config entry: while it is unavailable
        its state carries no member list, but the loaded entity keeps it
        (Home Assistant's ``GroupEntity._entity_ids``), so a hub outage does
        not empty the group (#793).
        """
        if entry is None or entry.config_entry_id is None:
            loaded = _text_list(
                getattr(self._loaded_entity(entity_id), "_entity_ids", None)
            )
            return loaded, bool(loaded)
        config_entry = self._hass.config_entries.async_get_entry(entry.config_entry_id)
        if config_entry is None:
            return [], False
        registry = er.async_get(self._hass)
        members: list[str] = []
        complete = True
        for listed in _text_list(config_entry.options.get(CONF_ENTITIES)):
            resolved = er.async_resolve_entity_id(registry, listed)
            if resolved is None:
                complete = False
                continue
            members.append(resolved.lower())
        return members, complete

    def reach(self, domain: str, match: str) -> set[str]:
        """Return every entity a rule on ``domain`` with this match reaches."""
        # A word with no letter next to it: "Gate1" and "Barn Doors" match,
        # "Gatekeeper" and "Indoor" do not.
        word = _word_pattern(match)
        # An id is read as the rule reads a direct call's target: the word
        # anywhere in it. `cover.backdoor` is held when opened directly, so a
        # group holding it is held too.

        def in_domain(entity_id: str) -> bool:
            return not domain or entity_id.split(".", 1)[0] == domain

        matched = {
            entity_id
            for entity_id in self.classes
            if in_domain(entity_id)
            and (
                match in entity_id
                or match in self.classes[entity_id]
                or any(word.search(name) for name in self.names[entity_id])
            )
        }
        # A member no state or registry entry describes (its integration not
        # set up yet) could be anything a group in the domain could hold.
        matched |= {
            member
            for member in self.holders
            if member not in self.classes and in_domain(member)
        }
        # A group helper whose members cannot be read could hold anything; an
        # entity not loaded (not disabled, and not a window covering by its
        # integration's class) could be such a group; and one that could not
        # be read could be anything.
        matched |= {
            entity_id
            for entity_id in self.unreadable_groups | self.unknown
            if in_domain(entity_id)
        }
        return self.climb(matched)


@dataclass(frozen=True)
class AuditReach:
    """What the security audit learns from the entity index (#793)."""

    # Entities the index knows to be sensitive that their snapshot state does
    # not show: a cover classed or named as an entry only in the registry
    # (the integration's class under a user's "Show as", an alias), and a
    # lock or alarm panel present only in the registry. Not already seeds,
    # not disabled.
    sensitive: list[str] = field(default_factory=list)
    # Group helper -> the sensitive entities it holds, at any depth.
    groups: dict[str, list[str]] = field(default_factory=dict)
    # Group helpers whose members could not all be read: reported with the
    # members that could be, so what they hold may be incomplete.
    unreadable_groups: list[str] = field(default_factory=list)
    # Entities whose read raised, in a sensitive domain: not followed.
    unreadable: list[str] = field(default_factory=list)
    # Relay -> the sensitive entities it moves (#898): the switch under a
    # switch_as_x cover or lock, the members of a switch group it is, the
    # groups holding them, another wrapper of the same switch, and what a
    # template cover's or lock's actions drive. Not a sensitive entity or a
    # group already listed, nor a disabled one.
    relays: dict[str, list[str]] = field(default_factory=dict)
    # What could not be read to find relays (a switch_as_x entry, a template
    # entity's actions): the relays under them are not reported.
    unread_relays: list[str] = field(default_factory=list)


def audit_reach(
    hass: HomeAssistant,
    entity_ids: Iterable[str],
    *,
    cover_classes: Collection[str],
    sensitive_domains: Collection[str],
) -> AuditReach:
    """
    Return what the security audit reaches from the sensitive ``entity_ids``.

    Membership is read as the Critical Action PIN reads it: a group's state,
    ``group_entities`` for a ZHA or MQTT group, or a helper's config entry or
    loaded entity while it is unavailable, to any depth. This read reports
    where the PIN gates, so it differs from the PIN in four ways. An entity
    counts by any class, name or id word the index knows for it, so a garage
    opener shown as a blind, or aliased "Garage Door", is in ``sensitive``,
    and so is a lock or alarm panel present only in the registry. Only a
    group whose member list Home Assistant wrote itself, in the member's own
    domain, is followed (a cover group holding covers, a lock group holding
    locks): an old-style ``group.*`` is not, because every voice path drives
    it through ``homeassistant.turn_on``, which skips covers and locks, and
    ``homeassistant.toggle``, which would reach a cover, has no Assist
    sentences and is not an Assist LLM tool (pinned by a test); and an
    ``entity_id`` attribute on anything else is a reference, not a group. A
    disabled entity is skipped, since no assistant can reach it. A group whose
    members cannot all be read, or that lists a member Home Assistant does not
    know, is reported with the members that could be read and named in
    ``unreadable_groups``, not held. A seed is never listed as holding
    another. The relays a sensitive cover or lock is driven through are
    followed as the PIN follows them (``relay_reach``), so an exposed
    ``switch.garage_relay`` under a garage cover is reported (#898); unlike
    the PIN, an entity not set up or unreadable is not taken for one.
    """
    # Read for the audit: a problem is reported in the audit's notes and
    # logged once, not as a PIN hold with a traceback every cycle.
    unread: list[str] = []
    wrapped = read_switch_wrappers(hass, unread)
    drives = read_template_drives(hass, unread)
    for text in unread:
        key = (_AUDIT_PURPOSE, "relays", text)
        if key not in _LOGGED_UNREADABLE:
            _LOGGED_UNREADABLE.add(key)
            LOGGER.warning(
                "%s: could not read %s; the relays under it are not reported",
                _AUDIT_PURPOSE,
                text,
            )
    index = _EntityIndex(hass, wrapped, drives, purpose=_AUDIT_PURPOSE)
    wanted = {entity_id.lower() for entity_id in entity_ids}
    classes = {c.lower() for c in cover_classes}
    words = [_word_pattern(word) for word in cover_classes]
    always = {domain.lower() for domain in sensitive_domains}

    def is_sensitive(entity_id: str) -> bool:
        domain = _domain(entity_id)
        if domain in always:
            return True
        if domain != "cover":
            return False
        # .get: a template wrapper can be listed before its first state is
        # written, and so be in neither (#898 review).
        if not index.classes.get(entity_id, set()).isdisjoint(classes):
            return True
        texts = [_plain(entity_id), *index.names.get(entity_id, [])]
        return any(word.search(text) for text in texts for word in words)

    sensitive = sorted(
        entity_id
        for entity_id in index.classes
        if entity_id not in wanted
        and entity_id not in index.disabled
        and is_sensitive(entity_id)
    )
    seeds = wanted | set(sensitive)
    held: dict[str, set[str]] = {}
    for entity_id in seeds:
        for group_id in _audit_holders(index, entity_id):
            if group_id not in seeds:
                held.setdefault(group_id, set()).add(entity_id)
    domains = always | {"cover"}

    def named(entity_ids: Iterable[str]) -> list[str]:
        return sorted(
            entity_id
            for entity_id in entity_ids
            if entity_id not in index.disabled and _domain(entity_id) in domains
        )

    # A group listing a member Home Assistant knows nothing about (a YAML id
    # with no state and no registry entry) may hold more than it shows, and
    # so may one holding a member of its own domain that is not loaded or
    # could not be read, since that member could be a group itself (#899).
    unseen = index.unknown | index.unreadable
    partial = index.unreadable_groups | {
        group_id
        for group_id in index.ha_groups
        if any(
            member not in index.classes
            or (member in unseen and _domain(member) == _domain(group_id))
            for member in index.members.get(group_id, ())
        )
    }
    # Every group holding a partly read group may hold what it could not show.
    partial |= {
        holder
        for group_id in list(partial)
        for holder in _audit_holders(index, group_id)
    }
    # What moves a sensitive wrapper through its relay (#898). A disabled
    # wrapper counts: disabling it does not disconnect the relay, which still
    # opens the door. Only what can move it by voice is reported.
    relays: dict[str, set[str]] = {}
    for wrapper, relay in _relay_pairs(index):
        # A disabled relay is not reported, but a switch group it is still has
        # live members that open the door: the walk goes through it.
        if not (wrapper in wanted or is_sensitive(wrapper)):
            continue
        if wrapper in index.drives and _domain(relay) not in RELAY_DOMAINS:
            # A template's side effect (the light it also turns on) does not
            # move the door; the PIN holds it anyway, the audit does not
            # report it.
            continue
        for entity_id in _audit_relay_reach(index, relay, wrapper):
            if entity_id not in seeds and entity_id not in index.disabled:
                relays.setdefault(entity_id, set()).add(wrapper)
    return AuditReach(
        sensitive=sensitive,
        groups={
            group_id: sorted(members) for group_id, members in sorted(held.items())
        },
        unreadable_groups=named(partial & index.ha_groups),
        unreadable=named(index.unreadable),
        unread_relays=sorted(set(unread)),
        relays={
            entity_id: sorted(moved) for entity_id, moved in sorted(relays.items())
        },
    )


# The domains Assist and the voice assistants drive an old-style ``group.*``
# without reaching: they turn it on and off with ``homeassistant.turn_on``
# and ``turn_off``, which skip covers, locks and valves.
# Buttons have no turn_on either: a group cannot press one.
_TURN_ON_SKIPS = frozenset({"cover", "lock", "valve", "button", "input_button"})


def _audit_voice_holders(index: _EntityIndex, entity_id: str) -> set[str]:
    """
    Return the groups that drive ``entity_id`` when one is turned on, any depth.

    A group Home Assistant wrote the member list of, in the member's domain,
    and an old-style ``group.*`` unless the member is in ``_TURN_ON_SKIPS``.
    Not anything else with an ``entity_id`` attribute: that is a reference.
    """
    found: set[str] = set()
    pending = [entity_id]
    while pending:
        member = pending.pop()
        for group_id in index.holders.get(member, ()):
            if (
                group_id in found
                or group_id not in index.ha_groups
                or group_id in index.disabled
            ):
                continue
            group_domain = _domain(group_id)
            if group_domain == "group":
                if _domain(member) in _TURN_ON_SKIPS:
                    continue
            elif group_domain != _domain(member):
                continue
            found.add(group_id)
            pending.append(group_id)
    return found


def _audit_relay_reach(index: _EntityIndex, relay: str, wrapper: str) -> set[str]:
    """
    Return what moves ``wrapper`` by voice through ``relay``, for the audit.

    The relay; the members of a group it is (a disabled group's too: its
    members still switch); what a switch_as_x wrapper or a template entity
    among those drives in turn (a template garage cover opening another
    switch_as_x cover reaches the switch under it); the groups driving any
    of them; and every other wrapper of any of them with the groups driving
    it. Not ``wrapper`` itself, nor a group reached only through it. Narrower
    than the PIN's ``relay_reach``: only real groups, no references, nothing
    unknown. Disabled entities are walked through and filtered by the caller.
    """
    switches = {relay}
    pending = [relay]
    while pending:
        entity_id = pending.pop()
        below: set[str] = set()
        if entity_id in index.ha_groups:
            below |= {
                member
                for member in index.members.get(entity_id, ())
                if _domain(member) == _domain(entity_id)
                or (
                    _domain(entity_id) == "group"
                    and _domain(member) not in _TURN_ON_SKIPS
                )
            }
        if entity_id != wrapper and entity_id in index.wrapped:
            below.add(index.wrapped[entity_id][0])
        if entity_id != wrapper:
            below |= {
                driven
                for driven in index.drives.get(entity_id, ())
                if _domain(driven) in RELAY_DOMAINS
            }
        for member in below - switches:
            switches.add(member)
            pending.append(member)
    for entity_id in list(switches):
        if entity_id not in index.disabled:
            switches |= _audit_voice_holders(index, entity_id)
    # Up from every live one: the wrappers and template entities driving it,
    # then whatever drives those in turn, to any depth. Not through a
    # disabled entity, which no wrapper can switch.
    found = set(switches)
    pending = [e for e in switches if e not in index.disabled]
    while pending:
        entity_id = pending.pop()
        for other in index.wrappers_of.get(entity_id, ()):
            if other == wrapper or other in index.disabled or other in found:
                continue
            found.add(other)
            found |= _audit_voice_holders(index, other)
            pending.append(other)
    return found


def _relay_pairs(index: _EntityIndex) -> list[tuple[str, str]]:
    """
    Return (wrapper, relay) for every wrapper a relay moves.

    A switch_as_x wrapper and the switch it wraps; a template cover or lock
    and each entity its actions drive.
    """
    return [
        (wrapper, switch_id) for wrapper, (switch_id, _invert) in index.wrapped.items()
    ] + [
        (wrapper, entity_id)
        for wrapper, driven in index.drives.items()
        for entity_id in driven
    ]


def _word_pattern(word: str) -> re.Pattern[str]:
    """Return the PIN's name match for ``word``: whole word, plural allowed."""
    return re.compile(rf"(?<![a-z]){re.escape(_plain(word))}(?:e?s)?(?![a-z])")


def _audit_holders(index: _EntityIndex, entity_id: str) -> set[str]:
    """Return the groups holding ``entity_id``, however deep, in its own domain."""
    found: set[str] = set()
    pending = [entity_id]
    while pending:
        member = pending.pop()
        for group_id in index.holders.get(member, ()):
            if group_id in found or group_id in index.disabled:
                continue
            # A group Home Assistant wrote the member list of, in the member's
            # own domain, is one a voice assistant opens or unlocks through.
            # The domain check is what keeps an old-style group.* out (its
            # platform name is its domain, so it is in ha_groups): see
            # audit_reach for why it is no voice path to a cover or lock.
            if group_id not in index.ha_groups or _domain(group_id) != _domain(member):
                continue
            found.add(group_id)
            pending.append(group_id)
    return found


def _domain(entity_id: str) -> str:
    return entity_id.split(".", 1)[0]


def guarded_relay_reach(
    hass: HomeAssistant, domains: Collection[str]
) -> tuple[set[str], list[str]]:
    """
    Return every entity a call on which reaches a relay under ``domains``.

    For a floor that bars a domain whatever the rules say (Sentinel's, #789):
    the switch under a switch_as_x wrapper of one of ``domains`` and what a
    template cover or lock of them drives, with everything ``relay_reach``
    counts as reaching it (a group holding it, a member of a group it is,
    another wrapper of it, an entity not set up that could be either). Also
    what could not be read, for a caller that must refuse when the answer is
    incomplete: an unreadable switch_as_x entry or template is not logged
    here, and the relay under it is not in the reach.

    As complete as the readers it uses, which is not complete: see the limits
    listed at ``SentinelExecutionService._critical_reason``.
    """
    problems: list[str] = []
    wrapped = read_switch_wrappers(hass, problems)
    drives = read_template_drives(hass, problems)
    if not any(_domain(wrapper) in domains for wrapper in [*wrapped, *drives]):
        return set(), problems
    index = _EntityIndex(hass, wrapped, drives)
    reach: set[str] = set()
    for wrapper, relay in _relay_pairs(index):
        if _domain(wrapper) in domains:
            switches, wrappers = index.relay_reach(relay, wrapper)
            reach |= switches | wrappers
    return reach, problems


def relay_wrappers_reached(hass: HomeAssistant, targets: Iterable[str]) -> list[str]:
    """
    Return the cover, valve and lock wrappers a call on ``targets`` can move.

    Through the relay under one: the relay itself, a group holding it, a
    member of a switch group it wraps, or another wrapper of any of those.
    For the PIN prompt, which names what the PIN allows (#794).
    """
    wanted = {target.lower() for target in targets}
    wrapped = read_switch_wrappers(hass) if wanted else {}
    drives = read_template_drives(hass) if wanted else {}
    if not wrapped and not drives:
        return []
    index = _EntityIndex(hass, wrapped, drives)
    moved: set[str] = set()
    for wrapper, switch_id in _relay_pairs(index):
        if wrapper.split(".", 1)[0] not in _OPENING_SERVICES:
            continue
        # Not the fail-closed unknowns: the gate holds those, but a switch not
        # set up yet is not known to move this door, so the line does not say so.
        switches, wrappers = index.relay_reach(switch_id, wrapper, fail_closed=False)
        if wanted & (switches | wrappers):
            moved.add(wrapper)
    return sorted(moved)


def _switch_rules(
    index: _EntityIndex, rule: Mapping[str, str], reached: set[str] | None
) -> list[dict[str, str]]:
    """
    Return copies of an opening ``rule`` for the relays under its entities.

    The switch under a switch_as_x wrapper, and what a template cover or lock
    drives (#780).

    ``reached`` is what the rule's ``entity_match`` reaches; None for a rule
    with none, which covers every entity of its domain. A rule with no domain
    applies to each wrapper in the wrapper's own domain, as it does to calls.
    """
    rule_domain = (rule.get("domain") or "").lower()
    service = (rule.get("service") or "").lower()
    copies: list[dict[str, str]] = []
    for wrapper, (switch_id, invert) in sorted(index.wrapped.items()):
        domain = wrapper.split(".", 1)[0]
        opening = _OPENING_SERVICES.get(domain)
        if (
            opening is None
            or (rule_domain and rule_domain != domain)
            # A cover or valve relay moves either way, so a rule holding any
            # movement of its wrapper holds it (closing, too); a lock relay,
            # only an unlocking rule.
            or (service and service not in _MOVING_SERVICES.get(domain, opening))
            or (reached is not None and wrapper not in reached)
        ):
            continue
        if domain in _EVERY_RELAY_CALL or not service:
            relay_services = [""]
        else:
            relay_services = ["turn_off" if invert else "turn_on", "toggle"]
        switches, wrappers = index.relay_reach(switch_id, wrapper)
        # Another wrapper of the relay (a second cover, a light, one over a
        # group holding it) drives it too: every call on it is held.
        held = [
            (target, relay_service)
            for target in sorted(switches)
            for relay_service in relay_services
        ] + [(target, "") for target in sorted(wrappers)]
        copies.extend(
            {
                **rule,
                "domain": target.split(".", 1)[0],
                "service": relay_service,
                CRITICAL_RULE_EXACT_ENTITY: target,
            }
            for target, relay_service in held
        )
    for wrapper, driven in sorted(index.drives.items()):
        domain = wrapper.split(".", 1)[0]
        opening = _OPENING_SERVICES.get(domain)
        if (
            opening is None
            or (rule_domain and rule_domain != domain)
            or (service and service not in _MOVING_SERVICES.get(domain, opening))
            or (reached is not None and wrapper not in reached)
        ):
            continue
        # What a template wrapper's actions call is not known to be one way
        # or the other: every call on it is held.
        targets: set[str] = set()
        for entity_id in sorted(driven):
            switches, wrappers = index.relay_reach(entity_id, wrapper)
            targets |= switches | wrappers
        copies.extend(
            {
                **rule,
                "domain": target.split(".", 1)[0],
                "service": "",
                CRITICAL_RULE_EXACT_ENTITY: target,
            }
            for target in sorted(targets)
        )
    return copies


def expand_critical_rules(
    hass: HomeAssistant | None, rules: Iterable[Mapping[str, str]]
) -> list[dict[str, str]]:
    """
    Return the rules plus a copy per entity they reach that their ids miss.

    One per entity an ``entity_match`` misses, and one per relay under a
    switch_as_x wrapper a rule holds (see the module docstring). A rule for
    alarm panels without a code is replaced by its copies, so the result does
    not always start with the given rules.
    """
    expanded = [dict(rule) for rule in rules]
    if hass is not None and getattr(hass, "states", None) is not None:
        expanded = _panel_without_code_rules(hass, expanded)
    if hass is None or getattr(hass, "states", None) is None:
        if any(rule.get("entity_match") for rule in expanded):
            LOGGER.warning(
                "Critical Action PIN: no Home Assistant instance; covers, "
                "locks and the relays under them are matched by entity id only"
            )
        return expanded
    wrapped = read_switch_wrappers(hass)
    drives = read_template_drives(hass)
    if not any(rule.get("entity_match") for rule in expanded) and not any(
        wrapper.split(".", 1)[0] in _OPENING_SERVICES for wrapper in [*wrapped, *drives]
    ):
        # Nothing for a rule with no entity_match to reach but relays.
        return expanded
    index = _EntityIndex(hass, wrapped, drives)
    reached: dict[tuple[str, str], set[str]] = {}
    extra: list[dict[str, str]] = []
    for rule in expanded:
        match = (rule.get("entity_match") or "").lower()
        if not match:
            extra.extend(_switch_rules(index, rule, None))
            continue
        key = ((rule.get("domain") or "").lower(), match)
        if key not in reached:
            reached[key] = index.reach(*key)
        extra.extend(
            {**rule, CRITICAL_RULE_EXACT_ENTITY: entity_id}
            for entity_id in sorted(reached[key])
            if match not in entity_id
        )
        extra.extend(_switch_rules(index, rule, reached[key]))
    # One copy per entity, domain and service: copies made from several rules
    # (`door` and `garage` both reaching "Garage Door") hold the same calls.
    unique: dict[tuple[str, str, str], dict[str, str]] = {}
    for rule in extra:
        key = (
            rule[CRITICAL_RULE_EXACT_ENTITY],
            (rule.get("domain") or "").lower(),
            (rule.get("service") or "").lower(),
        )
        unique.setdefault(key, rule)
    return expanded + [_with_registry_facts(hass, rule) for rule in unique.values()]


_ALARM_DOMAIN = "alarm_control_panel"
# The panel's own attribute and entity option: what code it takes, and the
# code Home Assistant fills in when a call gives none.
_ATTR_CODE_FORMAT = "code_format"
_CONF_DEFAULT_CODE = "default_code"


def panels_without_code(hass: HomeAssistant) -> list[str]:
    """
    Return the alarm panels a call can disarm without knowing a code (#1055).

    One with no code format (it takes no code), one with a default code set
    in its entity settings (Home Assistant fills it in), and one whose code
    cannot be read: not set up yet, or not reporting, since an automation
    the agent writes runs later. A disabled panel cannot run, so it is not
    counted.
    """
    registry = er.async_get(hass)
    entity_ids = {state.entity_id for state in hass.states.async_all(_ALARM_DOMAIN)}
    entity_ids.update(
        entry.entity_id
        for entry in registry.entities.values()
        if entry.domain == _ALARM_DOMAIN
    )
    found: list[str] = []
    for entity_id in sorted(entity_ids):
        entry = registry.async_get(entity_id)
        if entry is not None and entry.disabled:
            continue
        state = hass.states.get(entity_id)
        attributes = state.attributes if state is not None else {}
        options = entry.options.get(_ALARM_DOMAIN, {}) if entry is not None else {}
        if (
            state is None
            or attributes.get(ATTR_RESTORED)
            # Whatever it showed last, while not reporting its code says
            # nothing (#1055 review).
            or state.state == STATE_UNAVAILABLE
            or attributes.get(_ATTR_CODE_FORMAT) is None
            or options.get(_CONF_DEFAULT_CODE)
        ):
            found.append(entity_id)
    return found


def _panel_without_code_rules(
    hass: HomeAssistant, rules: list[dict[str, str]]
) -> list[dict[str, str]]:
    """Replace each rule for panels without a code by one copy per such panel."""
    if not any(rule.get(CRITICAL_RULE_PANEL_WITHOUT_CODE) for rule in rules):
        return rules
    panels = panels_without_code(hass)
    result: list[dict[str, str]] = []
    for rule in rules:
        if not rule.get(CRITICAL_RULE_PANEL_WITHOUT_CODE):
            result.append(rule)
            continue
        result.extend(
            _with_registry_facts(hass, {**rule, CRITICAL_RULE_EXACT_ENTITY: panel})
            for panel in panels
        )
    return result


def _with_registry_facts(hass: HomeAssistant, rule: dict[str, str]) -> dict[str, str]:
    """
    Add a copy's registry id, read on every check.

    What a device action, or a target, may name the entity by (#804). Not set
    for an entity the registry does not know: nothing can name it that way.
    """
    entry = er.async_get(hass).async_get(rule[CRITICAL_RULE_EXACT_ENTITY])
    if entry is None:
        return rule
    return {**rule, CRITICAL_RULE_REGISTRY_ID: entry.id.lower()}
