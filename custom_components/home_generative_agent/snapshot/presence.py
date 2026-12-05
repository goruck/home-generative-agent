"""Where a tracker or a person is: at home, away, or not known."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from homeassistant.const import (
    ATTR_GPS_ACCURACY,
    ATTR_LATITUDE,
    ATTR_LONGITUDE,
    STATE_HOME,
    STATE_NOT_HOME,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
)
from homeassistant.util.location import distance

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from homeassistant.core import State

_NO_READING = frozenset({STATE_UNKNOWN, STATE_UNAVAILABLE, ""})
_ZONE_DOMAIN = "zone"
_HOME_ZONE = "zone.home"
_ATTR_IN_ZONES = "in_zones"
_ATTR_RADIUS = "radius"
_ATTR_FRIENDLY_NAME = "friendly_name"
_MAX_LATITUDE = 90.0
_MAX_LONGITUDE = 180.0


def _number(value: Any) -> float | None:
    """Return a finite real-number attribute as a float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _point(attributes: Mapping[str, Any]) -> tuple[float, float] | None:
    """Return a valid (latitude, longitude) from state attributes, else None."""
    lat = _number(attributes.get(ATTR_LATITUDE))
    lon = _number(attributes.get(ATTR_LONGITUDE))
    if lat is None or lon is None:
        return None
    if abs(lat) > _MAX_LATITUDE or abs(lon) > _MAX_LONGITUDE:
        return None
    return lat, lon


def _inside(
    point: tuple[float, float], zone: State | None, accuracy: float = 0.0
) -> bool | None:
    """
    Return whether ``point`` lies in ``zone``, or None when that is unknown.

    The test Home Assistant's zone helper uses: the distance to the zone's
    centre, less the GPS accuracy, is inside the radius. An unavailable zone
    or one without a usable centre and radius settles nothing.
    """
    if zone is None or zone.state == STATE_UNAVAILABLE:
        return None
    centre = _point(zone.attributes)
    radius = _number(zone.attributes.get(_ATTR_RADIUS))
    if centre is None or radius is None:
        return None
    gap = distance(point[0], point[1], centre[0], centre[1])
    if gap is None or not math.isfinite(gap):
        return None
    return gap - accuracy < radius


def _listed_zones_at_home(
    in_zones: list[Any], zones: Mapping[str, State]
) -> bool | None:
    """
    Read a tracker's ``in_zones`` list: home, away, or None when unsure.

    Home Assistant adds the enclosing zones only when it places a fix itself;
    a list the integration supplies may name a "Driveway" zone and not the home
    zone around it, so a listed zone whose centre is inside home counts as home.
    """
    home_zone = zones.get(_HOME_ZONE)
    unsure = False
    for zone_id in in_zones:
        if zone_id == _HOME_ZONE:
            return True
        zone = zones.get(zone_id) if isinstance(zone_id, str) else None
        centre = _point(zone.attributes) if zone is not None else None
        inside = _inside(centre, home_zone) if centre is not None else None
        if inside:
            return True
        if inside is None:
            unsure = True
    return None if unsure else False


def at_home(state: State, zones: Mapping[str, State]) -> bool | None:
    """
    Return True (home), False (away) or None (no usable reading).

    For a ``device_tracker``; a person is :func:`person_at_home`'s to place.

    Evidence in the order it can be trusted: Home Assistant's own ``home``;
    the fix's coordinates against the home zone; the zones the tracker lists
    (a tracker's state names only the closest zone, so a car parked in a
    "Driveway" zone inside the home radius reads "Driveway"); last, a location
    name the integration reports. An empty ``in_zones`` is what Home Assistant
    writes when it placed nothing, so it settles nothing. A reading nothing
    settles is no reading, and the lock keeps alerting (#1088).
    """
    reading = state.state.strip()
    if reading in _NO_READING:
        return None
    if reading == STATE_HOME:
        return True
    point = _point(state.attributes)
    if point is not None:
        accuracy = max(_number(state.attributes.get(ATTR_GPS_ACCURACY)) or 0.0, 0.0)
        inside = _inside(point, zones.get(_HOME_ZONE), accuracy)
        if inside is not None:
            return inside
    in_zones = state.attributes.get(_ATTR_IN_ZONES)
    if isinstance(in_zones, list) and in_zones:
        listed = _listed_zones_at_home(in_zones, zones)
        if listed is not None:
            return listed
    return _named_location_at_home(reading)


def _named_location_at_home(reading: str) -> bool | None:
    """Read a location name an integration reports: home, not_home, else None."""
    folded = reading.casefold()
    if folded == STATE_HOME:
        return True
    if folded == STATE_NOT_HOME:
        return False
    return None


def zone_states(states: Iterable[State]) -> dict[str, State]:
    """Return the zone states among *states*, by entity id."""
    return {s.entity_id: s for s in states if s.domain == _ZONE_DOMAIN}


def _zone_inside_home(zone: State | None, home_zone: State | None) -> bool:
    """
    Return True for a zone centred inside the home zone and no larger than it.

    A "Garden" or "Garage" zone, which may reach a little past the home
    radius. Not a "Near Home" or "Neighbourhood" zone centred on the house:
    that one is larger than home, and a person in it has left.
    """
    if zone is None or home_zone is None:
        return False
    centre = _point(zone.attributes)
    radius = _number(zone.attributes.get(_ATTR_RADIUS))
    home_radius = _number(home_zone.attributes.get(_ATTR_RADIUS))
    if centre is None or radius is None or home_radius is None:
        return False
    return radius <= home_radius and _inside(centre, home_zone) is True


def person_at_home(state: State, zones: Mapping[str, State]) -> bool:
    """
    Return True when a person is at home, in the home zone or a zone inside it.

    Home Assistant names the smallest zone a person is in, so someone in a
    "Garden" or "Garage" zone inside the home zone has that zone's name as
    their state, not ``home`` (#1140). Every "is anyone home" answer goes
    through here, so the away rules agree with each other. A person nothing
    places at home is not home: away, or not known, which is the caller's to
    tell apart by the state.

    Not the order :func:`at_home` uses for a car. There a wrong "home" only
    keeps a lock alert on; here it turns the away alerts off, so Home
    Assistant's own placement is the answer and a coarse fix never overrules
    it (its improved presence detection exists to say such a fix is not
    home):

    - ``home`` is home and ``not_home`` is away, whatever else is reported.
    - A person lists every zone Home Assistant placed them in (``in_zones``):
      home when that names the home zone or a zone inside it, away otherwise.
    - With no zones listed (a legacy tracker, a tracker that reports only a
      location name, an older Home Assistant): home when the fix itself, its
      accuracy not counted, is inside the home zone, or when the zone the
      state names is inside it. Zones that share that name must all be, unless
      the fix says which one it is.
    """
    reading = state.state.strip()
    if reading in _NO_READING:
        return False
    # Exactly: a zone the user named "Home" is another place, shown as "Home".
    if reading in (STATE_HOME, STATE_NOT_HOME):
        return reading == STATE_HOME
    home_zone = zones.get(_HOME_ZONE)
    in_zones = state.attributes.get(_ATTR_IN_ZONES)
    if isinstance(in_zones, list) and in_zones:
        return _HOME_ZONE in in_zones or any(
            _zone_inside_home(zones.get(zone_id), home_zone)
            for zone_id in in_zones
            if isinstance(zone_id, str)
        )
    point = _point(state.attributes)
    if point is not None and _inside(point, home_zone) is True:
        return True
    named = [
        zone
        for zone in zones.values()
        if zone.attributes.get(_ATTR_FRIENDLY_NAME) == reading
    ]
    if point is not None:
        # Two zones may share a name: the fix says which one this is.
        named = [zone for zone in named if _inside(point, zone) is True] or named
    return bool(named) and all(_zone_inside_home(zone, home_zone) for zone in named)
