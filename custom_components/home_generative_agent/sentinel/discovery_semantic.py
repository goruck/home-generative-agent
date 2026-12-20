"""Deterministic semantic key utilities for discovery candidates and rules."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from custom_components.home_generative_agent.const import LOW_BATTERY_SENSORS_TEMPLATE

# Away/home/night context resolves through evidence_paths.presence_signal /
# night_signal — the same functions the normalizer delegates to — so the
# candidate key provably matches the normalizer's routing. The former local
# regex mirrors are gone: this module's decoupling convention was about not
# importing the normalization module, and a shared leaf module is the fix
# for the drift hazard the mirrors created (issue #518 review noted an
# asymmetric pair keys a candidate home=1 while its activated rule keys
# home=0, breaking dedup in both directions; issue #524).
from .evidence_paths import (
    NETWORK_POSTURE_ALERT_VALUE,
    camera_evidence_entity_ids,
    candidate_attached_inactivity_signal,
    candidate_inactivity_signal,
    candidate_pattern_prose,
    canonicalize_evidence_path,
    inactivity_route_exempt,
    motion_class_entity_ids,
    network_client_direction,
    network_client_keys,
    network_posture_expected,
    network_posture_keys,
    night_signal,
    presence_signal,
    states_unknown_person,
    usable_environmental_class_entity_ids,
    usable_motion_class_entity_ids,
)

if TYPE_CHECKING:
    from .proposal_templates import NormalizedRule

_SEMANTIC_KEY_CONTEXT_RE = re.compile(r"\|(?:template|night|home|scope)=[^|]+")
# Quote characters the discovery LLM sometimes wraps around entity IDs in
# evidence paths. Mirrors proposal_templates._EVIDENCE_QUOTE_CHARS; kept local
# to avoid coupling the semantic-key module to the normalization module.
_EVIDENCE_QUOTE_CHARS = "'\"`"
# Dot-notation entity IDs embedded in candidate prose. Mirrors
# proposal_templates._TEXT_ENTITY_ID_PATTERN / _find_text_motion_entity_ids
# (issue #518): index-based evidence paths (entities[31].state) never resolve
# to an entity ID, so without a prose fallback such a candidate keys
# subject=unknown|entities= and can never dedup against its activated rule.
# Motion-only, matching what the normalizer can actually normalize from
# prose: a broader fallback would mint coverage keys for candidate classes
# (lock/entry) that stay unsupported, letting an unresolvable candidate's
# history key suppress a later fully-evidenced, approvable proposal
# (issue #518 Codex structured review). Also reused by _extract_entity_ids
# to shape-check bare-bracket evidence tokens (issue #522) — the domain
# gate for that use lives in _BARE_BRACKET_DOMAINS below.
_TEXT_ENTITY_ID_RE = re.compile(r"(?<![a-z0-9_.])([a-z_]+\.[a-z0-9_]+)")
# Bare-bracket token shape: a dot-notation entity ID optionally followed by
# an attribute suffix (entities[sensor.x.state], LLM output variance).
# Mirrors proposal_templates._DOT_NOTATION_ENTITY_PATTERN — a fullmatch-only
# check would reject the attribute-suffixed form the normalizer accepts,
# keying entities= empty while the activated rule keys the sensor (issue
# #522 testing review, empirically reproduced dedup break).
_BARE_BRACKET_TOKEN_RE = re.compile(r"^([a-z_]+\.[a-z0-9_]+)(?:[.\[]|$)")
# Domains accepted from bare-bracket evidence tokens (issue #522). Mirrors
# proposal_templates._HA_ENTITY_DOMAINS; kept local per this module's
# decoupling convention. Without the gate, snapshot-path tokens like
# entities[derived.is_night] or entities[attributes.window_state] would key
# pseudo-entities the normalizer resolves to nothing ("window" substring →
# subject=entry_window), diverging candidate keys from their rule keys.
# The domains the normalizer's entry "open for too long" rule watches (its
# _find_entry_entity_ids domain gate, #1171).
_ENTRY_DURATION_DOMAINS = frozenset({"binary_sensor", "cover"})
_BARE_BRACKET_DOMAINS = frozenset(
    {
        "alarm_control_panel",
        "binary_sensor",
        "camera",
        "cover",
        "input_boolean",
        "input_number",
        "light",
        "lock",
        "media_player",
        "person",
        "sensor",
        "switch",
        "vacuum",
    }
)
# Mirrors proposal_templates._LOW_BATTERY_QUALIFIERS — an asymmetric list
# breaks dedup in both directions (issue #522 adversarial review).
_LOW_BATTERY_QUALIFIERS = ("low", "below", "under", "weak")
_SLUG_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
# Mirrors proposal_templates._ENVIRONMENTAL_SIGNAL_TERMS (issue #541); kept
# local per this module's decoupling convention. An asymmetric vocabulary
# breaks dedup in both directions: a term only the normalizer knows registers
# a statistical rule whose key the candidate never matches, and a term only
# this module knows collapses context on a candidate that stays unsupported.
_ENVIRONMENTAL_SIGNAL_TERMS = (
    "temperature",
    "temp",
    "humidity",
    "pressure",
    "co2",
    "co",
    "carbon dioxide",
    "carbon monoxide",
    "pm25",
    "pm2 5",
    "pm10",
    "aqi",
    "air quality",
    "moisture",
    "illuminance",
    "lux",
)
# Mirrors proposal_templates._NUMERIC_THRESHOLD_PATTERN: the normalizer
# routes an environmental candidate with positive-numeric-threshold prose to
# sensor_threshold_condition (context-carrying params) and everything else to
# the context-free statistical templates, so the key's context collapse must
# flip on the same detector.
# Mirrors proposal_templates._NOT_A_READING (#958 review).
_NOT_A_READING = (
    r"(?!\s*-?\s*(?:hours?|hrs?|h|minutes?|mins?|seconds?|secs?|s|days?|d|weeks?"
    r"|wks?|months?|x|times|sigma|\u03c3|std|stddev|sd|standard deviations?"
    r"|st|nd|rd|th)\b)"
    r"(?!\s*(?:%|percent)\s*of\b(?!\s+the\s+time\b))"
    r"(?!\d|[.,]\d)"
)
_NUMERIC_THRESHOLD_RE = re.compile(
    r"(?:>|above|exceeds?|over|more than|greater than)\s*"
    r"(\d{1,3}(?:,\d{3})+|\d+,\d{1,2}|\d+(?:\.\d+)?)" + _NOT_A_READING
)


def _has_environmental_signal(text_or_entity_id: str) -> bool:
    """
    Mirror of proposal_templates._has_environmental_signal (issue #541).

    Whole-token matching over a non-alphanumeric split; never fed the
    candidate_id slug (issue #522 posture — no slug-only routing).
    """
    normalized = f" {_SLUG_TOKEN_SPLIT_RE.sub(' ', text_or_entity_id.lower())} "
    return any(f" {term} " in normalized for term in _ENVIRONMENTAL_SIGNAL_TERMS)


# Mirrors proposal_templates._LOW_THRESHOLD_PATTERN (#958): low-side prose
# ("drops below 3") routes to sensor_threshold_condition too, with any finite
# value, zero and negatives included.
_LOW_THRESHOLD_RE = re.compile(
    r"(?:<=?|(?<![a-z])(?:below|under|beneath|less than|lower than))\s*"
    r"([-\u2212\u2013\u2011]?(?:\d{1,3}(?:,\d{3})+|\d+,\d{1,2}|\d+(?:\.\d+)?))"
    + _NOT_A_READING
)
# Mirrors proposal_templates._LOW_SIDE_NORMAL_PATTERN and its lookback.
_LOW_SIDE_NORMAL_RE = re.compile(
    r"\b(?:normally|usually|typically|generally|never|fails? to|failing to)\b"
    r"(?:(?!\b(?:alert|warn|notify|flag|if|when)\b)[^.;:!?,])*$"
)
_LOW_SIDE_LOOKBACK = 60
# Mirrors proposal_templates._POWER_ENERGY_TERMS exactly: a power or energy
# candidate gets no low-side threshold rule. Not _POWER_ANOMALY_TERMS, whose
# two deltas would break the parity this check needs.
_LOW_SIDE_POWER_TERMS = (
    "power",
    "energy",
    "watt",
    "consumption",
    "usage",
    "kilowatt",
)


def _threshold_number(raw: str) -> float | None:
    """Mirror of proposal_templates._threshold_value."""
    raw = re.sub("[\u2212\u2013\u2011]", "-", raw)
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", raw):
        raw = raw.replace(",", "")
    else:
        raw = raw.replace(",", ".")
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _has_low_threshold(text: str) -> bool:
    """Mirror of proposal_templates._low_threshold_value's success path."""
    for match in _LOW_THRESHOLD_RE.finditer(text):
        before = text[max(0, match.start() - _LOW_SIDE_LOOKBACK) : match.start()]
        if _LOW_SIDE_NORMAL_RE.search(before):
            continue
        if _threshold_number(match.group(1)) is not None:
            return True
    return False


def _threshold_side(text: str, *, low_side: bool) -> str | None:
    """
    Mirror of proposal_templates._extract_threshold: "above", "below" or None.

    ``low_side`` is the normalizer's environmental-and-not-power verdict;
    see _low_side_allowed.
    """
    match = _NUMERIC_THRESHOLD_RE.search(text)
    high = _threshold_number(match.group(1)) if match else None
    if high is not None and high > 0:
        return "above"
    if low_side and _has_low_threshold(text):
        return "below"
    return None


def _normalizer_sensor_ids(evidence_paths: list[str]) -> list[str]:
    """
    Return the non-battery sensor ids the normalizer collects, sorted.

    Its collector reads shapes _extract_entity_ids does not: a dot-notation
    path (``sensor.heater_power.state``) and a domainless legacy id
    (``heater_power``). The low side has to see the same sensors, or the key
    and the rule part ways on which route and which sensor (#958 review).
    """
    entity_ids = list(_extract_entity_ids(evidence_paths))
    for path in evidence_paths:
        if path.startswith("entities[") or "entity_ids contains " in path:
            continue
        match = _BARE_BRACKET_TOKEN_RE.match(path.strip(_EVIDENCE_QUOTE_CHARS))
        if match and match.group(1).split(".", 1)[0] in _BARE_BRACKET_DOMAINS:
            entity_ids.append(match.group(1))
    return sorted(
        {
            entity_id
            for entity_id in entity_ids
            if (entity_id.startswith("sensor.") or "." not in entity_id)
            and "battery" not in entity_id.lower()
        }
    )


def _low_side_allowed(
    text: str, evidence_paths: list[str], *, environmental: bool
) -> bool:
    """Return True when the normalizer would read a low-side threshold."""
    if not environmental:
        return False
    return not (
        _contains_any(text, _LOW_SIDE_POWER_TERMS)
        or any(
            _contains_any(entity_id, _LOW_SIDE_POWER_TERMS)
            for entity_id in _normalizer_sensor_ids(evidence_paths)
        )
    )


# Mirrors proposal_templates._STALENESS_TERMS for the environmental leg's
# staleness gate ONLY (issue #541 ship red-team review); kept local per this
# module's decoupling convention. The pre-existing staleness predicate leg
# below keeps its own narrower tuple — this mirror exists so the env verdict
# flips on exactly the signal that makes the normalizer's env arm defer to
# its entity_staleness branch.
_ENV_STALENESS_GATE_TERMS = (
    "stale",
    "not updated",
    "tracking",
    "staleness",
    "last seen",
    "last updated",
    "gps",
)


def _has_environmental_candidate_signal(
    text: str,
    entity_ids: list[str],
    named_battery_ids: list[str],
    subject: str,
    env_class_ids: frozenset[str] = frozenset(),
) -> bool:
    """
    Environmental leg verdict (issue #541), mirroring the normalizer's guard.

    Non-battery ``sensor.*`` evidence must be present (the statistical branch
    cannot register a rule without it), and the signal reads from prose or an
    evidence entity ID — never the candidate_id slug (issue #522 posture).
    Battery-NAMED ids are excluded so home-battery telemetry like
    ``sensor.battery_temperature`` keeps its base treatment.

    The ``subject == "sensor"`` gate is the #540 battery-arm lesson applied
    to this leg: the key chain's earlier subject classes (entry, lock,
    motion, alarm) mirror normalizer branches that run BEFORE its statistical
    branch, so a motion candidate that incidentally cites a temperature
    sensor ("motion in the attic near the temperature sensor while away")
    must keep its subject=motion|predicate=active keying — the normalizer
    registers a motion rule for it, and an environmental predicate steal
    would leave that rule unable to dedup its own candidate. Sensor-only
    evidence is exactly ``subject == "sensor"`` here, because the subject
    chain assigns "sensor" only when no earlier class matched.
    """
    if subject != "sensor":
        return False
    # Staleness gate (ship red-team review): the normalizer's env arm defers
    # staleness-worded candidates to its entity_staleness branch, so the key
    # must fall through to the staleness predicate leg for the same prose or
    # the mirror breaks in both directions.
    if _contains_any(text, _ENV_STALENESS_GATE_TERMS):
        return False
    non_battery_sensor_ids = [
        entity_id
        for entity_id in entity_ids
        if entity_id.startswith("sensor.") and entity_id not in named_battery_ids
    ]
    if not non_battery_sensor_ids:
        return False
    # Device class counts like the name does (issue #962), as in the
    # normalizer's _environmental_statistical_signal.
    return _has_environmental_signal(text) or any(
        _has_environmental_signal(entity_id) or entity_id in env_class_ids
        for entity_id in non_battery_sensor_ids
    )


# Prose wording that keys a candidate predicate=power_anomaly. Baseline /
# deviation wording is included because statistical candidates describe their
# pattern that way regardless of the measured quantity. Near-mirror of
# proposal_templates._POWER_ENERGY_TERMS with two pre-existing, intentional
# deltas: "baseline"/"deviation" exist only here (keying-side statistical
# wording), and "usage" exists only on the normalizer side (a usage-only-prose
# candidate keys via other legs; closing that residual would rekey existing
# pending proposals, so it stays documented rather than fixed).
_POWER_ANOMALY_TERMS = (
    "power",
    "energy",
    "watt",
    "consumption",
    "kilowatt",
    "baseline",
    "deviation",
)


def _has_power_anomaly_signal(text: str, *, environmental: bool) -> bool:
    """Power/baseline prose wording, or the environmental leg (issue #541)."""
    return environmental or _contains_any(text, _POWER_ANOMALY_TERMS)


def _override_env_prose_steal(
    text: str,
    predicate: str,
    entities: list[str],
    sensor_ids: list[str],
    *,
    environmental: bool,
) -> tuple[str, list[str]]:
    """
    Re-key environmental candidates whose prose grazed an entry/lock/alarm leg.

    "Temperature drops sharply, which may mean a window was left open" keys
    predicate=open via the bare-substring leg, but the normalizer's entry,
    lock, and alarm branches all require matching entity evidence while its
    statistical branch does not — so this sensor-only candidate registers
    baseline_deviation and an open/unlocked/disarmed key would never dedup
    against it (ship red-team review, reproduced). The environmental verdict
    is subject-gated to sensor-only evidence, so candidates with real entry,
    lock, or alarm evidence never reach this override; unavailable, camera,
    and battery predicates are deliberately not listed — their normalizer
    branches run before the statistical branch and fire on prose alone.

    Availability wording blocks the override entirely (Codex adversarial
    review, reproduced): "unavailable; unable to open its connection" keys
    predicate=open (the open leg precedes the unavailable leg), and
    rewriting it to power_anomaly would let an active baseline rule on the
    same sensor falsely cover the OUTAGE proposal the normalizer's
    availability branch actually registers. Keeping the base key restores
    the pre-#541 no-cover/no-suppress behavior.
    """
    if (
        environmental
        and predicate in ("unlocked", "open", "disarmed")
        and not _contains_any(text, ("unavailable", "offline", "unreachable"))
    ):
        predicate = "power_anomaly"
        if not entities and sensor_ids:
            entities = sensor_ids
    return predicate, entities


def _resolve_night_home(
    evidence_paths: list[str],
    text: str,
    predicate: str,
    *,
    environmental: bool,
    low_side: bool,
) -> tuple[str, str]:
    """
    Resolve the key's night/home fields, applying context-free overrides.

    Occupancy resolves through the shared evidence-first signal (issue
    #524): without the structured paths, an evidence-only away candidate
    keys home=any and never dedups against its activated home=0 rule
    (issue #516 review).

    low_battery override: the normalizer's battery templates ignore
    night/occupancy context entirely, and rule_semantic_key hardcodes
    night=any|home=any for low_battery_sensors — a battery candidate
    carrying night or occupancy wording would otherwise never dedup against
    its own activated rule and be re-proposed indefinitely (issue #522
    red-team review).

    Environmental override: see _environmental_context_collapses —
    statistical environmental candidates collapse to the context-free key
    their registered rule carries; threshold-prose candidates keep context
    (issue #541).
    """
    night = "1" if night_signal(evidence_paths, text) else "any"
    home = {"away": "0", "home": "1", "any": "any"}[
        presence_signal(evidence_paths, text)
    ]
    if predicate == "low_battery" or _environmental_context_collapses(
        text, predicate=predicate, environmental=environmental, low_side=low_side
    ):
        night = "any"
        home = "any"
    return night, home


def _environmental_context_collapses(
    text: str,
    *,
    predicate: str,
    environmental: bool,
    low_side: bool,
) -> bool:
    """
    Return True when an env candidate's night/home context must collapse.

    Statistical environmental candidates key context-free (issue #541): the
    normalizer routes them to baseline_deviation / time_of_day_anomaly, whose
    params and rule keys carry no occupancy/night context, so context
    variants must collapse to one key — the #540 battery pile-up lesson.
    Threshold-prose candidates keep context, mirroring
    sensor_threshold_condition's require_night/require_away/require_home
    params. ``environmental`` is the subject-gated
    _has_environmental_candidate_signal verdict, and the predicate gate
    keeps the collapse off candidates an earlier keying leg claimed.
    """
    return (
        predicate == "power_anomaly"
        and environmental
        and _threshold_side(text, low_side=low_side) is None
    )


def _has_low_battery_signal(text: str, slug_text: str) -> bool:
    """
    Mirror of proposal_templates._has_low_battery_signal (issue #522).

    Prose keeps substring semantics; the candidate_id slug is matched on
    whole tokens, and each surface must carry the full conjunctive signal
    on its own ("backup_battery_water_flow" must not qualify via "flow").
    """
    if "battery" in text and _contains_any(text, _LOW_BATTERY_QUALIFIERS):
        return True
    tokens = set(_SLUG_TOKEN_SPLIT_RE.split(slug_text))
    return "battery" in tokens and any(
        qualifier in tokens for qualifier in _LOW_BATTERY_QUALIFIERS
    )


# A slug token is only trusted as a device identity when it looks
# like a hardware address rather than a room or an ordinal. The reported
# #571 shape is a Zigbee IEEE address ("0xffffaa67127301f8"); MAC-style
# object IDs qualify too. This shape test IS the extractor — an earlier
# rule that stripped topic words and trusted a sole leftover let
# "low_battery_sensor_kitchen" and "kitchen_battery_low" both reduce to
# "kitchen", merging two genuinely different devices (review of #573).
# A device address and a place code are syntactically indistinguishable,
# so no "looks technical" heuristic can separate them. Five were tried
# and an adversarial reviewer broke every one with a room label wearing
# the same shape (Codex passes 2-6 on the #573 hardening): "contains a
# digit" admits "kitchen1"; prose corroboration lets "basement1"
# corroborate itself while losing a MAC written "AA:BB:CC:DD:EE:FF";
# "at least half digits" admits "room1234"; bare hex-ness admits
# "12345678"; hex-with-a-letter admits "a1234567". Each collapsed two
# sensors that base main kept apart, which is the one outcome that is
# strictly worse than shipping nothing.
#
# So the gate is the 0x prefix, and only that. It is a hexadecimal
# literal marker, not something a room or unit label carries, and it is
# exactly the Zigbee IEEE address shape the #571 report shows. Bare
# MAC-style ids are deliberately given up along with everything else:
# an unrecognized token costs only the prose-hash drift this feature set
# out to reduce, which is what main already does, while a wrong one
# hides a low-battery card the user never sees.
# An all-zero body is the null EUI, a placeholder the stack emits when it
# has no address to report — two unrelated sensors can genuinely both
# carry it, so it identifies nothing (Codex pass 7).
_MIN_BATTERY_DEVICE_TOKEN_LEN = 8
_HEX_TOKEN_CHARS = frozenset("0123456789abcdef")
_DEVICE_ADDRESS_PREFIX = "0x"


def _is_device_shaped_token(token: str) -> bool:
    """Return True when a slug token is a 0x-prefixed hex device address."""
    if not token.startswith(_DEVICE_ADDRESS_PREFIX):
        return False
    # Length is judged on the body: "0x123456" is a 6-digit address
    # wearing an 8-character token (Codex pass 5).
    body = token[len(_DEVICE_ADDRESS_PREFIX) :]
    if len(body) < _MIN_BATTERY_DEVICE_TOKEN_LEN or not set(body) <= _HEX_TOKEN_CHARS:
        return False
    return set(body) != {"0"}


def battery_slug_device_token(candidate: dict[str, Any]) -> str | None:
    """
    Extract a stable device token from a low-battery candidate's slug.

    Issue #571 follow-up: a null-key low-battery candidate falls back to
    hashing title+summary, but that prose is re-generated every discovery
    cycle and routinely embeds the live reading ("Baterie klesla na 12 %"
    then "11 %"), so the same topic re-proposes as a new card each time.
    The candidate_id slug the model assigns (e.g.
    "low_battery_sensor_0xffffaa67127301f8") is comparatively stable across
    cycles for the same device.

    Only attempted when the candidate actually carries the low-battery
    signal, on the SAME text surface candidate_semantic_key's battery leg
    reads (_candidate_text_blob: title + summary + pattern +
    suggested_type). Reading a narrower surface here would be one more
    hand-mirrored predicate free to drift from its twin — this module's
    recurring failure mode (#516, #518, #522, #524) — and it measurably
    did: a locale-prose candidate whose only English battery surface is
    suggested_type="low_battery_sensors" took the battery leg for keying
    but not here, so the exact target class kept drifting (review of #573).

    The slug must contain exactly one device-shaped token
    (_is_device_shaped_token); every other token is ignored, whatever it
    says. Two such tokens are ambiguous about which one names the device,
    and none means there is no device identity to anchor on.

    The address is found by SHAPE, not by elimination. Requiring exactly
    one leftover after stripping a list of English topic words was the
    original rule and it silently excluded the users it was written for:
    the whole premise of preferring the slug over the prose (#522) is that
    the slug survives the discovery LLM writing in the home's language, and
    "nizka_baterie_senzoru_0xffffaa67127301f8" leaves four leftovers and
    resolved nothing. It also lost every slug the model decorated
    ("..._again"). Neither costs anything to admit: an extra word is not a
    second device address.

    Over-merging is the dangerous direction here: it hides a low-battery
    card the user never sees, whereas the worst a rejected token costs is
    the prose-hash drift this exists to reduce. Anything short of a
    confident device address falls through.
    """
    slug_text = str(candidate.get("candidate_id", "")).lower()
    if not _has_low_battery_signal(_candidate_text_blob(candidate), slug_text):
        return None
    device_tokens = [
        token
        for token in _SLUG_TOKEN_SPLIT_RE.split(slug_text)
        if _is_device_shaped_token(token)
    ]
    if len(device_tokens) != 1:
        return None
    return device_tokens[0]


# Mirrors proposal_templates._NON_BATTERY_ID_TOKENS for the battery-leg
# entity normalization below; kept local per this module's decoupling
# convention.
_NON_BATTERY_ID_TOKENS = (
    "power",
    "energy",
    "watt",
    "voltage",
    "current",
    "temperature",
    "humidity",
    "illuminance",
    "lux",
    "pressure",
    "co2",
    "motion",
    "door",
    "window",
    "occupancy",
    "presence",
    "smoke",
    "gas",
    "leak",
    "moisture",
    "flood",
    "signal",
    "rssi",
    "linkquality",
)


# Measurement-kind tokens that mark a battery-NAMED sensor as a real
# measurement stream rather than a charge level, but only when they appear
# AFTER the "battery" token: sensor.battery_power / sensor.battery_temperature
# are home-battery telemetry, while sensor.garage_temperature_sensor_battery /
# sensor.front_door_battery are charge levels of the named device.
# Deliberately narrower than _NON_BATTERY_ID_TOKENS: that list also carries
# device-type tokens (door, motion, window, smoke, leak) used to disqualify
# UNNAMED locale-fallback candidates — applying it to battery-named IDs would
# misclassify the canonical HA device-battery names and keep them gap-hinted,
# which is exactly the confusing-candidate behavior being suppressed
# (pre-landing review, adversarial round).
_BATTERY_MEASUREMENT_STREAM_TOKENS = (
    "power",
    "energy",
    "watt",
    "voltage",
    "current",
    "temperature",
    "humidity",
    "illuminance",
    "lux",
    "pressure",
    "co2",
    "signal",
    "rssi",
    "linkquality",
)


def is_battery_level_entity_id(entity_id: str) -> bool:
    """
    Classify battery-level ``sensor.*`` IDs for baseline-eligibility gating.

    Battery percentage declines monotonically, so a rolling-average deviation
    on it is only a laggy low-battery detector — threshold rules are the right
    tool, and the discovery gap hint must not push battery sensors at the LLM
    as statistical-anomaly material. A measurement-kind token AFTER the
    battery token (``sensor.battery_power`` on a home battery) marks a real
    measurement stream that stays baseline-eligible; device-named battery
    levels (``sensor.front_door_battery``,
    ``sensor.garage_temperature_sensor_battery``) are charge levels and are
    excluded. Lowercased defensively — registry IDs are canonically
    lowercase, but this also takes DB-sourced baseline IDs.
    """
    entity_id = entity_id.lower()
    if not entity_id.startswith("sensor."):
        return False
    object_id = entity_id.split(".", 1)[1]
    battery_pos = object_id.rfind("battery")
    if battery_pos == -1:
        return False
    tail = object_id[battery_pos + len("battery") :]
    return not any(token in tail for token in _BATTERY_MEASUREMENT_STREAM_TOKENS)


def _named_battery_sensor_entity_ids(entity_ids: list[str]) -> list[str]:
    """Battery-named ``sensor.*`` IDs — the normalizer's primary collection."""
    return sorted(
        {
            entity_id
            for entity_id in entity_ids
            if entity_id.startswith("sensor.") and "battery" in entity_id
        }
    )


def _battery_sensor_entity_ids(entity_ids: list[str]) -> list[str]:
    """
    Mirror of the normalizer's battery-sensor collection for key entities.

    Battery-named ``sensor.*`` IDs win; otherwise the single unambiguous
    non-excluded ``sensor.*`` survivor (the issue #522 locale fallback).
    Returns [] when the normalizer would also resolve nothing.
    """
    named = _named_battery_sensor_entity_ids(entity_ids)
    if named:
        return named
    fallback = sorted(
        {
            entity_id
            for entity_id in entity_ids
            if entity_id.startswith("sensor.")
            and not any(token in entity_id for token in _NON_BATTERY_ID_TOKENS)
        }
    )
    if len(fallback) == 1:
        return fallback
    return []


def _is_entry_domain(entity_id: str) -> bool:
    """Return True for the domains the normalizer reads as entry sensors."""
    if "." not in entity_id:
        return True
    return entity_id.split(".", 1)[0] in {"binary_sensor", "cover"}


# Mirror proposal_templates._ENTRY_TEXT_PATTERN, _WINDOW_TEXT_PATTERN and
# _NON_ENTRY_ID_TOKENS for its text entry fallback
# (_find_text_entry_entity_ids); kept local per this module's convention.
_ENTRY_TEXT_RE = re.compile(r"\b(?:doors?|windows?|entry|entries)\b")
_WINDOW_TEXT_RE = re.compile(r"\bwindows?\b")
_NON_ENTRY_ID_TOKENS = (
    "motion",
    "vmd",
    "battery",
    "occupancy",
    "presence",
    "smoke",
    "gas",
    "leak",
    "moisture",
    "flood",
    "tamper",
    "vibration",
    "carbon",
    "safety",
)
# Alarm states that send a candidate citing an alarm panel and a lock to the
# normalizer's alarm_state_mismatch branch, which runs before its lock
# branches.
_ALARM_STATE_TERMS = ("armed_home", "armed_away", "armed_night", "disarmed")


def _text_entry_entity_ids(
    entity_ids: list[str], text: str, motion_class_ids: frozenset[str]
) -> list[str]:
    """Cited binary_sensor/cover IDs the normalizer takes as entries from prose."""
    if not _ENTRY_TEXT_RE.search(text):
        return []
    return sorted(
        {
            entity_id
            for entity_id in entity_ids
            if "." in entity_id
            and entity_id.split(".", 1)[0] in {"binary_sensor", "cover"}
            and not any(token in entity_id for token in _NON_ENTRY_ID_TOKENS)
            and entity_id not in motion_class_ids
        }
    )


def candidate_semantic_key(  # noqa: C901, PLR0911, PLR0912, PLR0915
    candidate: dict[str, Any],
) -> str | None:
    """Build a stable semantic key for a discovery candidate."""
    evidence_paths = _string_list(candidate.get("evidence_paths"))
    text = _candidate_text_blob(candidate)
    # Mirrors the normalizer's inactivity check (issues #1162, #1166).
    inactive = candidate_inactivity_signal(candidate)
    # Mirrors the normalizer's slug_text (issue #522): candidate_id is
    # often the only English surface when the discovery LLM writes prose in
    # the home's locale, and the normalizer routes such candidates to
    # low_battery_sensors from the slug alone. Scoped to the battery
    # predicate leg only — the normalizer keeps every other signal
    # prose-only, and keying night/home/subject from slug tokens the
    # normalizer ignores would break the key mirror.
    slug_text = str(candidate.get("candidate_id", "")).lower()
    entity_ids = _extract_entity_ids(evidence_paths)
    # Device classes the discovery engine recorded for the cited sensors:
    # the normalizer reads the same field, so a sensor named in the home's
    # language keys as the rule it registers (issues #961, #962).
    # Gated exactly as the normalizer gates them.
    motion_class_ids = usable_motion_class_entity_ids(candidate, text)
    env_class_ids = usable_environmental_class_entity_ids(
        candidate, low_battery=_has_low_battery_signal(text, slug_text)
    )

    def is_motion(entity_id: str) -> bool:
        return _is_motion_named(entity_id) or entity_id in motion_class_ids

    network_key = _network_candidate_key(
        evidence_paths, text, candidate_pattern_prose(candidate)
    )
    if network_key is not None:
        return network_key
    camera_ids = camera_evidence_entity_ids(evidence_paths)
    lock_ids = sorted(
        entity_id for entity_id in entity_ids if entity_id.startswith("lock.")
    )
    # Motion-named IDs with an entry substring (binary_sensor.front_door_motion,
    # *_doorbell_motion) are motion sensors, not entries — without this the
    # candidate keys subject=entry_door while its activated motion rule keys
    # subject=motion and dedup never fires (#516 mirror, issue #518 review).
    # sensor.-domain IDs are excluded outright, mirroring the normalizer's
    # _find_entry_entity_ids domain gate ({binary_sensor, cover}): a
    # sensor.* entity can never register an entry rule there, and #541 makes
    # the divergence bite — sensor.outdoor_temperature would key
    # subject=entry_door via the "door" substring while its promotion
    # registers a subject=sensor baseline rule that then never dedups its
    # own re-proposals (ship testing-specialist review, reproduced).
    # Domainless legacy IDs keep the tolerant substring behavior, matching
    # the normalizer's domainless leg.
    window_ids = sorted(
        entity_id
        for entity_id in entity_ids
        if "window" in entity_id
        and not is_motion(entity_id)
        and not entity_id.startswith("sensor.")
    )
    door_ids = sorted(
        entity_id
        for entity_id in entity_ids
        if ("door" in entity_id or "entry" in entity_id)
        and not is_motion(entity_id)
        and not entity_id.startswith("sensor.")
    )
    motion_ids = sorted(entity_id for entity_id in entity_ids if is_motion(entity_id))
    if not motion_ids:
        # Index-based evidence paths (entities[31].state, issue #518) carry
        # no entity ID — fall back to motion-named binary_sensor IDs in the
        # prose so the candidate keys the same subject/entities as its
        # activated rule. Gated per-class (no *motion* evidence resolved,
        # not "no evidence at all") to mirror the normalizer: a candidate
        # citing a person tracker in evidence plus an index-based motion
        # path still normalizes from prose (issue #518 adversarial review).
        motion_ids = _extract_text_motion_ids(text, motion_class_ids)
    sensor_ids = sorted(
        entity_id
        for entity_id in entity_ids
        if entity_id.startswith(("sensor.", "binary_sensor."))
    )
    alarm_ids = sorted(
        entity_id
        for entity_id in entity_ids
        if entity_id.startswith("alarm_control_panel.")
    )
    # Entries are only the domains the normalizer's _find_entry_entity_ids
    # accepts (binary_sensor, cover, domainless legacy IDs). A door-named
    # lock (lock.front_door_lock) registers a lock rule there, so keying it
    # subject=entry_door here meant its active rule never covered the
    # proposal and discovery re-proposed it (issue #1138).
    entry_named = bool(window_ids or door_ids)
    entry_unresolved = False
    window_ids = [e for e in window_ids if _is_entry_domain(e)]
    door_ids = [e for e in door_ids if _is_entry_domain(e)]
    inactivity_entry_ids = door_ids + window_ids
    if entry_named and not window_ids and not door_ids and not lock_ids:
        # Only non-entry domains were door- or window-named
        # (light.garage_door_light). The normalizer then takes the cited
        # binary_sensor/cover from the prose (cover.garaz), so key on that.
        # With none, the candidate may still be about something else it
        # cites (a motion sensor beside camera.front_door), so it goes on to
        # the other subjects; only a key that would name no entity at all is
        # withheld at the end, since every such candidate would share it
        # (issue #1138 review).
        text_entry_ids = _text_entry_entity_ids(entity_ids, text, motion_class_ids)
        if not text_entry_ids:
            entry_unresolved = True
        elif _WINDOW_TEXT_RE.search(text):
            window_ids = text_entry_ids
        else:
            door_ids = text_entry_ids

    # The normalizer refuses a proposal that ties a lack of motion to a motion
    # sensor before its entry, lock and statistical routes (issue #1166
    # review), so it keys as inactivity on that sensor whatever else it cites:
    # an active door, lock or motion rule must not cover it, and it must not
    # suppress them. Mirrors the normalizer's condition, low-battery route
    # included.
    # Match the normalizer's entry fallback even when the contact has no
    # English entry token. A motion sensor named after a door blocks that
    # fallback, as does a resolved lock or alarm.
    if (
        not inactivity_entry_ids
        and not lock_ids
        and not alarm_ids
        and not any(
            _is_motion_sensor_named(entity_id, motion_class_ids)
            and any(token in entity_id for token in ("door", "window", "entry"))
            for entity_id in entity_ids
        )
    ):
        inactivity_entry_ids = _text_entry_entity_ids(
            entity_ids, text, motion_class_entity_ids(candidate)
        )
    battery_ids = _named_battery_sensor_entity_ids(entity_ids)
    has_low_battery_signal = _has_low_battery_signal(text, slug_text)
    if not battery_ids and has_low_battery_signal:
        battery_ids = _battery_sensor_entity_ids(entity_ids)
    low_battery_route = bool(battery_ids) and (
        has_low_battery_signal or _contains_any(text, ("battery", "low", "below"))
    )
    inactivity_refused = bool(
        motion_ids
        and candidate_attached_inactivity_signal(candidate)
        and (
            inactivity_entry_ids
            or lock_ids
            or alarm_ids
            or not (inactivity_route_exempt(text) or low_battery_route)
        )
    )
    unknown_person_on_camera = (
        not inactivity_refused
        and _has_unknown_person_signal(text)
        and bool(camera_ids or _contains_any(text, ("camera", "cam")))
    )
    if unknown_person_on_camera:
        # The normalizer is asked directly rather than mirrored, as for lock
        # durations (#1241). Its unknown-person rules ignore the hour and the
        # alarm, so a proposal worded "at night" keys as the rule it becomes
        # and is covered by it; one it sends elsewhere (a battery, a lock)
        # keys as that rule.
        normalized = _normalized_rule(candidate, evidence_paths)
        if normalized is not None:
            rule_key = rule_semantic_key(
                {"template_id": normalized.template_id, "params": normalized.params}
            )
            # Candidate keys never carry |template=; the statistical legs
            # below key those.
            if rule_key is not None and "|template=" not in rule_key:
                return rule_key
            unknown_person_on_camera = False
        elif (
            camera_ids and not lock_ids and states_unknown_person(text, evidence_paths)
        ):
            # Refused: keyed on the camera with no occupancy, which no rule
            # is, so an alarm or motion rule cannot hide it.
            return (
                "v1|subject=camera|predicate=unknown_person|night=any|home=any|"
                f"scope=any|entities={camera_ids[0]}"
            )
    if not inactivity_refused and any(
        entity_id.split(".", 1)[0] in _ENTRY_DURATION_DOMAINS
        for entity_id in entity_ids
    ):
        # A door or window candidate the normalizer turns into an "open for
        # too long" rule keys as that rule, as a lock's does (#1171). Asked
        # for any contact sensor or cover cited, not only those keyed as
        # entries here: the normalizer also finds a door named in the home's
        # language from the prose.
        duration_key = _duration_rule_key(candidate, evidence_paths, lock=False)
        if duration_key is not None:
            return duration_key
    subject = "unknown"
    entities: list[str] = []
    if inactivity_refused:
        subject = "motion"
        entities = motion_ids
    elif window_ids:
        subject = "entry_window"
        entities = window_ids
    elif door_ids:
        subject = "entry_door"
        entities = door_ids
    elif lock_ids and not (
        alarm_ids and not motion_ids and _contains_any(text, _ALARM_STATE_TERMS)
    ):
        # A lock candidate the normalizer turns into an "unlocked for too
        # long" rule keys as that rule (#1165).
        duration_key = _duration_rule_key(candidate, evidence_paths, lock=True)
        if duration_key is not None:
            return duration_key
        # A candidate citing an alarm panel with an alarm state takes the
        # normalizer's alarm_state_mismatch branch, which precedes its lock
        # branches. Keyed as a lock, an active lock rule would cover an alarm
        # proposal the user never approved (issue #1138 review).
        subject = "lock"
        entities = lock_ids
    elif motion_ids:
        subject = "motion"
        entities = motion_ids
    elif alarm_ids:
        subject = "alarm"
        entities = alarm_ids
    elif sensor_ids:
        subject = "sensor"
        entities = sensor_ids

    predicate = "unknown"
    named_battery_ids = _named_battery_sensor_entity_ids(entity_ids)
    # Environmental leg (issue #541): mirrors the normalizer's widened
    # statistical branch, subject-gated per the #540 battery-arm lesson.
    # Computed once so the power_anomaly leg below and the context collapse
    # in _resolve_night_home share one verdict.
    has_environmental_signal = _has_environmental_candidate_signal(
        text, entity_ids, named_battery_ids, subject, env_class_ids
    )
    lock_battery_targets = (
        _battery_sensor_entity_ids(entity_ids)
        if lock_ids
        and _has_low_battery_signal(text, slug_text)
        # The normalizer's availability branch precedes its lock-battery
        # branch — an unavailable lock-battery sensor routes to
        # unavailable_sensors, so the hoist must not steal the predicate
        # from the unavailable leg below (issue #522 verification round 2).
        and not _contains_any(text, ("unavailable", "offline", "unreachable"))
        else []
    )
    if inactivity_refused:
        predicate = "inactivity"
    elif lock_battery_targets:
        # Mirrors the normalizer's lock-battery precedence (issue #522
        # verification round): a lock candidate with a low-battery signal
        # routes to low_battery_sensors BEFORE the unlocked-lock and
        # open-entry branches, so "unlocked"/"open" prose on a compound
        # lock-battery candidate must not steal the predicate — the key
        # would never match the activated battery rule.
        predicate = "low_battery"
        subject = "sensor"
        entities = lock_battery_targets
    elif "unlocked" in text:
        predicate = "unlocked"
    elif "open" in text:
        predicate = "open"
    elif _contains_any(text, ("unavailable", "offline", "unreachable")):
        predicate = "unavailable"
    elif "disarmed" in text and not (inactive and motion_ids):
        # Main's #1163 wording on the alarm route ("no motion for 24 hours
        # while the alarm is disarmed") is refused by the alarm-motion
        # branches; keyed disarmed, it would hide or suppress a real
        # alarm-motion proposal on the same sensor (issue #1166 review). It
        # falls through to the motion leg below. Without a motion entity it is
        # an alarm proposal that keeps the disarmed key.
        predicate = "disarmed"
    elif (
        unknown_person_on_camera
        # The normalizer's lock-battery branch precedes its camera branches:
        # a compound candidate citing a lock plus low-battery wording
        # normalizes to low_battery_sensors, so it must not key as an
        # unknown-person camera candidate (verification round 4).
        # Full conjunctive signal so a slug-only battery candidate (issue
        # #522) keeps the same lock-battery precedence the normalizer
        # applies — and prose with incidental "battery" but no qualifier
        # keeps its camera keying, matching the normalizer branch order.
        and not (lock_ids and _has_low_battery_signal(text, slug_text))
    ):
        # Checked before the battery/power/motion legs, mirroring the
        # normalizer's branch order (camera branches precede the battery
        # and power branches): an unknown-person camera candidate that also
        # cites a motion sensor or a power spike normalizes to the
        # sensitive camera template, so keying it subject=motion or
        # predicate=power_anomaly would let a plain motion or baseline
        # rule's coverage check silently swallow the camera proposal
        # (issue #518 verification reviews). Term lists mirror
        # proposal_templates._UNKNOWN_TERMS/_PERSON_TERMS ("occupant"/
        # "resident" cover their plurals as substrings). Text-only camera
        # signals key entities= to match any-camera rules.
        subject = "camera"
        predicate = "unknown_person"
        # The normalizer builds the rule on the first camera cited, so the
        # key names that one camera too (issue #1220).
        entities = camera_ids[:1]
    elif (
        (
            # Inactivity with a low-battery route is keyed on the battery
            # only when the normalizer refuses nothing else first: a motion
            # subject and no entry, lock or alarm (issue #1176 review).
            inactive
            and low_battery_route
            and motion_ids
            and not inactivity_entry_ids
            and not lock_ids
            and not alarm_ids
        )
        or has_low_battery_signal
        or (
            # Second arm mirrors the normalizer's disjunctive battery branch:
            # battery-named sensor evidence plus battery/low/below prose routes
            # to low_battery_sensors even WITHOUT a low-battery qualifier — a
            # "battery baseline deviation" candidate normalizes to the threshold
            # template, so keying it predicate=power_anomaly (with night/home
            # context preserved) would let context variants pile up as distinct
            # novel candidates and the activated rule never dedup re-proposals.
            # Named IDs only: the normalizer invokes its locale fallback solely
            # on the conjunctive signal, so the fallback must not widen this arm.
            named_battery_ids
            and _contains_any(text, ("battery", "low", "below"))
            # Sensor-only-evidence gate (pre-landing adversarial review,
            # empirically reproduced regression): the normalizer's battery
            # branch sits AFTER its alarm/motion/camera/entry branches, and the
            # key chain does not mirror all of them — a motion+camera candidate
            # that incidentally cites a battery sensor with bare "low" prose
            # ("camera activity stays low") must keep its motion/camera keying,
            # or an activated low_battery rule on that sensor silently swallows
            # the unrelated proposal and the activated motion rule never dedups
            # it. The arm therefore fires only when battery sensors are the
            # ONLY subject evidence. Window/door/motion-named ids that are
            # themselves battery-named (sensor.front_door_battery,
            # sensor.hallway_motion_battery) do not block: the normalizer's
            # _NON_ENTRY_ID_TOKENS contains "battery" and its away-motion
            # branches guard on battery_sensor_ids, so such ids are never
            # entries or motion subjects there and its battery branch handles
            # them (Codex structured review). Mixed motion+battery shapes keep
            # their (pre-existing, base-parity) keying rather than gaining a
            # new mismatch.
            # A cited camera alone does not take the candidate off the battery
            # branch: the normalizer's camera branches need an unknown-person
            # signal (keyed above) or a motion sensor (issue #1220 review).
            and not (camera_ids and motion_ids)
            and not lock_ids
            and not alarm_ids
            and all(
                eid in named_battery_ids
                for eid in (*window_ids, *door_ids, *motion_ids)
            )
        )
    ):
        predicate = "low_battery"
        # Mirror the normalizer's battery routing (issue #522 adversarial
        # review): it always registers subject=sensor rules on the
        # battery-named sensor.* IDs (or the single fallback survivor),
        # regardless of lock evidence, night wording, or occupancy — so the
        # key must not carry a lock subject, contextual evidence entities,
        # or night/home context the rule key (night=any|home=any) never has,
        # or the activated rule can never dedup re-proposals.
        battery_entity_ids = _battery_sensor_entity_ids(entity_ids)
        if battery_entity_ids:
            subject = "sensor"
            entities = battery_entity_ids
        elif subject == "unknown":
            # Nothing resolved at all: the normalizer's battery collection
            # came back empty AND no other evidence gave the candidate a
            # subject — a slug-only candidate_id ("low_battery_sensor_<id>")
            # whose evidence_paths list is empty or unparsable (issue #571).
            # Mirrors the normalizer, whose battery branch is gated on a
            # non-empty battery_sensor_ids (proposal_templates.py), so with
            # nothing resolved it never registers low_battery_sensors and
            # the key must not claim that predicate. Keying it anyway is
            # strictly worse than no key: EVERY such candidate — regardless
            # of which physical sensor it concerns — collides on one
            # constant "...|predicate=low_battery|...|entities=" string
            # (over-merging distinct sensors), while it can never match a
            # properly-evidenced duplicate about the very same sensor
            # (under-merging, the reported symptom). Returning None routes
            # these through _candidate_identity_hash exactly like other
            # null-key candidates (Bug 2 fix) already do.
            #
            # RETURNED DIRECTLY, not by falling through to the
            # subject/predicate "unknown" guard below: the window back-fill
            # there (subject=entry_window on "window"/"windows" prose) fires
            # first and would rescue the candidate straight back into a
            # constant key — window and door contacts being exactly the
            # battery-powered devices this leg sees most (pre-landing
            # review, reproduced across three independent passes).
            #
            # Gated on subject == "unknown" so the fix stays scoped to the
            # evidence-less shape. _battery_sensor_entity_ids only ever
            # returns sensor.* IDs, so it is also empty for a battery
            # candidate citing a lock, an alarm panel, a binary_sensor
            # contact, or two ambiguous non-battery sensors — those keep a
            # resolved subject, and blanking their predicate would make
            # them key identically to any unrelated predicate-less
            # candidate about the same entity, silently dropping one for
            # the other. They keep their pre-existing (base-parity) keying;
            # the mixed-shape mismatches that keying carries are recorded
            # in TODOS.md rather than traded for a new collision.
            return None
    elif _has_power_anomaly_signal(text, environmental=has_environmental_signal):
        predicate = "power_anomaly"
        if not entities and sensor_ids:
            entities = sensor_ids
    elif subject != "unknown" and _contains_any(
        text,
        ("stale", "staleness", "not updated", "last seen", "last updated"),
    ):
        # Mirrors the normalizer's staleness guard: a stale/dead-sensor
        # candidate must not key predicate=active, or an active motion rule
        # on the same sensor makes discovery drop it as already-covered
        # before the approval gate can return the honest "unsupported"
        # (verification round 4). Subject-less staleness candidates keep
        # keying None so identity-hash dedup applies — a shared
        # subject=unknown|predicate=staleness|entities= key would collide
        # across unrelated stale-tracker candidates.
        predicate = "staleness"
    elif "motion" in text or "activity" in text or inactive:
        # An inactivity proposal ("no motion for 24 hours", "vmd idle for 24
        # hours") is refused by the normalizer's motion routes. Keying it
        # predicate=active would let an active motion rule hide it as already
        # covered (issue #1166). Like staleness, it gets a predicate of its
        # own, and only with a resolved subject: subject-less inactivity
        # candidates key None so identity-hash dedup applies.
        if not inactive:
            # Refused when it cites several cameras (issue #1241), so it must
            # not key as the one-camera rule on the same sensors.
            predicate = (
                "active_several_cameras"
                if subject == "motion"
                and len(camera_ids) > 1
                and _normalized_rule(candidate, evidence_paths) is None
                else "active"
            )
        elif subject != "unknown":
            predicate = "inactivity"
    if predicate == "unavailable" and sensor_ids:
        subject = "sensor"
        entities = sensor_ids
    predicate, entities = _override_env_prose_steal(
        text, predicate, entities, sensor_ids, environmental=has_environmental_signal
    )

    low_side = _low_side_allowed(
        text, evidence_paths, environmental=has_environmental_signal
    )
    night, home = _resolve_night_home(
        evidence_paths,
        text,
        predicate,
        environmental=has_environmental_signal,
        low_side=low_side,
    )
    if (
        predicate == "power_anomaly"
        and _threshold_side(text, low_side=low_side) is not None
    ):
        # A threshold candidate keys as the threshold rule it registers
        # (#958 low side, #1197 high side): apart from a statistical one on
        # the same sensor, each side apart from the other, and covered by its
        # own rule. Only when it registers one: "window left open with the
        # temperature above 30" registers an entry rule, and keyed as the
        # temperature rule it would hide that rule's proposals (#1197 review).
        threshold_key = _threshold_rule_key(candidate, evidence_paths)
        if threshold_key is not None:
            return threshold_key
    if subject == "lock" and predicate == "unlocked":
        # The unlocked-lock rules never gate on night and key night=any, so a
        # night-worded proposal would never be covered by its own rule.
        night = "any"
    if subject == "unknown" and _contains_any(text, ("window", "windows")):
        subject = "entry_window"
    if predicate == "unknown" and "open" in text:
        predicate = "open"

    if subject == "unknown" and predicate == "unknown":
        return None
    if entry_unresolved and not entities:
        return None
    entities_csv = ",".join(sorted(set(entities)))
    return (
        f"v1|subject={subject}|predicate={predicate}|night={night}|"
        f"home={home}|scope=any|entities={entities_csv}"
    )


def _network_posture_key(posture_key: str, expected: bool) -> str:  # noqa: FBT001
    state = "on" if expected else "off"
    return (
        f"v1|subject=network_posture|predicate={posture_key}_{state}|night=any|"
        f"home=any|scope=any|entities="
    )


def _network_candidate_key(
    evidence_paths: list[str], text: str, pattern: str
) -> str | None:
    """
    Return the key for a candidate that cites the network section, else None.

    Mirrors ``proposal_templates._normalize_network_candidate`` through the
    shared readers in ``evidence_paths``: a client path keys on the client's
    pseudonymized key with the cited occupancy and night context, a posture
    path on the setting and the value the candidate wants an alert on.
    """
    client_keys = network_client_keys(evidence_paths)
    if client_keys:
        # Only accepted candidates need to mirror the normalizer; an
        # ambiguous one keys as "present" and is refused there anyway.
        predicate = network_client_direction(pattern, text) or "present"
        night = "1" if night_signal(evidence_paths, text) else "any"
        home = {"away": "0", "home": "1", "any": "any"}[
            presence_signal(evidence_paths, text)
        ]
        return (
            f"v1|subject=network_client|predicate={predicate}|night={night}|"
            f"home={home}|scope=any|entities={client_keys[0]}"
        )
    posture_keys = network_posture_keys(evidence_paths)
    if posture_keys:
        key = posture_keys[0]
        expected = network_posture_expected(key, text)
        if expected is None:
            expected = NETWORK_POSTURE_ALERT_VALUE[key]
        return _network_posture_key(key, expected)
    return None


def rule_semantic_key(  # noqa: C901, PLR0911, PLR0912, PLR0915
    rule: dict[str, Any],
) -> str | None:
    """Build a stable semantic key for an active/generated rule."""
    template_id = str(rule.get("template_id", ""))
    params = rule.get("params", {}) or {}
    if template_id in {"network_client_present_when", "network_client_absent_when"}:
        client_key = str(params.get("client_key", ""))
        if not client_key:
            return None
        predicate = "present" if template_id.endswith("present_when") else "absent"
        home = (
            "0"
            if params.get("require_away")
            else "1"
            if params.get("require_home")
            else "any"
        )
        night = "1" if params.get("require_night") else "any"
        return (
            f"v1|subject=network_client|predicate={predicate}|night={night}|"
            f"home={home}|scope=any|entities={client_key}"
        )
    if template_id == "network_posture_equals":
        posture_key = str(params.get("posture_key", ""))
        expected = params.get("expected")
        if not posture_key or not isinstance(expected, bool):
            return None
        return _network_posture_key(posture_key, expected)
    if template_id in {"unlocked_lock_when_home", "unlocked_lock_while_away"}:
        lock_id = str(params.get("lock_entity_id", ""))
        if not lock_id:
            return None
        # The away variant had no key, so its active rule never covered the
        # proposal it came from (issue #1138).
        home = "1" if template_id == "unlocked_lock_when_home" else "0"
        return (
            f"v1|subject=lock|predicate=unlocked|night=any|home={home}|scope=any|"
            f"entities={lock_id}"
        )
    if template_id == "alarm_disarmed_open_entry":
        entry_ids = sorted(set(_string_list(params.get("entry_entity_ids"))))
        if not entry_ids:
            return None
        entry_subject = (
            "entry_window"
            if any("window" in item for item in entry_ids)
            else "entry_door"
        )
        return (
            f"v1|subject={entry_subject}|predicate=open|night=any|home=any|scope=any|"
            f"entities={','.join(entry_ids)}"
        )
    if template_id == "open_any_window_at_night_while_away":
        return (
            "v1|subject=entry_window|predicate=open|night=1|home=0|scope=any|entities="
        )
    if template_id == "unknown_person_camera_no_home":
        camera_id = str(params.get("camera_entity_id", ""))
        if not camera_id and params.get("camera_selector") != "any":
            return None
        return (
            "v1|subject=camera|predicate=unknown_person|night=any|home=0|scope=any|"
            f"entities={camera_id}"
        )
    if template_id == "unknown_person_camera_when_home":
        camera_id = str(params.get("camera_entity_id", ""))
        if not camera_id and params.get("camera_selector") != "any":
            return None
        return (
            "v1|subject=camera|predicate=unknown_person|night=any|home=1|scope=any|"
            f"entities={camera_id}"
        )
    if template_id == "motion_without_camera_activity":
        motion_ids = sorted(set(_string_list(params.get("motion_entity_ids"))))
        if not motion_ids:
            return None
        return (
            "v1|subject=motion|predicate=active|night=any|home=any|scope=any|"
            f"entities={','.join(motion_ids)}"
        )
    if template_id == "motion_detected_at_night_while_alarm_disarmed":
        motion_ids = sorted(set(_string_list(params.get("motion_entity_ids"))))
        if not motion_ids:
            return None
        return (
            "v1|subject=motion|predicate=active|night=1|home=any|scope=any|"
            f"entities={','.join(motion_ids)}"
        )
    if template_id == "motion_detected_at_night_while_away":
        motion_ids = sorted(set(_string_list(params.get("motion_entity_ids"))))
        if not motion_ids:
            return None
        return (
            "v1|subject=motion|predicate=active|night=1|home=0|scope=any|"
            f"entities={','.join(motion_ids)}"
        )
    if template_id == "motion_detected_while_away":
        motion_ids = sorted(set(_string_list(params.get("motion_entity_ids"))))
        if not motion_ids:
            return None
        return (
            "v1|subject=motion|predicate=active|night=any|home=0|scope=any|"
            f"entities={','.join(motion_ids)}"
        )
    if template_id == "unavailable_sensors_while_home":
        sensor_ids = sorted(set(_string_list(params.get("sensor_entity_ids"))))
        if not sensor_ids:
            return None
        return (
            "v1|subject=sensor|predicate=unavailable|night=any|home=1|scope=any|"
            f"entities={','.join(sensor_ids)}"
        )
    if template_id == "unavailable_sensors":
        sensor_ids = sorted(set(_string_list(params.get("sensor_entity_ids"))))
        if not sensor_ids:
            return None
        return (
            "v1|subject=sensor|predicate=unavailable|night=any|home=any|scope=any|"
            f"entities={','.join(sensor_ids)}"
        )
    if template_id == LOW_BATTERY_SENSORS_TEMPLATE:
        sensor_ids = sorted(set(_string_list(params.get("sensor_entity_ids"))))
        if not sensor_ids:
            return None
        return (
            "v1|subject=sensor|predicate=low_battery|night=any|home=any|scope=any|"
            f"entities={','.join(sensor_ids)}"
        )
    if template_id in {"baseline_deviation", "time_of_day_anomaly"}:
        entity_id = str(params.get("entity_id", ""))
        if not entity_id:
            return None
        return (
            f"v1|subject=sensor|predicate=power_anomaly"
            f"|template={template_id}|entities={entity_id}"
        )
    if template_id == "sensor_threshold_condition":
        sensor_id = str(params.get("sensor_entity_id", ""))
        if not sensor_id:
            return None
        # Keyed as its candidate is, context included, so the rule covers a
        # later proposal of the same idea (#958 low side, #1197 high side).
        predicate = (
            "power_threshold_below"
            if params.get("below") is True
            else "power_threshold"
        )
        night = "1" if params.get("require_night") else "any"
        home = (
            "0"
            if params.get("require_away")
            else "1"
            if params.get("require_home")
            else "any"
        )
        return (
            f"v1|subject=sensor|predicate={predicate}|night={night}|"
            f"home={home}|scope=any|entities={sensor_id}"
        )
    if template_id == "entity_state_duration":
        entity_id = str(params.get("entity_id", ""))
        target_state = str(params.get("target_state", ""))
        if not entity_id:
            return None
        return (
            f"v1|subject=entity|predicate=state_duration"
            f"|entities={entity_id}|state={target_state}"
        )
    if template_id == "entity_staleness":
        entity_id = str(params.get("entity_id", ""))
        if not entity_id:
            return None
        return f"v1|subject=entity|predicate=staleness|entities={entity_id}"
    return None


def rule_key_covers_candidate_key(rule_key: str, candidate_key: str) -> bool:
    """
    Return True if rule_key semantically covers candidate_key.

    For most templates the keys are structurally identical and simple equality
    suffices. For baseline_deviation / time_of_day_anomaly, rule_semantic_key
    embeds |template=<name>| and omits |night=|home=|scope=|, while
    candidate_semantic_key always emits those context fields. When |template=|
    is present in the rule key, normalize both to subject+predicate+entities
    before comparing.

    For superset-safe predicates, a rule keyed night=any / home=any also
    covers a candidate keying the specific value: the rule fires in a
    superset of the candidate's conditions. Without this, a pre-#524
    approved unavailable_sensors rule (home=any) stops covering the same
    idea once structured evidence keys the candidate home=1 — the candidate
    is re-proposed as a new while_home rule and approving it double-alerts
    on every occupied-hours outage (issue #524 red-team). The converse is
    NOT coverage: a home=1 rule is silent while away and cannot cover a
    home=any candidate.
    """
    if rule_key == candidate_key:
        return True
    if "|template=" in rule_key:
        return _SEMANTIC_KEY_CONTEXT_RE.sub(
            "", rule_key
        ) == _SEMANTIC_KEY_CONTEXT_RE.sub("", candidate_key)
    return _key_fields_covered(rule_key, candidate_key)


# Predicates whose rule templates carry no firing qualifier OUTSIDE the
# semantic key, so night=any|home=any truly means "fires unconditionally".
# NOT safe (issue #524 adversarial review, empirically reproduced):
# predicate=active — motion_without_camera_activity keys any/any but fires
# only while cameras are idle; predicate=open — alarm_disarmed_open_entry
# keys any/any but fires only while the alarm is disarmed. Generalized
# any-covers-specific for those falsely reports distinct night/away
# candidates as already covered (promote flow returns "already_active").
_SUPERSET_SAFE_PREDICATES = frozenset({"unavailable"})


def _key_fields_covered(rule_key: str, candidate_key: str) -> bool:
    """Field-wise coverage: rule night/home 'any' covers a specific value."""
    rule_fields = rule_key.split("|")
    candidate_fields = candidate_key.split("|")
    if len(rule_fields) != len(candidate_fields):
        return False
    predicate = next(
        (
            field.removeprefix("predicate=")
            for field in rule_fields
            if field.startswith("predicate=")
        ),
        "",
    )
    if predicate not in _SUPERSET_SAFE_PREDICATES:
        return False
    for rule_field, candidate_field in zip(rule_fields, candidate_fields, strict=True):
        if rule_field == candidate_field:
            continue
        prefix, _, rule_value = rule_field.partition("=")
        candidate_prefix, _, _candidate_value = candidate_field.partition("=")
        if (
            prefix != candidate_prefix
            or prefix not in ("night", "home")
            or rule_value != "any"
        ):
            return False
    return True


def entity_evidence_path(entity_id: str) -> str:
    """
    Render the canonical evidence path citing one concrete entity.

    Deliberately adjacent to _extract_entity_ids, which parses this exact
    shape: a writer and a parser of the same string in two modules is the
    mirror drift this file keeps paying for (#516, #518, #522, #524).
    """
    return f"entities[entity_id={entity_id}].state"


def battery_evidence_entity_id(
    candidate: dict[str, Any],
    battery_entity_ids: list[str],
) -> str | None:
    """
    Resolve the battery sensor a low-battery candidate names but never cites.

    Issue #571: the discovery LLM routinely writes the device address into
    the candidate_id slug ("low_battery_sensor_0xffffaa67127301f8") and its
    prose while leaving evidence_paths empty, despite the prompt's ENTITY
    REQUIREMENT. Such a candidate cannot key semantically at all (see the
    battery leg of candidate_semantic_key), so it can never dedup against a
    properly-evidenced proposal about the very same sensor, and the user is
    left with two cards for one idea.

    ``battery_entity_ids`` is the caller's list of battery-LEVEL sensors
    that actually exist; the caller classifies them, so this stays a pure
    function over text. The device token comes from battery_slug_device_token
    — same gate, same narrowness — and must match a WHOLE object-id token,
    not a substring, so one address can never resolve a longer address that
    merely starts with it.

    Exactly one match is required. Zero means the address names nothing this
    home reports and there is nothing honest to cite; two or more means the
    address is ambiguous, and attaching the wrong sensor would let a real
    low-battery card be dropped as a duplicate of an unrelated one — the
    one outcome this whole feature treats as worse than doing nothing.
    """
    device_token = battery_slug_device_token(candidate)
    if device_token is None:
        return None
    matches = {
        entity_id
        for entity_id in battery_entity_ids
        if device_token in _SLUG_TOKEN_SPLIT_RE.split(entity_id.lower())
    }
    if len(matches) != 1:
        return None
    return next(iter(matches))


def _extract_entity_ids(evidence_paths: list[str]) -> list[str]:
    entity_ids: list[str] = []
    for path in evidence_paths:
        if path.startswith("entities[entity_id="):
            entity_id = path.split("entities[entity_id=", 1)[1].split("]", 1)[0]
            entity_id = entity_id.strip(_EVIDENCE_QUOTE_CHARS)
            if entity_id:
                entity_ids.append(entity_id)
        elif "entity_ids contains " in path:
            # LLM-generated format: entities[entity_ids contains sensor.foo].state
            part = path.split("entity_ids contains ", 1)[1]
            entity_id = part.split("]")[0].strip().strip(_EVIDENCE_QUOTE_CHARS)
            if entity_id:
                entity_ids.append(entity_id)
        elif path.startswith("entities["):
            # Bare-bracket format: entities[sensor.foo].state (issue #522).
            # Mirrors proposal_templates._extract_entity_id_from_evidence_path:
            # the bracket token must be a dot-notation entity ID with a known
            # HA domain, so index-based brackets (entities[31].state, issue
            # #518) and snapshot paths (entities[derived.is_night]) still
            # resolve nothing.
            token = path.split("entities[", 1)[1].split("]", 1)[0]
            token = token.strip(_EVIDENCE_QUOTE_CHARS)
            token_match = _BARE_BRACKET_TOKEN_RE.match(token)
            if token_match is not None:
                entity_id = token_match.group(1)
                if entity_id.split(".", 1)[0] in _BARE_BRACKET_DOMAINS:
                    entity_ids.append(entity_id)
    return entity_ids


def _is_motion_named(entity_id: str) -> bool:
    # Covers are never motion subjects: Motion Blinds names real blinds and
    # garage doors cover.motionblinds_* (issue #1176 review). Mirrors
    # _is_motion_subject_id in proposal_templates.py.
    return not entity_id.startswith("cover.") and (
        "motion" in entity_id or "vmd" in entity_id
    )


def _is_motion_sensor_named(
    entity_id: str, motion_class_ids: frozenset[str] = frozenset()
) -> bool:
    # Stricter test for a motion sensor named after a door: only a
    # binary_sensor or a domainless ID, as _is_motion_sensor_id in
    # proposal_templates.py (issue #1136).
    if "." in entity_id and not entity_id.startswith("binary_sensor."):
        return False
    return "motion" in entity_id or "vmd" in entity_id or entity_id in motion_class_ids


def _extract_text_motion_ids(
    text: str, motion_class_ids: frozenset[str] = frozenset()
) -> list[str]:
    """Motion binary_sensor IDs written in candidate prose (#518, #961)."""
    entity_ids: list[str] = []
    for match in _TEXT_ENTITY_ID_RE.finditer(text):
        entity_id = match.group(1)
        if entity_id.startswith("binary_sensor.") and (
            _is_motion_named(entity_id) or entity_id in motion_class_ids
        ):
            entity_ids.append(entity_id)
    return sorted(set(entity_ids))


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)


# --- Environmental occupancy-context sanitizer (issue #541 field data) ---
#
# The discovery prompt's ENVIRONMENTAL SENSOR RULE forbids conditioning
# environmental candidates on occupancy, but the LLM violates it every cycle,
# storing draft cards that promise conditioning ("While Away During Day") the
# activated context-free rule never has. This section is the deterministic
# enforcement layer. Design constraints proven by adversarial review:
#
# - Path recognition delegates to evidence_paths.canonicalize_evidence_path —
#   the local-regex version missed quoted, "!"-negated, "is false", and
#   bare-alias spellings that keying itself counts as context.
# - A prose clause is removed only when its content is ENTIRELY context
#   vocabulary plus glue words ("pure decoration"): first-trigger-wins
#   removal gutted "alert when <core> while nobody is home" to "alert.",
#   and bare-word vocabulary matched "home temperature", "Home Assistant",
#   and "7-day average" (cross-model adversarial, reproduced).
# - Threshold-prose candidates are excluded outright: a day-only threshold
#   keys night=any|home=any, and clause removal swallowed "exceeds 1000 ppm
#   during the day", silently rewriting an approvable threshold rule into a
#   baseline rule (cross-model adversarial, reproduced).
# - Per-field length cap: the removal loop is quadratic in the worst case
#   and DISCOVERY_OUTPUT_SCHEMA does not bound prose length — an 80 KB
#   hostile field measurably stalled the event loop for ~50 s.
# - The sanitized candidate must key identically to the original; when the
#   only environmental signal lives inside a removed clause the predicate
#   flips to unknown and the candidate becomes unpromotable, so any key
#   drift reverts the whole sanitize (adversarial review, reproduced).

_ENV_CONTEXT_CANONICAL_PATHS = frozenset(
    {
        "derived.anyone_home",
        "derived.people_home",
        "derived.is_night",
    }
)

# Clause openers. "at night", "if away", and "with nobody home" decorate
# candidates without the while/when spellings (red-team review), so the
# trigger set is broad — safety comes from the pure-decoration residue
# check, not from trigger rarity.
_ENV_CONTEXT_CLAUSE_TRIGGER_RE = re.compile(
    r"\b(while|whilst|when|during|at|if|with)\b",
    re.IGNORECASE,
)
# A "." bounds a clause only when it is not part of a dotted token
# ("derived.anyone_home", "pm2.5") — otherwise the machine-syntax clause
# "while not derived.anyone_home" truncates at "derived" and is never
# recognized as pure decoration.
_ENV_CLAUSE_BREAK_RE = re.compile(r"[,;:]|\.(?!\w)")
# Context vocabulary, matched per whole token after a non-alphanumeric
# split (so machine spellings like "derived.anyone_home" decompose into
# vocabulary tokens too).
_ENV_CONTEXT_TOKEN_RE = re.compile(
    r"^(?:home|away|night(?:time)?|overnight|day(?:time)?|occupan\w*|occupied|"
    r"unoccupied|presen(?:t|ce)|nobody|noone|anyone|someone|everyone|people)$",
    re.IGNORECASE,
)
# Connective/filler tokens that may appear inside a pure-decoration clause
# without making it substantive ("while it is daytime and someone is home").
_ENV_CLAUSE_GLUE_TOKENS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "at",
        "currently",
        "derived",
        "during",
        "false",
        "hour",
        "hours",
        "if",
        "in",
        "is",
        "it",
        "no",
        "not",
        "of",
        "one",
        "only",
        "or",
        "still",
        "the",
        "true",
        "was",
        "were",
        "when",
        "while",
        "whilst",
        "with",
    }
)
_ENV_PARENTHETICAL_RE = re.compile(r"\s*\(([^()]{0,120})\)")
_ENV_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
# Fields longer than this skip prose stripping entirely (structural strips
# still apply): the clause-removal loop re-scans after each removal, and
# schema-valid hostile prose has no length bound.
_MAX_PROSE_STRIP_LEN = 2000
_MAX_CLAUSE_STRIP_PASSES = 10
_MIN_STRIPPED_PROSE_LEN = 8

# candidate_id tokens popped from the tail (garage_temp_baseline_deviation_
# away_day -> garage_temp_baseline_deviation). Trailing-only so mid-slug
# tokens stay untouched.
_ENV_CONTEXT_ID_TOKENS = frozenset(
    {
        "away",
        "day",
        "daytime",
        "home",
        "night",
        "nighttime",
        "occupied",
        "overnight",
        "present",
        "unoccupied",
    }
)
# Connectives left dangling once a context token is popped
# ("co2_while_away" -> "co2_while" -> "co2"); popped only AFTER a context
# pop so legitimate slugs never lose these tokens.
_ENV_ID_CONNECTIVE_TOKENS = frozenset(
    {"and", "at", "during", "if", "in", "no", "not", "when", "while", "whilst", "with"}
)


def _is_env_context_path(path: str) -> bool:
    """Report whether a path canonicalizes to an occupancy/night derived path."""
    canonical = canonicalize_evidence_path(path)
    return canonical.removeprefix("not ").strip() in _ENV_CONTEXT_CANONICAL_PATHS


def _is_pure_context_clause(clause: str) -> bool:
    """
    Report whether the clause is entirely context vocabulary plus glue.

    Any substantive token ("temperature", "assistant", "7", "average")
    disqualifies the clause, so "when the home temperature deviates",
    "when Home Assistant restarts", and "the 7-day average" all survive
    while "while it is daytime and someone is home" is removed.
    """
    saw_vocab = False
    for token in _ENV_TOKEN_SPLIT_RE.split(clause.lower()):
        if not token:
            continue
        if _ENV_CONTEXT_TOKEN_RE.match(token):
            saw_vocab = True
            continue
        if token not in _ENV_CLAUSE_GLUE_TOKENS:
            return False
    return saw_vocab


def _strip_env_context_clauses(text: str) -> str:
    """
    Remove pure-decoration occupancy/time clauses from candidate prose.

    A clause runs from a trigger word to the next punctuation break (or end
    of string) and is removed only when _is_pure_context_clause holds.
    Parenthetical decoration ("(Away, Daytime)") is removed by the same
    residue test. Falls back to the original text when the remainder is too
    short to stand as prose; oversized fields are returned untouched (see
    _MAX_PROSE_STRIP_LEN).
    """
    if len(text) > _MAX_PROSE_STRIP_LEN:
        return text
    removed_any = False
    result = text
    # Bounded re-scan: spans shift after each removal, and every pass
    # removes at least one trigger word, so the pass cap is a formality.
    for _ in range(_MAX_CLAUSE_STRIP_PASSES):
        match = None
        for candidate_match in _ENV_CONTEXT_CLAUSE_TRIGGER_RE.finditer(result):
            break_match = _ENV_CLAUSE_BREAK_RE.search(result, candidate_match.end())
            end = break_match.start() if break_match else len(result)
            clause = result[candidate_match.start() : end]
            if _is_pure_context_clause(clause):
                match = (candidate_match.start(), end)
                break
        if match is None:
            break
        start, end = match
        # Eat the whitespace before the trigger so no double space remains.
        while start > 0 and result[start - 1].isspace():
            start -= 1
        result = result[:start] + result[end:]
        removed_any = True

    def _drop_pure_parenthetical(paren_match: re.Match[str]) -> str:
        if _is_pure_context_clause(paren_match.group(1)):
            return ""
        return paren_match.group(0)

    without_parens = _ENV_PARENTHETICAL_RE.sub(_drop_pure_parenthetical, result)
    if without_parens != result:
        result = without_parens
        removed_any = True
    if not removed_any:
        return text
    # Cleanup: separators left dangling where a clause was cut out.
    result = re.sub(r"\s+([.,;:])", r"\1", result)
    result = re.sub(r"([.,;:]){2,}", r"\1", result)
    result = re.sub(r"\s{2,}", " ", result).strip(" ,;:")
    if len(result.strip()) < _MIN_STRIPPED_PROSE_LEN:
        return text
    return result


def _strip_env_context_id_tokens(candidate_id: str) -> str:
    """Pop trailing context tokens (and then-dangling connectives) from a slug."""
    tokens = candidate_id.split("_")
    popped_context = False
    while len(tokens) > 1:
        tail = tokens[-1].lower()
        if tail in _ENV_CONTEXT_ID_TOKENS:
            # Protect the time_of_day template slug: popping its "day"
            # would corrupt attic_temp_time_of_day_anomaly-style ids.
            if tail == "day" and [t.lower() for t in tokens[-3:]] == [
                "time",
                "of",
                "day",
            ]:
                break
            tokens.pop()
            popped_context = True
            continue
        if popped_context and tail in _ENV_ID_CONNECTIVE_TOKENS:
            tokens.pop()
            continue
        break
    return "_".join(tokens)


def _normalized_rule(
    candidate: dict[str, Any], evidence_paths: list[str]
) -> NormalizedRule | None:
    """Return the rule the normalizer registers for *candidate*, else None."""
    # Deferred: proposal_templates is the larger module and nothing else in
    # this one needs it.
    from .proposal_templates import normalize_candidate  # noqa: PLC0415

    try:
        return normalize_candidate({**candidate, "evidence_paths": evidence_paths})
    except (TypeError, ValueError, AttributeError, UnicodeError):
        # The normalizer also converts fields the key never reads
        # (confidence_hint, the candidate_id hash). Keys are rebuilt from
        # every stored proposal and discovery record on each run, so one
        # malformed record must not fail the run (#1168 review).
        return None


def _threshold_rule_key(
    candidate: dict[str, Any], evidence_paths: list[str]
) -> str | None:
    """
    Key of the threshold rule the normalizer registers, else None (#1197).

    Asked directly rather than mirrored, as for lock durations: the rule's
    side, its one sensor and its context then match by construction, and a
    candidate the normalizer sends to another template keeps its own key.
    """
    normalized = _normalized_rule(candidate, evidence_paths)
    if normalized is None or normalized.template_id != "sensor_threshold_condition":
        return None
    return rule_semantic_key(
        {"template_id": normalized.template_id, "params": normalized.params}
    )


def _has_unknown_person_signal(text: str) -> bool:
    """Mirror of the normalizer's _UNKNOWN_TERMS and _PERSON_TERMS check."""
    return _contains_any(
        text, ("unknown", "unrecognized", "stranger", "unidentified", "indeterminate")
    ) and _contains_any(text, ("person", "people", "face", "occupant", "resident"))


def _duration_rule_key(
    candidate: dict[str, Any], evidence_paths: list[str], *, lock: bool
) -> str | None:
    """
    Key of the state-duration rule the normalizer registers, else None.

    On a lock with ``lock``, else on a door or window (#1171).

    Approving a lock candidate with a duration ("unlocked for more than 2
    hours") registers entity_state_duration on the lock, so the candidate
    must key as that rule or the active rule never covers it (#1165). The
    normalizer is asked directly rather than mirrored: its branches before
    the lock-duration one (availability, alarm with motion, entries found
    from other path shapes) send many lock-citing candidates elsewhere, and
    a hand-copied check keyed them as the lock, so an active lock rule hid
    those distinct proposals (#1168 review).
    """
    normalized = _normalized_rule(candidate, evidence_paths)
    if normalized is None or normalized.template_id != "entity_state_duration":
        return None
    if str(normalized.params.get("entity_id", "")).startswith("lock.") != lock:
        return None
    return rule_semantic_key(
        {"template_id": normalized.template_id, "params": normalized.params}
    )


def _candidate_text_blob(candidate: dict[str, Any]) -> str:
    """Lowercased prose blob shared by keying and the sanitizer gate."""
    return " ".join(
        [
            str(candidate.get("title", "")),
            str(candidate.get("summary", "")),
            candidate_pattern_prose(candidate),
            str(candidate.get("suggested_type", "")),
        ]
    ).lower()


def _env_sanitizer_gate_passes(key: str, candidate: dict[str, Any]) -> bool:
    """
    Gate the sanitizer to collapsed-key environmental statistical candidates.

    Only that shape may be touched: the key must read subject=sensor,
    predicate=power_anomaly, night=any, home=any; threshold prose and
    non-environmental candidates are excluded.
    """
    fields = dict(part.split("=", 1) for part in key.split("|")[1:] if "=" in part)
    if (
        fields.get("subject") != "sensor"
        or fields.get("predicate") != "power_anomaly"
        or fields.get("night") != "any"
        or fields.get("home") != "any"
    ):
        return False
    text = _candidate_text_blob(candidate)
    # Threshold prose routes to sensor_threshold_condition; clause removal
    # would swallow the threshold phrase and silently reroute the rule
    # (cross-model adversarial, reproduced) — thresholds pass untouched.
    evidence_paths = _string_list(candidate.get("evidence_paths"))
    entity_ids = _extract_entity_ids(evidence_paths)
    named_battery_ids = _named_battery_sensor_entity_ids(entity_ids)
    env_class_ids = usable_environmental_class_entity_ids(
        candidate,
        low_battery=_has_low_battery_signal(
            text, str(candidate.get("candidate_id", "")).lower()
        ),
    )
    environmental = _has_environmental_candidate_signal(
        text,
        entity_ids,
        named_battery_ids,
        "sensor",
        env_class_ids,
    )
    low_side = _low_side_allowed(text, evidence_paths, environmental=environmental)
    return environmental and _threshold_side(text, low_side=low_side) is None


def sanitize_environmental_candidate(
    candidate: dict[str, Any],
) -> dict[str, Any] | None:
    """
    Strip occupancy/night decoration from an environmental statistical candidate.

    Deterministic enforcement of the discovery prompt's ENVIRONMENTAL SENSOR
    RULE (issue #541): drops occupancy/night derived evidence paths (every
    spelling canonicalize_evidence_path recognizes), pure-decoration prose
    clauses, and trailing context tokens from the candidate_id (which seeds
    the rule ID) BEFORE the candidate is keyed and stored, so the approval
    card describes the context-free rule that Approve actually creates.

    Gated on the candidate's own collapsed key (subject=sensor,
    predicate=power_anomaly, night=any, home=any), the absence of numeric
    threshold prose, and the shared environmental verdict — threshold
    candidates (whose sensor_threshold_condition params legitimately keep
    require_night/require_away/require_home), availability candidates, and
    every non-environmental leg pass through untouched. The sanitized copy
    must derive the SAME semantic key as the original; any drift reverts the
    sanitize entirely. Returns the sanitized copy, or None when the
    candidate is out of scope, nothing needed stripping, or the key-drift
    guard fired. The environmental_context_stripped marker means decoration
    was removed; prose stripping is best-effort, so residual decoration
    (e.g. a leading "Nighttime" adjective) may survive in rare shapes.
    """
    key = candidate_semantic_key(candidate)
    if not key or not _env_sanitizer_gate_passes(key, candidate):
        return None

    changed = False
    sanitized: dict[str, Any] = dict(candidate)

    raw_paths = candidate.get("evidence_paths")
    if isinstance(raw_paths, list):
        kept_paths = [
            path
            for path in raw_paths
            if not (isinstance(path, str) and _is_env_context_path(path))
        ]
        if len(kept_paths) != len(raw_paths):
            sanitized["evidence_paths"] = kept_paths
            changed = True

    for field in ("title", "summary", "pattern"):
        value = candidate.get(field)
        if isinstance(value, str) and value:
            stripped = _strip_env_context_clauses(value)
            if stripped != value:
                sanitized[field] = stripped
                changed = True

    candidate_id = candidate.get("candidate_id")
    if isinstance(candidate_id, str) and candidate_id:
        stripped_id = _strip_env_context_id_tokens(candidate_id)
        if stripped_id != candidate_id:
            sanitized["candidate_id"] = stripped_id
            changed = True

    if not changed:
        return None
    # Key-invariance guard: when the only environmental signal lived inside
    # a removed clause, the sanitized candidate would key predicate=unknown
    # and become unpromotable — revert rather than corrupt (adversarial
    # review, reproduced).
    if candidate_semantic_key(sanitized) != key:
        return None
    sanitized["environmental_context_stripped"] = True
    return sanitized
