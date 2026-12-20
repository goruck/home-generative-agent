"""
Canonical ``derived.*`` evidence-path handling for discovery (issue #524).

Single source of truth for resolving occupancy and night context from a
discovery candidate's ``evidence_paths`` plus its prose. The normalizer
(``proposal_templates``), the semantic dedup keys (``discovery_semantic``),
and the discovery engine all resolve through this module so their answers
cannot drift — the proposals card mirrors ``presence_signal`` /
``night_signal`` in JS (``www/hga-proposals-card.js``).

Structured evidence paths are the primary signal because candidate prose
may not be English forever (issue #524 groundwork for translating discovery
``title``/``summary``); the English regexes remain as a legacy fallback for
candidates generated before the CONTEXT REQUIREMENT prompt clause existed.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

ANYONE_HOME_PATH: Final = "derived.anyone_home"
NOT_ANYONE_HOME_PATH: Final = "not derived.anyone_home"
IS_NIGHT_PATH: Final = "derived.is_night"
NOT_IS_NIGHT_PATH: Final = "not derived.is_night"

PresenceSignal = Literal["away", "home", "any"]

# Matches anyone_home == false / anyone_home = 0 / anyone_home=False etc.
# Machine syntax: checked before the prose term patterns so a candidate
# carrying both an anyone_home expression and contrary direction words
# resolves from the unambiguous expression, not the prose.
ANYONE_HOME_FALSE_PATTERN = re.compile(
    r"anyone_home\s*(?:==?\s*|\bis\s+)(?:false|0)\b", re.IGNORECASE
)
ANYONE_HOME_TRUE_PATTERN = re.compile(
    r"anyone_home\s*(?:==?\s*|\bis\s+)(?:true|1)\b", re.IGNORECASE
)
# The negated derived path spelled inside pattern/prose text rather than as
# its own evidence path ("is_night AND not derived.anyone_home") — machine
# syntax like the expressions above, language-independent, same tier.
NOT_ANYONE_HOME_TEXT_PATTERN = re.compile(r"(?:\bnot\s+|!)\s*derived\.anyone_home")
# Away/home occupancy wording. Word-bounded so "present" doesn't match
# "presence" (an availability candidate about presence sensors is not a
# someone-is-home condition) and "home" doesn't match "anyone_home"/
# "armed_home" (issue #514 adversarial review). "nobody/no one (is) (at)
# home" is matched with optional filler words — bare "nobody home" missed
# the flagship phrasing "nobody is home" (issue #516 adversarial review).
# One compiled pattern per direction, shared by the normalizer and the
# semantic keys: an asymmetric pair would key a candidate home=1 while its
# activated rule keys home=0, breaking dedup in both directions (issue #518
# Codex structured review, empirically reproduced).
AWAY_TERMS_PATTERN = re.compile(
    r"\b(?:away|no(?:body|\s+one)\s+(?:is\s+)?(?:at\s+)?home|empty|unoccupied"
    r"|no occupants|without occupants)\b"
)
HOME_TERMS_PATTERN = re.compile(
    r"\b(?:someone home|occupied|home|present|occupants|residents)\b"
)

# Union of Python's and JavaScript's \s classes so the card mirror
# canonicalizes identically: JS \s includes U+FEFF (Python's does not);
# Python \s includes U+0085 and U+001C-U+001F (JS's does not). The JS
# mirror normalizes the same union.
_WHITESPACE_RE = re.compile("[\\s\ufeff]+")
# Quote characters the LLM sometimes wraps around a whole path — the
# discovery prompt itself renders the negated form inside single quotes
# ("the exact string 'not derived.anyone_home'"), so wrapped spellings are
# an expected output mode (cf. _EVIDENCE_QUOTE_CHARS in the entity-ID
# parsers).
_QUOTE_CHARS = "'\"`"
_NOT_PREFIX_RE = re.compile(r"^(?:not\s+|!\s*)")
# Trailing boolean comparisons the LLM appends to a derived path instead of
# using the canonical negated form ("derived.anyone_home == false"). Values
# are optionally quoted (LLM output variance) and include the HA state
# idiom (off/no, on/yes) alongside JSON booleans — the snapshot vocabulary
# the model reads is dominated by on/off entity states.
_FALSE_SUFFIX_RE = re.compile(r"\s*(?:==?\s*|\bis\s+)['\"`]?(?:false|0|off|no)['\"`]?$")
_TRUE_SUFFIX_RE = re.compile(r"\s*(?:==?\s*|\bis\s+)['\"`]?(?:true|1|on|yes)['\"`]?$")
# Bare derived-key spellings the LLM emits without the "derived." prefix —
# unambiguous (no HA domain is named "anyone_home"/"is_night"), so they
# alias to the canonical paths.
_DERIVED_ALIASES: Final = {
    "anyone_home": ANYONE_HOME_PATH,
    "is_night": IS_NIGHT_PATH,
}


# The camera an evidence path cites, in every bracket form the model writes:
# camera_activity[entity_id=camera.x], camera_activity[camera_entity_id=x]
# (the domain may be left off there, and the "=" spaced or missing),
# camera_activity[last_activity for camera.x], entities[entity_id=camera.x],
# entities[entity_ids contains camera.x] and entities[camera.x]. The ID may be
# quoted.
_CAMERA_ACTIVITY_PATH_RE = re.compile(
    r"^camera_activity\[(?:"
    r"(?:(?:camera_)?entity_id(?:[ \t]*=|[ \t])|entity_ids contains )"
    r"[ \t]*['\"`]?(?:camera\.)?"
    r"|[a-z_]+ for [ \t]*['\"`]?camera\."
    r")([a-z0-9_]+)['\"`]?[ \t]*\]"
)
_CAMERA_ENTITY_PATH_RE = re.compile(
    r"^entities\[(?:entity_id=|entity_ids contains )?"
    r"[ \t]*['\"`]?camera\.([a-z0-9_]+)['\"`]?[ \t]*\]"
)


# "unknown person", "unrecognized adult face", "a stranger": the text names a
# person nobody knows. Whole words, close together, so "camera interface
# status unknown" and "person.sam is unknown" do not count.
_UNKNOWN_PERSON_RE = re.compile(
    r"\bstrangers?\b|"
    r"\b(?:unknown|unrecognized|unidentified|indeterminate)[ _-]+(?:[a-z]+[ _-]+)?"
    r"(?:persons?|people|faces?|occupants?|residents?)(?![a-z0-9_]|\.[a-z0-9_])"
)
_PERSON_WORD_RE = re.compile(
    r"\b(?:persons?|people|faces?|occupants?|residents?)(?![a-z0-9_]|\.[a-z0-9_])"
)
_NO_UNKNOWN_PERSON_RE = re.compile(
    r"\b(?:no|without(?: an?| any)?)[ _-]+"
    r"(?:unknown|unrecognized|unidentified|indeterminate|strangers?)\b"
)


def states_unknown_person(text: str, evidence_paths: object) -> bool:
    """
    Return True when a proposal is about an unknown person (issue #1241).

    Stricter than the normalizer's any-words check, because it takes a
    proposal away from the alarm and motion rules. Beside evidence on who the
    camera recognized, the two words need not be together; the caller has
    checked the first one.
    """
    if _NO_UNKNOWN_PERSON_RE.search(text):
        return False
    if _UNKNOWN_PERSON_RE.search(text):
        return True
    return (
        _PERSON_WORD_RE.search(text) is not None
        and isinstance(evidence_paths, (list, tuple))
        and any(
            isinstance(path, str) and "recognized_people" in path
            for path in evidence_paths
        )
    )


def _strip_camera_path(path: str) -> str:
    # Spaces and tabs only, named outright: \s and strip() differ between
    # Python and the card's JS (U+FEFF, U+0085), and the two must agree.
    return path.strip(" \t" + _QUOTE_CHARS)


def cites_camera_activity(evidence_paths: object) -> bool:
    """
    Return True when a path cites a camera's activity, not just the camera.

    A ``camera_activity[...]`` path says the proposal is about what the
    camera saw. An ``entities[...camera.x]`` path only names the camera
    beside the proposal's real subject, so a "motion while away" proposal
    that cites one keeps its plain motion rule (issue #1220).
    """
    if not isinstance(evidence_paths, (list, tuple)):
        return False
    return any(
        isinstance(path, str)
        and _CAMERA_ACTIVITY_PATH_RE.match(_strip_camera_path(path)) is not None
        for path in evidence_paths
    )


def camera_evidence_entity_ids(evidence_paths: object) -> list[str]:
    """
    Return the cameras the evidence paths cite, first cited first.

    The one reader of a candidate's camera, shared by the normalizer (which
    builds the rule on the first camera) and the dedup key, so the two cannot
    name different cameras for one proposal (issue #1220). A camera is read
    from the evidence only; nothing is inferred from the candidate ID.
    """
    if not isinstance(evidence_paths, (list, tuple)):
        return []
    camera_ids: list[str] = []
    for path in evidence_paths:
        if not isinstance(path, str):
            continue
        stripped = _strip_camera_path(path)
        match = _CAMERA_ACTIVITY_PATH_RE.match(
            stripped
        ) or _CAMERA_ENTITY_PATH_RE.match(stripped)
        if match is None:
            continue
        camera_id = f"camera.{match.group(1)}"
        if camera_id not in camera_ids:
            camera_ids.append(camera_id)
    return camera_ids


def canonicalize_evidence_path(path: str) -> str:
    """
    Normalize an evidence path for membership checks.

    Lowercases, collapses whitespace, rewrites ``!x`` to ``not x``, and
    folds a trailing boolean comparison into the negation: ``x == false`` /
    ``x = 0`` negates, ``x == true`` / ``x = 1`` is the bare path, and a
    double negation (``not x == false``) resolves positive. Consumers were
    previously literal string membership checks, so any spelling variant
    silently fell through to the English-prose fallback (issue #524).
    """
    canonical = _WHITESPACE_RE.sub(" ", path.lower()).strip()
    canonical = canonical.strip(_QUOTE_CHARS).strip()
    negated = False
    # Loop so stacked prefixes fold by parity ("!!x", "not not x").
    while prefix := _NOT_PREFIX_RE.match(canonical):
        negated = not negated
        # Re-strip quotes: inner-quoted variants ("not 'derived.x'") keep a
        # wrapping quote after the prefix is removed and would miss every
        # structured tier (adversarial review).
        canonical = canonical[prefix.end() :].strip(_QUOTE_CHARS).strip()
    if _FALSE_SUFFIX_RE.search(canonical):
        negated = not negated
        canonical = _FALSE_SUFFIX_RE.sub("", canonical)
    else:
        canonical = _TRUE_SUFFIX_RE.sub("", canonical)
    canonical = canonical.strip(_QUOTE_CHARS).strip()
    canonical = _DERIVED_ALIASES.get(canonical, canonical)
    return f"not {canonical}" if negated else canonical


def canonical_evidence_paths(evidence_paths: object) -> frozenset[str]:
    """Canonicalized path set; tolerates malformed LLM output shapes."""
    if not isinstance(evidence_paths, (list, tuple, set, frozenset)):
        return frozenset()
    paths = cast("Iterable[object]", evidence_paths)
    return frozenset(
        canonicalize_evidence_path(path) for path in paths if isinstance(path, str)
    )


def has_derived_path(evidence_paths: object, canonical_path: str) -> bool:
    """Return True when the canonicalized paths contain ``canonical_path``."""
    return canonical_path in canonical_evidence_paths(evidence_paths)


def is_derived_path(path: str) -> bool:
    """Return True for ``derived.*`` paths, including negated spellings."""
    return canonicalize_evidence_path(path).removeprefix("not ").startswith("derived.")


def presence_signal(  # noqa: PLR0911 — one return per priority tier
    evidence_paths: object, text: str
) -> PresenceSignal:
    """
    Resolve occupancy direction from structured evidence, then prose.

    ``text`` must be pre-lowercased by the caller (every caller builds the
    blob with ``.lower()``): the term tiers are case-sensitive by design,
    matching the historical patterns, while the expression tiers are
    IGNORECASE.

    Priority order (mirrored by _presenceSignal in hga-proposals-card.js):
    1. ``not derived.anyone_home`` path → "away" — the LLM's canonical,
       unambiguous absence-of-occupancy assertion.
    2. ``anyone_home ==`` boolean expressions or a negated-path mention in
       the text — machine syntax, language-independent; outranks prose term
       matching so mixed signals resolve from the unambiguous expression.
    3. English away/home term regexes — legacy prose fallback.
    4. Bare ``derived.anyone_home`` path → "home". Citing the path does not
       assert it is true — the LLM historically cites it while the prose
       says "while nobody is home" — so it ranks BELOW the away signals in
       tiers 1-3 to avoid inverting such candidates. When the prose carries
       no direction at all (non-English text, issue #524), it is the only
       signal left and reads as presence-required, matching how
       discovery_semantic keys it and how the discovery prompt's CONTEXT
       REQUIREMENT instructs the model to use it.
    5. Otherwise "any" — occupancy direction unknown.
    """
    paths = canonical_evidence_paths(evidence_paths)
    if NOT_ANYONE_HOME_PATH in paths:
        return "away"
    if ANYONE_HOME_FALSE_PATTERN.search(text) or NOT_ANYONE_HOME_TEXT_PATTERN.search(
        text
    ):
        return "away"
    if ANYONE_HOME_TRUE_PATTERN.search(text):
        return "home"
    if AWAY_TERMS_PATTERN.search(text):
        return "away"
    if HOME_TERMS_PATTERN.search(text):
        return "home"
    if ANYONE_HOME_PATH in paths:
        return "home"
    return "any"


def night_signal(evidence_paths: object, text: str) -> bool:
    """
    Return True when the candidate carries a nighttime signal.

    Structured ``derived.is_night`` evidence first; an explicit negated
    path ("derived.is_night == false") blocks the "night" substring
    fallback, which would otherwise fire on the very text that negates it
    (adversarial review). The substring fallback also covers "nighttime"/
    "overnight". ``text`` must be pre-lowercased by the caller (same
    contract as ``presence_signal``).

    Known limitation (Codex P2, deliberate): a negated path returns the
    same False as no night condition, so a daytime-only candidate
    normalizes to an all-hours template — no daytime-only template exists,
    and broadening (a superset of the stated window, visible at approval)
    beats the pre-#524 behavior of inverting to a night rule or dropping
    the candidate.
    """
    paths = canonical_evidence_paths(evidence_paths)
    if IS_NIGHT_PATH in paths:
        return True
    if NOT_IS_NIGHT_PATH in paths:
        return False
    return "night" in text


# ---------------------------------------------------------------------------
# Network section paths (network security plan, step 10)
# ---------------------------------------------------------------------------
# ``network.clients[key=3fa2c1b0].connected`` cites a router client by its
# pseudonymized key; ``network.posture.upnp_enabled`` cites a router setting.
# The normalizer and the semantic keys resolve both through here so a
# candidate and its activated rule always agree.
NETWORK_CLIENT_PATH_RE: Final = re.compile(
    r"network\.clients\[\s*(?:key\s*=\s*)?['\"`]*([0-9a-f]{8,16})['\"`]*\s*\]"
)
NETWORK_POSTURE_PATH_RE: Final = re.compile(r"network\.posture\.([a-z0-9_]+)")
# The settings a rule may watch, each with the value worth an alert when the
# prose does not say: a setting that opens the network (UPnP, guest Wi-Fi,
# dynamic DNS, IPv6) turning on, a protection (WPA3, threat blocking, ad
# blocking) turning off.
NETWORK_POSTURE_ALERT_VALUE: Final[dict[str, bool]] = {
    "upnp_enabled": True,
    "guest_network_enabled": True,
    "ddns_enabled": True,
    "ipv6_enabled": True,
    "wpa3_enabled": False,
    "malware_blocking_enabled": False,
    "ad_blocking_enabled": False,
}
# Wording that says a device is missing / present. The candidate's
# ``pattern`` field is read first (the prompt names the template there); the
# prose decides only when the pattern does not, and both directions in the
# prose is ambiguous rather than a guess.
_NETWORK_ABSENT_TERMS: Final = (
    "absent",
    "missing",
    "not connected",
    "disconnected",
    "offline",
    "not on the network",
    "left the network",
    "drops off",
    "dropped off",
    "goes away",
)
_NETWORK_PRESENT_TERMS: Final = (
    "is connected",
    "connected to",
    "connects",
    "joins",
    "joined",
    "appears",
    "shows up",
    "is on the network",
    "present on",
)
# Explicit state words only: a bare "on"/"off" is a preposition as often
# as a state ("turned off on the router"), and "active" says nothing.
_NETWORK_OFF_RE: Final = re.compile(
    r"\b(?:turned off|switched off|disabled|is off|goes off|gets disabled)\b"
)
_NETWORK_ON_RE: Final = re.compile(
    r"\b(?:turned on|switched on|enabled|is on|goes on|gets enabled)\b"
)
# (setting, watched value) pairs a built-in rule already reports; a
# proposal for one of these would double-alert next to the static rule.
NETWORK_POSTURE_STATIC_RULES: Final[dict[tuple[str, bool], str]] = {
    ("upnp_enabled", True): "network_upnp_enabled",
    ("ddns_enabled", True): "network_ddns_enabled",
    ("wpa3_enabled", False): "network_wpa3_disabled",
    ("malware_blocking_enabled", False): "network_protection_disabled",
}

NetworkDirection = Literal["present", "absent"]


def network_client_keys(evidence_paths: object) -> list[str]:
    """Return the client keys the evidence paths cite, in order, deduplicated."""
    keys: list[str] = []
    if not isinstance(evidence_paths, list):
        return keys
    for path in evidence_paths:
        if not isinstance(path, str):
            continue
        for match in NETWORK_CLIENT_PATH_RE.finditer(path.lower()):
            if match.group(1) not in keys:
                keys.append(match.group(1))
    return keys


def network_posture_keys(evidence_paths: object) -> list[str]:
    """Return the watched router settings the evidence paths cite."""
    keys: list[str] = []
    if not isinstance(evidence_paths, list):
        return keys
    for path in evidence_paths:
        if not isinstance(path, str):
            continue
        for match in NETWORK_POSTURE_PATH_RE.finditer(path.lower()):
            key = match.group(1)
            if key in NETWORK_POSTURE_ALERT_VALUE and key not in keys:
                keys.append(key)
    return keys


def network_client_direction(pattern: str, prose: str) -> NetworkDirection | None:
    """
    Return whether a client candidate is about presence or absence.

    The ``pattern`` field wins when it names the template; otherwise the
    prose, and prose that argues both ways (a device connected while another
    is offline) is None: not a rule that can be written from it.
    """
    lowered_pattern = pattern.lower()
    if "absent" in lowered_pattern and "present" not in lowered_pattern:
        return "absent"
    if "present" in lowered_pattern and "absent" not in lowered_pattern:
        return "present"
    lowered = prose.lower()
    absent = any(term in lowered for term in _NETWORK_ABSENT_TERMS)
    present = any(term in lowered for term in _NETWORK_PRESENT_TERMS)
    if absent and not present:
        return "absent"
    if present and not absent:
        return "present"
    if not absent and not present:
        return "present"
    return None


def network_posture_expected(key: str, text: str) -> bool | None:
    """
    Return the setting value the candidate wants an alert on.

    An explicit on or off in the prose wins; nothing explicit means the
    value that opens the network for that setting; both is None (ambiguous).
    """
    lowered = text.lower()
    off = bool(_NETWORK_OFF_RE.search(lowered))
    on = bool(_NETWORK_ON_RE.search(lowered))
    if off and on:
        return None
    if off:
        return False
    if on:
        return True
    return NETWORK_POSTURE_ALERT_VALUE[key]


# --- Device classes of cited entities (issues #961, #962) -------------------
#
# Entity IDs follow the home's language (``binary_sensor.chodba`` is a hallway
# motion sensor, ``sensor.podkrovi_teplota`` an attic temperature), so the
# English name tests in the normalizer and the semantic keys miss them. The
# discovery engine records the device class Home Assistant reports for each
# such entity a candidate cites, under this key, and both read it through the
# helpers below. Only the engine writes the field: a value the model supplied
# is dropped before the engine writes its own.
EVIDENCE_DEVICE_CLASSES_KEY: Final = "evidence_device_classes"
MOTION_DEVICE_CLASS: Final = "motion"
# The discovery reducer's environmental device classes
# (snapshot/discovery_reducer.py), which is what lets such a sensor reach the
# model in the first place.
ENVIRONMENTAL_DEVICE_CLASSES: Final = frozenset(
    {
        "temperature",
        "humidity",
        "pressure",
        "atmospheric_pressure",
        "carbon_dioxide",
        "carbon_monoxide",
        "pm25",
        "pm10",
        "aqi",
        "moisture",
        "illuminance",
    }
)
# Classes with a hard day/night cycle, judged per hour of the day.
DIURNAL_DEVICE_CLASSES: Final = frozenset({"illuminance"})


def recordable_device_class(entity_id: str, device_class: object) -> str | None:
    """Return the device class to record for an entity, or None."""
    if not isinstance(device_class, str):
        return None
    if entity_id.startswith("binary_sensor."):
        return device_class if device_class == MOTION_DEVICE_CLASS else None
    if entity_id.startswith("sensor."):
        return device_class if device_class in ENVIRONMENTAL_DEVICE_CLASSES else None
    return None


def evidence_device_classes(candidate: object) -> dict[str, str]:
    """
    Return the recorded device classes of a candidate, entity ID to class.

    Anything that is not an entry the engine could have written is ignored,
    so a stored record that was edited by hand cannot widen a rule.
    """
    if not isinstance(candidate, dict):
        return {}
    recorded = cast("dict[object, object]", candidate).get(EVIDENCE_DEVICE_CLASSES_KEY)
    if not isinstance(recorded, dict):
        return {}
    classes: dict[str, str] = {}
    for entity_id, device_class in cast("dict[object, object]", recorded).items():
        if not isinstance(entity_id, str):
            continue
        accepted = recordable_device_class(entity_id, device_class)
        if accepted is not None:
            classes[entity_id] = accepted
    return classes


# A door, window or other contact a candidate cites, in a path of any shape.
_CONTACT_EVIDENCE_RE = re.compile(
    r"(?<![a-z0-9_.])(?:binary_sensor|cover)\.[a-z0-9_]+", re.IGNORECASE
)


def motion_class_entity_ids(candidate: object) -> frozenset[str]:
    """Return every cited binary sensor Home Assistant reports as motion."""
    return frozenset(
        entity_id
        for entity_id, device_class in evidence_device_classes(candidate).items()
        if device_class == MOTION_DEVICE_CLASS
    )


def usable_motion_class_entity_ids(candidate: object, text: str) -> frozenset[str]:
    """
    Return the motion sensors by class, when the candidate is about motion.

    Every motion route in the normalizer needs "motion" or "vmd" in the
    text. Without it a cited motion sensor is context, and treating it as
    the subject would key a temperature proposal as a motion one (review of
    #961). ``text`` is the lowercased prose the caller routes on.

    A candidate labelled ``motion_absent_when`` is about motion whatever
    language its prose is in (#1174). That label only refuses, so counting
    the sensor cannot give it a motion rule; without it the refusal would
    not see the sensor, and the candidate would go on to a rule about
    something else it cites.
    """
    if (
        "motion" not in text
        and "vmd" not in text
        and not (
            isinstance(candidate, dict) and candidate_states_motion_absent(candidate)
        )
    ):
        return frozenset()
    return motion_class_entity_ids(candidate)


def usable_environmental_class_entity_ids(
    candidate: object, *, low_battery: bool
) -> frozenset[str]:
    """
    Return the environmental sensors by class, when the class may route.

    The class stands in for an English name only on a candidate that is
    about sensors alone. It must not route:

    - a low-battery candidate: its battery sensor may have no English name
      either, and the environmental route would then put the rule on the
      thermometer the battery belongs to;
    - a candidate that cites a binary sensor or a cover: that may be a door
      or window contact named in the home's language, which the keying side
      cannot tell from context, and the candidate would lose its night and
      occupancy conditions as an environmental one.

    Both keep what the candidate did before the class was recorded (review
    of #962). ``low_battery`` is the caller's own low-battery verdict.
    """
    if low_battery or not isinstance(candidate, dict):
        return frozenset()
    paths = cast("dict[object, object]", candidate).get("evidence_paths")
    if isinstance(paths, list) and any(
        isinstance(path, str) and _CONTACT_EVIDENCE_RE.search(path)
        for path in cast("list[object]", paths)
    ):
        return frozenset()
    return frozenset(
        entity_id
        for entity_id, device_class in evidence_device_classes(candidate).items()
        if device_class in ENVIRONMENTAL_DEVICE_CLASSES
    )


def diurnal_class_entity_ids(candidate: object) -> frozenset[str]:
    """Return the cited sensors whose class swings with daylight."""
    return frozenset(
        entity_id
        for entity_id, device_class in evidence_device_classes(candidate).items()
        if device_class in DIURNAL_DEVICE_CLASSES
    )


# What a threshold rule's sensor measures (#1157), as one fixed word: the
# normalizer picks a freeze rule's severity by it and triage is told it. A
# device class decides; without one, the entity ID's whole tokens do, and an
# ID naming two kinds names none.
_SENSOR_KIND_BY_CLASS: Final[dict[str, str]] = {
    "temperature": "temperature",
    "humidity": "humidity",
    "moisture": "moisture",
    "pressure": "pressure",
    "atmospheric_pressure": "pressure",
    "carbon_dioxide": "air_quality",
    "carbon_monoxide": "air_quality",
    "pm25": "air_quality",
    "pm10": "air_quality",
    "aqi": "air_quality",
    "illuminance": "illuminance",
    "power": "power",
    "energy": "energy",
}
_SENSOR_KIND_BY_TOKEN: Final[dict[str, str]] = {
    "temperature": "temperature",
    "temp": "temperature",
    "humidity": "humidity",
    "moisture": "moisture",
    "pressure": "pressure",
    "co2": "air_quality",
    "pm25": "air_quality",
    "pm10": "air_quality",
    "aqi": "air_quality",
    "illuminance": "illuminance",
    "lux": "illuminance",
    "power": "power",
    "watt": "power",
    "watts": "power",
    "energy": "energy",
    "kwh": "energy",
}
_ID_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def _kinds_named(text: str) -> set[str]:
    """Return the sensor kinds whole tokens of *text* name."""
    return {
        _SENSOR_KIND_BY_TOKEN[token]
        for token in _ID_TOKEN_SPLIT_RE.split(text.lower())
        if token in _SENSOR_KIND_BY_TOKEN
    }


def threshold_sensor_kind(
    entity_id: str, device_class: object = None, prose: str = ""
) -> str | None:
    """
    Return what a threshold rule's sensor measures, or None when unclear.

    The device class decides, then the entity ID. ``prose`` is the proposal's
    wording, for a sensor whose ID names no kind at all (one named in the
    home's language, with no class recorded): it counts only when it names
    one kind. An ID naming two kinds is unclear, whatever the wording says.
    """
    if isinstance(device_class, str) and device_class in _SENSOR_KIND_BY_CLASS:
        return _SENSOR_KIND_BY_CLASS[device_class]
    kinds = _kinds_named(entity_id.split(".", 1)[-1]) or _kinds_named(prose)
    return kinds.pop() if len(kinds) == 1 else None


# Inactivity proposals ("no motion for 24 hours while away") ask to alert on
# the *absence* of motion, but every motion template fires when motion is
# detected (issues #1162, #1166). A refusal is the safe failure: the user
# sees "unsupported" and gets no rule, while a wrong motion rule alerts on
# the opposite of what was asked. So this check only ever adds refusals to
# the rule from #1163, never removes one:
#
# 1. The #1163 rule, unchanged: negated-motion wording plus a duration.
#    Models often state the expected baseline ("no motion is expected while
#    away") when proposing exactly a motion-detected rule, so the negation
#    alone is not enough.
# 2. A few phrases where the absence is attached to a motion subject
#    ("motion sensor stayed off all day", "binary_sensor.hallway_motion
#    reports no motion"). "No activity" on a motion sensor also needs a time
#    span, since models write it as a baseline too ("normally there is no
#    activity from the motion sensor while away, so any motion is
#    suspicious").
#
# The normalizer refuses a proposal that matches part 2 outright when it
# cites a motion sensor, rather than letting it fall through to a rule about
# something else it cites (a door, a lock, a temperature sensor);
# availability, low-battery and staleness proposals keep their own rules
# (inactivity_route_exempt). Wording that only part 1 matches keeps main's
# routing: main's rule also matches lock and door proposals that mention a
# quiet motion sensor ("front door unlocked for 1 hour with no movement
# inside"), and those keep their rules.
#
# Whitespace runs are collapsed before matching, so no pattern backtracks
# across a long run of spaces.
#
# The proposals card mirrors all of this in www/hga-proposals-card.js, and
# one table of examples runs through both.
_NEGATED_MOTION_PATTERN: Final = re.compile(
    r"\b(?:no|without|zero|lack of|absence of)[\s-]+(?:[\w\u2019']+\s+){0,2}?"
    r"(?:motion|movement)\b"
    r"|\b(?:motion|movement)\s+(?:[\w\u2019']+\s+){0,2}?"
    r"(?:not|never|\w+n[\u2019']t)\b"
    r"|(?:\bnot|\bnever|n[\u2019']t)\s+(?:been\s+)?"
    r"(?:detect|report|sens|see|seen|register|trigger)\w*\s+"
    r"(?:[\w\u2019']+\s+){0,2}?(?:motion|movement)\b"
    r"|\binactiv(?:e|ity)\b|\bmotionless\b"
)
_INACTIVITY_DURATION_PATTERN: Final = re.compile(
    r"\b(?:\d+(?:\.\d+)?|an?|one|two|three|four|five|six|eight|ten|twelve"
    r"|several|many|few|couple(?:\s+of)?)\s*-?\s*"
    r"(?:min(?:ute)?s?|h|hrs?|hours?|days?|weeks?)\b"
    r"|\bsince\s+(?:yesterday|last\s+\w+|this\s+\w+|\d)"
)
# A time span without a number, for the "no activity" phrase only; main's
# rule above keeps its own duration words.
_INACTIVITY_SPAN_PATTERN: Final = re.compile(
    r"\ball\s+(?:day|night|week|weekend|morning|afternoon|evening)\b"
    r"|\btoday\b|\bovernight\b"
)
# A motion subject: a token containing a motion word ("motion",
# "binary_sensor.hallway_motion"), optionally followed by "sensor". A camera
# entity is not one: its motion is the camera rule's. The motion word sits
# in a lookahead so the token is scanned once; "[\w.]*motion[\w.]*" took
# quadratic time on a long run of "motion" (11 s for 24,000 characters).
_MOTION_SUBJECT = (
    r"(?<![\w.])(?!camera\.)(?=[\w.]*?(?:motion|movement|occupancy|pir|vmd))"
    r"[\w.]+(?:\s+sensors?)?"
)
# "no activity for 24 hours on the motion sensor"
_NO_ACTIVITY_PATTERN: Final = re.compile(
    r"\bno\s+activity\b(?:\s+[\w'.]+){0,6}?\s+(?:on|from|at|by)\s+"
    rf"(?:(?!(?:camera|cam|video)\b)[\w']+\s+){{0,2}}?{_MOTION_SUBJECT}"
)
_ATTACHED_ABSENCE_PATTERN: Final = re.compile(
    # "motion sensor stayed off all day"
    rf"{_MOTION_SUBJECT}\s+(?:stayed|remained)\s+"
    r"(?:off|idle|clear|quiet|inactive)\b"
    # "binary_sensor.hallway_motion has been idle since the morning"; not
    # "has been off", which also describes the quiet time before a real
    # motion alert ("after the motion sensor has been off for 8 hours").
    rf"|{_MOTION_SUBJECT}\s+(?:has|have)\s+been\s+(?:idle|inactive|quiet)\b"
    # "binary_sensor.hallway_motion reports no motion"
    rf"|{_MOTION_SUBJECT}\s+(?:reports|detects|registers|sees)\s+no\s+motion\b"
    # "notify if no motion is detected in the hallway"
    r"|\b(?:if|when|whenever|unless)\s+no\s+motion\s+(?:is|was|has\s+been)\s+"
    r"detected\b"
)
# Wording whose own rule an inactivity proposal on a motion sensor keeps:
# the normalizer's availability, low-battery and staleness routes. Low
# battery is checked by each caller, which has its own slug-aware signal.
_INACTIVITY_EXEMPT_TERMS: Final = (
    "unavailable",
    "offline",
    "unreachable",
    "stale",
    "not updated",
    "last seen",
    "last updated",
)
_CANDIDATE_TEXT_FIELDS: Final = ("title", "summary", "pattern", "suggested_type")


def _collapse_spaces(text: str) -> str:
    # str.split() splits on exactly the characters Python's \s matches.
    return " ".join(text.split())


def attached_inactivity_signal(text: str) -> bool:
    """Return True when lowercased prose ties a lack of motion to a motion sensor."""
    text = _collapse_spaces(text)
    return bool(
        _ATTACHED_ABSENCE_PATTERN.search(text)
        or (
            _NO_ACTIVITY_PATTERN.search(text)
            and (
                _INACTIVITY_DURATION_PATTERN.search(text)
                or _INACTIVITY_SPAN_PATTERN.search(text)
            )
        )
    )


def inactivity_signal(text: str) -> bool:
    """Return True when lowercased prose asks to alert on a lack of motion."""
    collapsed = _collapse_spaces(text)
    return bool(
        (
            _NEGATED_MOTION_PATTERN.search(collapsed)
            and _INACTIVITY_DURATION_PATTERN.search(collapsed)
        )
        or attached_inactivity_signal(collapsed)
    )


def inactivity_route_exempt(text: str) -> bool:
    """
    Return True when lowercased prose keeps a non-motion route despite inactivity.

    An unavailable or stale motion sensor "stayed idle all day" too; those
    proposals keep the availability and staleness rules main gave them
    instead of the inactivity refusal.
    """
    return any(term in text for term in _INACTIVITY_EXEMPT_TERMS)


def _candidate_text(candidate: Mapping[str, object]) -> str:
    # The same text the normalizer reads.
    return " ".join(
        candidate_pattern_prose(candidate)
        if field == "pattern"
        else str(candidate.get(field, ""))
        for field in _CANDIDATE_TEXT_FIELDS
    ).lower()


# The direction a motion candidate states in its ``pattern`` field, as the
# discovery prompt's MOTION RULE asks (issue #1174), the way a network
# candidate names network_client_absent_when. Reading the prose for more
# wordings kept fixing one and breaking another (#1167), and prose in the
# home's language cannot be read at all.
MOTION_ABSENT_PATTERN: Final = "motion_absent_when"
MOTION_DETECTED_PATTERN: Final = "motion_detected_when"
_MOTION_ABSENT_PATTERN_RE: Final = re.compile(
    rf"(?<![a-z0-9]){MOTION_ABSENT_PATTERN}(?![a-z0-9])"
)
_MOTION_DETECTED_PATTERN_RE: Final = re.compile(
    rf"(?<![a-z0-9]){MOTION_DETECTED_PATTERN}(?![a-z0-9])"
)


_MOTION_DIRECTION_PATTERN_RE: Final = re.compile(
    rf"(?<![a-z0-9])(?:{MOTION_ABSENT_PATTERN}|{MOTION_DETECTED_PATTERN})(?![a-z0-9])"
)


def _pattern_field(candidate: Mapping[str, object]) -> str:
    pattern = candidate.get("pattern")
    return pattern.lower() if isinstance(pattern, str) else ""


def candidate_pattern_prose(candidate: Mapping[str, object]) -> str:
    """
    Return a candidate's ``pattern`` without the motion direction it states.

    Every route reads the pattern as prose, and several ask whether the text
    says "motion": a sensor Home Assistant classes as a motion sensor counts
    only then (#961). The direction words are a label, not prose. Left in,
    ``motion_detected_when`` alone would turn a proposal written in the
    home's language into a motion rule, on the model's word (#1174).

    Lowercased first, as the label is read: a token that is not a label
    there is not taken out here either.
    """
    return _MOTION_DIRECTION_PATTERN_RE.sub(
        " ", str(candidate.get("pattern", "")).lower()
    )


def candidate_states_motion_absent(candidate: Mapping[str, object]) -> bool:
    """
    Return True when a candidate's ``pattern`` says it is about a lack of motion.

    It only ever adds a refusal. A pattern naming both directions counts as
    absent, and ``motion_detected_when`` lifts no refusal the prose earns: a
    model that mislabels an inactivity proposal must not get a rule that
    fires when motion is detected (#1162).
    """
    return bool(_MOTION_ABSENT_PATTERN_RE.search(_pattern_field(candidate)))


def candidate_states_motion_direction(candidate: Mapping[str, object]) -> bool:
    """Return True when a candidate's ``pattern`` names either motion direction."""
    pattern = _pattern_field(candidate)
    return bool(
        _MOTION_ABSENT_PATTERN_RE.search(pattern)
        or _MOTION_DETECTED_PATTERN_RE.search(pattern)
    )


def candidate_inactivity_signal(candidate: Mapping[str, object]) -> bool:
    """Return True when a discovery candidate asks to alert on a lack of motion."""
    return candidate_states_motion_absent(candidate) or inactivity_signal(
        _candidate_text(candidate)
    )


def candidate_attached_inactivity_signal(candidate: Mapping[str, object]) -> bool:
    """
    Return True when a candidate ties a lack of motion to a motion sensor.

    By its prose, or by saying so in ``pattern``: callers count it only for a
    candidate that cites a motion sensor.
    """
    return candidate_states_motion_absent(candidate) or attached_inactivity_signal(
        _candidate_text(candidate)
    )
