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
    """
    if "motion" not in text and "vmd" not in text:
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


# Inactivity proposals ("no motion for 24 hours while away") ask to alert on
# the *absence* of motion, but every motion template fires when motion is
# detected (issues #1162, #1166). Models also state the expected baseline
# ("no motion is expected while away") when they propose exactly a
# motion-detected rule, so the decision takes these steps:
#
# 1. Negations that state a baseline ("no motion is expected", "should have
#    no motion", "normally stays clear") are dropped.
# 2. Motion negated in the same sentence as a duration ("no motion for 24
#    hours") is inactivity, whatever else the text says (#1162). State words
#    ("has been off for 8 hours") don't take this step: a trigger next to
#    them still makes a motion rule.
# 3. Otherwise the text is inactivity when it negates motion and names no
#    motion trigger that is not itself negated or habitual ("reports no
#    motion while nobody is home", "stayed off all day").
#
# A negation counts only when it is about motion. "No motion" stops counting
# only after a camera ("the camera sees no motion"); the "isn't" forms also
# stop after the alarm or presence ("the alarm isn't armed", "residents
# aren't home"). "Stays off" and "has been idle" count only when their
# subject is motion or the sensor; "inactivity" and "inactive" also count
# when the candidate cites a motion entity and their clause names no other
# subject, such as a camera or the alarm ("hallway inactivity while away").
# Callers join the candidate's fields with ". " (candidate_inactivity_signal)
# so no lookback crosses from one field into the next. The proposals card
# mirrors all of this in www/hga-proposals-card.js, and one table of
# examples runs through both.
_APOSTROPHE = "'\u2019"
_WORD = rf"[\w{_APOSTROPHE}]+"
_NEGATOR = r"(?:no|without|zero|lack\s+of|absence\s+of)"
_NOT_CAMERA = r"(?!(?:camera|cam|video)\b)"
# Words that start a new clause inside a sentence.
_CONNECTOR = r"(?:and|or|but|while|when|whereas|if|during|until|unless)"
_NEGATED_MOTION_RE: Final = re.compile(
    # "no new motion", "lack of detected motion"; "no camera motion" negates
    # the camera, not the motion sensor.
    rf"(?P<neg>\b{_NEGATOR}[\s-]+(?:{_NOT_CAMERA}{_WORD}\s+){{0,2}}?"
    r"(?:motion|movement)\b"
    # "no activity", but not "no camera activity" (the camera rule's wording).
    rf"|\b{_NEGATOR}[\s-]+{_NOT_CAMERA}(?:{_WORD}\s+)?activity\b"
    r"|\bmotionless\b)"
    # "motion has not been detected"; in "motion when residents aren't home"
    # the negation belongs to another clause.
    rf"|\b(?:motion|movement)\s+(?:(?!{_CONNECTOR}\b){_WORD}\s+){{0,2}}?"
    rf"(?:not|never|\w+n[{_APOSTROPHE}]t)\b"
    rf"|(?:\bnot|\bnever|n[{_APOSTROPHE}]t)\s+(?:been\s+)?"
    r"(?:detect|report|sens|see|seen|register|trigger)\w*\s+"
    rf"(?:{_WORD}\s+){{0,2}}?(?:motion|movement)\b"
    # State words: their subject must be motion or the sensor.
    r"|(?P<state>\b(?:stay|remain)(?:s|ed|ing)?\s+"
    r"(?:off|clear|idle|inactive|quiet|still)\b"
    r"|\b(?:has|have|had)\s+been\s+(?:off|clear|idle|inactive|quiet)\b)"
    r"|(?P<noun>\binactiv(?:e|ity)\b)"
)
_MOTION_TRIGGER_RE: Final = re.compile(
    r"\b(?:detect|sens|see|register|trigger|pick|report)\w*\s+(?:up\s+)?"
    r"(?:any\s+|new\s+)?(?:motion|movement)\b"
    r"|\b(?:motion|movement)\s+(?:(?:is|was|gets|got|being)\s+)?"
    r"(?:detected|sensed|seen|registered|triggered|occurs|happens)\b"
    r"|\b(?:motion|movement)(?:\s+sensors?)?\s+(?:is\s+)?(?:active|triggered|on)\b"
    r"|\b(?:motion|movement)\s+(?:events?|indicates?)\b"
    r"|\bany\s+(?:new\s+)?(?:motion|movement)\b"
    r"|\b(?:unexpected|suspicious|unusual)\s+(?:motion|movement)\b"
    r"|\bdetects?\s+anything\b"
    r"|\bchang(?:es|ed|ing)?\s+to\s+on\b"
    r"|\b(?:alert|notify|warn)\w*\s+(?:me\s+)?(?:on|about|of|for)\s+"
    r"(?:any\s+)?(?:motion|movement)\b"
    rf"|\bflag\w*\s+(?:{_WORD}\s+){{0,2}}?(?:motion|movement)\b"
    # Verbs with no motion word of their own: their subject must be motion
    # or the sensor ("the sensor trips", not "the light turns on").
    r"|(?P<verb>\b(?:fires?|fired|firing|trips?|tripped|tripping)\b"
    r"|\b(?:turns?|turned|goes|went|switch(?:es|ed)?)\s+on\b)"
)
# A negation in a clause with one of these states what is normal, not what
# to alert on.
_BASELINE_RE: Final = re.compile(
    r"\b(?:expected|expect|should|normally|usually|typically|normal|unusual)\b"
)
# A trigger in a clause with one of these describes a habit ("normally the
# sensor detects motion"), not what to alert on.
_HABITUAL_RE: Final = re.compile(r"\b(?:normally|usually|typically)\b")
# A period inside an entity ID ("binary_sensor.hallway") is not a break.
_SENTENCE_BREAK_RE: Final = re.compile(r"[.;:!?](?=\s)")
_CLAUSE_BREAK_RE: Final = re.compile(rf"[.;:!?,](?=\s)|\b{_CONNECTOR}\b")
_INACTIVITY_DURATION_RE: Final = re.compile(
    r"\b(?:\d+(?:\.\d+)?|an?|one|two|three|four|five|six|eight|ten|twelve"
    r"|several|many|few|couple(?:\s+of)?)\s*-?\s*"
    r"(?:min(?:ute)?s?|h|hrs?|hours?|days?|weeks?)\b"
    r"|\bsince\s+(?:yesterday|last\s+\w+|this\s+\w+|\d)"
)
_WORD_RE: Final = re.compile(_WORD)
_SUBJECT_TOKEN_RE: Final = re.compile(rf"[\w.{_APOSTROPHE}]+")
_MOTION_SUBJECT_RE: Final = re.compile(r"motion|movement|sensor|\bpir\b|occupancy")
_CAMERA_SUBJECT_RE: Final = re.compile(r"camera|\bcams?\b|video")
_ALARM_SUBJECT_RE: Final = re.compile(r"alarm")
_NEGATOR_WORDS: Final = frozenset(
    {"no", "not", "never", "without", "zero", "lack", "absence"}
)
_CANDIDATE_TEXT_FIELDS: Final = ("title", "summary", "pattern", "suggested_type")
# The checks scan the text once per match, so their cost grows with the
# square of its length; a discovery candidate's fields are far shorter.
_INACTIVITY_TEXT_LIMIT: Final = 2048
_MOTION_EVIDENCE_RE: Final = re.compile(
    r"(?<![a-z0-9_.])binary_sensor\.[a-z0-9_]*(?:motion|occupancy|pir)",
    re.IGNORECASE,
)

_SubjectClass = Literal["motion", "camera", "alarm"]


def _clause_before(text: str, start: int) -> str:
    """Return the part of ``start``'s clause that comes before it."""
    return _CLAUSE_BREAK_RE.split(text[:start])[-1]


def _clause_after(text: str, end: int) -> str:
    """Return the part of ``end``'s clause that comes after it."""
    return _CLAUSE_BREAK_RE.split(text[end:])[0]


def _subject_class(tokens: Iterable[str]) -> _SubjectClass | None:
    """Return the class of the first subject word in ``tokens``."""
    for token in tokens:
        if token.startswith("camera."):
            return "camera"
        if _MOTION_SUBJECT_RE.search(token):
            return "motion"
        if _CAMERA_SUBJECT_RE.search(token):
            return "camera"
        if _ALARM_SUBJECT_RE.search(token):
            return "alarm"
    return None


def _subject_before(text: str, start: int) -> _SubjectClass | None:
    """Return the class of the nearest subject word before ``start``."""
    return _subject_class(
        reversed(_SUBJECT_TOKEN_RE.findall(_clause_before(text, start)))
    )


def _state_subject(text: str, start: int, end: int) -> _SubjectClass | None:
    """
    Return the subject class of a state word such as "inactive".

    The subject usually comes first ("the sensor stays idle"); with none
    before it, the clause after it counts ("inactivity on the motion sensor",
    "inactive alarm").
    """
    return _subject_before(text, start) or _subject_class(
        _SUBJECT_TOKEN_RE.findall(_clause_after(text, end))
    )


def _is_negated_at(text: str, start: int) -> bool:
    """Return True when one of the three words before ``start`` negates it."""
    for word in _WORD_RE.findall(_clause_before(text, start))[-3:]:
        if word in _NEGATOR_WORDS or word.endswith(("n't", "n\u2019t")):
            return True
    return False


def _clause_at(text: str, start: int, end: int) -> str:
    """Return the clause that holds ``text[start:end]``."""
    return _clause_before(text, start) + text[start:end] + _clause_after(text, end)


def _sentence_at(text: str, start: int, end: int) -> str:
    """Return the sentence that holds ``text[start:end]``."""
    before = _SENTENCE_BREAK_RE.split(text[:start])[-1]
    after = _SENTENCE_BREAK_RE.split(text[end:])[0]
    return before + text[start:end] + after


def _negation_counts(text: str, match: re.Match[str], *, cites_motion: bool) -> bool:
    """Return True when a negation match is about motion and states no baseline."""
    start, end = match.start(), match.end()
    if _BASELINE_RE.search(_clause_at(text, start, end)):
        return False
    if match.group("state"):
        return _state_subject(text, start, end) == "motion"
    if match.group("noun"):
        # A camera or alarm anywhere in the clause is its subject.
        subject = _state_subject(text, start, end)
        return subject == "motion" or (subject is None and cites_motion)
    subject = _subject_before(text, start)
    if match.group("neg"):
        return subject != "camera"
    return subject not in ("camera", "alarm")


def _is_live_trigger(text: str, match: re.Match[str]) -> bool:
    """Return True when a trigger match asks to alert on motion."""
    start = match.start()
    if _is_negated_at(text, start):
        return False
    if _HABITUAL_RE.search(_clause_at(text, start, match.end())):
        return False
    return not match.group("verb") or _subject_before(text, start) == "motion"


def inactivity_signal(text: str, *, cites_motion: bool = False) -> bool:
    """
    Return True when lowercased prose asks to alert on a lack of motion.

    ``cites_motion`` says the candidate cites a motion entity, which lets a
    bare "inactivity" count.
    """
    text = text[:_INACTIVITY_TEXT_LIMIT]
    negations = [
        match
        for match in _NEGATED_MOTION_RE.finditer(text)
        if _negation_counts(text, match, cites_motion=cites_motion)
    ]
    if not negations:
        return False
    if any(
        not match.group("state")
        and _INACTIVITY_DURATION_RE.search(
            _sentence_at(text, match.start(), match.end())
        )
        for match in negations
    ):
        return True
    return not any(
        _is_live_trigger(text, match) for match in _MOTION_TRIGGER_RE.finditer(text)
    )


def candidate_cites_motion(candidate: Mapping[str, object]) -> bool:
    """Return True when a candidate's evidence names a motion entity."""
    paths = candidate.get("evidence_paths")
    if isinstance(paths, list) and any(
        isinstance(path, str) and _MOTION_EVIDENCE_RE.search(path) for path in paths
    ):
        return True
    return MOTION_DEVICE_CLASS in evidence_device_classes(candidate).values()


def candidate_inactivity_signal(candidate: Mapping[str, object]) -> bool:
    """Return True when a discovery candidate asks to alert on a lack of motion."""
    return inactivity_signal(
        ". ".join(
            str(candidate.get(field) or "") for field in _CANDIDATE_TEXT_FIELDS
        ).lower(),
        cites_motion=candidate_cites_motion(candidate),
    )
