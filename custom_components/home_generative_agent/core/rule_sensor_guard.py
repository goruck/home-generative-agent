"""
Repairs issue for approved Sentinel rules that can no longer fire (#960).

A dynamic rule that lists a sensor Home Assistant has no state for (renamed,
re-paired under a new ID, disabled, removed) does not fire, by design. Since
3.46.0 the log names such a rule once; a log line is easy to miss, and the
rule stays listed as active. A rule that has been in that state for an hour
is now named in Repairs too, with the sensors it is missing.

Since #1224 the record covers every rule that names an entity, of any domain.
A rule that watches several entry or motion sensors is in it when it has lost
one of them and can still fire for the rest.

The hour keeps a restart, an integration still loading its entities and a
device being re-paired from raising it. The count survives a reload of this
integration (every Sentinel config save) and starts again after a restart of
Home Assistant, when every entity is briefly without a state.
"""

from __future__ import annotations

import hashlib
import inspect
import time
from typing import TYPE_CHECKING, Any

from homeassistant.core import callback
from homeassistant.helpers import issue_registry as ir

from ..const import DOMAIN  # noqa: TID252

if TYPE_CHECKING:
    from collections.abc import Mapping

    from homeassistant.core import HomeAssistant

ISSUE_RULE_CANNOT_FIRE = "sentinel_rule_cannot_fire"

# How long a rule must have been unable to fire before Repairs names it.
RULE_UNRESOLVED_BEFORE_ISSUE_S = 3600.0

_RULES_SHOWN = 10
_SENSORS_SHOWN = 5
_ID_MAX_CHARS = 100

# See model_provider_guard: Home Assistant 2026.9+ ties an issue to its entry.
_ISSUE_TAKES_ENTRY = (
    "config_entry_id" in inspect.signature(ir.async_create_issue).parameters
)

# entry_id -> rule_id -> when the rule was first seen unable to fire
# (monotonic). Module level so a reload of the entry does not restart the hour.
_UNRESOLVED_SINCE: dict[str, dict[str, float]] = {}
# Entries this module has raised an issue for since Home Assistant started.
# An issue of this kind does not outlive a restart, so an entry not in here
# has none, and a run with nothing to report leaves the issue registry alone.
_RAISED: set[str] = set()


def _now() -> float:
    return time.monotonic()


def _prefix(entry_id: str) -> str:
    """Prefix of every issue id of one entry."""
    return f"{ISSUE_RULE_CANNOT_FIRE}_{entry_id}_"


def _code(value: str) -> str:
    """One ID as inline code; a stored ID is not trusted to be a tidy slug."""
    text = value[:_ID_MAX_CHARS].replace("`", "'").replace("\n", " ")
    return f"`{text}`"


def _rules_text(rules: Mapping[str, tuple[str, ...]]) -> str:
    lines: list[str] = []
    for rule_id in sorted(rules)[:_RULES_SHOWN]:
        missing = rules[rule_id]
        shown = ", ".join(_code(sensor) for sensor in missing[:_SENSORS_SHOWN])
        if len(missing) > _SENSORS_SHOWN:
            shown += f" (+{len(missing) - _SENSORS_SHOWN})"
        lines.append(f"- {_code(rule_id)}: {shown}")
    if len(rules) > _RULES_SHOWN:
        lines.append(f"- (+{len(rules) - _RULES_SHOWN})")
    return "\n".join(lines)


@callback
def _delete_issues(
    hass: HomeAssistant, entry_id: str, *, keep: str | None = None
) -> None:
    prefix = _prefix(entry_id)
    for domain, issue_id in list(ir.async_get(hass).issues):
        if domain == DOMAIN and issue_id.startswith(prefix) and issue_id != keep:
            ir.async_delete_issue(hass, DOMAIN, issue_id)


@callback
def async_sync_rule_cannot_fire_issue(
    hass: HomeAssistant,
    entry_id: str,
    unresolved: Mapping[str, tuple[str, ...]],
) -> None:
    """
    Raise, update or clear the issue from one Sentinel run's result.

    *unresolved* maps each rule that could not fire this run to the sensors
    it lists that have no state; pass an empty mapping when every rule
    resolved or none is left.

    The id names the set of rules: Home Assistant keeps an Ignore when an
    issue is raised again under its id, so one id for the entry would let an
    Ignore of one dead rule hide the next rule to die. The same set raised
    again on the next run keeps the Ignore, and so does a change in which of
    a listed rule's sensors are missing. A rule that fired again and then
    stops for another hour is a new event: its issue was deleted, and the
    Ignore with it.
    """
    now = _now()
    since = _UNRESOLVED_SINCE.setdefault(entry_id, {})
    for rule_id in list(since):
        if rule_id not in unresolved:
            del since[rule_id]
    standing: dict[str, tuple[str, ...]] = {}
    for rule_id, missing in unresolved.items():
        first_seen = since.setdefault(rule_id, now)
        if now - first_seen >= RULE_UNRESOLVED_BEFORE_ISSUE_S:
            standing[rule_id] = missing
    if not since:
        del _UNRESOLVED_SINCE[entry_id]
    if not standing:
        if entry_id in _RAISED:
            _RAISED.discard(entry_id)
            _delete_issues(hass, entry_id)
        return
    _RAISED.add(entry_id)
    digest = hashlib.sha256("\n".join(sorted(standing)).encode()).hexdigest()[:16]
    issue_id = _prefix(entry_id) + digest
    # The entry must exist for the link, or Home Assistant raises.
    link: dict[str, Any] = (
        {"config_entry_id": entry_id}
        if _ISSUE_TAKES_ENTRY and hass.config_entries.async_get_entry(entry_id)
        else {}
    )
    _delete_issues(hass, entry_id, keep=issue_id)
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key=ISSUE_RULE_CANNOT_FIRE,
        translation_placeholders={"rules": _rules_text(standing)},
        **link,
    )


@callback
def async_clear_rule_cannot_fire_issue(hass: HomeAssistant, entry_id: str) -> None:
    """Drop the issue and the count: Sentinel is off, or the entry is gone."""
    _UNRESOLVED_SINCE.pop(entry_id, None)
    _RAISED.discard(entry_id)
    _delete_issues(hass, entry_id)
