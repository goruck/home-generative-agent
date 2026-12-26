"""LLM discovery engine for advisory anomaly ideas."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any, cast

import voluptuous as vol
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.util import dt as dt_util
from langchain_core.messages import HumanMessage, SystemMessage

from custom_components.home_generative_agent.const import (
    CONF_SENTINEL_DISCOVERY_INTERVAL_SECONDS,
    SENTINEL_TRIAGE_CALL_GAP_S,
    SIGNAL_SENTINEL_RUN_COMPLETE,
)
from custom_components.home_generative_agent.core.discovery_guard import (
    OUTCOME_DEFERRED,
    OUTCOME_EMPTY_OUTPUT,
    OUTCOME_ERROR,
    OUTCOME_INVALID_OUTPUT,
    OUTCOME_LLM_ERROR,
    OUTCOME_NO_MODEL,
    OUTCOME_OK,
    OUTCOME_SNAPSHOT_ERROR,
    OUTCOME_TIMEOUT,
    DiscoveryHealth,
    async_sync_discovery_issue,
    discovery_health,
    failed_call_outcome,
    resolved_model_name,
)
from custom_components.home_generative_agent.core.stop_latch import StopLatch
from custom_components.home_generative_agent.core.utils import (
    SENTINEL_ADMISSION_TIMEOUT_S,
    SentinelLLMDeferredError,
    cancel_and_wait,
    cancel_requested,
    extract_final,
    loads_model_json_object,
    run_sentinel_model_call,
    wait_sentinel_call_gap,
)
from custom_components.home_generative_agent.explain.discovery_prompts import (
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
)
from custom_components.home_generative_agent.snapshot.builder import (
    async_build_full_state_snapshot,
)
from custom_components.home_generative_agent.snapshot.discovery_reducer import (
    reduce_snapshot_for_discovery,
)

from .discovery_schema import DISCOVERY_OUTPUT_SCHEMA, DISCOVERY_SCHEMA_VERSION
from .discovery_semantic import (
    battery_evidence_entity_id,
    battery_slug_device_token,
    candidate_semantic_key,
    entity_evidence_path,
    is_battery_level_entity_id,
    rule_semantic_key,
    sanitize_environmental_candidate,
)
from .evidence_paths import (
    EVIDENCE_DEVICE_CLASSES_KEY,
    candidate_pattern_prose,
    candidate_states_motion_direction,
    is_derived_path,
    network_client_keys,
    network_posture_keys,
    presence_signal,
    recordable_device_class,
)
from .logging_utils import RepeatingLogLimiter
from .proposal_templates import explain_normalize_candidate
from .redaction import redact_network_identifiers
from .rules.network_common import NETWORK_RULE_TYPES

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .baseline import SentinelBaselineUpdater
    from .discovery_store import DiscoveryStore
    from .proposal_store import ProposalStore
    from .rule_registry import RuleRegistry

LOGGER = logging.getLogger(__name__)

# Hard cap on discovery LLM calls: prevents the chat model from being
# monopolised when the snapshot is large (observed 180s+ without a cap).
_DISCOVERY_LLM_TIMEOUT_S: float = 60.0
# How much of an unparseable discovery reply the debug log shows (#1114).
_INVALID_OUTPUT_LOG_CHARS = 500
# When the cycle behind a stored record finished, on Home Assistant's clock.
_COMPLETED_AT_KEY = "completed_at"
# Max semantic keys sent in the discovery prompt. The post-hoc filter catches
# any duplicates that slip through, so a generous cap is safe.
_MAX_SEMANTIC_KEYS_IN_PROMPT: int = 60

# Markers that identify rule-derived baseline monitoring hint keys.
# rule_semantic_key() for baseline_deviation and time_of_day_anomaly embeds
# |template=<name>| in the key; candidate_semantic_key() never does.
# Using template markers (not predicate markers) is critical: candidate keys
# with predicate=power_anomaly may be multi-entity bundles from rejected or
# pending proposals, and a single bundle key must not suppress individual
# entity proposals for all entities it lists.
_BASELINE_TEMPLATES: frozenset[str] = frozenset(
    {"baseline_deviation", "time_of_day_anomaly"}
)
_BASELINE_TEMPLATE_MARKERS: frozenset[str] = frozenset(
    f"|template={template}" for template in _BASELINE_TEMPLATES
)

_ENTITIES_FIELD_RE = re.compile(r"\|entities=([^|]*)")
# Third alternative: bare-bracket evidence format entities[sensor.foo].state
# (issue #522). Without it, all-bare-bracket evidence yields an empty
# evidence set — short-circuiting the entity-text mismatch guard — and
# mixed-format evidence reads a legitimately-cited entity as a hallucination,
# silently dropping an approvable candidate. Pseudo-domain tokens
# (entities[derived.x]) are harmless here: the evidence set is only an
# exclusion list matched against real snapshot entity IDs.
_EVIDENCE_ENTITY_RE = re.compile(
    r"\bentity_id=([a-z0-9_]+\.[a-z0-9_]+)|"
    r"\bentity_ids\s+contains\s+([a-z0-9_]+\.[a-z0-9_]+)|"
    r"\bentities\[['\"`]*([a-z0-9_]+\.[a-z0-9_]+)"
)
_TEXT_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ENTITY_DESCRIPTOR_STOPWORDS: frozenset[str] = frozenset(
    {
        "binary",
        "class",
        "device",
        "entity",
        "high",
        "low",
        "percentage",
        "sensor",
        "state",
        "switch",
    }
)
_MIN_PLURAL_TOKEN_LENGTH = 3


def _is_cumulative_energy_entity(entity_id: str) -> bool:
    """
    Return True for monotonically increasing kWh counters.

    These sensors can never produce meaningful rolling-average baseline
    proposals — the ever-growing value drifts away from any fixed baseline.
    Mirrors proposal_templates._is_cumulative_energy_sensor. Used only for
    the monitoring-gap hint; dropping a candidate is decided by the
    normalizer itself (_is_unpromotable_cumulative_energy), so the two
    cannot disagree on which candidates are unpromotable.
    """
    local = entity_id.split(".", 1)[-1] if "." in entity_id else entity_id
    return local.endswith("_energy") or local == "energy"


def _is_unpromotable_cumulative_energy(candidate: dict[str, Any]) -> bool:
    """
    Return True when normalization would reject a cumulative energy counter.

    A statistical candidate over a kWh counter (the value only ever grows)
    can never become a rule, so letting it through only mints an
    "unsupported" draft the user has to reject by hand. The monitoring-gap
    hint already omits these counters, but the model still finds them in the
    snapshot. Ask the normalizer itself rather than re-deriving its routing
    here: a THRESHOLD candidate on the same counter is a valid rule and must
    pass. The normalizer assumes string evidence paths, so a candidate with
    junk elements is left to the existing gates rather than crashing the
    discovery cycle.
    """
    evidence_paths = candidate.get("evidence_paths")
    if not isinstance(evidence_paths, list) or not all(
        isinstance(p, str) for p in evidence_paths
    ):
        return False
    return (
        explain_normalize_candidate(candidate).reason_code == "cumulative_energy_sensor"
    )


def _reports_ordinary_use(
    candidate: dict[str, Any], mostly_idle: Collection[str]
) -> bool:
    """
    Return True for a statistical candidate about using an idle appliance.

    Such a rule reports a mostly idle appliance only while everyone is away
    (#1264), so a proposal that does not say "away" would describe alerts it
    never gives. The normalizer is asked for the sensor and the template, as
    in _is_unpromotable_cumulative_energy.
    """
    evidence_paths = candidate.get("evidence_paths")
    if (
        not mostly_idle
        or not isinstance(evidence_paths, list)
        or not all(isinstance(p, str) for p in evidence_paths)
    ):
        return False
    normalized = explain_normalize_candidate(candidate).normalized
    if normalized is None or normalized.template_id not in _BASELINE_TEMPLATES:
        return False
    if normalized.params.get("entity_id") not in mostly_idle:
        return False
    text = " ".join(
        str(candidate.get(key, ""))
        for key in ("title", "summary", "pattern", "suggested_type")
    ).lower()
    return presence_signal(evidence_paths, text) != "away"


def _is_battery_level_entity(hass: HomeAssistant, entity_id: str) -> bool:
    """
    Metadata-first battery-level check for the monitoring-gap exclusion.

    Live state metadata is locale-independent and authoritative where
    present: a ``device_class: battery`` sensor is a charge level whatever
    its object id says (``sensor.zamek_vrata_baterie``), and any other
    declared device_class or a non-percent unit marks a telemetry stream
    (``sensor.ev_battery_charging_rate``) that must stay baseline-eligible
    even though its name contains "battery" (Codex review rounds). Only
    when metadata is absent does the English name heuristic decide.
    """
    state = hass.states.get(entity_id)
    if state is not None:
        attributes = getattr(state, "attributes", {}) or {}
        device_class = attributes.get("device_class")
        if device_class is not None:
            return device_class == "battery"
        unit = attributes.get("unit_of_measurement")
        if unit is not None and unit != "%":
            return False
    return is_battery_level_entity_id(entity_id)


def _battery_level_entity_ids(
    hass: HomeAssistant, snapshot: Mapping[str, Any]
) -> list[str]:
    """
    List the battery-LEVEL sensors this home actually reports.

    Sourced from the snapshot (the authoritative home-state representation)
    and classified by the same metadata-first predicate the monitoring-gap
    exclusion uses, so there is one answer to "is this a battery level" in
    this module rather than two that can drift.
    """
    entity_ids: list[str] = []
    for entity in snapshot.get("entities", []):
        if not isinstance(entity, Mapping):
            continue
        entity_id = str(entity.get("entity_id", ""))
        if entity_id.startswith("sensor.") and _is_battery_level_entity(
            hass, entity_id
        ):
            entity_ids.append(entity_id)
    return entity_ids


# A motion or environmental sensor in an evidence path of any shape. The
# lookbehind keeps "sensor.x" from matching inside "binary_sensor.x". Entity
# IDs are lower-case ASCII; an ID written any other way names no entity, and
# a rule on it would never resolve its sensor.
_CLASSED_ENTITY_RE = re.compile(
    r"(?<![a-z0-9_.])((?:binary_sensor|sensor)\.[a-z0-9_]+)", re.ASCII
)
# In prose only a binary sensor is looked up: that is all the normalizer's
# text fallback takes from prose (issue #518).
_PROSE_CLASSED_ENTITY_RE = re.compile(
    r"(?<![a-z0-9_.])(binary_sensor\.[a-z0-9_]+)", re.ASCII
)


def _cites_only_environmental_sensors(path: str, classes: dict[str, str]) -> bool:
    """Return True when a path names sensors, all of them environmental."""
    cited = _CLASSED_ENTITY_RE.findall(path)
    return bool(cited) and all(
        entity_id.startswith("sensor.") and entity_id in classes for entity_id in cited
    )


def _cited_device_classes(
    hass: HomeAssistant, candidate: dict[str, Any]
) -> dict[str, str]:
    """Return the classes worth recording for the sensors a candidate names."""
    # Some tests build the engine around a bare object.
    states = getattr(hass, "states", None)
    if states is None:
        return {}
    in_paths: set[str] = set()
    evidence_paths = candidate.get("evidence_paths")
    if isinstance(evidence_paths, list):
        for path in evidence_paths:
            if isinstance(path, str):
                in_paths.update(_CLASSED_ENTITY_RE.findall(path))
    named = set(in_paths)
    for field in ("title", "summary", "pattern", "suggested_type"):
        named.update(_PROSE_CLASSED_ENTITY_RE.findall(str(candidate.get(field, ""))))
    classes: dict[str, str] = {}
    for entity_id in sorted(named):
        attributes = getattr(states.get(entity_id), "attributes", None)
        if isinstance(attributes, Mapping):
            device_class = recordable_device_class(
                entity_id, attributes.get("device_class")
            )
            if device_class is not None:
                classes[entity_id] = device_class
    # An environmental class may route only a candidate that cites nothing
    # but environmental sensors and derived context. Anything else it cites
    # may be what the proposal is about: a battery or power sensor named in
    # the home's language, an alarm, a lock, an entity given only by index.
    # None of those has a name or a class here to say so, and the rule would
    # land on the thermometer cited beside it (review of #962).
    paths = evidence_paths if isinstance(evidence_paths, list) else []
    if not all(
        isinstance(path, str)
        and (is_derived_path(path) or _cites_only_environmental_sensors(path, classes))
        for path in paths
    ):
        classes = {
            entity_id: device_class
            for entity_id, device_class in classes.items()
            if not entity_id.startswith("sensor.")
        }
    return classes


def _record_evidence_device_classes(
    hass: HomeAssistant, candidate: dict[str, Any]
) -> dict[str, Any]:
    """
    Record what Home Assistant says each cited sensor is (issues #961, #962).

    Entity IDs follow the home's language, so the normalizer and the semantic
    key cannot tell from the name that ``binary_sensor.chodba`` is a motion
    sensor or ``sensor.podkrovi_teplota`` a temperature. Live state metadata
    can, the same way _is_battery_level_entity reads it. Only motion binary
    sensors and environmental sensors are recorded, and only entities the
    candidate itself names: in an evidence path, or for a binary sensor in
    its prose too.

    The classes are recorded only when they are what makes the candidate a
    rule: a candidate that already normalizes without them is left exactly
    as it was, in its rule, its key and its stored text, and so is one they
    do not help. Two review passes found a dozen ways a class changes a
    candidate that was fine without it; this rules the whole kind out.

    Whatever the model put in the field is dropped first: the field decides
    which rule a proposal becomes, so only this function may write it.
    """
    plain = candidate
    if EVIDENCE_DEVICE_CLASSES_KEY in candidate:
        plain = dict(candidate)
        del plain[EVIDENCE_DEVICE_CLASSES_KEY]
    # The normalizer expects the schema's list of strings; a direct caller
    # may pass less, and must not crash the discovery cycle here.
    evidence_paths = plain.get("evidence_paths")
    if not isinstance(evidence_paths, list) or not all(
        isinstance(path, str) for path in evidence_paths
    ):
        return plain
    classes = _cited_device_classes(hass, plain)
    if not classes or explain_normalize_candidate(plain).normalized is not None:
        return plain
    recorded = {**plain, EVIDENCE_DEVICE_CLASSES_KEY: classes}
    if explain_normalize_candidate(recorded).normalized is None:
        return plain
    return recorded


def _backfill_battery_evidence(
    candidate: dict[str, Any],
    key: str | None,
    battery_entity_ids: list[str] | None,
) -> tuple[dict[str, Any], str | None]:
    """
    Cite the sensor an evidence-less low-battery candidate only names.

    Issue #571's remaining symptom: the discovery LLM writes the device
    address into the slug and the prose but leaves evidence_paths empty, so
    the candidate keys None and falls back to an identity hash — and a hash
    can never equal the semantic key of the properly-evidenced proposal
    about the same sensor. The two describe one idea and sit side by side on
    the approval card forever.

    The prompt already forbids this shape (ENTITY REQUIREMENT) and the model
    emits it anyway, which is why the enforcement here is deterministic
    rather than another sentence of instruction: resolve the address against
    the sensors the home actually reports and add the evidence path the
    candidate should have carried.

    Returns the (candidate, key) pair to carry on with — the originals
    unchanged unless a sensor was resolved. Only null-key candidates are
    eligible: one that already keys semantically is already deduping, and
    adding evidence to it would move the key it is deduping on.

    The rewritten key is re-computed and required to be non-null before the
    rewrite is accepted: a path that buys no key would be a fabricated
    citation on the card for no dedup benefit.
    """
    if key is not None or not battery_entity_ids:
        return candidate, key
    entity_id = battery_evidence_entity_id(candidate, battery_entity_ids)
    if entity_id is None:
        return candidate, key
    path = entity_evidence_path(entity_id)
    existing = candidate.get("evidence_paths")
    paths: list[Any] = list(existing) if isinstance(existing, list) else []
    if path in paths:
        return candidate, key
    enriched = dict(candidate)
    enriched["evidence_paths"] = [*paths, path]
    backfilled_key = candidate_semantic_key(enriched)
    if backfilled_key is None:
        return candidate, key
    # Marked so the stored record, the approval card, and any later audit
    # can tell a cited entity the model chose from one the integration
    # resolved on its behalf.
    enriched["evidence_backfilled"] = True
    LOGGER.debug(
        "Discovery backfilled battery evidence for %s: %s",
        enriched.get("candidate_id"),
        path,
    )
    return enriched, backfilled_key


def _entity_ids_from_key(key: str) -> set[str]:
    """Parse the entities= CSV field from a semantic key into exact entity IDs."""
    m = _ENTITIES_FIELD_RE.search(key)
    if not m:
        return set()
    return {e for e in m.group(1).split(",") if e}


_STATIC_RULE_IDS: frozenset[str] = frozenset(
    {
        "unlocked_lock_at_night",
        "open_entry_while_away",
        "appliance_power_duration",
        "plug_on_while_away",
        "camera_entry_unsecured",
        "unknown_person_camera_no_home",
        "unknown_person_camera_night_home",
        "vehicle_detected_near_camera_home",
        "camera_missing_snapshot_night_home",
        "alarm_disarmed_during_external_threat",
        "phone_battery_low_at_night_home",
    }
    # The HA / network security family, so discovery does not re-propose
    # "alert on unavailable locks" or "failed logins" as candidates.
    | NETWORK_RULE_TYPES
)


class SentinelDiscoveryEngine:
    """Periodic LLM discovery loop (advisory only)."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        options: dict[str, object],
        model: Any,
        store: DiscoveryStore,
        rule_registry: RuleRegistry | None = None,
        proposal_store: ProposalStore | None = None,
        baseline_updater: SentinelBaselineUpdater | None = None,
        deployment: str = "edge",
        health_stats: dict[str, Any] | None = None,
        entry_id: str | None = None,
        model_key: str = "",
    ) -> None:
        """Initialize advisory discovery dependencies and runtime state."""
        self._hass = hass
        self._options = options
        self._model = model
        self._store = store
        self._rule_registry = rule_registry
        self._proposal_store = proposal_store
        self._baseline_updater = baseline_updater
        self._deployment = deployment
        self._health_stats = health_stats
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._run_lock = asyncio.Lock()
        self._discovery_cycle_stats: dict[str, int] = {}
        # Whose repair issue a run of failed cycles raises. None raises none:
        # with discovery off, only a manual run ever gets here.
        self._entry_id = entry_id
        # How the cycles have been ending (#1173), across the entry's reloads.
        self._health = (
            DiscoveryHealth()
            if entry_id is None
            else discovery_health(hass, entry_id, model_key)
        )
        # The model that wrote the last cycle's reply, when it got one.
        self._answered_by: str | None = None
        self._log_limiter = RepeatingLogLimiter(LOGGER)
        # One-way latch set by stop(). An engine belongs to exactly one
        # config-entry setup, so once it has been stopped it must never run
        # again — see the note in start().
        self._stopped = False
        # Closed once stop() has stopped waiting (#988): a cycle left behind
        # saves no records and cleans up no proposals. Proposal approvals
        # are the user's and are not latched.
        self._latch = StopLatch("Sentinel discovery")
        # The manual run in progress (async_run_now), stopped with the loop.
        self._run_now_task: asyncio.Task[bool] | None = None

    def start(self) -> None:
        """Start the discovery loop."""
        # A deferred start can still be in flight when the entry unloads.
        # async_unload_entry() calls stop() and then awaits several more times,
        # and Home Assistant runs the entry's on-unload callbacks only after it
        # returns — so EVENT_HOMEASSISTANT_STARTED landing in one of those
        # windows would resurrect this instance moments before HA deletes its
        # runtime_data, leaving an orphaned discovery loop with stale options
        # proposing candidates alongside the replacement entry. The listener
        # cancel cannot close that window; the latch can, because it is checked
        # here rather than at dispatch.
        if self._stopped:
            LOGGER.debug("SentinelDiscoveryEngine stopped; refusing to start.")
            return

        if self._task is not None:
            return
        self._stop_event.clear()
        self._task = self._hass.async_create_task(self._run_loop())

    @property
    def stopped(self) -> bool:
        """Return True once stop() has been called; it cannot start again."""
        return self._stopped

    async def stop(self) -> None:
        """Stop the discovery loop."""
        # Latch before the not-started early return, not after: the entry that
        # never started is exactly the one whose deferred start is still armed.
        self._stopped = True

        try:
            if self._task is not None:
                self._stop_event.set()
                # Bounded, and a cancel of this caller gets through (#985).
                await cancel_and_wait(self._task, "Sentinel discovery loop")
                self._task = None
            await cancel_and_wait(self._run_now_task, "Sentinel discovery manual run")
        finally:
            # A stop whose caller was cancelled before that wait still
            # cancels the manual run.
            if self._run_now_task is not None:
                self._run_now_task.cancel()
            # A cycle left behind by the bounded wait saves nothing (#988).
            self._latch.close()
            self._store.close(self._latch)

    async def _run_loop(self) -> None:
        interval = _coerce_int(
            self._options.get(CONF_SENTINEL_DISCOVERY_INTERVAL_SECONDS), default=3600
        )
        while not self._stop_event.is_set():
            try:
                await self._run_once_guarded()
            except Exception as err:
                # A cancel the model library turned into an error is a stop,
                # not a failed cycle (#985).
                if cancel_requested():
                    raise asyncio.CancelledError from err
                # A dead loop silently disables discovery until the
                # integration reloads (issue #465); drop the cycle and
                # keep the loop alive.
                self._log_limiter.warning(
                    "cycle_error",
                    "Discovery cycle failed unexpectedly; will retry next interval.",
                    exc_info=True,
                )
            else:
                self._log_limiter.recovered(
                    "cycle_error",
                    "Discovery cycle recovered after %d failed cycle(s).",
                )
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
            except TimeoutError:
                continue

    async def async_run_now(self) -> bool:
        """
        Run one discovery cycle immediately if idle.

        Returns False when a cycle is in progress or discovery has stopped: a
        manual run during a reload or shutdown must not run on the stopped
        engine (#986).
        """
        if self._stopped:
            LOGGER.debug("Discovery stopped; skipping manual trigger.")
            return False
        if self._run_lock.locked() or self._run_now_task is not None:
            # The task takes the lock only once it starts: a manual run
            # already started counts as busy too.
            LOGGER.debug("Discovery run already in progress; skipping manual trigger.")
            return False
        # In a task of its own, so stop() cancels and waits for it like the
        # loop's cycle (#988). Forgotten when it ends, not when the caller
        # stops waiting: a run that caught its cancel is still one to end.
        task = asyncio.create_task(
            self._run_once_guarded(), name="Sentinel discovery manual run"
        )
        self._run_now_task = task
        task.add_done_callback(self._forget_run_now)
        try:
            await asyncio.wait([task])
        except asyncio.CancelledError:
            # The caller was cancelled: so is the run, bounded as a stop is.
            await cancel_and_wait(task, "Sentinel discovery manual run")
            raise
        return False if task.cancelled() else task.result()

    def _forget_run_now(self, task: asyncio.Task[bool]) -> None:
        """Drop the finished manual run, once it has really ended."""
        if self._run_now_task is task:
            self._run_now_task = None

    async def _run_once_guarded(self) -> bool:
        """Run one cycle under the lock; False when discovery stopped meanwhile."""
        async with self._run_lock:
            if self._stopped:
                return False
            try:
                outcome = await self._run_once()
            except Exception:
                # A cancel the model library turned into an error is a stop,
                # not a failed cycle (#985).
                if not cancel_requested():
                    self._note_outcome(OUTCOME_ERROR)
                raise
            self._note_outcome(outcome)
        return True

    def _note_outcome(self, outcome: str) -> None:
        """Record how a cycle ended, and raise or clear the repair issue."""
        if self._stopped:
            # A cycle that outlived the stop: the reloaded entry's engine, or
            # the cleanup of a removed one, owns the issue now.
            return
        if outcome == OUTCOME_OK:
            self._health.note_success(dt_util.utcnow().isoformat())
        else:
            self._health.note_failure(
                outcome, self._answered_by or resolved_model_name(self._model)
            )
        if self._entry_id is None:
            return
        async_sync_discovery_issue(self._hass, self._entry_id, self._health)
        # The health sensor otherwise shows this only after the next Sentinel
        # run.
        async_dispatcher_send(self._hass, SIGNAL_SENTINEL_RUN_COMPLETE)

    @property
    def last_outcome(self) -> str | None:
        """Return how the most recent cycle ended."""
        return self._health.last_outcome

    @property
    def discovery_cycle_stats(self) -> dict[str, int]:
        """Return stats from the most recent discovery cycle."""
        return dict(self._discovery_cycle_stats)

    async def async_health(self) -> dict[str, Any]:
        """Return how the discovery cycles have been ending (#1173)."""
        last_success = self._health.last_success
        if last_success is None:
            # Nothing since Home Assistant started: the newest stored record
            # says when a cycle last succeeded before that.
            # Not its generated_at, which the model writes.
            for record in await self._store.async_get_latest(1):
                stored = record.get(_COMPLETED_AT_KEY)
                last_success = stored if isinstance(stored, str) else None
        return {
            "last_outcome": self._health.last_outcome,
            "last_success": last_success,
            "consecutive_failures": self._health.failures,
        }

    async def _run_once(self) -> str:
        """Run one discovery cycle and return its outcome."""
        stats = {
            "candidates_generated": 0,
            "candidates_novel": 0,
            "candidates_deduplicated": 0,
            "unsupported_ttl_expired": 0,
        }
        self._answered_by = None
        # The counts change together with the outcome: zeros beside the last
        # cycle's "ok" would read as a cycle that found nothing. A cancelled
        # cycle has no outcome, so it leaves them alone.
        try:
            outcome = await self._run_cycle(stats)
        except Exception:
            if not cancel_requested():
                self._discovery_cycle_stats = stats
            raise
        self._discovery_cycle_stats = stats
        return outcome

    async def _run_cycle(self, stats: dict[str, int]) -> str:  # noqa: PLR0911, PLR0912, PLR0915
        if self._model is None:
            LOGGER.warning("Discovery skipped: no model configured.")
            return OUTCOME_NO_MODEL

        try:
            snapshot = await async_build_full_state_snapshot(self._hass)
        except (ValueError, TypeError, KeyError):
            self._log_limiter.warning(
                "snapshot_build",
                "Failed to build snapshot for discovery.",
                exc_info=True,
            )
            return OUTCOME_SNAPSHOT_ERROR
        self._log_limiter.recovered(
            "snapshot_build",
            "Discovery snapshot build recovered after %d failed cycle(s).",
        )

        mostly_idle: set[str] = set()
        if self._baseline_updater is not None:
            mostly_idle = (
                await self._baseline_updater.async_fetch_mostly_idle_entity_ids()
            )
            ready_ids = await self._baseline_updater.async_fetch_ready_entity_ids()
            snapshot["derived"]["baseline_ready_entities"] = ready_ids

        # The reducer's network section carries pseudonymized client keys
        # and boolean router settings only; the gate catches any address a
        # future field could bring (network-security-plan.md, step 8).
        reduced_snapshot = redact_network_identifiers(
            reduce_snapshot_for_discovery(snapshot)
        )
        # Not ASCII-escaped: the model is asked to write a sensor's unit as
        # the snapshot shows it, and would copy "\u00b0F" for "°F" (#1196).
        compact_snapshot = json.dumps(
            reduced_snapshot, default=str, separators=(",", ":"), ensure_ascii=False
        )
        # Bug 3 fix: prune stale unsupported proposals before building exclusion
        # context so they stop blocking the card indefinitely.  Wrapped in
        # try/except so a cleanup failure never aborts the discovery cycle.
        if self._proposal_store is not None and not self._latch.refuses(
            "proposal cleanup"
        ):
            try:
                expired = await self._proposal_store.cleanup_unsupported_ttl()
                if expired:
                    LOGGER.debug(
                        "Discovery TTL cleanup: expired %d unsupported proposal(s).",
                        expired,
                    )
                    stats["unsupported_ttl_expired"] += expired
            except Exception:  # noqa: BLE001
                self._log_limiter.warning(
                    "ttl_cleanup",
                    "Discovery TTL cleanup failed; continuing.",
                    exc_info=True,
                )
        (
            active_rule_ids,
            hint_keys,
            filter_keys,
        ) = await self._existing_semantic_context()
        # hint_keys: active rules + pending proposals — what is truly active or
        # awaiting approval.  Sent to the LLM so it avoids re-proposing covered
        # topics.  History record keys are intentionally excluded: a past
        # multi-entity bundle key listing "sensor.fridge_switch_0_power" among
        # several others would mislead the LLM into thinking each individual
        # entity is already monitored, suppressing standalone proposals.
        # filter_keys: full set including history — used only by the post-hoc
        # dedup filter to prevent identical candidates from re-appearing.
        capped_keys = sorted(hint_keys)[:_MAX_SEMANTIC_KEYS_IN_PROMPT]

        # Compute monitoring gaps: baseline-ready entities with no active
        # statistical anomaly rule.  Only rule_semantic_key()-derived keys
        # contain |template=<name>|; candidate_semantic_key()-derived keys never
        # do.  Using template markers prevents rejected or pending multi-entity
        # bundle proposals (which list many entity_ids in one key) from
        # suppressing individual entity proposals for every entity they mention.
        baseline_hint_keys = {
            k for k in hint_keys if any(m in k for m in _BASELINE_TEMPLATE_MARKERS)
        }
        try:
            baseline_ready: list[str] = (
                reduced_snapshot.get("derived", {}).get("baseline_ready_entities") or []
            )
        except (AttributeError, TypeError):
            baseline_ready = []
        covered_entity_ids: set[str] = set()
        for key in baseline_hint_keys:
            covered_entity_ids.update(_entity_ids_from_key(key))
        # Battery-level sensors are excluded like cumulative energy counters:
        # a battery percentage declines monotonically, so baseline deviation
        # on it is only a laggy low-battery detector — and gap-hinting them
        # makes the LLM propose confusing occupancy/night-conditioned battery
        # candidates the threshold template never evaluates.
        # An appliance that is off most of the day is far from its average in
        # every ordinary use, so it is no gap either (#1264).
        unmonitored = [
            eid
            for eid in baseline_ready
            if eid not in covered_entity_ids
            and eid not in mostly_idle
            and not _is_cumulative_energy_entity(eid)
            and not _is_battery_level_entity(self._hass, eid)
        ]
        if LOGGER.isEnabledFor(logging.DEBUG):
            for eid in baseline_ready:
                if eid in covered_entity_ids:
                    covering = [
                        k for k in baseline_hint_keys if eid in _entity_ids_from_key(k)
                    ]
                    LOGGER.debug(
                        "Discovery gap: %s covered by %d key(s): %s",
                        eid,
                        len(covering),
                        covering,
                    )
        LOGGER.debug(
            "Discovery gap analysis: %d baseline-ready, %d baseline hint keys, "
            "%d unmonitored: %s",
            len(baseline_ready),
            len(baseline_hint_keys),
            len(unmonitored),
            unmonitored,
        )
        if getattr(self._model, "is_null_model", False) is True:
            # The placeholder setup puts in for a provider that did not answer
            # then: its reply reads as an empty one.
            self._log_limiter.warning(
                "null_model",
                "Discovery skipped: the model's provider was unavailable when "
                "Home Generative Agent loaded.",
            )
            return OUTCOME_NO_MODEL
        unmonitored_json = json.dumps(unmonitored, separators=(",", ":"))

        now = dt_util.utcnow().isoformat()
        # Rule ids and stored semantic keys join the prompt after the
        # snapshot, so the rendered prompt passes the gate as a whole.
        prompt = redact_network_identifiers(
            USER_PROMPT_TEMPLATE.format(
                snapshot=compact_snapshot,
                active_rule_ids=json.dumps(
                    sorted(active_rule_ids), separators=(",", ":")
                ),
                existing_semantic_keys=json.dumps(capped_keys, separators=(",", ":")),
                unmonitored_baseline_entities=unmonitored_json,
            )
        )
        messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]

        try:
            # Like triage and explanations: not right after another Sentinel
            # call on a shared GPU (#866).
            await wait_sentinel_call_gap(SENTINEL_TRIAGE_CALL_GAP_S, self._deployment)
            result = await run_sentinel_model_call(
                self._model,
                messages,
                deployment=self._deployment,
                category="discovery",
                admission_timeout_s=SENTINEL_ADMISSION_TIMEOUT_S,
                call_timeout_s=_DISCOVERY_LLM_TIMEOUT_S,
                health_stats=self._health_stats,
            )
        except SentinelLLMDeferredError as err:
            LOGGER.info("Discovery LLM call deferred: %s", err)
            return OUTCOME_DEFERRED
        except Exception as err:  # noqa: BLE001
            # Provider errors (e.g. ollama.ResponseError for an un-pulled
            # model, httpx transport failures) do not subclass the usual
            # ValueError/RuntimeError families; a narrow catch here let them
            # escape and kill the discovery loop (issue #465).
            outcome = failed_call_outcome(err)
            # A limiter key each: the notice for one kind names its log line,
            # which a run of the other must not have used up.
            if type(err) is TimeoutError:
                self._log_limiter.warning(
                    outcome,
                    "Discovery LLM call timed out after %.0fs; skipping cycle.",
                    _DISCOVERY_LLM_TIMEOUT_S,
                )
            else:
                self._log_limiter.warning(outcome, "Discovery LLM call failed: %s", err)
            return outcome
        for failed in (OUTCOME_TIMEOUT, OUTCOME_LLM_ERROR):
            self._log_limiter.recovered(
                failed, "Discovery LLM call recovered after %d failed cycle(s)."
            )

        # A fallback may have answered, not the model configured first.
        metadata = getattr(result, "response_metadata", None)
        if isinstance(metadata, Mapping):
            name = metadata.get("model") or metadata.get("model_name")
            self._answered_by = str(name) if name else None
        content = extract_final(getattr(result, "content", None) or "")
        if not content:
            self._log_limiter.warning(
                OUTCOME_EMPTY_OUTPUT, "Discovery LLM returned an empty reply."
            )
            return OUTCOME_EMPTY_OUTPUT
        self._log_limiter.recovered(
            OUTCOME_EMPTY_OUTPUT,
            "Discovery LLM reply recovered after %d empty response(s).",
        )

        try:
            # Claude and Gemini often fence the JSON (#1114); any text around
            # the object raises.
            payload = loads_model_json_object(content)
        except ValueError:
            self._log_invalid_output(content, "was not a single JSON object")
            return OUTCOME_INVALID_OUTPUT

        payload.setdefault("schema_version", DISCOVERY_SCHEMA_VERSION)
        payload.setdefault("generated_at", now)
        payload.setdefault("model", resolved_model_name(self._model))

        try:
            validated = cast("dict[str, Any]", DISCOVERY_OUTPUT_SCHEMA(payload))
        except vol.Invalid:
            self._log_invalid_output(content, "failed schema validation")
            return OUTCOME_INVALID_OUTPUT
        self._log_limiter.recovered(
            "invalid_output",
            "Discovery output recovered after %d invalid response(s).",
        )

        raw_candidates = validated.get("candidates", [])
        if not isinstance(raw_candidates, list):
            self._log_limiter.warning(
                "invalid_candidates",
                "Discovery output candidates were not a list.",
            )
            return OUTCOME_INVALID_OUTPUT
        self._log_limiter.recovered(
            "invalid_candidates",
            "Discovery candidates recovered after %d invalid response(s).",
        )
        candidates = [item for item in raw_candidates if isinstance(item, dict)]
        stats["candidates_generated"] = len(candidates)
        unlabelled = sum(
            1 for item in candidates if _motion_candidate_without_direction(item)
        )
        if unlabelled:
            # Not an error: such a candidate is read from its prose, as before
            # the prompt asked for the label (issue #1174).
            LOGGER.debug(
                "Discovery: %d motion candidate(s) state no direction in pattern.",
                unlabelled,
            )
        candidates, unknown_network = _drop_unknown_network_citations(
            candidates, reduced_snapshot
        )
        filtered, filtered_candidates = self._filter_novel_candidates(
            candidates,
            filter_keys,
            baseline_ready,
            # From the FULL snapshot, not the reduced one: the reducer caps
            # and trims entities, and a battery sensor dropped from the
            # prompt is still the sensor a candidate's device address names
            # (issue #571).
            _battery_level_entity_ids(self._hass, snapshot),
            mostly_idle,
        )
        filtered_candidates = [*unknown_network, *filtered_candidates]
        stats["candidates_novel"] = len(filtered)
        stats["candidates_deduplicated"] = len(filtered_candidates)
        validated["candidates"] = filtered
        validated["filtered_candidates"] = filtered_candidates
        validated[_COMPLETED_AT_KEY] = dt_util.utcnow().isoformat()
        await self._store.async_append(validated)
        LOGGER.info(
            "Discovery cycle complete: %d generated, %d novel, %d deduplicated.",
            len(candidates),
            len(filtered),
            len(filtered_candidates),
        )
        return OUTCOME_OK

    def _log_invalid_output(self, content: str, problem: str) -> None:
        """Warn about an unusable discovery reply; debug logging shows its start."""
        self._log_limiter.warning(
            "invalid_output",
            "Discovery output %s (%d chars); debug logging shows the start of "
            "the reply.",
            problem,
            len(content),
        )
        LOGGER.debug(
            "Discovery output that %s: %s",
            problem,
            content[:_INVALID_OUTPUT_LOG_CHARS],
        )

    async def _existing_semantic_context(  # noqa: PLR0912
        self,
    ) -> tuple[set[str], set[str], set[str]]:
        """
        Return (active_rule_ids, hint_keys, filter_keys).

        hint_keys — active rules + pending proposals.  Sent to the LLM so it
        avoids re-proposing what is genuinely monitored or already in the
        approval queue.  History record keys are excluded because past
        multi-entity bundles would mislead the LLM into suppressing individual
        entity proposals that were never actually activated.

        filter_keys — full superset including discovery history.  Used only by
        the post-hoc dedup filter so identical candidates do not re-appear.
        """
        # Bug 4 fix: seed with static built-in rule IDs so the LLM is told
        # those topics are already covered and stops re-suggesting them.
        active_rule_ids: set[str] = set(_STATIC_RULE_IDS)
        hint_keys: set[str] = set()
        filter_keys: set[str] = set()
        # Secondary identity keys for pending null-key proposals. Kept OUT
        # of hint_keys on purpose: hint_keys is truncated to
        # _MAX_SEMANTIC_KEYS_IN_PROMPT and sorted, and "ident|" sorts ahead
        # of "v1|", so a second opaque hash per candidate would evict real
        # semantic keys from the prompt to no benefit — the LLM cannot
        # compute either hash. The dedup filter is where they matter.
        extra_identity_keys: set[str] = set()

        if self._rule_registry is not None:
            for rule in self._rule_registry.list_rules():
                rule_id = str(rule.get("rule_id", ""))
                if rule_id:
                    active_rule_ids.add(rule_id)
                key = rule_semantic_key(rule)
                if key:
                    hint_keys.add(key)

        if self._proposal_store is not None:
            proposals = await self._proposal_store.async_get_latest(200)
            for proposal in proposals:
                # Bug 1 fix: rejected proposals must still block re-suggestion.
                # The old `continue` meant rejected candidates' keys were never
                # added to the exclusion set, letting identical proposals recur.
                #
                # Accepted proposals are excluded from hint_keys: their coverage
                # is tracked by the live rule via rule_semantic_key (if enabled).
                # If the user later disables the rule, the topic becomes
                # re-proposable — the accepted proposal must not silently suppress
                # it forever.
                status = str(proposal.get("status", "pending"))
                if status == "approved":
                    continue
                candidate = proposal.get("candidate")
                if isinstance(candidate, dict):
                    key = candidate_semantic_key(candidate)
                    if key:
                        hint_keys.add(key)
                    else:
                        # Bug 2 fix: null-key candidates (e.g. "stale tracking"
                        # patterns that don't resolve to a known subject/predicate)
                        # use a title+summary hash so they are still excluded.
                        hint_keys.add(_candidate_identity_hash(candidate))
                        extra_identity_keys |= _candidate_identity_keys(candidate)

        # filter_keys starts as a copy of hint_keys, then adds history records.
        filter_keys = set(hint_keys) | extra_identity_keys
        discovery_records = await self._store.async_get_latest(200)
        for payload in discovery_records:
            for candidate in payload.get("candidates", []):
                if not isinstance(candidate, dict):
                    continue
                # ALWAYS recompute; never trust a record's stored
                # "semantic_key". DISCOVERY_OUTPUT_SCHEMA lets the model
                # supply that field, and preferring it (as this did) let a
                # null-key candidate's model-chosen string suppress the
                # unrelated real proposal it names for the life of the
                # 200-record window — the #572 adversarial finding. #573
                # stops new records carrying one; recomputing closes the
                # records already stored, and the second Codex pass showed
                # a version-gated variant still leaks whenever the key
                # chain later learns to key that shape.
                #
                # This is TODOS.md's own prescription for the paired
                # migration gap ("drop stored-key preference entirely and
                # always recompute … cheap: it is a pure function over a
                # dict"): the stored value came from an older key chain,
                # so it matches nothing computed today anyway, and keeping
                # it only desynchronizes history from fresh candidates.
                key = candidate_semantic_key(candidate)
                if key:
                    filter_keys.add(key)
                else:
                    # Bug 2 fix: same null-key hash fallback for past records.
                    filter_keys |= _candidate_identity_keys(candidate)

        return active_rule_ids, hint_keys, filter_keys

    def _filter_novel_candidates(  # noqa: PLR0912
        self,
        candidates: list[dict[str, Any]],
        existing_keys: set[str],
        known_entity_ids: list[str] | None = None,
        battery_entity_ids: list[str] | None = None,
        mostly_idle: Collection[str] = (),
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        seen_batch: set[str] = set()
        filtered: list[dict[str, Any]] = []
        dropped: list[dict[str, str]] = []
        entity_descriptor_index = _build_entity_descriptor_index(known_entity_ids or [])
        for llm_candidate in candidates:
            # First, so every later step keys and stores the same candidate.
            # The guards below read only paths and prose, which this leaves
            # as the model wrote them.
            candidate = _record_evidence_device_classes(self._hass, llm_candidate)
            # Hard filter: candidates whose every evidence_path is a
            # 'derived.*' context path have no concrete entity evidence and
            # can never be promoted to a rule.  Gate BEFORE the dedup check
            # so these do not pollute the dedup exclusion set. Negated
            # spellings count too — a lone "not derived.anyone_home" is just
            # as unpromotable (issue #524).
            # Non-string junk elements are not concrete evidence: the gate
            # passes only when at least one STRING path resolves outside
            # derived.* (adversarial review — a junk element must not count
            # as the concrete entity path).
            evidence_paths = candidate.get("evidence_paths")
            if (
                isinstance(evidence_paths, list)
                and len(evidence_paths) > 0
                and not any(
                    isinstance(p, str) and not is_derived_path(p)
                    for p in evidence_paths
                )
            ):
                dropped.append(
                    {
                        "candidate_id": str(candidate.get("candidate_id", "")),
                        "dedupe_reason": "derived_only_paths",
                    }
                )
                continue

            evidence_entity_ids = _entity_ids_from_evidence_paths(evidence_paths)
            mismatch_entities = _candidate_text_entity_mismatches(
                candidate,
                evidence_entity_ids,
                entity_descriptor_index,
            )
            if mismatch_entities:
                dropped.append(
                    {
                        "candidate_id": str(candidate.get("candidate_id", "")),
                        "dedupe_reason": "entity_text_mismatch",
                        "mismatch_entities": ",".join(sorted(mismatch_entities)),
                    }
                )
                continue

            # Deterministic enforcement of the prompt's ENVIRONMENTAL SENSOR
            # RULE (issue #541): the LLM keeps decorating environmental
            # statistical candidates with occupancy/night context the
            # activated rule never has, so strip it before keying/storage —
            # the approval card must describe the rule that Approve creates.
            # Runs AFTER the derived-only and entity-text-mismatch guards so
            # those judge the LLM's actual output, not the rewritten copy
            # (red-team review: a hallucinated entity named only inside a
            # stripped clause must still drop the candidate).
            sanitized = sanitize_environmental_candidate(candidate)
            if sanitized is not None:
                candidate = sanitized
            # Issue #571: a low-battery candidate that names a device address
            # but cites no entity keys None and can never dedup against the
            # properly-evidenced proposal about that same sensor. Resolve the
            # address and cite it. Runs AFTER the derived-only and
            # entity-text-mismatch guards for the same reason the
            # environmental sanitizer does: those guards must judge the LLM's
            # actual output, not a copy this code wrote.
            candidate, key = _backfill_battery_evidence(
                candidate,
                candidate_semantic_key(candidate),
                battery_entity_ids,
            )
            # Bug 2 fix: null-key candidates (unknown subject/predicate) fall
            # back to identity hashes so they are still deduplicated. A
            # null-key candidate carries MORE THAN ONE identity key (prose
            # and, for low-battery slugs, device token) and matches on
            # intersection: the two surfaces drift independently, so
            # matching on either one alone loses the re-proposals that
            # kept the other stable (review of #573).
            identity_keys = {key} if key else _candidate_identity_keys(candidate)

            # Runs after the sanitizer and backfill (it judges the candidate
            # promote would normalize) and before dedup (a dropped candidate
            # must not claim a batch key).
            if _is_unpromotable_cumulative_energy(candidate):
                dropped.append(
                    {
                        "candidate_id": str(candidate.get("candidate_id", "")),
                        "dedupe_reason": "cumulative_energy_sensor",
                    }
                )
                continue
            if _reports_ordinary_use(candidate, mostly_idle):
                dropped.append(
                    {
                        "candidate_id": str(candidate.get("candidate_id", "")),
                        "dedupe_reason": "mostly_idle_sensor",
                    }
                )
                continue

            dedupe_reason: str | None = None
            matched = identity_keys & existing_keys
            if matched:
                dedupe_reason = (
                    "existing_semantic_key" if key else "existing_identity_hash"
                )
            else:
                matched = identity_keys & seen_batch
                if matched:
                    dedupe_reason = "batch_duplicate"
            if dedupe_reason is not None:
                dropped_entry: dict[str, str] = {
                    "candidate_id": str(candidate.get("candidate_id", "")),
                    "dedupe_reason": dedupe_reason,
                }
                if key:
                    dropped_entry["semantic_key"] = key
                else:
                    # Report the canonical (prose) hash when it is what
                    # matched, so the debug field stays comparable across
                    # records; otherwise report the key that actually hit.
                    canonical = _candidate_identity_hash(candidate)
                    dropped_entry["identity_hash"] = (
                        canonical if canonical in matched else min(matched)
                    )
                dropped.append(dropped_entry)
                # A dropped duplicate deliberately does NOT contribute its
                # keys to seen_batch. Prose equality and device-token
                # equality are two heuristics, and the union of two
                # heuristic equivalences is not transitive: propagating a
                # dropped candidate's surfaces lets A link B to C even
                # though B and C share no key, silently hiding a genuinely
                # distinct low-battery card. Forcing transitivity was
                # tried and reverted (third Codex pass on the #573
                # hardening). The residue is that batch ORDER can change
                # how many cards survive, but only among candidates with
                # identical prose — indistinguishable on the card anyway,
                # and base main merged those unconditionally.
                continue
            enriched = dict(candidate)
            if key:
                enriched["semantic_key"] = key
            else:
                # Adversarial finding on the #572 review (2026-08-25): when
                # the computed key is falsy, the model's own optional
                # "semantic_key" field (DISCOVERY_OUTPUT_SCHEMA) was left
                # untouched in `enriched` and persisted into the discovery
                # record. _collect_existing_keys prefers a stored
                # semantic_key over recomputation, so an LLM-declared string
                # on a null-key candidate could suppress an unrelated,
                # differently-keyed real proposal as "existing_semantic_key"
                # for as long as it stays in the 200-record window. Drop it
                # explicitly so a null-key candidate can only ever be
                # recalled via its identity keys, matching what
                # _collect_existing_keys actually falls back to for it.
                enriched.pop("semantic_key", None)
            seen_batch |= identity_keys
            enriched["dedupe_reason"] = "novel"
            filtered.append(enriched)
        return filtered, dropped


def _candidate_identity_hash(candidate: dict[str, Any]) -> str:
    """
    Return a stable identity key for candidates that have no semantic key.

    Uses the first 16 hex digits of SHA-256(title + NUL + summary) so that
    two candidates with identical wording collide even if their other fields
    differ (e.g. different confidence_hint or candidate_id).

    This is the *canonical* key, reported as `identity_hash` on dropped
    entries. Dedup itself matches on the full set from
    _candidate_identity_keys, which adds the battery device-token key —
    see that function for why one key alone is not enough.
    """
    title = str(candidate.get("title", "")).strip().lower()
    summary = str(candidate.get("summary", "")).strip().lower()
    blob = f"{title}\x00{summary}".encode()
    return "ident|sha256=" + hashlib.sha256(blob).hexdigest()[:16]


def _candidate_identity_keys(candidate: dict[str, Any]) -> set[str]:
    """
    Return every identity key a null-key candidate may be recalled by.

    Two surfaces drift independently, so keying on either one alone loses
    re-proposals that key on the other (issue #571 follow-ups):

    * The prose (title+summary) is regenerated every discovery cycle and
      routinely embeds the live reading ("Baterie klesla na 12 %" then
      "11 %" the next cycle), so the same topic re-proposes as a new card.
    * The candidate_id slug is comparatively stable for the same device,
      but the model also decorates it freely ("..._again", an extra word),
      and it is absent or ambiguous for most non-hardware-addressed
      candidates.

    Returning BOTH and matching on set intersection is strictly additive:
    it can only merge candidates that already shared a surface, never
    split ones that used to collide. Choosing one key per candidate does
    split them — it regressed
    test_filter_zero_evidence_low_battery_dedups_on_identity_hash, where a
    twin differing only in candidate_id stopped deduping (review of #573).
    """
    keys = {_candidate_identity_hash(candidate)}
    device_token = battery_slug_device_token(candidate)
    if device_token is not None:
        blob = f"battery-device\x00{device_token}".encode()
        keys.add("ident|sha256=" + hashlib.sha256(blob).hexdigest()[:16])
    return keys


def _drop_unknown_network_citations(
    candidates: list[dict[str, Any]], reduced_snapshot: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Drop candidates citing a client key or setting the model was not shown.

    A hallucinated key would become a rule that never fires (or, for the
    absent template, one that could fire on nothing); the reduced snapshot
    is the only source of keys the model had, so a citation outside it is
    refused at ingestion with its own reason.
    """
    network = reduced_snapshot.get("network") or {}
    known_keys = {
        str(c.get("key"))
        for c in network.get("clients") or []
        if isinstance(c, Mapping) and c.get("key")
    }
    known_posture = set((network.get("posture") or {}).keys())
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for candidate in candidates:
        paths = candidate.get("evidence_paths")
        unknown = [k for k in network_client_keys(paths) if k not in known_keys]
        unknown += [k for k in network_posture_keys(paths) if k not in known_posture]
        if unknown:
            dropped.append(
                {
                    "candidate_id": str(candidate.get("candidate_id", "")),
                    "dedupe_reason": "unknown_network_key",
                }
            )
            continue
        kept.append(candidate)
    return kept, dropped


_MOTION_NAMED_EVIDENCE_RE = re.compile(
    r"binary_sensor\.[a-z0-9_]*(?:motion|occupancy|pir|vmd)"
)


def _motion_candidate_without_direction(candidate: dict[str, Any]) -> bool:
    """Return True for a candidate citing a motion sensor with no direction label."""
    paths = candidate.get("evidence_paths")
    if not isinstance(paths, list) or candidate_states_motion_direction(candidate):
        return False
    return any(
        isinstance(path, str) and _MOTION_NAMED_EVIDENCE_RE.search(path)
        for path in paths
    )


def _entity_ids_from_evidence_paths(evidence_paths: object) -> set[str]:
    """Extract concrete entity IDs from LLM evidence path strings."""
    if not isinstance(evidence_paths, list):
        return set()
    entity_ids: set[str] = set()
    for path in evidence_paths:
        if not isinstance(path, str):
            continue
        for match in _EVIDENCE_ENTITY_RE.finditer(path.lower()):
            entity_id = match.group(1) or match.group(2) or match.group(3)
            if entity_id:
                entity_ids.add(entity_id)
    return entity_ids


def _build_entity_descriptor_index(
    entity_ids: list[str],
) -> dict[str, frozenset[str]]:
    """Map entity IDs to distinctive text tokens usable in LLM output checks."""
    index: dict[str, frozenset[str]] = {}
    for entity_id in entity_ids:
        if not isinstance(entity_id, str) or "." not in entity_id:
            continue
        normalized = entity_id.lower()
        _domain, _dot, object_id = normalized.partition(".")
        tokens = _normalized_descriptor_tokens(object_id)
        if tokens:
            index[normalized] = frozenset(tokens)
    return index


def _candidate_text_entity_mismatches(
    candidate: dict[str, Any],
    evidence_entity_ids: set[str],
    entity_descriptor_index: dict[str, frozenset[str]],
) -> set[str]:
    """
    Return known non-evidence entities named by candidate text.

    English-only by construction: descriptor tokens come from entity
    object-ids, so the subset match silently never fires against
    non-English prose. Fine while discovery prose stays English — the
    translation follow-up to issue #524 must revisit this guard.
    """
    if not evidence_entity_ids or not entity_descriptor_index:
        return set()
    # The motion direction label in pattern is not a description of any
    # entity: its "motion" would complete the name of an uncited sensor.
    text = " ".join(
        candidate_pattern_prose(candidate)
        if field == "pattern"
        else str(candidate.get(field, ""))
        for field in ("candidate_id", "title", "summary", "pattern")
    ).lower()
    text_tokens = _normalized_descriptor_tokens(text)
    if not text_tokens:
        return set()

    evidence_entity_ids = {entity_id.lower() for entity_id in evidence_entity_ids}
    mismatches: set[str] = set()
    for entity_id, descriptor_tokens in entity_descriptor_index.items():
        if entity_id in evidence_entity_ids:
            continue
        if descriptor_tokens and descriptor_tokens.issubset(text_tokens):
            mismatches.add(entity_id)
    return mismatches


def _normalized_descriptor_tokens(value: str) -> frozenset[str]:
    """Return normalized entity-description tokens for text comparison."""
    return frozenset(
        _singularize_token(token)
        for token in _TEXT_TOKEN_RE.findall(value)
        if len(token) > 1
        and not token.isdigit()
        and token not in _ENTITY_DESCRIPTOR_STOPWORDS
    )


def _singularize_token(token: str) -> str:
    """Normalize simple English plurals that appear in LLM summaries."""
    if len(token) > _MIN_PLURAL_TOKEN_LENGTH and token.endswith("ies"):
        return token[: -len("ies")] + "y"
    if len(token) > _MIN_PLURAL_TOKEN_LENGTH and token.endswith("s"):
        return token[:-1]
    return token


def _coerce_int(value: object | None, default: int) -> int:
    """Coerce option values to int with a deterministic fallback."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default
