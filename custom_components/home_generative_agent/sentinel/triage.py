"""
Sentinel LLM triage service — Issue #262.

Provides ``SentinelTriageService``, which evaluates a single finding through
an optional LLM triage pass at autonomy level >= 1.

Design constraints (from sentinel_plan.md §6, §7)
--------------------------------------------------
* Input allowlist — the prompt contains **only** these fields:
  - Always included: ``type``, ``severity``, ``confidence``,
    ``is_sensitive``, ``entity_count``, ``suggested_actions_count``.
  - Optional sanitised evidence (when present in the finding):
    ``is_night``, ``anyone_home``, ``recognized_people_count`` (enrolled
    identities only), ``unknown_person_present``,
    ``last_changed_age_seconds``.
  - Only when heating or cooling explains a power finding (#922): the
    fixed word ``hvac_explained_by``, ``outdoor_temperature_C``/``_F``, and
    the bounded numbers ``deviation_pct``, ``power_w``, ``duration_min`` and
    ``threshold_min``.
  - Only for a low-battery finding (#1085): ``battery_level_pct``, the
    lowest triggering reading rounded down to a step of 5, and
    ``battery_threshold_pct``, the rule's threshold. A low-battery finding
    at or below ``SENTINEL_TRIAGE_BATTERY_FLOOR_PCT`` is not sent at all: it
    notifies with reason_code ``triage_battery_floor`` (``triage_deferred``
    once chat has taken the model this run).
  - Only for a plug left on while away (#789): ``threshold_min``, the wait
    the user set, and ``away_min``, how long everyone has been away rounded
    down to the threshold times a power of two (never below the threshold:
    the finding exists only once the wait is over).
  - Only for a threshold finding (#1157): ``sensor_kind`` (a fixed word,
    from the sensor's device class or entity ID), ``threshold_side``
    (``above``/``below``), the rule's ``threshold`` in four significant
    figures, the ``sensor_value`` in two, rounded away from the threshold so
    it never reads as not crossed, and ``sensor_unit`` when it is one
    of a fixed set of unit words. A rule compared in watts (#957) shows both
    figures in watts.
  - **Never** included: raw entity state values, attribute strings, area
    names, or free-form evidence text.
* Output schema: ``decision`` (``notify``|``suppress``), ``reason_code``,
  ``triage_confidence`` (float, audit-only), ``summary``.
* Triage cannot alter any finding field.
* ``triage_confidence`` is stored in the audit record but never gates
  execution — only the ``decision`` field gates ``notify`` vs ``suppress``.
* On timeout or any error the service fails-open: decision becomes
  ``notify`` with reason_code ``triage_error``.

Load on a shared local model (#866)
-----------------------------------
Triage is one model call per finding, in series. A run with many findings
used to send them back to back, and on a single-GPU host that shares the
chat model a voice turn arriving mid-burst cancelled the call in flight,
which on Ollama can wedge the runner and stall the voice turn itself. So,
per run (``begin_run``):

* at most ``max_per_run`` findings are triaged; the rest pass through with
  reason_code ``triage_cap``;
* consecutive calls are ``call_gap_s`` apart (measured from the last
  Sentinel model call of any kind, across runs), so a chat turn arriving in
  the gap starts without cancelling anything;
* once a call is deferred or interrupted by chat, no further call is made
  that run (``triage_deferred``): the admission gate would only defer each
  one in turn, and a call started between two voice turns is cancelled.

None of this applies to a cloud provider, or a local server marked
``model_provider_uncontended``: with no GPU to share, every finding is
triaged (``sentinel_calls_gated``).
"""

from __future__ import annotations

import logging
import math
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util
from langchain_core.messages import HumanMessage, SystemMessage

from custom_components.home_generative_agent.const import (
    LOW_BATTERY_SENSORS_TEMPLATE,
    RECOMMENDED_SENTINEL_TRIAGE_MAX_PER_RUN,
    SENTINEL_TRIAGE_BATTERY_FLOOR_PCT,
    SENTINEL_TRIAGE_CALL_GAP_S,
    SENTINEL_TRIAGE_NUM_PREDICT,
)
from custom_components.home_generative_agent.core.discovery_guard import (
    OUTCOME_DEFERRED,
    OUTCOME_INVALID_OUTPUT,
    OUTCOME_NO_MODEL,
    OUTCOME_OK,
    async_hide_triage_issue,
    async_sync_triage_issue,
    failed_call_outcome,
    resolved_model_name,
    triage_health,
)
from custom_components.home_generative_agent.core.utils import (
    SENTINEL_ADMISSION_TIMEOUT_S,
    SentinelLLMDeferredError,
    extract_final,
    loads_model_json_object,
    run_sentinel_model_call,
    sentinel_calls_gated,
    wait_sentinel_call_gap,
)
from custom_components.home_generative_agent.sentinel.evidence_paths import (
    threshold_sensor_kind,
)
from custom_components.home_generative_agent.sentinel.hvac_context import (
    hvac_explained_by,
    outdoor_reading,
)
from custom_components.home_generative_agent.sentinel.logging_utils import (
    RepeatingLogLimiter,
)
from custom_components.home_generative_agent.sentinel.models import (
    enrolled_people,
    has_unknown_person,
    occurrence_key,
)
from custom_components.home_generative_agent.sentinel.power_units import (
    is_power_unit,
    watts_per_unit,
)
from custom_components.home_generative_agent.sentinel.redaction import (
    redact_network_identifiers,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from custom_components.home_generative_agent.sentinel.models import AnomalyFinding
    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
    )

LOGGER = logging.getLogger(__name__)
_PARSE_LOG_LIMITER = RepeatingLogLimiter(LOGGER)

# Triage decision tokens.
TRIAGE_NOTIFY = "notify"
TRIAGE_SUPPRESS = "suppress"
TRIAGE_ERROR = "error"

# Reason codes for audit.
TRIAGE_REASON_LLM_NOTIFY = "llm_notify"
TRIAGE_REASON_LLM_SUPPRESS = "llm_suppress"
TRIAGE_REASON_TIMEOUT = "triage_timeout"
TRIAGE_REASON_ERROR = "triage_error"
TRIAGE_REASON_DISABLED = "triage_disabled"
TRIAGE_REASON_DEFERRED = "triage_deferred"
TRIAGE_REASON_CAP = "triage_cap"
TRIAGE_REASON_BATTERY_FLOOR = "triage_battery_floor"

# Reason codes of a finding the model never saw (#866).
TRIAGE_REASONS_NOT_RUN: frozenset[str] = frozenset(
    {
        TRIAGE_REASON_DISABLED,
        TRIAGE_REASON_DEFERRED,
        TRIAGE_REASON_CAP,
        TRIAGE_REASON_BATTERY_FLOOR,
    }
)
# Reason codes without a model decision: the above, plus a call that timed
# out or failed. The health sensor leaves these out of ``triage_suppress_rate``.
TRIAGE_REASONS_NO_DECISION: frozenset[str] = TRIAGE_REASONS_NOT_RUN | {
    TRIAGE_REASON_TIMEOUT,
    TRIAGE_REASON_ERROR,
}

# Input allowlist for optional sanitised evidence fields.
_ALLOWED_EVIDENCE_KEYS: frozenset[str] = frozenset(
    {
        "is_night",
        "anyone_home",
        "recognized_people_count",
        "unknown_person_present",
        "last_changed_age_seconds",
        # Explained power findings only (#922).
        "hvac_explained_by",
        "outdoor_temperature_C",
        "outdoor_temperature_F",
        "deviation_pct",
        "power_w",
        "duration_min",
        "threshold_min",
        # Low-battery findings only (#1085).
        "battery_level_pct",
        "battery_threshold_pct",
        # Plug left on while away only (#789).
        "away_min",
        # Threshold findings only (#1157).
        "sensor_kind",
        "threshold_side",
        "threshold",
        "sensor_value",
        "sensor_unit",
    }
)

_SYSTEM_PROMPT = """\
You are a security alert triage assistant for a home automation system.
Your task is to evaluate a security finding and decide whether the homeowner
should be notified or whether the alert can be safely suppressed.

Respond with a JSON object only — no markdown, no preamble:
{
  "decision": "notify" or "suppress",
  "reason_code": "<short_snake_case_code>",
  "triage_confidence": <float 0.0-1.0>,
  "summary": "<one-sentence explanation>"
}

Rules:
- "notify" means the homeowner SHOULD receive this alert.
- "suppress" means the alert is routine or low-value and can be skipped.
- "triage_confidence" reflects your confidence in this specific decision
  (0=uncertain, 1=certain).
- HARD LIMIT: "summary" must be under 120 characters. Stop writing when you reach it.
- hvac_explained_by means a thermostat is calling for heating or cooling, so
  some extra power draw on this load is expected. Weigh its size: a draw far
  above normal (deviation_pct), unusually high (power_w), or running many
  times longer than the threshold (duration_min vs threshold_min) can still
  be a fault, and should be notified.
- battery_level_pct is how low the lowest battery is, against the rule's
  battery_threshold_pct. A battery far below the threshold, or nearly empty,
  should be notified: the device may stop working soon.
- away_min is at least how long everyone has been away, against the
  threshold_min the user set for a smart plug they asked to be told about.
  The wait is over: a listed plug still on in an empty home should be
  notified.
- A threshold finding gives the sensor_kind, the rule's threshold, its
  threshold_side (above or below) and the sensor_value, in sensor_unit when
  known. Judge how far past the threshold the value is and what that means
  for this kind: a temperature below freezing can burst pipes, and should be
  notified.
- If you are uncertain, default to "notify".
- Return only the JSON object. Do not explain your reasoning."""

_USER_PROMPT_TEMPLATE = """\
Security alert to triage:
  type: {type}
  severity: {severity}
  confidence: {confidence:.2f}
  is_sensitive: {is_sensitive}
  entity_count: {entity_count}
  suggested_actions_count: {suggested_actions_count}{evidence_block}

Decision (JSON only):"""

# What the health sensor shows of triage's record, prefixed "triage_" (#1188).
TRIAGE_HEALTH_KEYS = ("last_outcome", "last_success", "consecutive_failures")


@dataclass(frozen=True)
class TriageDecision:
    """Result of a triage pass."""

    decision: str  # "notify" | "suppress" | "error"
    reason_code: str
    triage_confidence: float | None  # audit-only; never gates execution
    summary: str


class SentinelTriageService:
    """
    LLM-based triage service for sentinel findings.

    Accepts any LangChain-compatible chat model (``model.ainvoke(messages)``).
    Pass ``None`` to disable triage (all findings pass through as notify).
    """

    def __init__(  # noqa: PLR0913
        self,
        model: Any,
        *,
        timeout_seconds: int = 10,
        deployment: str = "edge",
        health_stats: dict[str, Any] | None = None,
        max_per_run: int = RECOMMENDED_SENTINEL_TRIAGE_MAX_PER_RUN,
        call_gap_s: float = SENTINEL_TRIAGE_CALL_GAP_S,
        hass: HomeAssistant | None = None,
        entry_id: str | None = None,
        model_key: str = "",
    ) -> None:
        """Initialise with a LangChain-compatible model."""
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._deployment = deployment
        self._health_stats = health_stats
        self._log_limiter = RepeatingLogLimiter(LOGGER)
        self._max_per_run = max(1, int(max_per_run))
        self._call_gap_s = max(0.0, float(call_gap_s))
        # Per-run state (#866); see begin_run.
        self._run_calls = 0
        self._run_skipped = 0
        self._run_deferred = False
        # How this run's model calls ended (#1188), and the record they go to
        # at its end: per entry, across reloads. None keeps no record.
        self._run_outcomes: list[str] = []
        # The model that wrote this run's last reply: a fallback, when the
        # primary did not answer.
        self._run_answered_by: str | None = None
        self._hass = hass
        self._entry_id = entry_id
        self._health = (
            triage_health(hass, entry_id, model_key)
            if hass is not None and entry_id is not None
            else None
        )

    def begin_run(self) -> None:
        """
        Start a Sentinel run: reset the per-run call budget (#866).

        The engine calls this once per run, before dispatching findings.
        """
        self._run_calls = 0
        self._run_skipped = 0
        self._run_deferred = False
        self._run_outcomes = []
        self._run_answered_by = None
        if self._health_stats is not None:
            self._health_stats["triage_calls_last_run"] = 0
            self._health_stats["triage_passed_through_last_run"] = 0

    def end_run(self) -> None:
        """
        Record how the run's triage went, and raise or clear the issue (#1188).

        The engine calls this when a run finishes. A run with a decision is
        fine, one whose every call failed is a failure, named after its most
        common cause; a run that asked the model nothing leaves the record be.
        """
        outcomes, self._run_outcomes = self._run_outcomes, []
        if self._health is None or self._hass is None or self._entry_id is None:
            return
        if not outcomes:
            return
        if OUTCOME_OK in outcomes:
            self._health.note_success(dt_util.utcnow().isoformat())
        else:
            counts = Counter(outcomes)
            latest = outcomes[-1]
            outcome = max(counts, key=lambda o: (counts[o], o == latest))
            self._health.note_failure(
                outcome, self._run_answered_by or resolved_model_name(self._model)
            )
        async_sync_triage_issue(self._hass, self._entry_id, self._health)

    def hide_issue(self) -> None:
        """Take the notice down while triage is not running (#1195)."""
        if self._hass is None or self._entry_id is None:
            return
        async_hide_triage_issue(self._hass, self._entry_id)

    def health(self) -> dict[str, Any]:
        """Return how triage's runs have been ending, for the health sensor."""
        if self._health is None:
            return dict.fromkeys(TRIAGE_HEALTH_KEYS)
        return {
            "last_outcome": self._health.last_outcome,
            "last_success": self._health.last_success,
            "consecutive_failures": self._health.failures,
        }

    def _noted(self, decision: TriageDecision) -> TriageDecision:
        """Record a parsed reply: a decision, or one triage could not use."""
        self._run_outcomes.append(
            OUTCOME_INVALID_OUTPUT
            if decision.reason_code == TRIAGE_REASON_ERROR
            else OUTCOME_OK
        )
        return decision

    def _pass_through(self, reason_code: str, summary: str) -> TriageDecision:
        """Return the decision of a finding this run did not send to the model."""
        self._run_skipped += 1
        if self._health_stats is not None:
            self._health_stats["triage_passed_through_last_run"] = self._run_skipped
        return TriageDecision(
            decision=TRIAGE_NOTIFY,
            reason_code=reason_code,
            triage_confidence=None,
            summary=summary,
        )

    def _not_sent(self, finding: AnomalyFinding) -> TriageDecision | None:
        """Return the decision on a finding never sent to the model, or None."""
        if self._model is None:
            return TriageDecision(
                decision=TRIAGE_NOTIFY,
                reason_code=TRIAGE_REASON_DISABLED,
                triage_confidence=None,
                summary="Triage disabled.",
            )
        if self._run_deferred:
            # Chat took the model earlier this run; do not start a call its
            # next turn would cancel (#866). A floor battery passes through
            # too: it is still notified, and gets no explanation call.
            return self._pass_through(
                TRIAGE_REASON_DEFERRED, "Triage deferred; chat was active this run."
            )
        if battery_at_floor(finding):
            # A nearly empty battery is never suppressed by the model (#1085):
            # no model call, no slot of the run's limit, not a pass-through.
            return TriageDecision(
                decision=TRIAGE_NOTIFY,
                reason_code=TRIAGE_REASON_BATTERY_FLOOR,
                triage_confidence=None,
                summary="Battery at or below the floor; not triaged.",
            )
        if getattr(self._model, "is_null_model", False) is True:
            # The placeholder setup puts in for a provider that did not answer
            # then: its reply would read as unusable output (#1188). Notified,
            # and not a pass-through: no slot of the run's limit was used.
            self._log_limiter.warning(
                "null_model",
                "Triage skipped: the model's provider was unavailable when "
                "Home Generative Agent loaded; failing open to notify.",
            )
            self._run_outcomes.append(OUTCOME_NO_MODEL)
            return TriageDecision(
                decision=TRIAGE_NOTIFY,
                reason_code=TRIAGE_REASON_ERROR,
                triage_confidence=None,
                summary="Triage has no model; defaulting to notify.",
            )
        return None

    async def triage(
        self,
        finding: AnomalyFinding,
        snapshot: FullStateSnapshot,
    ) -> TriageDecision:
        """
        Run LLM triage on *finding*.

        Returns a ``TriageDecision``.  Fails-open on timeout or any
        exception: the caller treats an ``error`` decision as ``notify``.
        """
        if (not_sent := self._not_sent(finding)) is not None:
            return not_sent
        if not sentinel_calls_gated(self._deployment):
            # No GPU shared with chat: no limit, no gap (#866).
            self._run_calls += 1
            if self._health_stats is not None:
                self._health_stats["triage_calls_last_run"] = self._run_calls
            return await self._triage_call(finding, snapshot)
        if self._run_calls >= self._max_per_run:
            if self._run_skipped == 0:
                LOGGER.info(
                    "Sentinel triage reached its limit of %d call(s) this run; "
                    "the run's remaining findings pass through untriaged.",
                    self._max_per_run,
                )
            return self._pass_through(
                TRIAGE_REASON_CAP, "Triage limit reached this run; passing through."
            )
        # Space the calls (after any Sentinel model call, across runs too) so
        # a chat turn arriving between two of them starts without cancelling
        # anything (#866).
        await wait_sentinel_call_gap(self._call_gap_s, self._deployment)
        self._run_calls += 1
        if self._health_stats is not None:
            self._health_stats["triage_calls_last_run"] = self._run_calls
        try:
            return await self._triage_call(finding, snapshot)
        except SentinelLLMDeferredError as err:
            # Chat held the model: no decision was made, so this finding is
            # a pass-through, and the rest of the run follows. A request
            # refused at admission was not a call; one interrupted in flight
            # had reached the model and stays counted. The model's own
            # reason_code never drives this: only the gate raises here.
            LOGGER.debug("Triage deferred: %s", err)
            if not err.started:
                self._run_calls -= 1
                if self._health_stats is not None:
                    self._health_stats["triage_calls_last_run"] = self._run_calls
            self._run_deferred = True
            self._run_outcomes.append(OUTCOME_DEFERRED)
            return self._pass_through(
                TRIAGE_REASON_DEFERRED, "Triage deferred; chat was active."
            )

    async def _triage_call(
        self,
        finding: AnomalyFinding,
        snapshot: FullStateSnapshot,
    ) -> TriageDecision:
        """Send one finding to the model; fail open on anything but a deferral."""
        prompt = _build_prompt(finding, snapshot)
        start = time.monotonic()

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
        try:
            result = await run_sentinel_model_call(
                self._model,
                messages,
                deployment=self._deployment,
                category="triage",
                admission_timeout_s=SENTINEL_ADMISSION_TIMEOUT_S,
                call_timeout_s=float(self._timeout_seconds),
                health_stats=self._health_stats,
                output_limit=SENTINEL_TRIAGE_NUM_PREDICT,
            )
            elapsed_ms = int((time.monotonic() - start) * 1000)
            self._log_limiter.recovered(
                "llm_call",
                "Triage LLM call recovered after %d failed attempt(s).",
            )
            # Parsing runs inside the try on purpose. It used to sit after the
            # handlers, so anything it raised bypassed the fail-open contract
            # and propagated through _dispatch_item, _run_once and _timed_run
            # into _run_loop -- none of which catch -- ending the engine task.
            # SentinelEngine.start() then refuses to replace a non-None task,
            # so Sentinel stayed dead until the config entry was reloaded.
            metadata = getattr(result, "response_metadata", None)
            if isinstance(metadata, Mapping):
                name = metadata.get("model") or metadata.get("model_name")
                self._run_answered_by = str(name) if name else None
            return self._noted(_parse_response(result, elapsed_ms))
        except SentinelLLMDeferredError:
            # triage() turns this into a pass-through and stops the run's
            # triage (#866); the fail-open handler below must not eat it.
            raise
        except TimeoutError as err:
            self._run_outcomes.append(failed_call_outcome(err))
            elapsed_ms = int((time.monotonic() - start) * 1000)
            self._log_limiter.warning(
                "llm_call",
                "Triage LLM call timed out after %d ms; failing open to notify.",
                elapsed_ms,
            )
            return TriageDecision(
                decision=TRIAGE_NOTIFY,
                reason_code=TRIAGE_REASON_TIMEOUT,
                triage_confidence=None,
                summary="Triage timed out; defaulting to notify.",
            )
        except Exception as err:  # noqa: BLE001
            # Fail-open must hold for *any* exception: provider errors such
            # as ollama.ResponseError (un-pulled model) or httpx transport
            # failures do not subclass the families above, and an escaped
            # error here would abort finding processing (issue #465).
            self._run_outcomes.append(failed_call_outcome(err))
            self._log_limiter.warning(
                "llm_call",
                "Triage LLM call failed: %s; failing open to notify.",
                err,
            )
            return TriageDecision(
                decision=TRIAGE_NOTIFY,
                reason_code=TRIAGE_REASON_ERROR,
                triage_confidence=None,
                summary=f"Triage error: {err!s}",
            )


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


# Bounded figures of a power finding's size, for an explained finding (#922).
_MAGNITUDE_KEYS = ("deviation_pct", "power_w", "duration_min", "threshold_min")
_MAGNITUDE_MAX = 100_000


def _finite_number(value: Any) -> float | None:
    """Return *value* as a finite float, or None for anything else."""
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ):
        return float(value)
    return None


def _power_magnitude(evidence: dict[str, Any]) -> list[str]:
    """Return how big a power finding is, as allowlisted ``key: number`` lines."""
    figures = dict(evidence)
    if "power_w" not in figures:
        # A deviation finding carries its reading in its own unit: in watts,
        # so 200 W and 20 kW never read alike (a zero baseline gives both
        # deviation_pct 100).
        factor = watts_per_unit(str(evidence.get("unit_of_measurement") or ""))
        current = evidence.get("current_value")
        if (
            factor is not None
            and isinstance(current, (int, float))
            and not isinstance(current, bool)
        ):
            figures["power_w"] = current * factor
    lines: list[str] = []
    for key in _MAGNITUDE_KEYS:
        value = _finite_number(figures.get(key))
        if value is not None:
            bounded = max(-_MAGNITUDE_MAX, min(_MAGNITUDE_MAX, value))
            lines.append(f"{key}: {bounded:.0f}")
    return lines


# A low-battery finding's level goes in steps (#1085): the triage answer is
# remembered for the exact prompt, so a reading 1% lower must not be a new
# question, while one a few steps lower must be.
_BATTERY_LEVEL_STEP = 5


def _lowest_battery_reading(finding: AnomalyFinding) -> float | None:
    """
    Return a low-battery finding's lowest triggering reading, or None.

    A rule's finding is typed by its own rule id; the template it was
    approved from is in its evidence, as the notifier reads it.
    """
    evidence = finding.evidence or {}
    if evidence.get("template_id") != LOW_BATTERY_SENSORS_TEMPLATE:
        return None
    levels = evidence.get("sensor_levels")
    if not isinstance(levels, dict):
        return None
    triggering = set(finding.triggering_entities)
    readings = [
        number
        for sensor_id, value in levels.items()
        if sensor_id in triggering and (number := _finite_number(value)) is not None
    ]
    return min(readings) if readings else None


def battery_at_floor(finding: AnomalyFinding) -> bool:
    """
    Return True for a low-battery finding at or below the floor (#1085).

    Such a finding is never suppressed by the model. The engine also skips its
    remembered triage answers: the prompt rounds the level down to a step, so
    a battery at the floor can match an answer given just above it.
    """
    lowest = _lowest_battery_reading(finding)
    return lowest is not None and lowest <= SENTINEL_TRIAGE_BATTERY_FLOOR_PCT


def _battery_level(finding: AnomalyFinding) -> list[str]:
    """Return a low-battery finding's level and threshold as allowlisted lines."""
    evidence = finding.evidence or {}
    if evidence.get("template_id") != LOW_BATTERY_SENSORS_TEMPLATE:
        return []
    lines: list[str] = []
    lowest = _lowest_battery_reading(finding)
    if lowest is not None:
        bounded_level = max(0.0, min(100.0, lowest))
        stepped = int(bounded_level // _BATTERY_LEVEL_STEP) * _BATTERY_LEVEL_STEP
        lines.append(f"battery_level_pct: {stepped}")
    threshold = _finite_number(evidence.get("threshold"))
    if threshold is not None:
        bounded = max(0.0, min(100.0, threshold))
        lines.append(f"battery_threshold_pct: {bounded:.0f}")
    return lines


# How long a home has been empty goes in doubling steps from the wait (#789):
# the triage answer is remembered for the exact prompt, and the time away grows
# every run, so a fixed step would ask the model again at almost every poll.
# A week: past that the figure says nothing more.
_AWAY_MIN_MAX = 7 * 24 * 60


def _plug_away_time(finding: AnomalyFinding) -> list[str]:
    """Return a plug finding's time away and wait as allowlisted lines."""
    if finding.type != "plug_on_while_away":
        return []
    evidence = finding.evidence or {}
    threshold = _finite_number(evidence.get("threshold_min"))
    if threshold is None:
        return []
    wait = int(max(1.0, min(float(_AWAY_MIN_MAX), threshold)))
    lines: list[str] = []
    away = _finite_number(evidence.get("away_min"))
    if away is not None:
        # The wait, doubled while the time away still covers it: 10, 20, 40...
        shown = wait
        while shown * 2 <= min(away, _AWAY_MIN_MAX):
            shown *= 2
        lines.append(f"away_min: {shown}")
    lines.append(f"threshold_min: {wait}")
    return lines


# A threshold finding's figures (#1157). The triage answer is remembered for
# the exact prompt, so the reading, which moves every poll, goes in two
# significant figures; the threshold is fixed and keeps four.
_READING_SIG_FIGS = 2
_THRESHOLD_SIG_FIGS = 4
_THRESHOLD_FIGURE_MAX = 1_000_000
# Units a threshold finding may name, each as a fixed word. Any other unit is
# left out, never passed through as text.
_THRESHOLD_UNIT_WORDS: Mapping[str, str] = {
    "°C": "C",
    "°F": "F",
    "K": "K",
    "%": "pct",
    "W": "W",
    "kW": "kW",
    "hPa": "hPa",
    "mbar": "mbar",
    "inHg": "inHg",
    "kPa": "kPa",
    "psi": "psi",
    "ppm": "ppm",
    # Home Assistant writes the Greek mu (U+03BC); the micro sign (U+00B5)
    # is kept for sensors that use it.
    "\u03bcg/m\u00b3": "ug_m3",
    "\u00b5g/m\u00b3": "ug_m3",
    "mg/m\u00b3": "mg_m3",
    "Pa": "Pa",
    "bar": "bar",
    "mmHg": "mmHg",
    "lx": "lx",
}


def _significant(value: float, figures: int, rounding: str = ROUND_HALF_EVEN) -> str:
    """
    Return *value* bounded and rounded to *figures* significant figures.

    ``rounding`` is a ``decimal`` rounding mode. Decimal, not float: a float
    floor of 0.3 in steps of 0.1 gives 0.2.
    """
    bounded = max(-_THRESHOLD_FIGURE_MAX, min(_THRESHOLD_FIGURE_MAX, value))
    if bounded == 0:
        return "0"
    exact = Decimal(repr(bounded))
    step = Decimal(1).scaleb(exact.adjusted() - figures + 1)
    return f"{float(exact.quantize(step, rounding=rounding)) + 0.0:g}"


def _threshold_reading(
    finding: AnomalyFinding, snapshot: FullStateSnapshot
) -> list[str]:
    """Return a threshold finding's kind, side and figures as allowlisted lines."""
    evidence = finding.evidence or {}
    if evidence.get("template_id") != "sensor_threshold_condition":
        return []
    value = _finite_number(evidence.get("sensor_value"))
    threshold = _finite_number(evidence.get("threshold"))
    if value is None or threshold is None:
        return []
    sensor_id = str(evidence.get("sensor_entity_id") or "")
    attributes: Mapping[str, Any] = next(
        (
            entity.get("attributes") or {}
            for entity in snapshot.get("entities", [])
            if entity.get("entity_id") == sensor_id
        ),
        {},
    )
    unit = attributes.get("unit_of_measurement")
    threshold_unit = evidence.get("threshold_unit")
    if isinstance(threshold_unit, str) and threshold_unit:
        # The rule compared in watts (#957): show both figures in watts.
        sensor_unit = evidence.get("sensor_unit")
        threshold_factor = watts_per_unit(threshold_unit)
        sensor_factor = (
            watts_per_unit(sensor_unit) if is_power_unit(sensor_unit) else None
        )
        if threshold_factor is not None and sensor_factor is not None:
            value *= sensor_factor
            threshold *= threshold_factor
            unit = "W"
    lines: list[str] = []
    kind = threshold_sensor_kind(sensor_id, attributes.get("device_class"))
    if kind is not None:
        lines.append(f"sensor_kind: {kind}")
    side = "below" if evidence.get("below") is True else "above"
    lines.append(f"threshold_side: {side}")
    # The threshold is rounded the other way, toward the side that does not
    # fire, so the two figures never print equal: 1000.5 and 1000.4 below it
    # would both read 1000.
    toward_quiet = ROUND_CEILING if side == "below" else ROUND_FLOOR
    lines.append(
        f"threshold: {_significant(threshold, _THRESHOLD_SIG_FIGS, toward_quiet)}"
    )
    # The reading is rounded away from the threshold, never toward it: it is
    # past the threshold or there is no finding, and 31.6 under a 32 freeze
    # limit shown as 32 reads as not crossed, which invites a suppress that
    # the memo then keeps (review of #1157).
    toward_past = ROUND_FLOOR if side == "below" else ROUND_CEILING
    lines.append(f"sensor_value: {_significant(value, _READING_SIG_FIGS, toward_past)}")
    if isinstance(unit, str) and unit in _THRESHOLD_UNIT_WORDS:
        lines.append(f"sensor_unit: {_THRESHOLD_UNIT_WORDS[unit]}")
    return lines


def triage_memo_key(
    finding: AnomalyFinding, snapshot: FullStateSnapshot
) -> tuple[str, str]:
    """
    Return what must stay the same for a triage answer to still apply.

    The finding, and the whole prompt the model answered: the id leaves out
    things the model weighs (severity, a power draw's size, a stranger label),
    and the prompt names no device. A new prompt field is covered as it lands.
    """
    # A new event of the same anomaly (a plug switched on again) is judged
    # afresh: the prompt does not show it (#789).
    return occurrence_key(finding), _build_prompt(finding, snapshot)


def _build_prompt(
    finding: AnomalyFinding,
    snapshot: FullStateSnapshot,
) -> str:
    """Build the triage prompt respecting the strict input allowlist."""
    # Always-allowed fields.
    entity_count = len(finding.triggering_entities)
    suggested_actions_count = len(finding.suggested_actions)

    # Optional sanitised evidence — only from the allowlist.
    evidence_items: list[str] = []
    raw_evidence = finding.evidence or {}
    derived = snapshot.get("derived", {})

    # is_night and anyone_home come from derived context (safer source).
    is_night = derived.get("is_night")
    anyone_home = derived.get("anyone_home")
    if is_night is not None:
        evidence_items.append(f"is_night: {is_night}")
    if anyone_home is not None:
        evidence_items.append(f"anyone_home: {anyone_home}")

    # recognized_people_count — count only, never names. Count ENROLLED
    # identities only: the raw list carries reserved pipeline labels, and an
    # unknown-person finding always contains "Unknown Person" — counting it
    # would tell the triage LLM a known person was recognized and invite it
    # to suppress the exact stranger alert the finding exists for. The
    # stranger signal is surfaced explicitly instead.
    people = raw_evidence.get("recognized_people")
    if isinstance(people, list):
        evidence_items.append(
            f"recognized_people_count: {len(enrolled_people(people))}"
        )
        if has_unknown_person(people):
            evidence_items.append("unknown_person_present: true")

    # last_changed_age_seconds — derived elapsed time, not raw timestamp.
    if "last_changed_age_seconds" in raw_evidence:
        val = raw_evidence["last_changed_age_seconds"]
        if isinstance(val, (int, float)):
            evidence_items.append(f"last_changed_age_seconds: {val:.0f}")

    # Heating or cooling demand that explains a power finding (#922): a fixed
    # word and numbers, never entity names or free text. The size of the draw
    # goes with it, so the model can tell routine heating load from a fault.
    if (explained := hvac_explained_by(raw_evidence)) is not None:
        evidence_items.append(f"hvac_explained_by: {explained}")
        if (reading := outdoor_reading(raw_evidence)) is not None:
            unit = "F" if reading[1] == "°F" else "C"
            evidence_items.append(f"outdoor_temperature_{unit}: {reading[0]}")
        evidence_items.extend(_power_magnitude(raw_evidence))

    # How low a low battery is (#1085): numbers only, never sensor names.
    evidence_items.extend(_battery_level(finding))

    # How long a plug has been left on in an empty home (#789): numbers only.
    evidence_items.extend(_plug_away_time(finding))

    # How far past its threshold a sensor is (#1157): a fixed kind word, the
    # side, numbers and a fixed unit word, never sensor names.
    evidence_items.extend(_threshold_reading(finding, snapshot))

    evidence_block = ""
    if evidence_items:
        evidence_block = "\n  evidence:\n    " + "\n    ".join(evidence_items)

    prompt = _USER_PROMPT_TEMPLATE.format(
        type=finding.type,
        severity=finding.severity,
        confidence=finding.confidence,
        is_sensitive=finding.is_sensitive,
        entity_count=entity_count,
        suggested_actions_count=suggested_actions_count,
        evidence_block=evidence_block,
    )
    # The allowlist admits no identifier today; the gate keeps that true if
    # it ever grows (docs/network-security-plan.md, Privacy of the Audit).
    return redact_network_identifiers(prompt)


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def _parse_response(result: Any, elapsed_ms: int) -> TriageDecision:  # noqa: ARG001
    """
    Parse LLM response into a ``TriageDecision``.

    Fails-open to ``notify`` on any parse error.
    """
    # extract_final drops reasoning, a bare </think> included (#1017).
    content = extract_final(getattr(result, "content", None) or "")

    try:
        # The reply must be one JSON object, bare or in one fence (#1114).
        # Text around it fails open: an example "suppress" in the prose must
        # never be read as the verdict. Only an object is returned: `[]`,
        # `null` or a bare `"notify"` raise ValueError here instead of
        # reaching .get() below, whose AttributeError once escaped triage()'s
        # fail-open block and killed the Sentinel run loop.
        parsed = loads_model_json_object(content)
    except ValueError:
        _PARSE_LOG_LIMITER.warning(
            "non_json",
            "Triage LLM reply was not a single JSON object (%d chars); failing open.",
            len(content),
        )
        return TriageDecision(
            decision=TRIAGE_NOTIFY,
            reason_code=TRIAGE_REASON_ERROR,
            triage_confidence=None,
            summary="Could not parse triage response.",
        )

    decision_raw = str(parsed.get("decision", TRIAGE_NOTIFY)).lower().strip()
    decision = TRIAGE_SUPPRESS if decision_raw == TRIAGE_SUPPRESS else TRIAGE_NOTIFY

    reason_code = str(parsed.get("reason_code", TRIAGE_REASON_LLM_NOTIFY)).strip() or (
        TRIAGE_REASON_LLM_SUPPRESS
        if decision == TRIAGE_SUPPRESS
        else TRIAGE_REASON_LLM_NOTIFY
    )
    if reason_code in TRIAGE_REASONS_NO_DECISION:
        # The triage_* codes describe how the call went, not what the model
        # decided; a model may not claim one (it would read as no decision
        # on the health sensor, #866).
        _PARSE_LOG_LIMITER.warning(
            "reserved_reason",
            "Triage LLM replied with the reserved reason code %r; recorded as "
            "the model's own decision instead.",
            reason_code,
        )
        reason_code = (
            TRIAGE_REASON_LLM_SUPPRESS
            if decision == TRIAGE_SUPPRESS
            else TRIAGE_REASON_LLM_NOTIFY
        )
    _PARSE_LOG_LIMITER.recovered(
        "non_json",
        "Triage JSON parsing recovered after %d invalid response(s).",
    )

    raw_conf = parsed.get("triage_confidence")
    triage_confidence: float | None
    try:
        triage_confidence = float(raw_conf)  # type: ignore[arg-type]
        triage_confidence = max(0.0, min(1.0, triage_confidence))
    except (TypeError, ValueError):
        triage_confidence = None

    summary = str(parsed.get("summary", "")).strip()[:240]

    LOGGER.debug(
        "Triage result: decision=%s reason=%s confidence=%s",
        decision,
        reason_code,
        triage_confidence,
    )
    return TriageDecision(
        decision=decision,
        reason_code=reason_code,
        triage_confidence=triage_confidence,
        summary=summary,
    )
