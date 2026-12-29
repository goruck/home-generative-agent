"""
Sentinel notification orchestrator — Issue #261.

Provides ``SentinelNotifier``, which wraps the notification dispatch layer
with:

* Action buttons: primary action (Ask Agent / Execute), False Alarm, Snooze
  24 h, Snooze Always.
* ``always`` confirmation guard: a permanent snooze fires a confirmation
  notification before writing to ``SuppressionState``; no HA service is
  called until the user explicitly confirms.
* Per-area routing: when ``CONF_SENTINEL_AREA_NOTIFY_MAP`` maps an area name
  to a notify service, findings whose triggering entities belong to that area
  are routed to that service instead of the global one.
* ``is_sensitive`` redaction: recognised-person names in the explanation text
  are replaced with ``"a recognised person"`` before the message is sent.

Non-snooze action callbacks (``execute``, ``handoff``, ``dismiss``) are
delegated to ``ActionHandler``.  The ``dismiss`` action sets
``user_response.false_positive = True`` in the audit record.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, NamedTuple

from homeassistant.core import callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.event import async_call_later, async_track_time_change
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.const import (
    ACT_SNOOZE_24H,
    ACT_SNOOZE_ALWAYS,
    ACT_SNOOZE_CANCEL,
    ACT_SNOOZE_CONFIRM,
    ACT_TRUST,
    ACT_UNDO,
    ACTION_PREFIX,
    CONF_NOTIFY_SERVICE,
    CONF_SENTINEL_AREA_NOTIFY_MAP,
    CONF_SENTINEL_DAILY_DIGEST_ENABLED,
    CONF_SENTINEL_DAILY_DIGEST_TIME,
    CONF_SENTINEL_PERSISTENT_RECORD,
    CONF_SENTINEL_RESPONSE_LANGUAGE,
    LOW_BATTERY_SENSORS_TEMPLATE,
    RECOMMENDED_SENTINEL_DAILY_DIGEST_ENABLED,
    RECOMMENDED_SENTINEL_DAILY_DIGEST_TIME,
    RECOMMENDED_SENTINEL_PERSISTENT_RECORD,
    SNOOZE_24H,
    SNOOZE_PERMANENT,
)
from custom_components.home_generative_agent.core.utils import extract_final
from custom_components.home_generative_agent.sentinel.hvac_context import (
    hvac_explained_by,
    outdoor_reading,
)
from custom_components.home_generative_agent.sentinel.models import (
    REVERSE_SERVICE,
    RULE_NAMED_TEMPLATES,
    SEMANTIC_KEY_SLUG_PREFIX,
    SEVERITY_RANK,
    enrolled_people,
    is_appliance_away,
    is_stranger_sighting,
    motion_subject,
    occurrence_key,
    subject_entity,
    trust_device_ids,
)
from custom_components.home_generative_agent.sentinel.network_summaries import (
    RENDERERS as LIST_SUMMARY_TYPES,
)
from custom_components.home_generative_agent.sentinel.network_summaries import (
    render as render_list_summary,
)
from custom_components.home_generative_agent.sentinel.notifier_messages import (
    notif_language,
    notif_msg,
    notif_plural_category,
)
from custom_components.home_generative_agent.sentinel.owed import SEEN_WHILE_SILENCED
from custom_components.home_generative_agent.sentinel.power_units import (
    is_energy_unit,
    is_power_unit,
)
from custom_components.home_generative_agent.sentinel.proposal_templates import (
    NETWORK_TEMPLATES,
)
from custom_components.home_generative_agent.sentinel.rules.network_common import (
    CHANGE_ALERT_RULE_TYPES,
    NETWORK_RULE_TYPES,
    printable,
)
from custom_components.home_generative_agent.sentinel.suppression import (
    SUPPRESSION_REASON_NOT_SUPPRESSED,
    record_cooldown_feedback,
    register_snooze,
    resolve_prompt,
)
from custom_components.home_generative_agent.snapshot.network import sanitize_label

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from homeassistant.core import Event, HomeAssistant

    from custom_components.home_generative_agent.audit.store import AuditStore
    from custom_components.home_generative_agent.notify.actions import ActionHandler
    from custom_components.home_generative_agent.sentinel.models import (
        AnomalyFinding,
        FindingAction,
    )
    from custom_components.home_generative_agent.snapshot.schema import (
        FullStateSnapshot,
    )

    from .suppression import SuppressionManager

LOGGER = logging.getLogger(__name__)

MAX_MOBILE_MESSAGE_CHARS = 220

# A notify service whose "push" is itself a persistent notification; the
# full-text record (#922) would post the alert twice. Same set as
# agent/critical_push.py's _NOT_A_PUSH; any persistent_notification.* service
# counts too.
_NOT_A_PUSH = frozenset({"notify.persistent_notification"})

# Ceiling for the burst-batch digest body (header plus per-finding lines).
MAX_BATCH_BODY_CHARS = 1200
# Ceiling for the "Also: ..." line a grouped push adds under its body. It has
# its own budget so the body's figures and call to action are never cut.
MAX_ALSO_LINE_CHARS = 120
# The also line keeps room for a two-digit "+N more" count; a larger count
# is shown as this.
_ALSO_MORE_RESERVED_COUNT = 99
_AUDIT_FETCH_LIMIT = 1000

_SEVERITY_INTERRUPT_LEVEL: dict[str, str] = {
    "high": "time-sensitive",
    "medium": "active",
    "low": "passive",
}
# Severity title strings now live in notifier_messages.py (localized).
# Localized severity words (digest summary, persistent fallback). Unknown
# severities must NOT be routed through notif_msg as keys: stored audit data
# could collide with an unrelated message id and surface its copy.
_SEVERITY_WORD_KEYS: dict[str, str] = {
    "high": "severity_word_high",
    "medium": "severity_word_medium",
    "low": "severity_word_low",
}

# Notification batching / rate-limiting.
_BATCH_RATE_LIMIT = 3
_BATCH_RATE_WINDOW_SECS = 60
_BATCH_FLUSH_DELAY_SECS = 30

# Per-finding cooldown: suppress repeated notifications for the same anomaly.
_FINDING_COOLDOWN_SECS = 1800  # 30 minutes

# Findings whose primary button records their devices as trusted. Each
# aggregates every device it found into one finding, and one tap trusts every
# id the finding carries while the push shows 220 characters: the button is
# offered only when the finding names exactly one device (a field test
# trusted an unidentified client together with the laptop the owner meant).
# With several devices the primary slot stays empty rather than falling back
# to Ask Agent, which cannot trust anything; the summary names the service.
_TRUST_DEVICE_TYPES = frozenset(
    {
        "radio_new_device_joined",
        "network_unknown_device_joined",
        "network_guest_client_present",
    }
)


def _offers_trust(finding: AnomalyFinding) -> bool:
    """Return True when the finding's primary button is Trust device."""
    return finding.type in _TRUST_DEVICE_TYPES and len(trust_device_ids(finding)) == 1


def _trust_hint(finding: AnomalyFinding, hass: HomeAssistant | None) -> str | None:
    """
    Return the "trust them with the service" line for a multi-device finding.

    The suggested actions are never rendered into a notification (they only
    pick the button), so the pointer has to be part of the body.
    """
    if finding.type in _TRUST_DEVICE_TYPES and len(trust_device_ids(finding)) > 1:
        return notif_msg(hass, "trust_several")
    return None


_SNOOZE_VERBS = frozenset(
    {
        ACT_SNOOZE_24H,
        ACT_SNOOZE_ALWAYS,
        ACT_SNOOZE_CONFIRM,
        ACT_SNOOZE_CANCEL,
    }
)


class SentinelNotifier:
    """
    Notification orchestrator for sentinel findings.

    Notification orchestrator injected into ``SentinelEngine``.  Exposes
    ``async_notify(finding, snapshot, explanation)`` and ``start()`` /
    ``stop()`` lifecycle methods.
    """

    def __init__(
        self,
        hass: HomeAssistant,
        options: dict[str, Any],
        suppression: SuppressionManager,
        action_handler: ActionHandler,
        audit_store: AuditStore | None = None,
    ) -> None:
        """Initialise the sentinel notifier."""
        self._hass = hass
        self._options = options
        self._suppression = suppression
        self._action_handler = action_handler
        self._audit_store = audit_store
        self._unsub: Callable[[], None] | None = None
        # Pending permanent-snooze intents: anomaly_id -> finding_type.
        # Written when the user taps "Snooze Always"; cleared on confirm/cancel.
        self._pending_always_snooze: dict[str, str] = {}
        # Notification batching state.
        self._notification_times: list[datetime] = []
        self._held_batch: list[tuple[AnomalyFinding, str | None, str | None]] = []
        self._batch_cancel: Callable[[], None] | None = None
        # Per-finding cooldown: occurrence key (the anomaly id, plus any new
        # event of it) -> time of last dispatch.
        self._cooldown_times: dict[str, datetime] = {}
        # True once the last async_notify call kept the alert's full-text
        # record (#922). Read by the engine when the push itself then raised:
        # the record is the copy the user can still see (#1194).
        self.last_record_kept = False
        # Daily digest time-change unsubscribe handle.
        self._digest_unsub: Callable[[], None] | None = None
        # Set by stop(); see the batching branch of async_notify.
        self._stopped = False
        # Task spawned by the daily digest callback; kept so stop() can cancel it.
        self._digest_task: asyncio.Task[None] | None = None
        # True while Sentinel is at autonomy level 0 (set by the engine).
        self._silenced: Callable[[], bool] = lambda: False

    # ---------------------------------------------------------------------- #
    # Lifecycle
    # ---------------------------------------------------------------------- #

    def start(self) -> None:
        """Subscribe to mobile app action events and start the daily digest timer."""
        if self._unsub is not None:
            return
        self._unsub = self._hass.bus.async_listen(
            "mobile_app_notification_action",
            self._handle_action_event,
        )
        enabled = bool(
            self._options.get(
                CONF_SENTINEL_DAILY_DIGEST_ENABLED,
                RECOMMENDED_SENTINEL_DAILY_DIGEST_ENABLED,
            )
        )
        if enabled and self._audit_store is not None:
            if self._digest_unsub is not None:
                self._digest_unsub()
                self._digest_unsub = None
            time_str = str(
                self._options.get(
                    CONF_SENTINEL_DAILY_DIGEST_TIME,
                    RECOMMENDED_SENTINEL_DAILY_DIGEST_TIME,
                )
            )
            try:
                parts = time_str.split(":")
                hour, minute = int(parts[0]), int(parts[1])
            except (ValueError, TypeError, IndexError):
                LOGGER.warning(
                    "Invalid daily digest time %r; defaulting to 08:00.", time_str
                )
                hour, minute = 8, 0
            self._digest_unsub = async_track_time_change(
                self._hass,
                self._async_send_daily_digest,
                hour=hour,
                minute=minute,
                second=0,
            )

    def stop(self) -> None:
        """Unsubscribe from action events and cancel the daily digest timer."""
        self._stopped = True
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
        if self._batch_cancel is not None:
            self._batch_cancel()
            self._batch_cancel = None
        if self._held_batch:
            # Sent now, not dropped: async_notify counted these as sent, so
            # the audit and the saved cooldowns say they reached the user.
            self._async_flush_batch()
        if self._digest_unsub is not None:
            self._digest_unsub()
            self._digest_unsub = None
        if self._digest_task is not None:
            self._digest_task.cancel()
            self._digest_task = None

    # ---------------------------------------------------------------------- #
    # Notification dispatch
    # ---------------------------------------------------------------------- #

    async def async_notify(  # noqa: PLR0913
        self,
        finding: AnomalyFinding,
        snapshot: FullStateSnapshot,
        explanation: str | None,
        *,
        also_line: str | None = None,
        canary_line: str | None = None,
        action_line: str | None = None,
        acted: bool = False,
    ) -> bool:
        """
        Send a proactive notification for *finding*.

        * Adds snooze action buttons.
        * Redacts person names when ``finding.is_sensitive`` is True.
        * Routes to a per-area notify service when configured.
        * Appends *also_line* (see ``related_findings_line``) under the body
          of a grouped push; the buttons still act on *finding* alone. Such a
          push is never held for the burst batch: the batch can cut a line or
          be lost at unload, while the engine holds every finding it names.
        * Appends *canary_line* (see ``canary_line``), what auto-execution
          would have run in canary mode. Such a push is not held either: a
          dry-run review relies on seeing every line.
        * Appends *action_line* (see ``action_line``), what Sentinel did by
          itself, and is not held either. With *acted*, every action ran, so
          the push offers no Execute button to run them again (#789).

        Returns False when the push was dropped as a repeat of the same
        anomaly within the per-finding cooldown, so the audit does not count
        it as reaching the user. True when it was sent or held for the next
        batch; a batch still held when ``stop`` runs is sent then.
        """
        self.last_record_kept = False
        # Register finding with the action handler so execute/handoff work.
        self._action_handler.register_finding(finding)

        # Sensitive redaction before building the message.
        clean_explanation = _redact_if_sensitive(explanation, finding)

        severity = finding.severity
        title = _severity_title(finding, self._hass)
        interrupt_level = _SEVERITY_INTERRUPT_LEVEL.get(severity, "active")
        subtitle = _build_subtitle(finding, self._hass, snapshot)
        mobile_msg = _mobile_message(
            clean_explanation,
            finding,
            str(self._options.get(CONF_SENTINEL_RESPONSE_LANGUAGE, "") or ""),
            self._hass,
        )
        persistent_msg = _persistent_message(clean_explanation, finding, self._hass)
        for line in (also_line, canary_line, action_line):
            if line:
                mobile_msg = f"{mobile_msg}\n{line}"
                persistent_msg = f"{persistent_msg}\n\n{escape_markdown(line)}"
        actions = _build_actions(finding, acted=acted, hass=self._hass)

        # Per-area routing.
        target_service = _resolve_notify_service(finding, snapshot, self._options)

        # Shared timestamp for both cooldown and burst-batching guards.
        now_dt = datetime.now()  # noqa: DTZ005

        # Per-finding cooldown: suppress if the same anomaly fired recently.
        # High-severity always bypasses so security events are never silenced,
        # and so does a push saying what Sentinel did: an action is never
        # taken with nothing said (#789). A dry run's line too, so it is
        # shown when live execution's would be (#1194).
        if severity != "high":
            # A new event of the same anomaly (a plug switched on again) is
            # not a repeat of the push already sent (#789).
            repeat_key = occurrence_key(finding)
            last_fired = self._cooldown_times.get(repeat_key)
            if (
                not action_line
                and not canary_line
                and last_fired is not None
                and (now_dt - last_fired).total_seconds() < _FINDING_COOLDOWN_SECS
            ):
                LOGGER.debug(
                    "Sentinel suppressed duplicate finding %s (cooldown %ds).",
                    finding.anomaly_id,
                    _FINDING_COOLDOWN_SECS,
                )
                return False
            # Record cooldown before the batch check so that batched findings
            # also consume their cooldown slot (prevents re-fire after flush).
            self._cooldown_times[repeat_key] = now_dt
            # The anomaly itself was told now too: a repeat of it without a
            # new event waits from this push, not the one before (#789).
            self._cooldown_times[finding.anomaly_id] = now_dt
            # Prune entries older than 2x the cooldown window to bound memory.
            cutoff_cd = now_dt - timedelta(seconds=_FINDING_COOLDOWN_SECS * 2)
            self._cooldown_times = {
                aid: ts for aid, ts in self._cooldown_times.items() if ts >= cutoff_cd
            }

        # Batching / rate-limiting for non-high severity.
        if severity != "high":
            cutoff = now_dt - timedelta(seconds=_BATCH_RATE_WINDOW_SECS)
            self._notification_times = [
                t for t in self._notification_times if t >= cutoff
            ]
            if (
                len(self._notification_times) >= _BATCH_RATE_LIMIT
                # A stopped notifier holds nothing: a push from a run that
                # outlived Sentinel's stop goes out now, never from a timer
                # left on the old notifier (#988).
                and not self._stopped
                and not also_line
                and not canary_line
                and not action_line
                and finding.type not in CHANGE_ALERT_RULE_TYPES
                # The batch goes to one recipient: a push for another one is
                # sent now rather than to the wrong phone (per-area routing).
                and all(svc == target_service for _f, _e, svc in self._held_batch)
            ):
                # Rate limit exceeded — buffer this finding.  Hold the redacted
                # explanation, never the raw one: with the full-text record on
                # (#922) the flush renders it into each held finding's record,
                # so storing the unredacted text would bypass
                # _redact_if_sensitive.
                self._held_batch.append((finding, clean_explanation, target_service))
                if self._batch_cancel is None:
                    self._batch_cancel = async_call_later(
                        self._hass,
                        _BATCH_FLUSH_DELAY_SECS,
                        self._async_flush_batch,
                    )
                return True
            self._notification_times.append(now_dt)

        if target_service:
            domain, _, service = target_service.partition(".")
            if not service:
                service = target_service
                domain = "notify"
            tag = f"hga_sentinel_{finding.anomaly_id[:32]}"
            data: dict[str, Any] = {
                "title": title,
                "message": mobile_msg,
                "data": {
                    "actions": actions,
                    "tag": tag,
                    "subtitle": subtitle,
                    "push": {"interruption-level": interrupt_level},
                },
            }
            if self._keeps_record(f"{domain}.{service}", finding):
                # Before the push: a removed or renamed notify service raises
                # here even with blocking=False, and then the record is the
                # only copy of the alert (#922). The record is a side copy, so
                # its own failure never stops the push.
                self.last_record_kept = await self._async_keep_record(
                    finding, title, persistent_msg
                )
            LOGGER.debug("Sending sentinel notification via %s.", target_service)
            await self._hass.services.async_call(domain, service, data, blocking=False)
        else:
            LOGGER.debug("Sending sentinel notification via persistent_notification.")
            await self._async_create_record(finding, title, persistent_msg)
        return True

    def _keeps_record(self, target: str, finding: AnomalyFinding) -> bool:
        """
        Return True when *finding*, pushed to *target*, also keeps a record (#922).

        Not when the push already is a persistent notification, which would
        post the alert twice, and never for a network or HA-security finding:
        persistent notifications reach every signed-in user, and these name
        tokens, accounts and devices meant for the push's own recipient.
        """
        # Home Assistant matches services case-insensitively.
        target = target.lower()
        return (
            bool(
                self._options.get(
                    CONF_SENTINEL_PERSISTENT_RECORD,
                    RECOMMENDED_SENTINEL_PERSISTENT_RECORD,
                )
            )
            and target not in _NOT_A_PUSH
            and not target.startswith("persistent_notification.")
            and not _is_network_finding(finding)
        )

    async def _async_keep_record(
        self, finding: AnomalyFinding, title: str, message: str
    ) -> bool:
        """Create *finding*'s full-text record (#922); a failure only warns."""
        try:
            await self._async_create_record(finding, title, message)
        except HomeAssistantError as err:
            LOGGER.warning(
                "Sentinel could not keep the full-text record of %s (%s); "
                "sending the push anyway.",
                finding.anomaly_id,
                type(err).__name__,
            )
            return False
        return True

    async def _async_create_record(
        self, finding: AnomalyFinding, title: str, message: str
    ) -> None:
        """
        Create *finding*'s persistent notification.

        This is the alert itself when no notify service is configured, and the
        full-text record next to a capped mobile push otherwise. One id per
        anomaly id, so a repeat of the same anomaly replaces its record; a rule
        whose evidence changes between runs gets a new id, and a new record.
        """
        await self._hass.services.async_call(
            "persistent_notification",
            "create",
            {
                "title": title,
                "message": message,
                "notification_id": f"hga_sentinel_{finding.anomaly_id}",
            },
            blocking=False,
        )

    # ---------------------------------------------------------------------- #
    # Action event handling
    # ---------------------------------------------------------------------- #

    @callback
    def _handle_action_event(self, event: Event) -> None:
        """Dispatch incoming mobile-action events."""
        action = event.data.get("action")
        if not isinstance(action, str):
            return
        if not action.startswith(ACTION_PREFIX):
            return

        stripped = action.removeprefix(ACTION_PREFIX)

        # Try to match a snooze verb prefix.
        for verb in _SNOOZE_VERBS:
            prefix = f"{verb}_"
            if stripped.startswith(prefix):
                anomaly_id = stripped[len(prefix) :]
                self._hass.async_create_task(self._handle_snooze(verb, anomaly_id))
                return

        # Non-snooze action — delegate to ActionHandler.
        self._hass.async_create_task(
            self._action_handler.handle_action(
                action, dict(event.data), user_id=event.context.user_id
            )
        )

    async def _handle_snooze(self, verb: str, anomaly_id: str) -> None:
        """Process a snooze action for *anomaly_id*."""
        now = dt_util.utcnow()
        finding = self._action_handler._pending_findings.get(  # noqa: SLF001
            anomaly_id
        )

        if verb == ACT_SNOOZE_24H:
            if finding:
                register_snooze(self._suppression.state, finding.type, SNOOZE_24H, now)
                for _entity_id in finding.triggering_entities:
                    record_cooldown_feedback(
                        self._suppression.state, _entity_id, finding.type
                    )
                await self._suppression.async_save()
                LOGGER.debug(
                    "Snooze 24 h registered for finding type %s.", finding.type
                )

        elif verb == ACT_SNOOZE_ALWAYS:
            # Guard: send confirmation notification; do NOT write snooze yet.
            if finding:
                self._pending_always_snooze[anomaly_id] = finding.type
                await self._send_always_confirmation(finding)

        elif verb == ACT_SNOOZE_CONFIRM:
            # User confirmed — write permanent snooze now.
            finding_type = self._pending_always_snooze.pop(anomaly_id, None)
            if finding_type:
                register_snooze(
                    self._suppression.state, finding_type, SNOOZE_PERMANENT, now
                )
                await self._suppression.async_save()
                LOGGER.debug(
                    "Permanent snooze confirmed for finding type %s.", finding_type
                )
            else:
                LOGGER.debug(
                    "Snooze confirm for %s but no pending intent; ignoring.",
                    anomaly_id,
                )

        elif verb == ACT_SNOOZE_CANCEL:
            self._pending_always_snooze.pop(anomaly_id, None)
            LOGGER.debug("Permanent snooze cancelled for %s.", anomaly_id)

    def set_silence_check(self, check: Callable[[], bool]) -> None:
        """
        Set what says Sentinel is at autonomy level 0 (#783).

        The engine stops new alerts at level 0 itself; this covers what the
        notifier sends on its own clock: a batch held before level 0 was set,
        and the daily digest of alerts sent earlier that day.
        """
        self._silenced = check

    @callback
    def _async_flush_batch(self, _now: Any = None) -> None:
        """Flush held batch of non-high-severity notifications as a single summary."""
        self._batch_cancel = None
        held = self._held_batch[:]
        self._held_batch.clear()
        if not held:
            return
        if self._silenced():
            # Counted as sent when they were held, so say what was dropped,
            # and clear their prompts: nothing was pushed to answer (#783).
            LOGGER.warning(
                "Sentinel autonomy level 0: dropped %d held alerts (%s).",
                len(held),
                ", ".join(sorted({finding.type for finding, _msg, _svc in held})),
            )
            for finding, _msg, _svc in held:
                resolve_prompt(self._suppression.state, finding.anomaly_id)
            self._hass.async_create_task(self._suppression.async_save())
            return

        count = len(held)
        types = list({_display_type(f, self._hass) for f, _, _svc in held})
        type_summary = ", ".join(types)
        header = notif_msg(
            self._hass,
            "batch_message",
            count=count,
            plural="s" if count > 1 else "",
            type_summary=type_summary,
        )
        message = _batch_body(header, held, self._options, self._hass)
        batch_title = notif_msg(self._hass, "batch_title")

        # Use the first non-None resolved service from the held batch (which
        # already incorporated the area map), then fall back to the global service.
        target_service = next(
            (svc for _f, _e, svc in held if svc is not None), None
        ) or self._options.get(CONF_NOTIFY_SERVICE)
        if target_service and isinstance(target_service, str):
            domain, _, service = target_service.partition(".")
            if not service:
                service = target_service
                domain = "notify"
            data: dict[str, Any] = {
                "title": batch_title,
                "message": message,
                "data": {
                    "tag": "hga_sentinel_batch_summary",
                    "push": {"interruption-level": "passive"},
                },
            }
            self._hass.async_create_task(
                self._hass.services.async_call(domain, service, data, blocking=False)
            )
            # The summary names each alert in a line; keep each one's full
            # text too, as an alert pushed on its own would (#922). Each one
            # is judged by its own target: the area map can send held alerts
            # to different services.
            for finding, explanation, svc in held:
                if self._keeps_record(_service_key(svc or target_service), finding):
                    self._hass.async_create_task(
                        self._async_keep_record(
                            finding,
                            _severity_title(finding, self._hass),
                            _persistent_message(explanation, finding, self._hass),
                        )
                    )
        else:
            self._hass.async_create_task(
                self._hass.services.async_call(
                    "persistent_notification",
                    "create",
                    {
                        "title": batch_title,
                        # The bodies carry device names and model text; the
                        # panel renders Markdown, so it is escaped here.
                        "message": escape_markdown(message),
                        "notification_id": "hga_sentinel_batch_summary",
                    },
                    blocking=False,
                )
            )

    @callback
    def _async_send_daily_digest(self, _now: Any = None) -> None:
        """Schedule the async daily digest coroutine from the time-change callback."""
        if self._digest_task is not None and not self._digest_task.done():
            LOGGER.debug(
                "Daily digest already in progress; skipping duplicate trigger."
            )
            return
        self._digest_task = self._hass.async_create_task(self._async_run_daily_digest())

    async def _async_run_daily_digest(self) -> None:
        """Fetch the last 24 hours of notified findings and push a summary."""
        if self._audit_store is None:
            return
        if self._silenced():
            LOGGER.debug("Sentinel is at autonomy level 0; no daily digest.")
            return

        cutoff = dt_util.utcnow() - timedelta(hours=24)
        try:
            records = await self._audit_store.async_get_latest(_AUDIT_FETCH_LIMIT)
        except Exception:
            LOGGER.warning(
                "Daily digest: failed to fetch audit records.", exc_info=True
            )
            return

        notified = [
            r
            for r in records
            if r.get("suppression_reason_code") == SUPPRESSION_REASON_NOT_SUPPRESSED
            and _record_notified_after(r, cutoff)
        ]
        count = len(notified)
        if count == 0:
            LOGGER.debug("Daily digest: no notified findings in the last 24 h.")
            return

        severity_counts: dict[str, int] = {}
        for r in notified:
            # Stored records are untrusted shapes: "finding" may be null or
            # a non-dict, and severity may be None/non-string. None of that
            # may break sorted() below or kill the digest task.
            finding_rec = r.get("finding")
            sev_raw = (
                finding_rec.get("severity") if isinstance(finding_rec, dict) else None
            )
            sev = str(sev_raw or "unknown")
            severity_counts[sev] = severity_counts.get(sev, 0) + 1
        sev_summary = ", ".join(
            f"{v} {notif_msg(self._hass, _SEVERITY_WORD_KEYS[k]) if k in _SEVERITY_WORD_KEYS else k}"  # noqa: E501
            for k, v in sorted(severity_counts.items())
        )
        digest_title = notif_msg(self._hass, "digest_title")
        message = notif_msg(
            self._hass,
            "digest_message",
            count=count,
            plural="s" if count > 1 else "",
            sev_summary=sev_summary,
        )

        notify_service = self._options.get(CONF_NOTIFY_SERVICE)
        if notify_service and isinstance(notify_service, str):
            domain, _, service = notify_service.partition(".")
            if not service:
                service = notify_service
                domain = "notify"
            data: dict[str, Any] = {
                "title": digest_title,
                "message": message,
                "data": {
                    "tag": "hga_sentinel_daily_digest",
                    "push": {"interruption-level": "passive"},
                },
            }
            await self._hass.services.async_call(domain, service, data, blocking=False)
        else:
            await self._hass.services.async_call(
                "persistent_notification",
                "create",
                {
                    "title": digest_title,
                    "message": message,
                    "notification_id": "hga_sentinel_daily_digest",
                },
                blocking=False,
            )
        LOGGER.debug("Daily digest sent: %s.", message)

    async def _send_always_confirmation(self, finding: AnomalyFinding) -> None:
        """
        Send a mobile confirmation notification for permanent snooze.

        No HA action is taken until the user taps Confirm.
        """
        notify_service = self._options.get(CONF_NOTIFY_SERVICE)
        if not notify_service or not isinstance(notify_service, str):
            LOGGER.debug(
                "No notify_service configured; cannot send snooze confirmation."
            )
            return

        friendly = _display_type(finding, self._hass)
        confirm_action = f"{ACTION_PREFIX}{ACT_SNOOZE_CONFIRM}_{finding.anomaly_id}"
        cancel_action = f"{ACTION_PREFIX}{ACT_SNOOZE_CANCEL}_{finding.anomaly_id}"
        domain, _, service = notify_service.partition(".")
        if not service:
            service = notify_service
            domain = "notify"

        data: dict[str, Any] = {
            "title": notif_msg(self._hass, "snooze_confirm_title"),
            "message": notif_msg(
                self._hass, "snooze_confirm_message", friendly=friendly
            ),
            "data": {
                "actions": [
                    {
                        "action": confirm_action,
                        "title": notif_msg(self._hass, "action_confirm"),
                        # It mutes the alert for good: as Execute.
                        "authenticationRequired": True,
                    },
                    {
                        "action": cancel_action,
                        "title": notif_msg(self._hass, "action_cancel"),
                    },
                ],
                "tag": f"hga_sentinel_snooze_{finding.anomaly_id[:32]}",
            },
        }
        await self._hass.services.async_call(domain, service, data, blocking=False)
        LOGGER.debug(
            "Permanent snooze confirmation sent for finding %s.", finding.anomaly_id
        )


# ---------------------------------------------------------------------------
# Action list builder
# ---------------------------------------------------------------------------


def _build_actions(
    finding: AnomalyFinding,
    *,
    acted: bool = False,
    hass: HomeAssistant | None = None,
) -> list[dict[str, Any]]:
    """
    Build mobile action buttons for *finding*.

    Primary action (execute or ask) is first, then False Alarm, then snooze.
    With *acted*, Sentinel already ran the finding's actions, so Execute is
    not offered: a tap would run them again, outside the hourly limit (#789).
    """
    actions: list[dict[str, Any]] = []

    if _offers_trust(finding):
        # Android shows three buttons; for a newly paired device the useful
        # primary action is recording it as recognized, not asking the agent.
        actions.append(
            {
                "action": f"{ACTION_PREFIX}{ACT_TRUST}_{finding.anomaly_id}",
                "title": notif_msg(hass, "action_trust_device"),
                # It mutes alerts about the device for good: as Execute.
                "authenticationRequired": True,
            }
        )
    elif finding.suggested_actions and finding.type not in _TRUST_DEVICE_TYPES:
        # A trust finding naming several devices gets no primary button at
        # all (see _TRUST_DEVICE_TYPES); every other sensitive finding may
        # be handed to the agent.
        if finding.is_sensitive:
            actions.append(
                {
                    "action": f"{ACTION_PREFIX}handoff_{finding.anomaly_id}",
                    "title": notif_msg(hass, "action_ask_agent"),
                }
            )
        elif "arm_alarm" in finding.suggested_actions:
            actions.append(
                {
                    "action": f"{ACTION_PREFIX}execute_{finding.anomaly_id}",
                    "title": notif_msg(hass, "action_arm_alarm"),
                    # iOS asks for Face ID or the passcode first: the tap
                    # acts, so a locked phone must not do it (#831 review).
                    "authenticationRequired": True,
                }
            )
        elif not acted:
            actions.append(
                {
                    "action": f"{ACTION_PREFIX}execute_{finding.anomaly_id}",
                    "title": notif_msg(hass, "action_execute"),
                    # iOS asks for Face ID or the passcode first: the tap
                    # acts, so a locked phone must not do it (#831 review).
                    "authenticationRequired": True,
                }
            )
        elif finding.actions and all(
            action.service in REVERSE_SERVICE for action in finding.actions
        ):
            # Everything Sentinel did can be put back by one tap.
            actions.append(
                {
                    "action": f"{ACTION_PREFIX}{ACT_UNDO}_{finding.anomaly_id}",
                    "title": notif_msg(hass, "action_undo"),
                    # iOS asks for Face ID or the passcode first: the tap
                    # acts, so a locked phone must not do it (#831 review).
                    "authenticationRequired": True,
                }
            )

    actions.append(
        {
            "action": f"{ACTION_PREFIX}dismiss_{finding.anomaly_id}",
            "title": notif_msg(hass, "action_false_alarm"),
        }
    )
    if finding.evidence.get(SEEN_WHILE_SILENCED):
        # A replay of a held-back change (#799, #801): a snooze mutes its
        # whole kind, every new admin or device to come included, which is
        # not what clearing a "may have been undone" notice should do.
        return actions
    actions.extend(
        [
            {
                "action": f"{ACTION_PREFIX}{ACT_SNOOZE_24H}_{finding.anomaly_id}",
                "title": notif_msg(hass, "action_snooze_24h"),
            },
            {
                "action": f"{ACTION_PREFIX}{ACT_SNOOZE_ALWAYS}_{finding.anomaly_id}",
                "title": notif_msg(hass, "action_snooze_always"),
            },
        ]
    )
    return actions


# ---------------------------------------------------------------------------
# Message helpers
# ---------------------------------------------------------------------------


def _redact_if_sensitive(
    explanation: str | None, finding: AnomalyFinding
) -> str | None:
    """
    Return *explanation* with recognised person names replaced.

    When ``finding.is_sensitive`` is True, enrolled names in
    ``finding.evidence["recognized_people"]`` are replaced with the generic
    phrase ``"a recognised person"``.  Reserved pipeline labels ("Unknown
    Person", "Indeterminate") are never redacted — they are not private
    identities, and substituting "Unknown Person" would rewrite "an unknown
    person was seen" into "a recognised person was seen", inverting the
    security meaning of the very findings that carry the label.  Returns the
    original string unchanged when the finding is not sensitive or there are
    no names to redact.
    """
    if not explanation or not finding.is_sensitive:
        return explanation

    recognized: list[Any] = finding.evidence.get("recognized_people", []) or []
    names = enrolled_people(
        person for person in recognized if isinstance(person, str) and person
    )
    if not names:
        return explanation

    redacted = explanation
    for person in names:
        redacted = re.sub(
            re.escape(person), "a recognised person", redacted, flags=re.IGNORECASE
        )
    return redacted


def _resolve_notify_service(
    finding: AnomalyFinding,
    snapshot: FullStateSnapshot,
    options: Mapping[str, Any],
) -> str | None:
    """
    Return the notify service to use for *finding*.

    Checks the per-area map first; falls back to the global notify service.
    Returns ``None`` when neither is configured (→ persistent notification).
    """
    area_map: dict[str, str] = options.get(CONF_SENTINEL_AREA_NOTIFY_MAP) or {}
    if area_map:
        area = _get_finding_area(finding, snapshot)
        if area and area in area_map:
            return area_map[area]

    global_service = options.get(CONF_NOTIFY_SERVICE)
    return global_service if isinstance(global_service, str) else None


def _get_finding_area(
    finding: AnomalyFinding, snapshot: FullStateSnapshot
) -> str | None:
    """Return the area of the first triggering entity found in the snapshot."""
    entity_map = {e["entity_id"]: e for e in snapshot.get("entities", [])}
    for entity_id in finding.triggering_entities:
        entity = entity_map.get(entity_id)
        if entity:
            area = entity.get("area")
            if area:
                return str(area)
    return None


def _normalize_text(text: str) -> str:
    text = extract_final(text)  # strips <think> blocks and collapses whitespace
    return text.replace("**", "").replace("`", "")


# Anomaly-type / template-id keys mapped to notif_msg() message ids. Values
# are message keys in notifier_messages.py, not display text -- the actual
# strings are localized there.
_KNOWN_TYPE_LABEL_KEYS = {
    "open_entry_while_away": "type_open_entry_while_away",
    "open_entry_at_night_when_home": "type_open_entry_at_night",
    "open_entry_at_night_when_home_window": "type_open_entry_at_night",
    "open_entry_at_night_while_away": "type_open_entry_at_night",
    "open_entry_at_night": "type_open_entry_at_night",
    "open_entry_at_night_window": "type_open_entry_at_night",
    "open_entry_at_night_door": "type_open_entry_at_night",
    "open_entry_at_night_entry": "type_open_entry_at_night",
    "open_any_window_at_night_while_away": "type_open_any_window_at_night_while_away",
    "motion_detected_at_night_while_away": "type_motion_detected_at_night_while_away",
    "motion_detected_while_away": "type_motion_detected_while_away",
    "unlocked_lock_at_night": "type_unlocked_lock_at_night",
    "camera_entry_unsecured": "type_camera_entry_unsecured",
    "pet_detected_at_night_no_occupancy": "type_pet_detected_at_night_no_occupancy",
    "alarm_disarmed_during_external_threat": (
        "type_alarm_disarmed_during_external_threat"
    ),
    "ha_sensitive_entity_exposed_without_pin": (
        "type_ha_sensitive_entity_exposed_without_pin"
    ),
    "ha_new_admin_or_token": "type_ha_new_admin_or_token",
    "ha_long_lived_token_stale": "type_ha_long_lived_token_stale",
    "ha_failed_logins": "type_ha_failed_logins",
    "ha_cloud_remote_ui_enabled": "type_ha_cloud_remote_ui_enabled",
    "ha_addon_exposed_port": "type_ha_addon_exposed_port",
    "ha_addon_unprotected": "type_ha_addon_unprotected",
    "ha_webhook_automation_public": "type_ha_webhook_automation_public",
    "ha_trusted_networks_bypass_login": "type_ha_trusted_networks_bypass_login",
    "ha_http_proxy_misconfigured": "type_ha_http_proxy_misconfigured",
    "security_device_unavailable": "type_security_device_unavailable",
    "network_unconfigured_discovered_device": (
        "type_network_unconfigured_discovered_device"
    ),
    "network_router_update_pending": "type_network_router_update_pending",
    "network_upnp_enabled": "type_network_upnp_enabled",
    "network_public_ip_changed": "type_network_public_ip_changed",
    "network_upnp_port_mapping_added": "type_network_upnp_port_mapping_added",
    "radio_new_device_joined": "type_radio_new_device_joined",
    "network_unknown_device_joined": "type_network_unknown_device_joined",
    "network_guest_client_present": "type_network_guest_client_present",
    "network_client_usage_anomaly": "type_network_client_usage_anomaly",
    # Discovery templates over the network section (keyed by template_id).
    "network_client_present_when": "type_network_client_present_when",
    "network_client_absent_when": "type_network_client_absent_when",
    "network_posture_equals": "type_network_posture_equals",
    "network_guest_network_idle": "type_network_guest_network_idle",
    "network_wpa3_disabled": "type_network_wpa3_disabled",
    "network_protection_disabled": "type_network_protection_disabled",
    "network_ddns_enabled": "type_network_ddns_enabled",
    "zwave_insecure_security_class": "type_zwave_insecure_security_class",
    "zigbee_permit_join_open": "type_zigbee_permit_join_open",
    "zwave_inclusion_active": "type_zwave_inclusion_active",
    "radio_coordinator_update_pending": "type_radio_coordinator_update_pending",
    "appliance_power_duration": "type_appliance_power_duration",
    "plug_on_while_away": "type_plug_on_while_away",
    LOW_BATTERY_SENSORS_TEMPLATE: "type_low_battery_sensors",
    "entity_state_duration": "type_entity_state_duration",
    "motion_detected_at_night_while_alarm_disarmed": (
        "type_motion_detected_at_night_while_alarm_disarmed"
    ),
    "alarm_state_mismatch": "type_alarm_state_mismatch",
    "alarm_disarmed_open_entry": "type_alarm_disarmed_open_entry",
    "baseline_deviation": "type_baseline_deviation",
    "time_of_day_anomaly": "type_time_of_day_anomaly",
    "entity_staleness": "type_entity_staleness",
    "lambda": "type_lambda",
    "motion_while_alarm_disarmed_and_home_present": (
        "type_motion_while_alarm_disarmed_and_home_present"
    ),
    "motion_without_camera_activity": "type_motion_without_camera_activity",
    "multiple_entries_open_count": "type_multiple_entries_open_count",
    "open_entry_when_home": "type_open_entry_when_home",
    "sensor_threshold_condition": "type_sensor_threshold_condition",
    "unavailable_sensors": "type_unavailable_sensors",
    "unavailable_sensors_while_home": "type_unavailable_sensors_while_home",
    "unknown_person_camera_no_home": "type_unknown_person_camera_no_home",
    "unknown_person_camera_when_home": "type_unknown_person_camera_when_home",
    "unknown_person_camera_night_home": "type_unknown_person_camera_night_home",
    "camera_missing_snapshot_night_home": "type_camera_missing_snapshot_night_home",
    "phone_battery_low_at_night_home": "type_phone_battery_low_at_night_home",
    "vehicle_detected_near_camera_home": "type_vehicle_detected_near_camera_home",
    "unlocked_lock_when_home": "type_unlocked_lock_when_home",
    "unlocked_lock_while_away": "type_unlocked_lock_while_away",
}


def _display_type(finding: AnomalyFinding, hass: HomeAssistant | None = None) -> str:
    """
    Friendly label for a finding.

    Dynamic rules carry slugified candidate IDs as ``finding.type``; when the
    type has no curated label but the rule's template does, prefer the
    template label so notifications never show raw candidate slugs
    (issue #516 review).
    """
    template_id = str(finding.evidence.get("template_id") or "")
    if (
        template_id == "sensor_threshold_condition"
        and finding.evidence.get("below") is True
    ):
        # A low-side rule (#958): "above threshold" would say the opposite.
        # Before the type lookup, which a rule named after the template hits.
        return notif_msg(hass, "type_sensor_threshold_condition_below")
    if is_appliance_away(finding):
        return notif_msg(
            hass, "type_appliance_away", appliance=_appliance_away_name(finding)
        )
    if finding.type in _KNOWN_TYPE_LABEL_KEYS:
        return notif_msg(hass, _KNOWN_TYPE_LABEL_KEYS[finding.type])
    if template_id in _KNOWN_TYPE_LABEL_KEYS:
        if template_id in RULE_NAMED_TEMPLATES and not finding.type.startswith(
            SEMANTIC_KEY_SLUG_PREFIX
        ):
            name = _friendly_type(finding.type, hass)
            if name != notif_msg(hass, "type_unlabeled_rule"):
                return name
        return notif_msg(hass, _KNOWN_TYPE_LABEL_KEYS[template_id])
    return _friendly_type(finding.type, hass)


def _friendly_type(anomaly_type: str, hass: HomeAssistant | None = None) -> str:
    if anomaly_type in _KNOWN_TYPE_LABEL_KEYS:
        return notif_msg(hass, _KNOWN_TYPE_LABEL_KEYS[anomaly_type])
    # Strip internal prefixes so they never appear in user-visible text:
    # • "candidate_"          — LLM-proposed dynamic rules awaiting approval
    # • "rule_NN_"            — LLM-generated rules with sequential numbering
    #                           e.g. "rule_02_high_energy_consumption_away"
    display = anomaly_type.removeprefix("candidate_")
    # Strip "rule_<digits>_" prefix (e.g. "rule_02_")
    parts = display.split("_")
    if len(parts) >= 3 and parts[0] == "rule" and parts[1].isdigit():  # noqa: PLR2004
        display = "_".join(parts[2:])
    display = display.replace("_", " ").strip().capitalize()
    # An approved rule id like "candidate_1" leaves no words at all.
    if not any(char.isalpha() for char in display):
        return notif_msg(hass, "type_unlabeled_rule")
    return display


def _record_notified_after(record: dict[str, Any], cutoff: datetime) -> bool:
    """Return True if *record* has a notification timestamp on or after *cutoff*."""
    notified_at_str = record.get("notification", {}).get("notified_at")
    if not notified_at_str:
        return False
    notified_dt = dt_util.parse_datetime(str(notified_at_str))
    if notified_dt is None:
        return False
    return notified_dt >= cutoff


# Longest device name the canary line repeats.
_CANARY_NAME_MAX_LEN = 64


def _friendly_entity(entity_id: str) -> str:
    if "." in entity_id:
        _, _, name = entity_id.partition(".")
    else:
        name = entity_id
    return name.replace("_", " ").strip().title()


# Suffixes appended to HA power-sensor entity names that don't describe the
# appliance itself (e.g. "Dishwasher Power" → strip " Power" → "Dishwasher").
_POWER_SUFFIXES: tuple[str, ...] = (
    " Power",
    " Wattage",
    " Energy",
    " Consumption",
    " Usage",
    " Draw",
    " Load",
)


def _strip_power_suffix(name: str) -> str:
    """Remove trailing power-sensor label words from an appliance display name."""
    name_lower = name.lower()
    for suffix in _POWER_SUFFIXES:
        if name_lower.endswith(suffix.lower()):
            return name[: -len(suffix)].strip()
    return name


def _is_power_class_evidence(ev: dict[str, Any]) -> bool:
    """
    Return True when a baseline finding's entity is a power/energy sensor.

    Baseline rules can target any numeric sensor (humidity, temperature, …),
    but the power/appliance copy only fits power-class entities.  Findings
    persisted before unit/device_class were captured in evidence fall back to
    the entity_id substring heuristic the copy previously relied on.
    """
    device_class = str(ev.get("device_class") or "")
    if device_class in {"power", "energy"}:
        return True
    unit = str(ev.get("unit_of_measurement") or "")
    if unit and (is_power_unit(unit) or is_energy_unit(unit)):
        # A power-dimension unit wins even under an exotic device_class
        # (e.g. energy_storage sensors reporting kWh).
        return True
    if "device_class" in ev or "unit_of_measurement" in ev:
        # New finding whose captured metadata says non-power; never fall back
        # to the entity_id heuristic here or unitless sensors named like
        # sensor.energy_score would get appliance copy.
        return False
    # Legacy findings persisted before the metadata was captured.
    entity_id = str(ev.get("entity_id") or "")
    return "power" in entity_id or "energy" in entity_id


def _appliance_power_duration_mobile_message(
    finding: AnomalyFinding,
    hass: HomeAssistant | None = None,
    cap: int | None = MAX_MOBILE_MESSAGE_CHARS,
) -> str:
    """Deterministic mobile copy for appliance_power_duration."""
    ev = finding.evidence
    raw_name = (ev.get("friendly_name") or "").strip()
    if raw_name:
        appliance = _strip_power_suffix(raw_name)
    else:
        entity_id = str(
            ev.get("entity_id")
            or (finding.triggering_entities[0] if finding.triggering_entities else "")
        )
        appliance = _strip_power_suffix(_friendly_entity(entity_id))

    power_w = ev.get("power_w")
    duration_min = ev.get("duration_min")
    threshold_min = ev.get("threshold_min")

    power_str = (
        notif_msg(hass, "body_power_watts", watts=round(float(power_w)))
        if power_w is not None
        else notif_msg(hass, "body_power_unknown")
    )
    dur_str = (
        notif_msg(hass, "body_duration_min", minutes=int(duration_min))
        if duration_min is not None
        else notif_msg(hass, "body_duration_unknown")
    )
    thr_str = (
        notif_msg(hass, "body_threshold_min", minutes=int(threshold_min))
        if threshold_min is not None
        else notif_msg(hass, "body_threshold_unknown")
    )

    note = _hvac_note(ev, hass)
    msg = notif_msg(
        hass,
        "body_appliance_power_explained" if note else "body_appliance_power",
        appliance=appliance,
        power=power_str,
        duration=dur_str,
        threshold=thr_str,
        note=note or "",
    )
    return _cap_keeping_note(msg, note, cap)


# Longest appliance name the away alert repeats: the title is one line.
_APPLIANCE_NAME_MAX_LEN = 40


def _appliance_away_name(finding: AnomalyFinding) -> str:
    """Return the appliance an away finding is about: "Washing machine"."""
    name = printable(str(finding.evidence.get("friendly_name") or "")).strip()
    name = _strip_power_suffix(name or _friendly_entity(finding.triggering_entities[0]))
    if len(name) > _APPLIANCE_NAME_MAX_LEN:
        name = name[: _APPLIANCE_NAME_MAX_LEN - 1].rstrip() + "…"
    return name[:1].upper() + name[1:]


def _appliance_away_message(
    finding: AnomalyFinding, hass: HomeAssistant | None = None
) -> str:
    """Return fixed copy for an appliance running in an empty home (#1270)."""
    power_w = finding.evidence.get("power_w")
    return notif_msg(
        hass,
        "body_appliance_away",
        appliance=_appliance_away_name(finding),
        power=(
            notif_msg(hass, "body_power_watts", watts=round(power_w))
            if isinstance(power_w, (int, float))
            else notif_msg(hass, "body_power_unknown")
        ),
    )


def _plug_on_while_away_mobile_message(
    finding: AnomalyFinding,
    hass: HomeAssistant | None = None,
    cap: int | None = MAX_MOBILE_MESSAGE_CHARS,
) -> str:
    """Return fixed copy for plug_on_while_away: which plugs, how long away."""
    ev = finding.evidence
    names = [
        str(name).strip()
        for name in ev.get("friendly_names") or []
        if isinstance(name, str) and name.strip()
    ] or [_friendly_entity(entity_id) for entity_id in finding.triggering_entities]
    away_min = ev.get("away_min")
    minutes = int(away_min) if isinstance(away_min, (int, float)) else 0

    def _message(shown: list[str]) -> str:
        listed = ", ".join(shown)
        if len(shown) < len(names):
            listed += f" +{len(names) - len(shown)}"
        return notif_msg(
            hass,
            "body_plugs_on_while_away" if len(names) > 1 else "body_plug_on_while_away",
            plugs=listed,
            minutes=minutes,
        )

    # Fewer names rather than the end cut off: the time away must survive.
    msg = _message(names)
    for count in range(len(names) - 1, 0, -1):
        if cap is None or len(msg) <= cap:
            break
        msg = _message(names[:count])
    if cap is not None and len(msg) > cap:
        # One name too long by itself: shorten the name, keep the sentence.
        over = len(msg) - cap + 1
        names = [names[0][: max(1, len(names[0]) - over)] + "…", *names[1:]]
        msg = _message(names[:1])
    return msg if cap is None else msg[:cap].rstrip()


def _cap_keeping_note(msg: str, note: str | None, cap: int | None) -> str:
    """
    Cut *msg* to *cap* characters, keeping the heating note it ends with (#922).

    The note is why the alert is likely expected; a long device name must not
    cut it off mid-sentence. No cap (the full-text record) keeps everything.
    """
    if cap is None or len(msg) <= cap:
        return msg.rstrip()
    if note and msg.endswith(note) and len(note) < cap - 1:
        head = msg[: len(msg) - len(note)].rstrip()
        return f"{head[: cap - len(note) - 1].rstrip()} {note}"
    return msg[:cap].rstrip()


def _hvac_note(ev: dict[str, Any], hass: HomeAssistant | None = None) -> str | None:
    """
    Return "Likely from heating, 2 °C outside." for an explained finding (#922).

    None when heating or cooling does not explain the finding. The unit is
    one of two fixed strings (see hvac_context.outdoor_reading), never text
    taken from an entity.
    """
    explained = hvac_explained_by(ev)
    if explained is None:
        return None
    reading = outdoor_reading(ev)
    outdoor = (
        notif_msg(hass, "hvac_outdoor", temp=f"{reading[0]} {reading[1]}")
        if reading is not None
        else ""
    )
    return notif_msg(
        hass,
        "body_hvac_expected",
        demand=notif_msg(hass, f"hvac_demand_{explained}"),
        outdoor=outdoor,
    )


def _build_subtitle(
    finding: AnomalyFinding,
    hass: HomeAssistant | None = None,
    snapshot: FullStateSnapshot | None = None,
) -> str:
    """Return the notification subtitle line for *finding*."""
    if finding.evidence.get("is_completion"):
        raw_name = str(finding.evidence.get("friendly_name") or "").strip()
        if not raw_name and finding.triggering_entities:
            raw_name = _friendly_entity(finding.triggering_entities[0])
        appliance = _strip_power_suffix(raw_name).title()
        if appliance:
            return notif_msg(hass, "subtitle_appliance_finished", appliance=appliance)
        return notif_msg(hass, "subtitle_appliance_cycle_complete")
    if finding.evidence.get("template_id") == "alarm_disarmed_open_entry":
        entry_id = str(finding.evidence.get("entry_entity_id") or "")
        entry_name = (
            _snapshot_name(entry_id, snapshot)
            if entry_id
            else notif_msg(hass, "fallback_entry")
        )
        return notif_msg(
            hass, "subtitle_entry_open_alarm_disarmed", entry_name=entry_name
        )
    if finding.evidence.get("template_id") in {
        "baseline_deviation",
        "time_of_day_anomaly",
    }:
        raw_name = str(finding.evidence.get("friendly_name") or "").strip()
        if not raw_name and finding.triggering_entities:
            raw_name = _friendly_entity(finding.triggering_entities[0])
        appliance = _strip_power_suffix(raw_name).title() or notif_msg(
            hass, "fallback_sensor"
        )
        deviation = str(finding.evidence.get("deviation_direction") or "")
        direction_key = (
            "direction_lower" if deviation == "below" else "direction_higher"
        )
        direction = notif_msg(hass, direction_key)
        subtitle_key = (
            "subtitle_power_deviation"
            if _is_power_class_evidence(finding.evidence)
            else "subtitle_reading_deviation"
        )
        return notif_msg(hass, subtitle_key, appliance=appliance, direction=direction)
    template_id = finding.evidence.get("template_id")
    if template_id == "entity_state_duration":
        device_subtitle = _state_duration_subtitle(finding, hass, snapshot)
    elif isinstance(template_id, str) and template_id in _MOTION_SUBTITLE_KEYS:
        device_subtitle = _motion_subtitle(
            finding, _MOTION_SUBTITLE_KEYS[template_id], hass, snapshot
        )
    else:
        device_subtitle = _open_entry_subtitle(finding, hass, snapshot)
    return device_subtitle or _display_type(finding, hass)


# Motion findings whose subtitle names the sensor (#897): a collapsed push
# shows title and subtitle only, so two pushes about two sensors looked the
# same until expanded.
_MOTION_SUBTITLE_KEYS = {
    "motion_detected_at_night_while_alarm_disarmed": (
        "subtitle_motion_night_alarm_disarmed"
    ),
    "motion_while_alarm_disarmed_and_home_present": (
        "subtitle_motion_alarm_disarmed_home"
    ),
    "motion_detected_at_night_while_away": "subtitle_motion_night_away",
    "motion_detected_while_away": "subtitle_motion_away",
    "motion_without_camera_activity": "subtitle_motion_no_camera",
}
# Sensors named in one subtitle before "+N" (the push cuts long subtitles).
_MOTION_SENSORS_SHOWN = 2


def _motion_subtitle(
    finding: AnomalyFinding,
    key: str,
    hass: HomeAssistant | None = None,
    snapshot: FullStateSnapshot | None = None,
) -> str | None:
    """
    Return "<sensors>: motion ..." for a motion template finding, else None.

    Every sensor that is on, in the rule's order, by its snapshot friendly
    name: naming only the first left a second push, for another sensor that
    turned on meanwhile, reading the same. With none on, the one
    ``motion_subject`` names (as the body does, #731);
    ``motion_without_camera_activity`` carries its one sensor as
    ``motion_entity_id``. None when no sensor can be named, so the caller
    falls back to the template label.
    """
    evidence = finding.evidence
    raw = evidence.get("motion_entity_ids")
    ids = [i for i in raw if isinstance(i, str) and i] if isinstance(raw, list) else []
    states = evidence.get("motion_states")
    sensors = (
        [i for i in ids if states.get(i) == "on"] if isinstance(states, dict) else []
    )
    if not sensors:
        single = evidence.get("motion_entity_id")
        subject = (
            single if isinstance(single, str) and single else motion_subject(finding)
        )
        sensors = [subject] if subject else []
    if not sensors:
        return None
    names = [_snapshot_name(i, snapshot) for i in sensors[:_MOTION_SENSORS_SHOWN]]
    extra = len(sensors) - len(names)
    sensor = ", ".join(names) + (f" +{extra}" if extra else "")
    return notif_msg(hass, key, sensor=sensor)


# Open-entry findings whose subtitle names the door or window (issue #729):
# the built-in rule by type, approved rules by template. The body is often
# model prose, which can leave the device out, so two pushes about two
# windows in one room read as duplicates.
_OPEN_ENTRY_TYPES = frozenset({"open_entry_while_away"})
_OPEN_ENTRY_TEMPLATES = frozenset(
    {
        "open_entry_while_away",
        "open_entry_when_home",
        "open_entry_at_night",
        "open_entry_at_night_when_home",
        "open_entry_at_night_while_away",
        "open_any_window_at_night_while_away",
    }
)


def _open_entry_subtitle(
    finding: AnomalyFinding,
    hass: HomeAssistant | None = None,
    snapshot: FullStateSnapshot | None = None,
) -> str | None:
    """
    Return "<door or window> open" for an open-entry finding, else None.

    An approved rule is matched by its template, which also says where the
    device is; only a finding with no template is matched by type, since an
    approved rule's type is its rule id and can be any slug. The device must
    be a door, window or cover in *snapshot*: approved entry rules pick their
    entities by name ("window" in the id), so the subtitle never calls a
    lock or a window heater "open". The name is the snapshot's friendly name,
    not read from the evidence, which is hashed into the anomaly id.
    """
    evidence = finding.evidence
    template_id = str(evidence.get("template_id") or "")
    if template_id:
        if template_id not in _OPEN_ENTRY_TEMPLATES:
            return None
        entity_id = str(evidence.get("entry_entity_id") or "")
    elif finding.type in _OPEN_ENTRY_TYPES:
        entity_id = str(evidence.get("entity_id") or "")
    else:
        return None
    entity = _snapshot_entity(entity_id, snapshot)
    if entity is None or not _is_entry_device(entity):
        return None
    return notif_msg(
        hass, "subtitle_entry_open", entity=_snapshot_name(entity_id, snapshot)
    )


def _snapshot_name(entity_id: str, snapshot: FullStateSnapshot | None) -> str:
    """
    Return *entity_id*'s friendly name from *snapshot*, else one from its id.

    Friendly names are untrusted entity attributes: ``sanitize_label`` drops
    control and format characters, collapses whitespace and caps the length,
    so a name can neither restyle a push nor push it past the payload limit.
    """
    entity = _snapshot_entity(entity_id, snapshot)
    if entity is not None:
        name = sanitize_label(entity.get("friendly_name"))
        if any(ch.isalnum() for ch in name):
            return name
    return sanitize_label(_friendly_entity(entity_id))


def _state_duration_subtitle(
    finding: AnomalyFinding,
    hass: HomeAssistant | None = None,
    snapshot: FullStateSnapshot | None = None,
) -> str | None:
    """
    Return "<device> open for 3 h" for an entity_state_duration finding.

    "open" only for a door, window or cover and "unlocked" only for a lock,
    per *snapshot*: approved rules pick their entity by name, so "on" may be
    a motion sensor. Any other device reads "unchanged for". Returns None
    when the evidence lacks the device or a usable duration, so the caller
    falls back to the template label.
    """
    entity_id = str(finding.evidence.get("entity_id") or "")
    hours = finding.evidence.get("duration_hours")
    if not isinstance(hours, (int, float)):
        return None
    if not entity_id or hours <= 0:
        return None
    raw_name = sanitize_label(finding.evidence.get("friendly_name"))
    entity = (
        raw_name
        if any(ch.isalnum() for ch in raw_name)
        else sanitize_label(_friendly_entity(entity_id))
    )
    duration = (
        notif_msg(hass, "duration_hours_short", hours=int(hours))
        if hours >= 1
        else notif_msg(hass, "duration_minutes_short", minutes=max(int(hours * 60), 1))
    )
    state = str(finding.evidence.get("state") or "")
    device = _snapshot_entity(entity_id, snapshot)
    key = "subtitle_state_unchanged_for"
    if device is not None:
        if _is_lock_device(device) and state in {"unlocked", "on"}:
            # A lock-class binary sensor reports "on" for unlocked.
            key = "subtitle_state_unlocked_for"
        elif _is_entry_device(device) and state in {"on", "open"}:
            key = "subtitle_state_open_for"
    return notif_msg(hass, key, entity=entity, duration=duration)


def _fallback_message(
    finding: AnomalyFinding, hass: HomeAssistant | None = None
) -> str:
    """
    Return the fixed body for a finding with no explanation and no template.

    Names the device the finding is about (see `_subject_entity`), not the
    first triggering entity: the motion-while-alarm-disarmed templates list
    the alarm panel first, and "Motion at night, alarm disarmed: Home Alarm"
    told the user nothing about where the motion was (#731).
    """
    summary = _display_type(finding, hass)
    subject = _subject_entity(finding) or (
        finding.triggering_entities[0] if finding.triggering_entities else None
    )
    entity = (
        _friendly_entity(subject)
        if subject
        else notif_msg(hass, "fallback_unknown_entity")
    )
    return notif_msg(
        hass,
        "fallback_message",
        summary=summary,
        entity=entity,
        action_hint=_severity_action_hint(finding.severity, hass),
    )


def _format_disarm_since(parsed: datetime, hass: HomeAssistant | None = None) -> str:
    """
    Return a human-readable 'since …' string for a disarm timestamp.

    Shows time-only when the disarm was today; prepends the date otherwise so
    a disarm from days ago is not mistaken for earlier today.
    """
    local = dt_util.as_local(parsed)
    local_now = dt_util.now()
    language = notif_language(hass)
    if language == "en":
        time_str = local.strftime("%-I:%M %p")
        date_str = local.strftime("%-d %b")
    else:
        # No platform-specific strftime flags and no English month names.
        time_str = f"{local.hour}:{local.minute:02d}"
        if language == "zh":
            date_str = f"{local.month}月{local.day}日"
        else:
            date_str = f"{local.day}. {local.month}."
    if local.date() == local_now.date():
        return time_str
    return notif_msg(hass, "disarm_since_other_day", date=date_str, time=time_str)


def _alarm_disarmed_mobile_message(
    finding: AnomalyFinding, hass: HomeAssistant | None = None
) -> str:
    """Deterministic mobile copy for alarm_disarmed_during_external_threat."""
    ev = finding.evidence

    cam_name = _camera_name(ev, hass)

    age_mins = _age_minutes(ev)
    if age_mins is not None:
        activity_phrase = notif_msg(
            hass, "body_alarm_camera_seen_ago", camera=cam_name, minutes=age_mins
        )
    else:
        # Unreachable for newly generated findings — the rule's freshness
        # gate guarantees a numeric age — but findings persisted before that
        # gate existed can still re-render through this branch.
        activity_phrase = notif_msg(hass, "body_alarm_camera_seen", camera=cam_name)

    last_changed = ev.get("alarm_last_changed")
    alarm_phrase = ""
    if last_changed:
        parsed = dt_util.parse_datetime(str(last_changed))
        if parsed is not None:
            alarm_phrase = notif_msg(
                hass,
                "body_alarm_disarmed_since",
                since=_format_disarm_since(parsed, hass),
            )
    if not alarm_phrase:
        alarm_phrase = notif_msg(hass, "body_alarm_disarmed_now")

    cta = notif_msg(hass, "body_alarm_cta")
    msg = f"{activity_phrase} {alarm_phrase} {cta}"
    return msg[:MAX_MOBILE_MESSAGE_CHARS].rstrip()


def _age_minutes(evidence: Mapping[str, Any]) -> int | None:
    """
    Return the sighting age in whole minutes (at least 1), or None.

    None when the evidence has no age, or carries one that is not a number
    (a stored finding edited by hand): the body then drops the "ago" phrase
    instead of the push being lost to a ValueError.
    """
    age = evidence.get("camera_activity_age_minutes")
    if age is None:
        return None
    try:
        minutes = float(age)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(minutes):
        return None
    return max(1, round(minutes))


def _camera_name(evidence: Mapping[str, Any], hass: HomeAssistant | None) -> str:
    """
    Return the camera's name for a fixed body: friendly name, else its id.

    A friendly name is an entity attribute the integration behind the
    camera chose, sometimes from the device itself: `sanitize_label` drops
    control and format characters, collapses every kind of whitespace
    (line and paragraph separators included), so a name cannot add a line
    to the push, and cuts it to 30 characters with an ellipsis so it cannot
    crowd out the rest of the body.
    """
    name = sanitize_label(evidence.get("camera_friendly_name"), limit=30)
    if name:
        return name
    camera_id = str(evidence.get("camera_entity_id") or "")
    if camera_id:
        return _friendly_entity(camera_id)[:30]
    return notif_msg(hass, "body_a_camera")


def _pet_mobile_message(
    finding: AnomalyFinding, hass: HomeAssistant | None = None
) -> str:
    """
    Return the fixed copy for pet_detected_at_night_no_occupancy.

    Names the animal and the camera, never a person: the rule fires on a
    caption that can describe a person alongside the pet, and a paraphrase
    of that caption was once a push about a recognized resident (#730). The
    occupancy clause states what the rule checked, presence now, not who
    was home when the frame was taken.
    """
    ev = finding.evidence
    camera = _camera_name(ev, hass)
    animal = _animal_word(str(ev.get("animal") or "pet"), hass)
    age_mins = _age_minutes(ev)
    if age_mins is not None:
        msg = notif_msg(
            hass, "body_pet_seen_ago", camera=camera, animal=animal, minutes=age_mins
        )
    else:
        msg = notif_msg(hass, "body_pet_seen", camera=camera, animal=animal)
    return msg[:MAX_MOBILE_MESSAGE_CHARS].rstrip()


def _animal_word(animal: str, hass: HomeAssistant | None) -> str:
    """
    Return *animal* in the notification language.

    An animal the tables do not know (a stored finding edited by hand, or a
    word added to the rule without its labels) reads as the generic "pet":
    the body never echoes a value it did not curate.
    """
    key = f"animal_{animal}"
    word = notif_msg(hass, key)
    return notif_msg(hass, "animal_pet") if word == key else word


def _alarm_disarmed_open_entry_mobile_message(
    finding: AnomalyFinding, hass: HomeAssistant | None = None
) -> str:
    """Deterministic mobile copy for alarm_disarmed_open_entry dynamic rule."""
    ev = finding.evidence
    entry_id = str(ev.get("entry_entity_id") or "")
    entry_name = (
        _friendly_entity(entry_id) if entry_id else notif_msg(hass, "body_an_entry")
    )

    alarm_phrase = notif_msg(hass, "body_entry_alarm_now")
    alarm_last_changed = ev.get("alarm_last_changed")
    if alarm_last_changed:
        parsed = dt_util.parse_datetime(str(alarm_last_changed))
        if parsed is not None:
            alarm_phrase = notif_msg(
                hass,
                "body_entry_alarm_since",
                since=_format_disarm_since(parsed, hass),
            )

    msg = notif_msg(hass, "body_entry_open_alarm", entry=entry_name, alarm=alarm_phrase)
    return msg[:MAX_MOBILE_MESSAGE_CHARS].rstrip()


def _baseline_deviation_mobile_message(  # noqa: PLR0915
    finding: AnomalyFinding,
    hass: HomeAssistant | None = None,
    cap: int | None = MAX_MOBILE_MESSAGE_CHARS,
) -> str:
    """Deterministic mobile copy for baseline_deviation and time_of_day_anomaly."""
    ev = finding.evidence
    raw_name = (ev.get("friendly_name") or "").strip()
    if not raw_name and finding.triggering_entities:
        raw_name = _friendly_entity(finding.triggering_entities[0])
    appliance = _strip_power_suffix(raw_name).title() or notif_msg(
        hass, "fallback_sensor"
    )

    current_value = ev.get("current_value")
    # DOW-blended time_of_day_anomaly findings carry the comparison value as
    # expected_value, not baseline_value (see _evaluate_dow_anomaly).
    baseline_value = ev.get("baseline_value")
    if baseline_value is None:
        baseline_value = ev.get("expected_value")
    deviation_pct = ev.get("deviation_pct")
    direction = str(ev.get("deviation_direction") or "")

    is_power = _is_power_class_evidence(ev)
    # Untrusted entity attribute: drop control/format characters (bidi
    # overrides can visually reorder push text), collapse whitespace, and cap
    # before it is embedded in notification copy.
    raw_unit = str(ev.get("unit_of_measurement") or "")
    unit = " ".join(
        "".join(ch for ch in raw_unit if unicodedata.category(ch)[0] != "C").split()
    )[:12]
    if not unit and is_power and "unit_of_measurement" not in ev:
        # Findings persisted before the unit was captured in evidence: power
        # circuits report watts by convention, energy circuits kWh.  Key
        # ABSENCE is the legacy signal — a present-but-empty unit means a
        # genuinely unitless sensor, where fabricating a unit would be wrong.
        unit = "kWh" if "energy" in str(ev.get("entity_id") or "") else "W"
    note = _hvac_note(ev, hass)
    cta = note or notif_msg(
        hass, "body_cta_appliance" if is_power else "body_cta_worth"
    )

    is_below = direction == "below"
    direction_word = notif_msg(hass, "body_dir_below" if is_below else "body_dir_above")
    # Persisted evidence re-renders through here: values may be missing,
    # non-numeric, or non-finite (poisoned baselines).  Rendering must never
    # raise — a crash here kills the dispatch path.
    pct_val: int | None = None
    if deviation_pct is not None:
        try:
            pct_f = float(deviation_pct)
            pct_val = round(pct_f) if math.isfinite(pct_f) else None
        except (TypeError, ValueError):
            pct_val = None
    have_values = False
    cur_f = base_f = 0.0
    if current_value is not None and baseline_value is not None:
        try:
            cur_f = float(current_value)
            base_f = float(baseline_value)
            have_values = math.isfinite(cur_f) and math.isfinite(base_f)
        except (TypeError, ValueError):
            have_values = False
    if have_values:
        cur = round(cur_f, 1)
        base = round(base_f, 1)
        if cur == base and cur_f != base_f:
            # A finding by distance carries no percentage, and in a coarse
            # unit (bar, inHg) one decimal can show both values alike.
            cur = round(cur_f, 3)
            base = round(base_f, 3)
        pct = ""
        if pct_val is not None:
            pct_key = (
                "body_baseline_pct_below" if is_below else "body_baseline_pct_above"
            )
            pct = " " + notif_msg(hass, pct_key, pct=pct_val)
        msg = notif_msg(
            hass,
            "body_baseline_values",
            appliance=appliance,
            cur=cur,
            unit=unit,
            base=base,
            pct=pct,
            cta=cta,
        )
    else:
        noun = notif_msg(hass, "body_noun_power" if is_power else "body_noun_reading")
        msg = notif_msg(
            hass,
            "body_baseline_noval" if pct_val is None else "body_baseline_noval_pct",
            appliance=appliance,
            noun=noun,
            pct=pct_val,
            direction=direction_word,
            cta=cta,
        )
    return _cap_keeping_note(msg, note, cap)


def _age_phrase(hass: HomeAssistant | None, noun: str, count: int) -> str:
    """Return "about 3 days" style text, inflected for the language's plurals."""
    category = notif_plural_category(count)
    key = f"age_{noun}_one" if category == "one" else f"age_{noun}s_{category}"
    return notif_msg(hass, key, count=count)


def _entity_staleness_mobile_message(
    finding: AnomalyFinding, hass: HomeAssistant | None = None
) -> str:
    """Deterministic mobile copy for entity_staleness findings."""
    ev = finding.evidence
    entity_id = str(ev.get("entity_id") or "").strip()
    raw_name = str(ev.get("friendly_name") or "").strip()
    if not raw_name and entity_id:
        raw_name = _friendly_entity(entity_id)

    age_hours = ev.get("age_hours")
    age_str = notif_msg(hass, "age_unknown")
    if age_hours is not None:
        try:
            age_h = float(age_hours)
            if age_h >= 48:  # noqa: PLR2004
                age_str = _age_phrase(hass, "day", int(age_h // 24))
            elif age_h >= 24:  # noqa: PLR2004
                age_str = _age_phrase(hass, "day", 1)
            elif age_h >= 2:  # noqa: PLR2004
                age_str = _age_phrase(hass, "hour", int(age_h))
            else:
                age_str = _age_phrase(hass, "hour", 1)
        except (TypeError, ValueError):
            pass

    if entity_id.startswith("person."):
        msg = notif_msg(hass, "body_stale_person", name=raw_name, age=age_str)
    else:
        msg = notif_msg(
            hass,
            "body_stale_sensor",
            name=raw_name or notif_msg(hass, "fallback_sensor"),
            age=age_str,
        )
    return msg[:MAX_MOBILE_MESSAGE_CHARS].rstrip()


_TEMPLATE_MOBILE_FORMATTERS: dict[
    str,
    Any,
] = {
    "alarm_disarmed_open_entry": _alarm_disarmed_open_entry_mobile_message,
    "baseline_deviation": _baseline_deviation_mobile_message,
    "time_of_day_anomaly": _baseline_deviation_mobile_message,
    "entity_staleness": _entity_staleness_mobile_message,
}

# Deterministic mobile bodies keyed on a built-in rule's finding type.
_TYPE_MOBILE_FORMATTERS: dict[str, Any] = {
    "alarm_disarmed_during_external_threat": _alarm_disarmed_mobile_message,
    "appliance_power_duration": _appliance_power_duration_mobile_message,
    "pet_detected_at_night_no_occupancy": _pet_mobile_message,
    "plug_on_while_away": _plug_on_while_away_mobile_message,
}


# Fixed copy a persistent record uses in full when there is no explanation.
_FULL_TEXT_FORMATTERS: dict[str, Any] = {
    "appliance_power_duration": _appliance_power_duration_mobile_message,
    "plug_on_while_away": _plug_on_while_away_mobile_message,
}


# Deterministic copy that carries security actuation detail — which camera,
# which entry, when the alarm was disarmed, and what to do about it. An LLM
# paraphrase blurs those or asserts things the evidence does not support
# ("someone is still inside"), so these never defer to a translated
# explanation, even when a response language is configured. Translating them
# needs real string templates, not model prose.
# Findings whose deterministic copy must never be replaced by model prose.
# The network / HA-security family qualifies as a whole: its summaries carry
# the exact token label, port, account, or device an attacker would want
# blurred, and parts of that evidence originate from untrusted sources.
# The pet rule qualifies for privacy, not security: it fires on a camera
# caption that can describe a person alongside the pet, and a paraphrase of
# that caption was once a push about a recognized resident (#730). Its fixed
# body names the animal and the camera, on every path and in every language.
_SECURITY_MESSAGE_TYPES = frozenset(
    {"alarm_disarmed_during_external_threat", "pet_detected_at_night_no_occupancy"}
    | NETWORK_RULE_TYPES
)
_SECURITY_MESSAGE_TEMPLATE_IDS = frozenset(
    {"alarm_disarmed_open_entry", *NETWORK_TEMPLATES}
)


# Characters that start Markdown links, images, emphasis, code, raw HTML, or
# tables. Persistent notifications render Markdown, and parts of a network
# summary come from the LAN (SSDP friendly names, mDNS titles) or from
# third-party add-on repositories, so a name shaped like a link must read as
# text there. Mobile pushes are plain text and stay unescaped.
_MARKDOWN_ESCAPE_RE = re.compile(r"([\\`*_\[\]<>~|])")


# What starts a heading, a list item or a numbered item ("1." or "1)") when
# it opens a line.
_MARKDOWN_LINE_START_RE = re.compile(r"^([#+-])|^(\d+)([.)])")


def escape_markdown(text: str) -> str:
    """
    Return *text* with Markdown syntax characters backslash-escaped.

    A leading "#", "-", "+", "1." or "1)" is escaped too: a fixed body opens
    with a camera's friendly name, and one named "# Porch" would otherwise
    render as a heading in the persistent notification.
    """
    escaped = _MARKDOWN_ESCAPE_RE.sub(r"\\\1", text)
    return _MARKDOWN_LINE_START_RE.sub(
        lambda m: f"\\{m.group(1)}" if m.group(1) else f"{m.group(2)}\\{m.group(3)}",
        escaped,
    )


def _security_device_summary(
    finding: AnomalyFinding, hass: HomeAssistant | None
) -> str | None:
    """
    Re-render a security_device_unavailable summary in the notification language.

    The rule stores its sentence in English (it has no ``hass``) but keeps the
    names and minutes in the evidence, so the sentence can be rebuilt from
    those figures. Returns None when the evidence is missing or malformed
    (e.g. a finding persisted by an older version), and the caller falls back
    to the stored English summary.
    """
    ev = finding.evidence
    ids = ev.get("entity_ids")
    names = ev.get("friendly_names")
    minutes = ev.get("unavailable_minutes")
    if not (
        isinstance(ids, list)
        and ids
        and isinstance(names, dict)
        and isinstance(minutes, dict)
    ):
        return None
    try:
        listed = ", ".join(
            notif_msg(
                hass,
                "summary_device_minutes",
                name=printable(str(names.get(entity_id) or entity_id)),
                minutes=int(minutes[entity_id]),
            )
            for entity_id in ids
        )
        key = f"summary_security_devices_{notif_plural_category(len(ids))}"
        text = notif_msg(
            hass,
            key,
            count=len(ids),
            minutes=int(ev["threshold_minutes"]),
            listed=listed,
        )
    except (KeyError, OverflowError, TypeError, ValueError):
        return None
    return printable(text)


# Network / HA-security rules whose sentence has no figures (#956): the rule
# builds its stored English from the same template, so a re-render in the
# notification language never says more or less than the rule did.
_FIXED_NETWORK_SUMMARY_KEYS: dict[str, str] = {
    "ha_cloud_remote_ui_enabled": "summary_ha_cloud_remote_ui_enabled",
    "ha_failed_logins": "summary_ha_failed_logins",
    "ha_trusted_networks_bypass_login": "summary_ha_trusted_networks_bypass_login",
    "network_public_ip_changed": "summary_network_public_ip_changed",
    "network_wpa3_disabled": "summary_network_wpa3_disabled",
    "network_ddns_enabled": "summary_network_ddns_enabled",
}
_HTTP_BAN_SUMMARY_KEYS: dict[str, str] = {
    "ip_ban_disabled": "summary_ha_ip_ban_disabled",
    "no_login_threshold": "summary_ha_no_login_threshold",
}


def _away_flag(finding: AnomalyFinding) -> bool | None:
    """Return the rule's display-only presence flag, or None when not stored."""
    away = finding.evidence.get("nobody_home")
    return away if isinstance(away, bool) else None


def _localized_network_summary(  # noqa: PLR0911, PLR0912
    finding: AnomalyFinding, hass: HomeAssistant | None
) -> str | None:
    """
    Re-render a network / HA-security sentence in the notification language.

    Each branch reads only the keys its rule stores. None when they are
    missing or malformed (a finding persisted by an older version), and the
    caller falls back to the stored English summary.
    """
    ev = finding.evidence
    ftype = finding.type
    if ev.get("template_id"):
        # A dynamic rule's type is its candidate id, which may spell a
        # built-in rule's name (``network_ddns_enabled`` watching DDNS off):
        # only the built-in rules store a sentence these templates match.
        return None
    if ev.get(SEEN_WHILE_SILENCED):
        # An owed replay (#799): its summary is the rule's sentence behind a
        # "Seen while ... may have been undone" note the template lacks.
        return None
    if ftype == "security_device_unavailable":
        return _security_device_summary(finding, hass)
    if ftype in LIST_SUMMARY_TYPES:
        return render_list_summary(ftype, ev, hass)
    if ftype in _FIXED_NETWORK_SUMMARY_KEYS:
        return notif_msg(hass, _FIXED_NETWORK_SUMMARY_KEYS[ftype])
    if ftype == "ha_http_proxy_misconfigured":
        key = _HTTP_BAN_SUMMARY_KEYS.get(str(ev.get("reason") or ""))
        return notif_msg(hass, key) if key else None
    if ftype == "network_guest_network_idle":
        days = ev.get("idle_days")
        if not isinstance(days, int) or isinstance(days, bool):
            return None
        category = notif_plural_category(days)
        return notif_msg(
            hass, f"summary_network_guest_network_idle_{category}", days=days
        )
    if ftype == "network_protection_disabled":
        return notif_msg(
            hass,
            "summary_network_protection_and_ads_disabled"
            if ev.get("ad_blocking_enabled") is False
            else "summary_network_protection_disabled",
        )
    if ftype == "zwave_inclusion_active":
        away = _away_flag(finding)
        if away is None:
            return None
        return notif_msg(
            hass,
            "summary_zwave_inclusion_active_away"
            if away
            else "summary_zwave_inclusion_active",
        )
    if ftype == "zigbee_permit_join_open":
        away = _away_flag(finding)
        ids = ev.get("entity_ids")
        if away is None or not isinstance(ids, list) or not ids:
            return None
        return notif_msg(
            hass,
            "summary_zigbee_permit_join_open_away"
            if away
            else "summary_zigbee_permit_join_open",
            ids=", ".join(str(entity_id) for entity_id in ids),
        )
    return None


def _service_key(target: str) -> str:
    """Return *target* as ``domain.service``; a bare name is a notify service."""
    domain, _, service = target.partition(".")
    return f"{domain}.{service}" if service else f"notify.{target}"


def _is_network_finding(finding: AnomalyFinding) -> bool:
    """Return True for a network / HA-security rule or template finding."""
    template_id = str(finding.evidence.get("template_id") or "")
    return finding.type in NETWORK_RULE_TYPES or template_id in NETWORK_TEMPLATES


def _network_summary(
    finding: AnomalyFinding, hass: HomeAssistant | None = None
) -> str | None:
    """
    Return the pre-rendered summary of a network / HA-security finding.

    These rules render their exact facts themselves; most have no triggering
    entity, so the generic fallback would name nothing. None for every other
    finding type or when the summary is empty.
    """
    if not _is_network_finding(finding):
        return None
    if localized := _localized_network_summary(finding, hass):
        return printable(localized)
    summary = str(finding.evidence.get("summary") or "").strip()
    return summary or None


def is_security_copy(finding: AnomalyFinding) -> bool:
    """
    Return True when *finding*'s deterministic copy must never be paraphrased.

    The engine consults this before calling the explainer: a finding whose
    push and persistent notification are both rendered from its own summary
    would spend a model call on prose that reaches nobody.
    """
    return (
        finding.type in _SECURITY_MESSAGE_TYPES
        or str(finding.evidence.get("template_id") or "")
        in _SECURITY_MESSAGE_TEMPLATE_IDS
    )


def _deterministic_mobile_message(
    finding: AnomalyFinding, hass: HomeAssistant | None = None
) -> str | None:
    """
    Return the fixed-template message for *finding*, or ``None``.

    These formatters render exact figures, units, and entity names that an LLM
    paraphrase can blur, so they are preferred over model prose. The words
    around the figures follow ``hass.config.language`` (English when *hass* is
    None or the language has no table).
    """
    if type_formatter := _TYPE_MOBILE_FORMATTERS.get(finding.type):
        return type_formatter(finding, hass)
    if is_appliance_away(finding):
        return _appliance_away_message(finding, hass)
    if (summary := _network_summary(finding, hass)) is not None:
        hint = _trust_hint(finding, hass)
        if hint is None:
            return summary[:MAX_MOBILE_MESSAGE_CHARS].rstrip()
        # The names come first and are cut; the pointer must survive the cut.
        room = MAX_MOBILE_MESSAGE_CHARS - len(hint) - 1
        return f"{summary[:room].rstrip()} {hint}"
    formatter = _TEMPLATE_MOBILE_FORMATTERS.get(
        str(finding.evidence.get("template_id") or "")
    )
    if formatter:
        return formatter(finding, hass)
    return None


def _batch_body(
    header: str,
    held: list[tuple[AnomalyFinding, str | None, str | None]],
    options: Mapping[str, Any],
    hass: HomeAssistant | None,
) -> str:
    """
    Return the burst-batch digest: *header* plus one line per held finding.

    Each line is the body the finding's own push would have carried, so a
    finding delayed by the rate limiter still names its devices, ports, or
    figures instead of collapsing to a bare type label (a four-device
    ``network_unconfigured_discovered_device`` finding once reached the phone
    as "1 home update: Unconfigured device discovered."). Duplicate bodies
    are listed once.
    """
    response_language = str(options.get(CONF_SENTINEL_RESPONSE_LANGUAGE, "") or "")
    lines: list[str] = []
    for finding, explanation, _svc in held:
        body = _mobile_message(explanation, finding, response_language, hass).strip()
        if body and body not in lines:
            lines.append(body)
    if not lines:
        return header
    shown: list[str] = []
    total = len(header)
    omitted = 0
    for line in lines:
        if shown and total + len(line) + 3 > MAX_BATCH_BODY_CHARS:
            omitted += 1
            continue
        shown.append(line)
        total += len(line) + 3
    if omitted:
        shown.append(notif_msg(hass, "batch_more", count=omitted))
    return header + "\n\n" + "\n".join(f"\u2022 {line}" for line in shown)


def _entity_display_name(entity_id: str, names: Mapping[str, str]) -> str | None:
    """
    Return the name the also line shows for *entity_id*, or None.

    Friendly names are untrusted entity attributes: control and format
    characters (bidi overrides, zero-width spaces) are dropped and whitespace
    collapsed, so a name can neither fake a line nor render as nothing. None
    when no visible name is left, or the name holds the list separator, since
    such a device cannot be named recognizably.
    """
    raw = names.get(entity_id) or _friendly_entity(entity_id)
    name = " ".join(
        "".join(
            ch if not unicodedata.category(ch).startswith("C") or ch.isspace() else ""
            for ch in raw
        ).split()
    )
    if any(ch in name for ch in ",()") or not any(ch.isalnum() for ch in name):
        return None
    return name


class AlsoPartners(NamedTuple):
    """The constituents a grouped push may name besides the one it shows."""

    due: Sequence[AnomalyFinding]
    # Not due yet, held back only by their own reminder clock (issue #736).
    held: Sequence[AnomalyFinding] = ()


def related_findings_line(
    shown: AnomalyFinding,
    partners: AlsoPartners,
    snapshot: FullStateSnapshot,
    options: Mapping[str, Any],
    hass: HomeAssistant | None = None,
) -> tuple[str | None, list[AnomalyFinding]]:
    """
    Return the "Also: ..." line for a grouped push and the findings it names.

    A grouped push shows *shown*; the other due constituents in
    ``partners.due`` are named by their devices (issue #727), most severe
    first, until the line reaches ``MAX_ALSO_LINE_CHARS``. The engine holds
    every returned finding as alerted, so a finding is returned only when
    the push really tells the user about it:

    * it has a device of its own, not one of *shown*'s, and every such device
      is on the line, so nothing is held without a mention. A device *shown*
      also has (the alarm panel behind every alarm-disarmed finding) is left
      off the line: the push already names it, and a same-type finding on
      it describes the same condition;
    * each device name on the line belongs to one device in the home: a
      name (ignoring case) that another device also goes by, under any name
      a notification may show for it, cannot be told apart;
    * it is the same type of finding as *shown*: a device name says what is
      wrong only when the condition is the one the push describes, so a
      stranger on camera or an unlocked lock is never reduced to a name;
    * or it is about the same door or window as *shown* (its subject
      device, see ``_subject_entity``) and its condition has a curated
      phrase (``_condition_label``): the line names that device with each
      condition, "Garage Window (open while home, alarm disarmed)", so one
      window tripping several rules is one push (field test of #727). Its
      own phrase must be on the line and true of that device. A rule
      without a curated phrase keeps its own push: a label made from an
      approved rule's id can say something else entirely;
    * it is routed to the same notify service as *shown*, so a finding for
      another area's phone is not held after reaching the wrong one.

    A stranger on camera is named whatever *shown* is (issue #964), first on
    the line, because rules set their own severity and confidence and a
    stranger is seldom what a group leads with. Any other finding is left out
    and keeps coming due on its own.

    The constituents in ``partners.held`` are not due yet, held back only by
    their own reminder clock. One about *shown*'s door or window is named with
    its condition like a due one (issue #736), in the room the due ones leave:
    the engine then restarts its clock with the push, so one window's rules,
    which first alerted at different times, come due together and make one
    reminder instead of one push each. A held finding is never named by its device
    alone, since that would not say what is still wrong.
    """
    names = {
        str(entity["entity_id"]): str(entity.get("friendly_name") or "").strip()
        for entity in snapshot.get("entities", [])
        if entity.get("entity_id")
    }
    owners = _name_owners(shown, partners.due, names)
    target = _resolve_notify_service(shown, snapshot, options)

    def _by_severity(findings: Sequence[AnomalyFinding]) -> list[AnomalyFinding]:
        return sorted(
            findings,
            key=lambda f: (SEVERITY_RANK.get(f.severity, 0), f.confidence),
            reverse=True,
        )

    ordered = _by_severity(partners.due)
    # Room for the "+N more" suffix is kept from the start: it can only grow
    # as later findings fail to fit.
    budget = MAX_ALSO_LINE_CHARS - len(
        " " + notif_msg(hass, "also_more", count=_ALSO_MORE_RESERVED_COUNT)
    )
    listed: dict[str, str] = {}
    left_out: set[str] = set()
    named: list[AnomalyFinding] = []
    strangers, sighted = _stranger_phrases(
        shown, ordered, target, snapshot, options, names, owners, budget, hass
    )
    named.extend(sighted)
    # What the sightings take comes off the room for every other name.
    budget -= len(_also_text(["", *strangers], 0, hass)) - len(
        _also_text([""], 0, hass)
    )
    conditions = _same_device_conditions(
        shown, ordered, snapshot, options, names, owners, budget, hass
    )
    head: list[str] = []
    same_device: list[AnomalyFinding] = []
    if conditions is not None:
        head_text, same_device = conditions
        named.extend(same_device)
        head = [head_text] if head_text else []
    for finding in ordered:
        if (
            finding in named
            or not finding.triggering_entities
            or finding.type != shown.type
            or _resolve_notify_service(finding, snapshot, options) != target
        ):
            continue
        own = [
            entity_id
            for entity_id in finding.triggering_entities
            if entity_id not in shown.triggering_entities
        ]
        if not own:
            continue
        new = {
            entity_id: _entity_display_name(entity_id, names)
            for entity_id in own
            if entity_id not in listed
        }
        if any(
            name is None or owners.get(name.casefold()) != {entity_id}
            for entity_id, name in new.items()
        ):
            left_out.update(new)
            continue
        shown_new = {
            entity_id: name for entity_id, name in new.items() if name is not None
        }
        candidate = [*head, *listed.values(), *shown_new.values()]
        if new and len(_also_text(candidate, 0, hass)) > budget:
            left_out.update(new)
            continue
        listed.update(shown_new)
        named.append(finding)
    left_out.difference_update(listed)
    if conditions is not None and partners.held:
        # Held conditions go in only the room the due findings left, so one
        # never takes a due finding's place on the line (#736).
        names_room = len(_also_text(["", *listed.values()], 0, hass)) - len(
            _also_text([""], 0, hass)
        )
        with_held = _same_device_conditions(
            shown,
            [*ordered, *_by_severity(partners.held)],
            snapshot,
            options,
            names,
            owners,
            budget - names_room,
            hass,
        )
        if (
            with_held is not None
            and with_held[0]
            and all(finding in with_held[1] for finding in same_device)
        ):
            head = [with_held[0]]
            named.extend(f for f in with_held[1] if f not in same_device)
    if not strangers and not head and not listed:
        # Nothing on the line: hold nothing, so a push the batch or a failed
        # delivery loses can never take a partner down with it.
        return None, []
    return _also_text([*strangers, *head, *listed.values()], len(left_out), hass), named


# Longest camera name on the also line, so one name cannot fill it.
_ALSO_CAMERA_NAME_MAX = 30


def _stranger_phrases(  # noqa: PLR0913
    shown: AnomalyFinding,
    ordered: Sequence[AnomalyFinding],
    target: str | None,
    snapshot: FullStateSnapshot,
    options: Mapping[str, Any],
    names: Mapping[str, str],
    owners: Mapping[str, set[str]],
    budget: int,
    hass: HomeAssistant | None,
) -> tuple[list[str], list[AnomalyFinding]]:
    """
    Return the also-line phrases for stranger sightings, and the findings told.

    When *shown* is itself a sighting, its own text already says so, and
    findings of its type are named by device: only another rule's sighting on
    another camera is added. A camera whose name is missing or shared is not
    guessed at, and one too long for the room left gives way to the short
    phrase, because a sighting left off here is not alerted again: it goes
    stale before its cooldown ends.
    """
    shown_sighting = is_stranger_sighting(shown)
    phrases: list[str] = []
    told: list[AnomalyFinding] = []
    for finding in ordered:
        if (
            not is_stranger_sighting(finding)
            or _resolve_notify_service(finding, snapshot, options) != target
        ):
            continue
        camera = str(finding.evidence.get("camera_entity_id") or "")
        if shown_sighting and (
            finding.type == shown.type or camera in shown.triggering_entities
        ):
            continue
        name = _entity_display_name(camera, names) if camera else None
        generic = notif_msg(hass, "also_unknown_person_any")
        for phrase in (
            notif_msg(hass, "also_unknown_person", camera=name[:_ALSO_CAMERA_NAME_MAX])
            if name is not None and owners.get(name.casefold(), {camera}) == {camera}
            else generic,
            generic,
        ):
            candidate = [*phrases, *([] if phrase in phrases else [phrase])]
            if len(_also_text(candidate, 0, hass)) <= budget:
                phrases = candidate
                told.append(finding)
                break
    return phrases, told


def _same_device_conditions(  # noqa: PLR0913
    shown: AnomalyFinding,
    ordered: Sequence[AnomalyFinding],
    snapshot: FullStateSnapshot,
    options: Mapping[str, Any],
    names: Mapping[str, str],
    owners: Mapping[str, set[str]],
    budget: int,
    hass: HomeAssistant | None,
) -> tuple[str | None, list[AnomalyFinding]] | None:
    """
    Return the "<device> (<conditions>)" head and the partners it covers.

    Partners about *shown*'s subject device whose condition has a curated
    phrase that is true of that device (see ``_condition_label``). A partner
    is covered only when its own phrase is on the line, even one the shown
    finding states too: its copy may never say it. One phrase covers only
    partners with the same other devices (the alarm panel), so a second
    panel's finding keeps its own push. None when *shown* has no nameable
    subject.
    """
    subject = _subject_entity(shown)
    if subject is None:
        return None
    subject_name = _entity_display_name(subject, names)
    if subject_name is None or owners.get(subject_name.casefold()) != {subject}:
        return None
    entity = _snapshot_entity(subject, snapshot)
    if entity is None:
        return None
    target = _resolve_notify_service(shown, snapshot, options)
    implied = _implied_context(shown, snapshot)
    phrases: dict[str, frozenset[str]] = {}
    covered: list[AnomalyFinding] = []
    for finding in ordered:
        if (
            _subject_entity(finding) != subject
            or _resolve_notify_service(finding, snapshot, options) != target
        ):
            continue
        condition = _condition_label(finding, entity, hass)
        if condition is None:
            continue
        context = frozenset(finding.triggering_entities) - {subject}
        # The phrase must not leave a device unidentified: an alarm panel is
        # named by "alarm disarmed" only when the push is about it or it is
        # the home's only panel.
        if not context <= implied:
            continue
        if condition in phrases:
            if phrases[condition] == context:
                covered.append(finding)
            continue
        head = _subject_text(subject_name, [*phrases, condition])
        if len(_also_text([head], 0, hass)) > budget or head.casefold() in owners:
            # Over the budget, or the rendered text is another device's name.
            continue
        phrases[condition] = context
        covered.append(finding)
    if not phrases:
        return None, []
    return _subject_text(subject_name, list(phrases)), covered


def _implied_context(
    shown: AnomalyFinding, snapshot: FullStateSnapshot
) -> frozenset[str]:
    """
    Return the devices a condition phrase may leave unnamed.

    Those the push is already about (*shown*'s), and the home's alarm panel
    when it has exactly one. An approved alarm rule may watch another entity
    (an alarm-mode select); "alarm disarmed" names only a lone panel.
    """
    by_domain: dict[str, list[str]] = {}
    for entity in snapshot.get("entities", []):
        entity_id = str(entity.get("entity_id") or "")
        if entity_id:
            by_domain.setdefault(entity_id.split(".", 1)[0], []).append(entity_id)
    panels = by_domain.get("alarm_control_panel", [])
    sole = set(panels) if len(panels) == 1 else set()
    return frozenset({*shown.triggering_entities, *sole})


def _subject_text(name: str, phrases: list[str]) -> str:
    """Render "<device> (<condition>, <condition>)"."""
    return f"{name} ({', '.join(phrases)})"


def _subject_entity(finding: AnomalyFinding) -> str | None:
    """Return the device *finding* is about (see `models.subject_entity`)."""
    return subject_entity(finding)


# Curated condition phrases for same-device folding, by template id (approved
# rules) or type (built-in rules). Only these: an approved rule's own label is
# built from its id, which the discovery model wrote and which can describe a
# different condition ("garage window open away night" on a rule that fires
# whenever the window has been open two hours).
_CONDITION_KEYS = {
    "open_entry_while_away": "condition_open_while_away",
    "open_entry_when_home": "condition_open_while_home",
    "open_entry_at_night": "condition_open_at_night",
    "open_entry_at_night_when_home": "condition_open_at_night",
    "open_entry_at_night_while_away": "condition_open_at_night",
    "open_any_window_at_night_while_away": "condition_open_at_night",
    "alarm_disarmed_open_entry": "condition_alarm_disarmed",
}
_DURATION_CONDITION_KEYS = {
    "on": "condition_open_too_long",
    "open": "condition_open_too_long",
    "unlocked": "condition_unlocked_too_long",
}


def _condition_label(
    finding: AnomalyFinding,
    subject: Mapping[str, Any],
    hass: HomeAssistant | None,
) -> str | None:
    """
    Return *finding*'s curated condition phrase, or None.

    Only when the phrase is true of *subject*, the device's snapshot entry:
    approved rules pick their devices by name, so "on" may be a motion
    sensor or a lock-class sensor rather than an open door. An "open" phrase
    needs a door, window or cover; "unlocked" needs a lock.
    """
    template_id = str(finding.evidence.get("template_id") or "")
    if template_id == "entity_state_duration":
        key = _DURATION_CONDITION_KEYS.get(str(finding.evidence.get("state") or ""))
    else:
        key = _CONDITION_KEYS.get(template_id or finding.type)
    if key is None:
        return None
    is_true = (
        _is_lock_device(subject)
        if key == "condition_unlocked_too_long"
        else _is_entry_device(subject)
    )
    return notif_msg(hass, key) if is_true else None


# Device classes whose "on" state means open, and covers (garage doors,
# gates), whose "open" state does.
_ENTRY_DEVICE_CLASSES = frozenset({"door", "window", "opening", "garage_door"})


def _device_class(entity: Mapping[str, Any]) -> str | None:
    """Return *entity*'s device class when it is a string."""
    # Attributes come from integrations; a malformed device class (a list,
    # say) must not raise and lose the alert.
    attributes = entity.get("attributes")
    if not isinstance(attributes, dict):
        return None
    device_class = attributes.get("device_class")
    return device_class if isinstance(device_class, str) else None


def _is_entry_device(entity: Mapping[str, Any]) -> bool:
    """Return True when *entity* is a door, window, or cover."""
    if entity.get("domain") == "cover":
        return True
    return _device_class(entity) in _ENTRY_DEVICE_CLASSES


def _is_lock_device(entity: Mapping[str, Any]) -> bool:
    """Return True when *entity* is a lock (or a lock-class binary sensor)."""
    return entity.get("domain") == "lock" or _device_class(entity) == "lock"


def _snapshot_entity(
    entity_id: str, snapshot: FullStateSnapshot | None
) -> Mapping[str, Any] | None:
    """Return *entity_id*'s snapshot entry, or None."""
    if not entity_id:
        return None
    for entity in (snapshot or {}).get("entities", []):
        if entity.get("entity_id") == entity_id:
            return entity
    return None


def _name_aliases(entity_id: str, names: Mapping[str, str]) -> set[str]:
    """
    Return every name a notification may show for *entity_id*, casefolded.

    The friendly name, the name derived from the id (the fallback copy), and
    the appliance copy's forms of both without a "Power"-style suffix. A
    friendly name the also line refuses to list (one with parentheses) is
    still an alias: rendered text could match it.
    """
    aliases: set[str] = set()
    raw = " ".join(
        "".join(
            ch if not unicodedata.category(ch).startswith("C") or ch.isspace() else ""
            for ch in str(names.get(entity_id) or "")
        ).split()
    )
    for name in (
        _entity_display_name(entity_id, names),
        raw,
        _friendly_entity(entity_id),
    ):
        if name:
            aliases.update(
                alias.casefold() for alias in (name, _strip_power_suffix(name)) if alias
            )
    return aliases


def _name_owners(
    shown: AnomalyFinding,
    related: Sequence[AnomalyFinding],
    names: Mapping[str, str],
) -> dict[str, set[str]]:
    """
    Map each casefolded name to the devices that may go by it.

    Covers every device in the snapshot and in the push, so a name shared
    with a device elsewhere in the home is caught, plus the names the shown
    finding's own copy takes from its evidence (the appliance name, the
    entry an alarm finding is about).
    """
    owners: dict[str, set[str]] = {}
    entity_ids = {
        *names,
        *shown.triggering_entities,
        *(
            entity_id
            for finding in related
            for entity_id in finding.triggering_entities
        ),
    }
    entry_id = str(shown.evidence.get("entry_entity_id") or "")
    if entry_id:
        entity_ids.add(entry_id)
    for entity_id in entity_ids:
        for alias in _name_aliases(entity_id, names):
            owners.setdefault(alias, set()).add(entity_id)
    evidence_name = str(shown.evidence.get("friendly_name") or "").strip()
    if evidence_name:
        # Belongs to the shown device when there is one; otherwise to no
        # device, so every partner going by it is refused.
        owner = (
            shown.triggering_entities[0]
            if len(shown.triggering_entities) == 1
            else "\0shown"
        )
        for alias in {evidence_name, _strip_power_suffix(evidence_name)}:
            if alias:
                owners.setdefault(alias.casefold(), set()).add(owner)
    return owners


def canary_line(
    actions: list[FindingAction],
    hass: HomeAssistant | None,
    *,
    away_min: int | None = None,
) -> str:
    """
    Return the line naming what auto-execution would have run (#783).

    Canary mode records the decision without acting; this puts it in the
    notification, where a user reviewing Sentinel before turning execution
    on reads it. The devices are the actions' own targets, named as Home
    Assistant names them, then how long everyone has been away when
    *away_min* is given (#789).
    """
    states = getattr(hass, "states", None)
    # One sentence per service, each with its own devices: two services on
    # different devices must not read as each service on every device.
    by_service: dict[str, list[str]] = {}
    for action in actions:
        by_service.setdefault(action.service, []).extend(action.entity_ids)
    return " ".join(
        notif_msg(
            hass,
            "canary_would_run",
            actions=service,
            # The time away once, after the first devices named.
            targets=_targets(
                entity_ids, states, hass, away_min=away_min if index == 0 else None
            ),
        )
        for index, (service, entity_ids) in enumerate(by_service.items())
    )


# How the engine words the error of a call it never made: a target gone
# since the gate, a condition that no longer holds, a malformed action.
# Devices the action line names per service; the rest are counted. A push
# payload is small, and the audit record lists every target.
_ACTION_LINE_MAX_NAMES = 6
_NEVER_CALLED_PREFIXES = ("not called", "not a targeted service call")


def call_was_made(result: Mapping[str, Any]) -> bool:
    """
    Return True when the call of one action *result* was made (#789).

    Answered, failed or unanswered: each may have acted. A call refused
    before it was made (``stopped``, or an error the engine words as never
    called) did nothing.
    """
    return result.get("status") in {"ok", "error", "timeout"} and not str(
        result.get("error") or ""
    ).startswith(_NEVER_CALLED_PREFIXES)


def any_call_made(outcome: Mapping[str, Any] | None) -> bool:
    """Return True when any call of *outcome* was made (``call_was_made``)."""
    return outcome is not None and any(
        call_was_made(result) for result in outcome.get("actions") or []
    )


def action_line(
    outcome: Mapping[str, Any],
    hass: HomeAssistant | None,
    *,
    away_min: int | None = None,
) -> str | None:
    """
    Return the line saying what Sentinel did by itself, or None (#789).

    With *away_min*, the devices are followed by how long everyone has been
    away: why now.

    One sentence per service for the calls that ran, one for those whose
    target does not show the change afterwards, and one for those that failed
    or got no answer, which may or may not have acted. A call that was never
    made is not mentioned: the alert stands as it is.
    """
    states = getattr(hass, "states", None)
    lines: list[str] = []
    # Said once, after the devices of the first sentence.
    away_left = away_min
    for key, statuses in (
        ("action_ran", {"ok"}),
        ("action_unconfirmed", {"ok"}),
        ("action_tried", {"error", "timeout"}),
    ):
        by_service: dict[str, list[str]] = {}
        for result in outcome.get("actions", []):
            if result.get("status") in statuses and call_was_made(result):
                # A call that was answered, with a target that does not show
                # the change, is said apart from the ones that do.
                unconfirmed = set(result.get("not_confirmed") or ())
                ids = [
                    entity_id
                    for entity_id in result["entity_ids"]
                    if key == "action_tried"
                    or (entity_id in unconfirmed) == (key == "action_unconfirmed")
                ]
                if ids:
                    by_service.setdefault(result["service"], []).extend(ids)
        for service, ids in by_service.items():
            lines.append(
                notif_msg(
                    hass,
                    key,
                    actions=service,
                    targets=_targets(ids, states, hass, away_min=away_left),
                )
            )
            away_left = None
    return " ".join(lines) or None


def _targets(
    entity_ids: list[str],
    states: Any,
    hass: HomeAssistant | None,
    *,
    away_min: int | None = None,
) -> str:
    """
    Return the action line's device names: the first few and a count.

    Then, with *away_min*, how long everyone has been away.
    """
    names = _canary_names(dict.fromkeys(entity_ids), states)
    if not names:
        text = notif_msg(hass, "fallback_unknown_entity")
    else:
        text = ", ".join(names[:_ACTION_LINE_MAX_NAMES])
        more = len(names) - _ACTION_LINE_MAX_NAMES
        if more > 0:
            text = f"{text}, {notif_msg(hass, 'also_more', count=more)}"
    if away_min is not None:
        text = notif_msg(hass, "line_away", targets=text, minutes=away_min)
    return text


def _canary_names(entity_ids: Iterable[str], states: Any) -> list[str]:
    """Return the dry-run line's device names, as Home Assistant names them."""
    names = []
    for entity_id in entity_ids:
        state = states.get(entity_id) if states is not None else None
        name = getattr(state, "name", None)
        if not isinstance(name, str) or not name.strip():
            name = _friendly_entity(entity_id)
        names.append(" ".join(name.split())[:_CANARY_NAME_MAX_LEN])
    return names


def _also_text(names: list[str], more: int, hass: HomeAssistant | None) -> str:
    """Render the also line for *names*, plus a count of devices left out."""
    text = notif_msg(hass, "also_line", names=", ".join(names))
    if more:
        count = min(more, _ALSO_MORE_RESERVED_COUNT)
        text = f"{text} {notif_msg(hass, 'also_more', count=count)}"
    return text


def _mobile_message(
    explanation: str | None,
    finding: AnomalyFinding,
    response_language: str = "",
    hass: HomeAssistant | None = None,
) -> str:
    """
    Return the mobile push body for *finding*.

    Deterministic per-template formatters win by default.  When a response
    language is configured the translated *explanation* wins instead for
    informational findings: the operator asked for model phrasing in that
    language, which the fixed templates (keyed on ``hass.config.language``)
    would otherwise override. ``_persistent_message`` already prefers the
    explanation, so the mobile push and the persistent notification would
    disagree for the same finding.

    Security copy (see ``is_security_copy``) is exempt and stays
    deterministic in every case: losing the camera, the entry, the disarm
    time, or the call to action matters more than the language it is in.

    Falls back to the deterministic string when no translation is usable
    (explainer disabled or empty explanation): the fixed template, with its
    exact figures, beats the generic fallback.
    """
    deterministic = _deterministic_mobile_message(finding, hass)
    if deterministic is not None and (
        not response_language or is_security_copy(finding)
    ):
        return deterministic
    if explanation:
        # The explanation is in the response language and is told about
        # heating already: no fixed note in another language here (#922).
        text = _normalize_text(explanation)
        if text and len(text) <= MAX_MOBILE_MESSAGE_CHARS:
            return text
    if deterministic is not None:
        return deterministic
    return _fallback_message(finding, hass)[:MAX_MOBILE_MESSAGE_CHARS].rstrip()


def _persistent_message(  # noqa: PLR0911
    explanation: str | None,
    finding: AnomalyFinding,
    hass: HomeAssistant | None = None,
) -> str:
    # Security copy never yields to model prose (see is_security_copy):
    # the summary names the token, port, or account, and a paraphrase built
    # from attacker-influenced evidence could drop or reshape it.
    if (summary := _network_summary(finding, hass)) is not None:
        hint = _trust_hint(finding, hass)
        text = escape_markdown(summary)
        return f"{text}\n\n{escape_markdown(hint)}" if hint else text
    if is_security_copy(finding) and (
        fixed := _deterministic_mobile_message(finding, hass)
    ):
        # The same fixed body as the push: the explainer is not called for
        # these (see is_security_copy), and the generic fallback below would
        # drop the camera, the animal or the alarm time it carries.
        return escape_markdown(fixed)
    # Everything below is rendered as Markdown and can carry text from the
    # home (device names) or the model, so it is escaped: a name such as
    # "[Check](https://...)" must not become a link in the panel.
    if explanation:
        text = _normalize_text(explanation)
        if text:
            if (note := _hvac_note(finding.evidence, hass)) and note not in text:
                # The model's prose (or its compact fallback) may not say why
                # the draw is likely expected; the fixed note does (#922).
                text = f"{text}\n\n{note}"
            return escape_markdown(text)

    # The record is the full text: no push length cap.
    if (full_text := _FULL_TEXT_FORMATTERS.get(finding.type)) is not None:
        return escape_markdown(full_text(finding, hass, cap=None))
    if is_appliance_away(finding):
        return escape_markdown(_appliance_away_message(finding, hass))
    if hvac_explained_by(finding.evidence) is not None:
        # A power deviation heating or cooling explains: the same body as the
        # push, so the record says why too (#922).
        return escape_markdown(
            _baseline_deviation_mobile_message(finding, hass, cap=None)
        )

    # The device the finding is about first; the context it also carries
    # (an alarm panel, the presence entities) after it (#731).
    subject = _subject_entity(finding)
    ordered = [
        *([subject] if subject in finding.triggering_entities else []),
        *(entity for entity in finding.triggering_entities if entity != subject),
    ]
    entities = ", ".join(_friendly_entity(entity) for entity in ordered)
    entities = entities or notif_msg(hass, "fallback_unknown_entity")
    severity_key = _SEVERITY_WORD_KEYS.get(finding.severity)
    severity_word = notif_msg(hass, severity_key) if severity_key else finding.severity
    return escape_markdown(
        notif_msg(
            hass,
            "persistent_fallback",
            summary=_display_type(finding, hass),
            severity=severity_word,
            entities=entities,
            hint=_severity_action_hint(finding.severity, hass),
        )
    )


def _severity_title(finding: AnomalyFinding, hass: HomeAssistant | None) -> str:
    """Return the notification title for *finding*'s severity."""
    title_key = {
        "high": "severity_title_high",
        "low": "severity_title_low",
    }.get(finding.severity, "severity_title_medium")
    return notif_msg(hass, title_key)


def _severity_action_hint(severity: str, hass: HomeAssistant | None = None) -> str:
    key = {"high": "action_hint_high", "medium": "action_hint_medium"}.get(
        severity, "action_hint_low"
    )
    return notif_msg(hass, key)
