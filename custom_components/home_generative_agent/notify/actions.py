"""Notification action handling for sentinel findings."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.const import (
    ACT_TRUST,
    ACT_UNDO,
    ACTION_PREFIX,
    DOMAIN,
)
from custom_components.home_generative_agent.core.utils import extract_final
from custom_components.home_generative_agent.sentinel.models import (
    REVERSE_SERVICE,
    STATE_AFTER_SERVICE,
    subject_entity,
    trust_device_ids,
)
from custom_components.home_generative_agent.sentinel.notifier_messages import (
    notif_msg,
)
from custom_components.home_generative_agent.sentinel.suppression import (
    PENDING_PROMPT_DEFAULT_TTL,
    SuppressionManager,
    prompt_is_live,
    record_cooldown_feedback,
    renew_prompt,
    resolve_prompt,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

    from custom_components.home_generative_agent.audit.store import AuditStore
    from custom_components.home_generative_agent.sentinel.models import AnomalyFinding
    from custom_components.home_generative_agent.sentinel.network_inventory import (
        NetworkInventory,
    )

LOGGER = logging.getLogger(__name__)

ACTION_ID_PARTS = 2
# How long an Undo call is given, as for the action it puts back.
_UNDO_TIMEOUT_S = 10.0
# An Undo button on an old push does nothing: the home has moved on.
_UNDO_MAX_AGE = timedelta(hours=24)
# Device names in the push that answers an Undo; the rest are counted.
_UNDO_MAX_NAMES = 6
EVENT_SENTINEL_EXECUTE_REQUESTED = "hga_sentinel_execute_requested"
EVENT_SENTINEL_ASK_REQUESTED = "hga_sentinel_ask_requested"


class ActionHandler:
    """Handle notification actions for sentinel findings."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        suppression: SuppressionManager,
        audit_store: AuditStore,
        *,
        entry_id: str = "",
        notify_service: str | None = None,
        pending_prompt_ttl: timedelta = PENDING_PROMPT_DEFAULT_TTL,
    ) -> None:
        """Initialize action handling dependencies."""
        self._hass = hass
        self._suppression = suppression
        self._audit_store = audit_store
        self._entry_id = entry_id
        self._notify_service = notify_service
        self._pending_prompt_ttl = pending_prompt_ttl
        self._pending_findings: dict[str, AnomalyFinding] = {}
        # Allows tests to inject a known entity_id without a real entity registry.
        self._conversation_entity_id_override: str | None = None
        # Set by setup when Sentinel keeps a device inventory (Trust button).
        self.network_inventory: NetworkInventory | None = None
        # Set by setup: told which devices an Undo turned back on, so the rule
        # that turned them off leaves them alone.
        self.on_undo: Callable[[list[str]], None] | None = None
        # Automatic actions already put back, by execution id: one Undo each.
        self._undone: set[str] = set()

    def register_finding(self, finding: AnomalyFinding) -> None:
        """Register a finding for action callbacks."""
        self._pending_findings[finding.anomaly_id] = finding

    async def handle_action(  # noqa: PLR0912
        self,
        action_id: str,
        payload: dict[str, Any],
        *,
        user_id: str | None = None,
    ) -> None:
        """
        Handle a mobile app action.

        ``user_id`` is the Home Assistant user behind the mobile-app event, used
        by actions that change what Sentinel treats as known.
        """
        if not action_id.startswith(ACTION_PREFIX):
            return
        parts = action_id.removeprefix(ACTION_PREFIX).split("_", 1)
        if len(parts) != ACTION_ID_PARTS:
            return
        action, anomaly_id = parts
        LOGGER.info("Handling sentinel action %s for %s.", action, anomaly_id)
        # Claimed before anything is awaited: the first answer to a push is the
        # one that counts, so a tap on another phone while an Execute runs
        # cannot put back a hold the Execute cleared.
        finding = self._pending_findings.pop(anomaly_id, None)
        self._answer_prompt(action, anomaly_id, finding)

        response = {
            "action": action,
            "payload": payload,
        }
        outcome: dict[str, Any] | None = None
        try:
            if action == "execute":
                outcome = await self._outcome_for_execute(finding, payload)
            elif action == "handoff":
                # Delegate to the conversation agent for PIN-gated or sensitive
                # actions.
                outcome = await self._outcome_for_handoff(finding, payload)
            elif action == ACT_UNDO:
                outcome = await self._outcome_for_undo(anomaly_id)
                if outcome is None:
                    # Nothing of Sentinel's to put back, or a second tap: the
                    # record stays as it is.
                    return
        except BaseException:
            # As before the claim above, a failed Execute or Ask Agent leaves
            # the push answerable, so a retry tap still finds its finding.
            if finding is not None:
                self._pending_findings.setdefault(anomaly_id, finding)
            raise
        if action == "dismiss":
            # User explicitly marked this alert as a false positive.
            # Record per-entity feedback so future cooldowns are extended.
            response["false_positive"] = True
            if finding is not None and finding.triggering_entities:
                for _entity_id in finding.triggering_entities:
                    record_cooldown_feedback(
                        self._suppression.state, _entity_id, finding.type
                    )
            outcome = {"status": "dismissed"}
        elif action == ACT_TRUST:
            outcome = await self._outcome_for_trust(finding, user_id)

        await self._suppression.async_save()

        if anomaly_id:
            # The finding was claimed at the top; popping again here would
            # drop a newer push of the same alert registered meanwhile.
            await self._audit_store.async_update_response(
                anomaly_id=anomaly_id,
                response=response,
                outcome=outcome,
            )

    def _answer_prompt(
        self, action: str, anomaly_id: str, finding: AnomalyFinding | None
    ) -> None:
        """Update the alert's pending-prompt hold for the button pressed."""
        state = self._suppression.state
        if action != "dismiss":
            # An action was taken: if the condition comes back, it is news.
            resolve_prompt(state, anomaly_id)
            return
        # A False Alarm says "I have seen this": hold the alert at least as
        # long as an unanswered one, not only for the shorter cooldowns, or a
        # standing condition would come back sooner for answering (#1084).
        # Only while the hold of a push since startup still runs, once per
        # push: a tap naming any other id (a repeated or late tap, one after a
        # restart, or an alert never sent) leaves the hold as it is.
        now = dt_util.utcnow()
        if finding is not None and prompt_is_live(
            state, anomaly_id, now, pending_prompt_ttl=self._pending_prompt_ttl
        ):
            renew_prompt(state, anomaly_id, now)

    async def _outcome_for_trust(
        self, finding: AnomalyFinding | None, user_id: str | None
    ) -> dict[str, Any]:
        """
        Record the finding's devices as trusted in the device inventory.

        Admin-only, like the trust service: the tap arrives from a phone, and a
        non-admin household member should not decide what the audit treats as
        recognized.
        """
        if finding is None:
            return {"status": "missing_finding"}
        inventory = self.network_inventory
        if inventory is None:
            return {"status": "unavailable"}
        user = await self._hass.auth.async_get_user(user_id) if user_id else None
        if user is None or not user.is_admin:
            LOGGER.warning(
                "Trust device ignored for %s: the action did not come from an "
                "admin user.",
                finding.anomaly_id,
            )
            return {"status": "not_admin"}
        device_ids = trust_device_ids(finding)
        if len(device_ids) != 1:
            # The button is only offered for a single device; a tap that
            # names several can only come from a notification built before
            # that rule, and must not trust a device the push never showed.
            # No device at all is nothing to trust either.
            if device_ids:
                LOGGER.warning(
                    "Trust device ignored for %s: the finding names %d devices, "
                    "and one tap may trust only one. Use the "
                    "sentinel_trust_network_device service.",
                    finding.anomaly_id,
                    len(device_ids),
                )
            return {
                "status": "several_devices" if device_ids else "no_devices",
                "device_count": len(device_ids),
            }
        try:
            trusted = await inventory.async_set_trusted(device_ids, trusted=True)
        except HomeAssistantError:
            return {"status": "save_failed"}
        LOGGER.info(
            "User %s trusted %d device(s) from a Sentinel notification.",
            user.name,
            len(trusted),
        )
        return {"status": "trusted", "device_keys": trusted}

    async def _outcome_for_undo(self, anomaly_id: str) -> dict[str, Any] | None:
        """
        Turn back on what Sentinel turned off by itself for this alert (#789).

        What to put back is read from the audit record of the action, never
        from the tap: the devices a call of Sentinel's was answered for and
        that show its change, and of those only the ones still in that state
        (one the user or an automation has switched since is left as it is).
        Once per action, and not from a push older than a day. Returns None
        when there is no such action to answer, so the record is not touched.
        """
        record = self._audit_store.action_record(anomaly_id)
        if record is None:
            LOGGER.info("Undo ignored for %s: Sentinel ran no action.", anomaly_id)
            return None
        execution_id = str(record.get("execution_id"))
        notified = dt_util.parse_datetime(
            str(record.get("notification", {}).get("notified_at") or "")
        )
        if (
            execution_id in self._undone
            or (record.get("response_outcome") or {}).get("status") == "undone"
            or notified is None
            or dt_util.utcnow() - dt_util.as_utc(notified) > _UNDO_MAX_AGE
        ):
            LOGGER.info(
                "Undo ignored for %s: already done, or the alert is too old.",
                anomaly_id,
            )
            return None
        # Claimed before anything is awaited: a tap on a second phone finds it.
        self._undone.add(execution_id)

        calls: dict[str, list[str]] = {}
        for result in record["action_outcome"]["actions"]:
            reverse = REVERSE_SERVICE.get(result.get("service", ""))
            if result.get("status") != "ok" or reverse is None:
                continue
            after = STATE_AFTER_SERVICE[result["service"]]
            unconfirmed = set(result.get("not_confirmed") or ())
            for entity_id in result["entity_ids"]:
                state = self._hass.states.get(entity_id)
                if (
                    entity_id not in unconfirmed
                    and state is not None
                    and state.state == after
                ):
                    calls.setdefault(reverse, []).append(entity_id)
        if not calls:
            self._undone.discard(execution_id)
            await self._async_send_agent_reply(notif_msg(self._hass, "undo_nothing"))
            return {"status": "nothing_to_undo", "actions": []}

        results: list[dict[str, Any]] = []
        for service, entity_ids in calls.items():
            domain, _, name = service.partition(".")
            error: str | None = None
            try:
                await asyncio.wait_for(
                    self._hass.services.async_call(
                        domain, name, {"entity_id": entity_ids}, blocking=True
                    ),
                    _UNDO_TIMEOUT_S,
                )
            except TimeoutError:
                error = f"no answer within {_UNDO_TIMEOUT_S:g} s"
            except Exception as err:  # noqa: BLE001 - any failure is the outcome
                error = str(err) or type(err).__name__
            results.append(
                {
                    "service": service,
                    "entity_ids": entity_ids,
                    "status": "error" if error else "ok",
                    **({"error": error} if error else {}),
                }
            )
            LOGGER.info(
                "Undo of Sentinel's action for %s: %s on %s: %s.",
                anomaly_id,
                service,
                ", ".join(entity_ids),
                error or "ok",
            )
        touched = [e for result in results for e in result["entity_ids"]]
        if self.on_undo is not None:
            # Also when a call failed or got no answer: the device may be on,
            # and the user asked for it to be.
            self.on_undo(touched)
        failed = [e for r in results if r["status"] != "ok" for e in r["entity_ids"]]
        if failed:
            # A failed Undo may be tried again.
            self._undone.discard(execution_id)
        await self._async_send_agent_reply(
            notif_msg(
                self._hass,
                "undo_failed" if failed else "undo_done",
                targets=self._names(failed or touched),
            )
        )
        return {"status": "undo_failed" if failed else "undone", "actions": results}

    def _names(self, entity_ids: list[str]) -> str:
        """Return the devices' names for a push: the first few and a count."""
        names = []
        for entity_id in entity_ids[:_UNDO_MAX_NAMES]:
            state = self._hass.states.get(entity_id)
            names.append(" ".join(str(getattr(state, "name", "") or entity_id).split()))
        text = ", ".join(names)
        more = len(entity_ids) - _UNDO_MAX_NAMES
        if more > 0:
            text = f"{text}, {notif_msg(self._hass, 'also_more', count=more)}"
        return text

    def _resolve_agent_entity_id(self) -> str | None:
        """Resolve the HGA conversation entity_id from the entity registry."""
        if self._conversation_entity_id_override is not None:
            return self._conversation_entity_id_override
        if not self._entry_id:
            return None
        registry = er.async_get(self._hass)
        return registry.async_get_entity_id("conversation", DOMAIN, self._entry_id)

    async def _outcome_for_execute(
        self, finding: AnomalyFinding | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Call the conversation agent to execute; fall back to event for blueprints."""
        if finding is None:
            LOGGER.warning("Execute: finding not found (cleaned up or expired).")
            return {"status": "missing_finding"}
        if finding.is_sensitive:
            return {
                "status": "blocked",
                "reason": "Sensitive action requires agent confirmation.",
            }
        entity_id = self._resolve_agent_entity_id()
        if not entity_id:
            # No entity found — fire the event so a blueprint can handle it.
            LOGGER.info("No conversation entity; firing execute_requested event.")
            event_data = _build_execute_event_data(finding, payload)
            self._hass.bus.async_fire(EVENT_SENTINEL_EXECUTE_REQUESTED, event_data)
            return {
                "status": "event_fired",
                "event_type": EVENT_SENTINEL_EXECUTE_REQUESTED,
            }
        LOGGER.debug("Calling conversation agent %s for execute.", entity_id)
        prompt = _build_execute_prompt(finding)
        result = await self._hass.services.async_call(
            "conversation",
            "process",
            {"agent_id": entity_id, "text": prompt},
            blocking=True,
            return_response=True,
        )
        reply = _extract_speech(result)
        reply_sent = False
        if reply and self._notify_service:
            await self._async_send_agent_reply(reply)
            reply_sent = True
            LOGGER.debug("Agent reply sent via %s.", self._notify_service)
        elif not reply:
            LOGGER.warning("Agent returned no speech reply.")
        elif not self._notify_service:
            LOGGER.debug("Agent called successfully but no notify_service configured.")
        return {
            "status": "agent_called",
            "entity_id": entity_id,
            "reply_sent": reply_sent,
        }

    async def _outcome_for_handoff(
        self, finding: AnomalyFinding | None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Call the conversation agent directly; fall back to event for blueprints."""
        if finding is None:
            LOGGER.warning("Handoff: finding not found (cleaned up or expired).")
            return {"status": "missing_finding"}
        entity_id = self._resolve_agent_entity_id()
        if not entity_id:
            # No entity found — fire the event so a blueprint can handle it.
            LOGGER.info("No conversation entity; firing ask_requested event.")
            event_data = _build_ask_event_data(finding, payload)
            self._hass.bus.async_fire(EVENT_SENTINEL_ASK_REQUESTED, event_data)
            return {"status": "event_fired", "event_type": EVENT_SENTINEL_ASK_REQUESTED}
        LOGGER.debug("Calling conversation agent %s for handoff.", entity_id)
        prompt = _build_ask_prompt(finding)
        result = await self._hass.services.async_call(
            "conversation",
            "process",
            {"agent_id": entity_id, "text": prompt},
            blocking=True,
            return_response=True,
        )
        reply = _extract_speech(result)
        reply_sent = False
        if reply and self._notify_service:
            await self._async_send_agent_reply(reply)
            reply_sent = True
            LOGGER.debug("Agent reply sent via %s.", self._notify_service)
        elif not reply:
            LOGGER.warning("Agent returned no speech reply.")
        elif not self._notify_service:
            LOGGER.debug("Agent called successfully but no notify_service configured.")
        return {
            "status": "agent_called",
            "entity_id": entity_id,
            "reply_sent": reply_sent,
        }

    async def _async_send_agent_reply(self, reply_text: str) -> None:
        """Send the agent reply as a push notification."""
        if not self._notify_service:
            return
        domain, _, service = self._notify_service.partition(".")
        if not service:
            service = self._notify_service
            domain = "notify"
        # Add notification data to make it actionable when tapped.
        cleaned = (
            extract_final(reply_text, max_chars=220).replace("**", "").replace("`", "")
        )
        notification_data = {
            "title": "Home Generative Agent",
            "message": cleaned,
            "data": {
                # Tag to group with other HGA notifications
                "tag": "hga_sentinel_reply",
                # For iOS: tapping could open HA to a view (no conversation URL)
                # "url": "/config/integrations"
            },
        }
        await self._hass.services.async_call(
            domain,
            service,
            notification_data,
            blocking=False,
        )


def _extract_speech(response: dict[str, Any] | None) -> str | None:
    """Extract the plain-speech text from a conversation.process response."""
    try:
        return response["response"]["speech"]["plain"]["speech"]  # type: ignore[index]
    except (KeyError, TypeError):
        return None


def _involves_camera(finding: AnomalyFinding) -> bool:
    """Return True if any triggering entity is a camera."""
    return any(e.startswith("camera.") for e in finding.triggering_entities)


def _format_evidence_summary(evidence: dict[str, Any]) -> str:
    """Return a compact key=value summary of alert-time evidence for the prompt."""
    skip = {"entity_id", "friendly_name", "area"}
    parts = [f"{k}={v}" for k, v in evidence.items() if k not in skip and v is not None]
    return ", ".join(parts[:6]) or "see entity"


def _build_entity_staleness_execute_prompt(finding: AnomalyFinding) -> str:
    """Build execute prompt for entity_staleness findings."""
    entity_id = finding.evidence.get("entity_id") or (
        finding.triggering_entities[0] if finding.triggering_entities else None
    )
    friendly = finding.evidence.get("friendly_name") or (
        entity_id.split(".")[-1].replace("_", " ").title() if entity_id else "an entity"
    )
    detected_at_str = dt_util.as_utc(finding.detected_at).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )
    age_hours = finding.evidence.get("age_hours")
    age_str = (
        f"{float(age_hours):.0f}h" if age_hours is not None else "an extended period"
    )
    max_stale_hours = finding.evidence.get("max_stale_hours", 24)
    is_person = bool(entity_id and entity_id.startswith("person."))

    if is_person:
        resolution_clause = (
            f"Use GetLiveContext to check the current state of {entity_id}. "
            f"This alert resolves ONLY if {friendly} is now home (state = 'home'). "
            f"A Home Assistant restart resets last_changed without resuming "
            f"location tracking — do NOT report resolved if last_changed looks recent. "
            f"If {friendly} is still not_home, acknowledge the staleness and advise "
            f"the user to check whether {friendly}'s phone is on and reachable."
        )
    else:
        resolution_clause = (
            f"Use GetLiveContext to check the current state of {entity_id}. "
            f"This alert resolves only if the sensor has genuinely updated since "
            f"{detected_at_str}. A system restart resets timestamps without the sensor "
            f"actually reporting new data — report what you find honestly."
        )

    return (
        f"Sentinel staleness alert detected at {detected_at_str}: "
        f"{friendly} ({entity_id}) had not updated for {age_str} "
        f"(threshold: {max_stale_hours}h). "
        f"{resolution_clause} "
        f"After assessing, reply in 1-2 plain-text sentences under 220 characters."
    )


def _build_execute_prompt(finding: AnomalyFinding) -> str:
    """Build a natural-language prompt for non-sensitive execute actions."""
    if finding.evidence.get("template_id") == "entity_staleness":
        return _build_entity_staleness_execute_prompt(finding)
    # The device the push named (#731): the agent is told the same primary.
    entity_id = subject_entity(finding) or (
        finding.triggering_entities[0] if finding.triggering_entities else None
    )
    friendly = finding.evidence.get("friendly_name") or (
        entity_id.split(".")[-1].replace("_", " ").title() if entity_id else "an entity"
    )
    suggested = (
        ", ".join(finding.suggested_actions)
        if finding.suggested_actions
        else "take appropriate action"
    )
    entity_clause = f" (entity_id: {entity_id})" if entity_id else ""
    extra = [e for e in finding.triggering_entities if e != entity_id]
    extra_clause = f" Also involved: {', '.join(extra)}." if extra else ""
    camera_clause = (
        " Also call get_camera_last_events to retrieve face recognition results"
        " and scene descriptions for the relevant camera(s)."
        if _involves_camera(finding)
        else ""
    )
    detected_at_str = dt_util.as_utc(finding.detected_at).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )
    evidence_summary = _format_evidence_summary(finding.evidence)
    return (
        f"Sentinel alert — {finding.severity} severity, "
        f"{finding.confidence:.0%} confidence, detected at {detected_at_str}. "
        f"Primary device: {friendly}{entity_clause}.{extra_clause} "
        f"Alert-time evidence: {evidence_summary}. "
        f"Suggested action: {suggested}. "
        f"Use GetLiveContext to check whether the alert condition is still active "
        f"(state may have changed since detection).{camera_clause} "
        f"If still active, use your Home Assistant tools to take "
        f"the suggested action now. "
        f"If the condition has since resolved, explicitly acknowledge what Sentinel "
        f"detected at {detected_at_str} and confirm it has resolved — "
        f"do not simply report current state without referencing the original alert. "
        f"After acting, reply in 1-2 plain-text sentences under 220 characters: "
        f"state what you did, or why you could not and what the user should do."
    )


def _build_ask_prompt(finding: AnomalyFinding) -> str:
    """Build a natural-language prompt from a finding for agent handoff."""
    # The device the push named (#731): the agent is told the same primary.
    entity_id = subject_entity(finding) or (
        finding.triggering_entities[0] if finding.triggering_entities else None
    )
    friendly = finding.evidence.get("friendly_name") or (
        entity_id.split(".")[-1].replace("_", " ").title() if entity_id else "an entity"
    )
    suggested = (
        ", ".join(finding.suggested_actions)
        if finding.suggested_actions
        else "take appropriate action"
    )
    entity_clause = f" (entity_id: {entity_id})" if entity_id else ""
    extra = [e for e in finding.triggering_entities if e != entity_id]
    extra_clause = f" Also involved: {', '.join(extra)}." if extra else ""
    camera_clause = (
        " Also call get_camera_last_events to retrieve face recognition results"
        " and scene descriptions for the relevant camera(s)."
        if _involves_camera(finding)
        else ""
    )
    detected_at_str = dt_util.as_utc(finding.detected_at).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )
    evidence_summary = _format_evidence_summary(finding.evidence)

    template_id = finding.evidence.get("template_id", "")
    if template_id == "alarm_disarmed_open_entry":
        entry_id = str(finding.evidence.get("entry_entity_id") or entity_id or "")
        entry_domain = entry_id.split(".", maxsplit=1)[0] if "." in entry_id else ""
        if entry_domain == "cover":
            action_clause = (
                f"Use your Home Assistant tools to close the cover entity {entry_id}."
            )
        else:
            action_clause = (
                f"The open entry ({entry_id}) is a read-only sensor — "
                f"you cannot close it programmatically. "
                f"Check if someone is home using GetLiveContext. "
                f"If home, this is likely expected behaviour; tell the user they can "
                f"close it manually or tap 'Snooze 24h' / 'Snooze Always' on the alert "
                f"if this is routine. Do NOT attempt to arm the alarm."
            )
    else:
        action_clause = (
            "If still active, use your Home Assistant tools to perform "
            "the suggested action now."
        )

    return (
        f"Sentinel security alert — {finding.severity} severity, "
        f"{finding.confidence:.0%} confidence, detected at {detected_at_str}. "
        f"Primary device: {friendly}{entity_clause}.{extra_clause} "
        f"Alert-time evidence: {evidence_summary}. "
        f"Suggested remediation: {suggested}. "
        f"Use GetLiveContext to check whether the alert condition is still active "
        f"(state may have changed since detection).{camera_clause} "
        f"{action_clause} "
        f"If the condition has since resolved, explicitly acknowledge what Sentinel "
        f"detected at {detected_at_str} and confirm it has resolved. "
        f"Do not ask clarifying questions — proceed autonomously. "
        f"If the action requires a PIN or alarm code you cannot obtain, "
        f"report that you cannot complete it; instruct the user to handle it manually. "
        f"After acting, reply in 1-2 plain-text sentences under 220 characters: "
        f"state what you did or could not do."
    )


def _build_ask_event_data(
    finding: AnomalyFinding, payload: dict[str, Any]
) -> dict[str, Any]:
    """Build payload for the hga_sentinel_ask_requested event."""
    return {
        **_build_execute_event_data(finding, payload),
        "suggested_prompt": _build_ask_prompt(finding),
    }


def _build_execute_event_data(
    finding: AnomalyFinding, payload: dict[str, Any]
) -> dict[str, Any]:
    """Build deterministic payload for automation execution hooks."""
    return {
        "requested_at": dt_util.as_utc(dt_util.utcnow()).isoformat(),
        "anomaly_id": finding.anomaly_id,
        "type": finding.type,
        "severity": finding.severity,
        "confidence": finding.confidence,
        "triggering_entities": list(finding.triggering_entities),
        "suggested_actions": list(finding.suggested_actions),
        "is_sensitive": finding.is_sensitive,
        "evidence": finding.evidence,
        "detected_at": dt_util.as_utc(finding.detected_at).isoformat(),
        "mobile_action_payload": dict(payload),
    }
