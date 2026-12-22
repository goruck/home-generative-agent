"""Notification action handling for sentinel findings."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.core import Context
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
from custom_components.home_generative_agent.sentinel.notifier import (
    any_call_made,
    call_was_made,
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
    from collections.abc import Awaitable, Callable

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
# A clock set back a little does not make an alert "from the future".
_UNDO_CLOCK_SLACK = timedelta(minutes=5)
# A device may show Sentinel's action this long after its call was answered
# and still count as unchanged since.
_UNDO_CHANGE_SLACK = timedelta(seconds=30)
# How long a device is given to show the Undo before it is said to have failed.
_UNDO_CONFIRM_WAIT_S = 3.0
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
        # Set by setup: False for an action of an earlier trip, by its start.
        self.undo_allowed: Callable[[str | None], bool] | None = None
        # Set by setup: why the reverse calls need a person, as for an
        # Execute tap (#831), or None.
        self.undo_block_reason: Callable[[dict[str, list[str]]], str | None] | None = (
            None
        )
        # Set by setup: makes a finding's stored calls for an Execute tap.
        self.run_on_tap: (
            Callable[[AnomalyFinding, str | None], Awaitable[dict[str, Any]]] | None
        ) = None
        # Automatic actions already put back, by execution id: one Undo each.
        self._undone: set[str] = set()

    def register_finding(self, finding: AnomalyFinding) -> None:
        """Register a finding for action callbacks."""
        self._pending_findings[finding.anomaly_id] = finding

    async def handle_action(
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
        if action == ACT_UNDO:
            # On its own path: it answers Sentinel's action, not the alert, so
            # the alert's pending finding, hold and other buttons stay as
            # they are, also when the tap is ignored.
            await self._undo(anomaly_id, payload, user_id)
            return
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
                outcome = await self._outcome_for_execute(finding, payload, user_id)
            elif action == "handoff":
                # Delegate to the conversation agent for PIN-gated or sensitive
                # actions.
                outcome = await self._outcome_for_handoff(finding, payload)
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

    async def _undo(
        self, anomaly_id: str, payload: dict[str, Any], user_id: str | None = None
    ) -> None:
        """
        Turn back on what Sentinel turned off by itself for this alert (#789).

        What to put back is read from the audit record of the action, never
        from the tap: the devices a call of Sentinel's was answered for and
        that showed its change. Of those, one that is on again is only left
        alone from here on; one that is off is turned on, unless it changed
        again after Sentinel's action (someone switched it since).

        Once per action; not from a push older than a day, and not once
        everyone has come home and left again. The outcome is written on
        that same record, in a field of its own, before the push that says
        what happened.
        """
        record = self._audit_store.action_record(anomaly_id)
        if record is None:
            LOGGER.info("Undo ignored for %s: Sentinel ran no action.", anomaly_id)
            return
        execution_id = str(record.get("execution_id"))
        if execution_id in self._undone or (
            (record.get("undo_outcome") or {}).get("status") == "undone"
        ):
            LOGGER.info("Undo ignored for %s: already done.", anomaly_id)
            return
        if (reason := self._undo_refused(record)) is not None:
            LOGGER.info("Undo ignored for %s: %s.", anomaly_id, reason)
            await self._answer_undo(anomaly_id, "undo_refused", [])
            return
        if (blocked := self._undo_blocked(record)) is not None:
            if self.on_undo is not None:
                # The tap still says the user wants them on, as an Undo that
                # ran does: the rule leaves alone the plugs it would have
                # turned on and those already back on.
                _calls, already = self._undo_targets(record)
                self.on_undo([*(e for ids in blocked.values() for e in ids), *already])
            await self._answer_undo_blocked(anomaly_id, blocked)
            return
        # Claimed before anything is awaited: a tap on a second phone finds it.
        self._undone.add(execution_id)
        done = False
        try:
            outcome = await self._undo_calls(anomaly_id, record, user_id)
            done = outcome["status"] == "undone"
            await self._audit_store.async_record_undo(
                record,
                {"action": ACT_UNDO, "payload": payload, "user_id": user_id},
                outcome,
            )
        finally:
            if not done:
                # Not done, or not known to be: the tap may be tried again.
                self._undone.discard(execution_id)
        key = {"undone": "undo_done", "undo_failed": "undo_failed"}.get(
            outcome["status"], "undo_nothing"
        )
        await self._answer_undo(
            anomaly_id, key, outcome["failed"] or outcome["turned_on"]
        )

    async def _answer_undo(
        self, anomaly_id: str, key: str, entity_ids: list[str]
    ) -> None:
        """Send the push that answers an Undo; a failure to send is logged."""
        try:
            await self._async_send_agent_reply(
                notif_msg(self._hass, key, targets=self._names(entity_ids))
            )
        except Exception:
            # What the Undo did is on record; only the push saying so is not.
            LOGGER.warning(
                "Could not send the answer to an Undo for %s.",
                anomaly_id,
                exc_info=True,
            )

    def _undo_blocked(self, record: dict[str, Any]) -> dict[str, list[str]] | None:
        """
        Return the reverse calls the floor refuses, or None (#831).

        Turning a plug back on can start what turning it off did not: a
        template switch's ``turn_on`` script, an automation waiting for it to
        come on. It is read as an Execute tap is; a check that cannot run
        refuses, as the floor does.
        """
        if self.undo_block_reason is None:
            return None
        calls, _already = self._undo_targets(record)
        if not calls:
            return None
        try:
            reason = self.undo_block_reason(calls)
        except Exception:
            LOGGER.exception("Undo refused: could not check what it would start.")
            reason = "critical_action"
        if reason is None:
            return None
        LOGGER.info(
            "Undo refused for %s: %s needs a person (%s).",
            record.get("anomaly_id") or "an alert",
            "; ".join(f"{s} on {', '.join(e)}" for s, e in calls.items()),
            reason,
        )
        return calls

    async def _answer_undo_blocked(
        self, anomaly_id: str, calls: dict[str, list[str]]
    ) -> None:
        """Send the push that says an Undo needs the user; a failure is logged."""
        try:
            await self._async_send_agent_reply(
                notif_msg(
                    self._hass,
                    "execute_needs_you",
                    actions=", ".join(calls),
                    targets=self._names([e for ids in calls.values() for e in ids]),
                )
            )
        except Exception:
            LOGGER.warning(
                "Could not send the answer to an Undo for %s.",
                anomaly_id,
                exc_info=True,
            )

    def _undo_refused(self, record: dict[str, Any]) -> str | None:
        """Return why *record*'s action is not to be undone now, or None."""
        notified = dt_util.parse_datetime(
            str((record.get("notification") or {}).get("notified_at") or "")
        )
        if notified is None:
            return "its alert has no time"
        age = dt_util.utcnow() - dt_util.as_utc(notified)
        if not timedelta(0) <= age + _UNDO_CLOCK_SLACK <= _UNDO_MAX_AGE:
            return "the alert is too old"
        finding = record.get("finding") or {}
        # A grouped alert keeps each part's evidence with the part.
        shown = (record.get("notification") or {}).get("shown_anomaly_id")
        for part in finding.get("constituent_findings") or []:
            if part.get("anomaly_id") == shown:
                finding = part
        evidence = finding.get("evidence") or {}
        if self.undo_allowed is not None and not self.undo_allowed(
            evidence.get("away_since")
        ):
            return "everyone has come home and left again since"
        return None

    def _undo_targets(
        self, record: dict[str, Any]
    ) -> tuple[dict[str, list[str]], list[str]]:
        """
        Return the reverse calls to make, and the devices that are on again.

        A device is turned back on only while it still shows what Sentinel's
        action left, unchanged since: one switched on and off again by
        someone is theirs, and one that is unavailable is left out.
        """
        outcome = record["action_outcome"]
        finished = dt_util.parse_datetime(str(outcome.get("finished_at") or ""))
        calls: dict[str, list[str]] = {}
        already: list[str] = []
        for result in outcome["actions"]:
            service = result.get("service", "")
            reverse = REVERSE_SERVICE.get(service)
            after = STATE_AFTER_SERVICE.get(service)
            before = STATE_AFTER_SERVICE.get(reverse or "")
            if result.get("status") != "ok" or reverse is None or after is None:
                continue
            unconfirmed = set(result.get("not_confirmed") or ())
            for entity_id in result["entity_ids"]:
                state = self._hass.states.get(entity_id)
                if entity_id in unconfirmed or state is None:
                    LOGGER.info(
                        "Undo leaves %s out: it never showed Sentinel's action, "
                        "or is gone.",
                        entity_id,
                    )
                    continue
                if state.state == before:
                    already.append(entity_id)
                elif (
                    state.state == after
                    and finished is not None
                    and state.last_changed
                    <= dt_util.as_utc(finished) + _UNDO_CHANGE_SLACK
                ):
                    calls.setdefault(reverse, []).append(entity_id)
                else:
                    LOGGER.info(
                        "Undo leaves %s as it is (%s): it changed after "
                        "Sentinel's action, or cannot be read.",
                        entity_id,
                        state.state,
                    )
        return calls, already

    async def _undo_calls(
        self, anomaly_id: str, record: dict[str, Any], user_id: str | None = None
    ) -> dict[str, Any]:
        """Make the reverse calls for *record*'s action and return the outcome."""
        calls, already = self._undo_targets(record)
        wanted = [e for entity_ids in calls.values() for e in entity_ids]
        if self.on_undo is not None and (wanted or already):
            # Before any call: the device's own state change wakes the rule,
            # which must find it left alone. One the user already turned on
            # by hand is left alone too: the tap says they want it on.
            self.on_undo([*wanted, *already])
        results: list[dict[str, Any]] = []
        for service, entity_ids in calls.items():
            error = await self._undo_call(service, entity_ids, user_id)
            results.append(
                {
                    "service": service,
                    "entity_ids": entity_ids,
                    "status": "error" if error else "ok",
                    **({"error": error} if error else {}),
                }
            )
        failed = await self._not_restored(results)
        for result in results:
            LOGGER.info(
                "Undo of Sentinel's action for %s: %s on %s: %s.",
                anomaly_id,
                result["service"],
                ", ".join(result["entity_ids"]),
                result.get("error") or "called",
            )
        if not wanted:
            status = "nothing_to_undo"
        else:
            status = "undo_failed" if failed else "undone"
        return {
            "status": status,
            "actions": results,
            "turned_on": [e for e in wanted if e not in failed],
            "failed": failed,
            "already_on": already,
        }

    async def _undo_call(
        self, service: str, entity_ids: list[str], user_id: str | None = None
    ) -> str | None:
        """Call *service* on *entity_ids* as the user who tapped; return the error."""
        domain, _, name = service.partition(".")
        task = self._hass.async_create_task(
            self._hass.services.async_call(
                domain,
                name,
                {"entity_id": entity_ids},
                blocking=True,
                # The logbook then names who turned it back on.
                context=Context(user_id=user_id),
            )
        )
        # Not wait_for: it waits for the cancelled call to end, and a call
        # that does not end would hold the Undo for good.
        done, _pending = await asyncio.wait({task}, timeout=_UNDO_TIMEOUT_S)
        if not done:
            task.cancel()
            return f"no answer within {_UNDO_TIMEOUT_S:g} s"
        if task.cancelled():
            return "cancelled"
        if (err := task.exception()) is not None:
            return str(err) or type(err).__name__
        return None

    async def _not_restored(self, results: list[dict[str, Any]]) -> list[str]:
        """
        Return the devices that do not show the Undo, also after a short wait.

        By the device's state alone. An answered call is no proof: a device
        that ignored it is said to have failed, and the Undo may be tried
        again. Nor is a failed call proof of the opposite: a device that came
        on after a call that errored or got no answer is on.
        """

        def _late() -> list[str]:
            return [
                entity_id
                for result in results
                for entity_id in result["entity_ids"]
                if getattr(self._hass.states.get(entity_id), "state", None)
                != STATE_AFTER_SERVICE.get(result["service"])
            ]

        if _late():
            await asyncio.sleep(_UNDO_CONFIRM_WAIT_S)
        return _late()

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
        self,
        finding: AnomalyFinding | None,
        payload: dict[str, Any],
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Run what the alert offers to do.

        A finding a rule built its own actions for makes those calls (#789);
        any other one goes to the conversation agent, or to a blueprint
        through an event when there is no agent.
        """
        if finding is None:
            LOGGER.warning("Execute: finding not found (cleaned up or expired).")
            return {"status": "missing_finding"}
        if finding.is_sensitive:
            return {
                "status": "blocked",
                "reason": "Sensitive action requires agent confirmation.",
            }
        if finding.actions:
            return await self._outcome_for_tap(finding, user_id)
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

    async def _outcome_for_tap(
        self, finding: AnomalyFinding, user_id: str | None
    ) -> dict[str, Any]:
        """
        Make *finding*'s stored calls for an Execute tap, and say how it went.

        Never through a model: the calls are the ones the rule built, on its
        own targets (#789). The engine applies the floor; what it refuses is
        left to the user.

        The outcome kept on record has statuses of its own (``executed``,
        ``execute_failed``, ``blocked``, ``no_longer_due``) and its calls
        under ``calls``: an automatic action's outcome is told apart by its
        ``status`` and ``actions``, and a tap must never read as one (health
        sensor, Undo).
        """
        if self.run_on_tap is None:
            # Sentinel is not running: nothing here may decide on the floor.
            LOGGER.warning(
                "Execute on %s not run: Sentinel is not running.", finding.anomaly_id
            )
            outcome: dict[str, Any] = {"status": "blocked", "reason": "no_sentinel"}
        else:
            outcome = await self.run_on_tap(finding, user_id)
        try:
            await self._async_send_agent_reply(self._tap_answer(finding, outcome))
        except Exception:
            # What the tap did is on record; only the push saying so is not.
            LOGGER.warning(
                "Could not send the answer to an Execute for %s.",
                finding.anomaly_id,
                exc_info=True,
            )
        return _tap_record(outcome)

    def _tap_answer(self, finding: AnomalyFinding, outcome: dict[str, Any]) -> str:
        """
        Return the push that answers an Execute tap, one sentence per kind.

        What did not work comes first: the reply is cut to a few hundred
        characters, and a plug still on matters more than the ones now off.
        """
        targets = self._names(
            [e for action in finding.actions for e in action.entity_ids]
        )
        actions = ", ".join(dict.fromkeys(a.service for a in finding.actions))
        if not any_call_made(outcome):
            return self._not_run_answer(outcome, actions, targets)
        sentences: list[str] = []
        for key in (
            "execute_failed",
            "execute_not_run",
            "execute_unconfirmed",
            "execute_done",
        ):
            by_service: dict[str, list[str]] = {}
            for result in outcome.get("actions", []):
                unconfirmed = set(result.get("not_confirmed") or ())
                for entity_id in result.get("entity_ids", []):
                    if not call_was_made(result):
                        # Refused before it was made: someone came home
                        # between two calls, or Sentinel is stopping.
                        kind = "execute_not_run"
                    elif result.get("status") != "ok":
                        kind = "execute_failed"
                    elif entity_id in unconfirmed:
                        kind = "execute_unconfirmed"
                    else:
                        kind = "execute_done"
                    if kind == key:
                        by_service.setdefault(result["service"], []).append(entity_id)
            sentences.extend(
                notif_msg(self._hass, key, actions=service, targets=self._names(ids))
                for service, ids in by_service.items()
            )
        return " ".join(sentences) or notif_msg(
            self._hass, "execute_not_run", actions=actions, targets=targets
        )

    def _not_run_answer(
        self, outcome: dict[str, Any], actions: str, targets: str
    ) -> str:
        """Return the push for an Execute tap that made no call, by why."""
        reason = outcome.get("reason")
        if outcome.get("status") == "no_longer_due":
            code = outcome.get("reason_code")
            if code in {"someone_home", "trip_ended"}:
                return notif_msg(self._hass, "execute_no_longer_due", targets=targets)
            if code == "presence_unknown":
                return notif_msg(
                    self._hass, "execute_presence_unknown", targets=targets
                )
        elif reason == "target_unavailable":
            return notif_msg(self._hass, "execute_unavailable", targets=targets)
        elif reason in _NEEDS_A_PERSON:
            return notif_msg(
                self._hass, "execute_needs_you", actions=actions, targets=targets
            )
        return notif_msg(
            self._hass, "execute_not_run", actions=actions, targets=targets
        )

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


# Why a tap was refused that only a person can get past: the PIN gate in the
# conversation, or the user in Home Assistant.
_NEEDS_A_PERSON = frozenset(
    {"critical_action", "relay_map_unreadable", "started_step_unreadable"}
)


def _tap_record(outcome: dict[str, Any]) -> dict[str, Any]:
    """
    Return what an Execute tap's *outcome* is kept as on its alert's record.

    A tap that made no call is ``blocked`` or ``no_longer_due``, with why:
    neither changed anything, so neither is kept as an action that acted.
    """
    calls = outcome.get("actions", [])
    status = outcome.get("status")
    if not any_call_made(outcome):
        return {
            "status": "no_longer_due" if status == "no_longer_due" else "blocked",
            "reason": outcome.get("reason") or "not_called",
            **(
                {"reason_code": outcome["reason_code"]}
                if "reason_code" in outcome
                else {}
            ),
            "calls": calls,
        }
    worked = status == "success" and not any(
        result.get("not_confirmed") for result in calls
    )
    return {
        "status": "executed" if worked else "execute_failed",
        "calls": calls,
        "finished_at": outcome.get("finished_at"),
        # Why the calls after the first ones were not made, if one was not.
        **{key: outcome[key] for key in ("reason", "reason_code") if key in outcome},
    }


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


def _alarm_presence_clause(finding: AnomalyFinding) -> str:
    """
    Return the occupancy precondition for an alarm-mode action (issue #1251).

    The alert names the alarm's state and who was home when it was detected.
    Someone may arrive before the tap, and the alarm's state alone still
    matches then: arming away around them would set it off.
    """
    if finding.evidence.get("template_id") != "alarm_state_mismatch":
        return ""
    presence = finding.evidence.get("expected_presence")
    if presence == "away":
        return (
            " The condition includes that nobody is home: check who is home "
            "now, and if anyone is, do not change the alarm and say so."
        )
    if presence == "home":
        return (
            " The condition includes that someone is home: check who is home "
            "now, and if nobody is, do not change the alarm and say so."
        )
    return ""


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
    presence_clause = _alarm_presence_clause(finding)
    return (
        f"Sentinel alert — {finding.severity} severity, "
        f"{finding.confidence:.0%} confidence, detected at {detected_at_str}. "
        f"Primary device: {friendly}{entity_clause}.{extra_clause} "
        f"Alert-time evidence: {evidence_summary}. "
        f"Suggested action: {suggested}. "
        f"Use GetLiveContext to check whether the alert condition is still active "
        f"(state may have changed since detection).{camera_clause}{presence_clause} "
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
